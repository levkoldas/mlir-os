// Bulk zeroing (guest/mm/heap.mlir zero_bulk).
//
// test_zero_bulk: for sizes 1, 2, 4, 8, 16 and 32 MiB (plus an odd tail)
// a buffer filled with 0xAA is cleared by zero_bulk; every byte of it must
// read 0 and the byte after it keep 0xAA (the serial reference is a
// memset of the same range).  Then the measurement, best of 3 rounds:
// "bench: zero <KiB> KiB memset <cycles> -> zero_bulk <cycles>", the data
// behind ZERO_PAR_MIN.  grp_alloc_zeroed of 8 MiB must read zero too.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @grp_alloc(i64, i64) -> !llvm.ptr
  llvm.func @grp_alloc_zeroed(i64, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @zero_bulk(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_a("bench: zero \00")
  llvm.mlir.global internal constant @m_b(" KiB memset \00")
  llvm.mlir.global internal constant @m_c(" -> zero_bulk \00")
  llvm.mlir.global internal constant @m_d(" cycles\0A\00")

  // Whether [p, p + n) is all zero (8 bytes a step, then the tail).
  func.func private @all_zero(%p: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %w = arith.divui %n, %c8 : i64
    %orw = scf.for %i = %c0 to %w step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %q : !llvm.ptr -> i64
      %a = arith.ori %acc, %v : i64
      scf.yield %a : i64
    }
    %tb = arith.muli %w, %c8 : i64
    %ort = scf.for %i = %tb to %n step %c1 iter_args(%acc = %orw) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %v64 = arith.extui %v : i8 to i64
      %a = arith.ori %acc, %v64 : i64
      scf.yield %a : i64
    }
    %z = arith.cmpi eq, %ort, %c0 : i64
    return %z : i1
  }

  func.func @test_zero_bulk() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %max = arith.constant 9223372036854775807 : i64
    %aa = arith.constant -86 : i8
    %z8 = arith.constant 0 : i8
    %z = llvm.mlir.zero : !llvm.ptr
    // 32 MiB + one page for the guard byte.
    %cap = arith.constant 33558528 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %z : !llvm.ptr
    %r = scf.if %oom -> (i64) {
      scf.yield %c1 : i64
    } else {
      %res = scf.for %k = %c0 to %c6 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %mib = arith.shli %c1, %k : i64
        %b0 = arith.shli %mib, %c20 : i64
        // An odd tail: stripes of unequal length.
        %odd = arith.constant 4093 : i64
        %n = arith.subi %b0, %odd : i64
        %m:2 = scf.for %rd = %c0 to %c3 step %c1 iter_args(%s = %max, %p = %max) -> (i64, i64) : i64 {
          %f0 = llvm.call @memset(%buf, %aa, %cap) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %t0 = native.rdtsc
          %f1 = llvm.call @memset(%buf, %z8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %t1 = native.rdtsc
          %f2 = llvm.call @memset(%buf, %aa, %cap) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %t2 = native.rdtsc
          llvm.call @zero_bulk(%buf, %n) : (!llvm.ptr, i64) -> ()
          %t3 = native.rdtsc
          %d0 = arith.subi %t1, %t0 : i64
          %d1 = arith.subi %t3, %t2 : i64
          %s1 = arith.minui %s, %d0 : i64
          %p1 = arith.minui %p, %d1 : i64
          scf.yield %s1, %p1 : i64, i64
        }
        %ok = func.call @all_zero(%buf, %n) : (!llvm.ptr, i64) -> i1
        %a1 = llvm.call @t_expect(%acc, %ok, %c2) : (i64, i1, i64) -> i64
        %gp = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %g = llvm.load %gp : !llvm.ptr -> i8
        %gok = arith.cmpi eq, %g, %aa : i8
        %a2 = llvm.call @t_expect(%a1, %gok, %c3) : (i64, i1, i64) -> i64
        %ma = llvm.mlir.addressof @m_a : !llvm.ptr
        llvm.call @puts(%ma) : (!llvm.ptr) -> ()
        %kib = arith.shrui %n, %c10 : i64
        llvm.call @putu64(%kib) : (i64) -> ()
        %mb = llvm.mlir.addressof @m_b : !llvm.ptr
        llvm.call @puts(%mb) : (!llvm.ptr) -> ()
        llvm.call @putu64(%m#0) : (i64) -> ()
        %mc = llvm.mlir.addressof @m_c : !llvm.ptr
        llvm.call @puts(%mc) : (!llvm.ptr) -> ()
        llvm.call @putu64(%m#1) : (i64) -> ()
        %md = llvm.mlir.addressof @m_d : !llvm.ptr
        llvm.call @puts(%md) : (!llvm.ptr) -> ()
        scf.yield %a2 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    }
    // A group allocation of 8 MiB, dirtied and freed first so its memory
    // is likely reused, reads zero.
    %c8m = arith.constant 8388608 : i64
    %d = llvm.call @grp_alloc(%c0, %c8m) : (i64, i64) -> !llvm.ptr
    %dn = llvm.icmp "ne" %d, %z : !llvm.ptr
    scf.if %dn {
      %f = llvm.call @memset(%d, %aa, %c8m) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      llvm.call @free(%d) : (!llvm.ptr) -> ()
    }
    %gz = llvm.call @grp_alloc_zeroed(%c0, %c8m) : (i64, i64) -> !llvm.ptr
    %gnn = llvm.icmp "ne" %gz, %z : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %r2 = llvm.call @t_expect(%r, %gnn, %c4) : (i64, i1, i64) -> i64
    %r3 = scf.if %gnn -> (i64) {
      %ok = func.call @all_zero(%gz, %c8m) : (!llvm.ptr, i64) -> i1
      %c5 = arith.constant 5 : i64
      %v = llvm.call @t_expect(%r2, %ok, %c5) : (i64, i1, i64) -> i64
      llvm.call @free(%gz) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    } else {
      scf.yield %r2 : i64
    }
    return %r3 : i64
  }
}
