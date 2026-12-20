// Grain of migrate_owner's copy phase (guest/mm/phys.mlir; the data
// behind PHYS_MIGRATE_GRAIN).
//
// test_migrate_copy_grain: the copy phase's shape, n frames of 4 KiB each
// copied by migrate_copy (one memcpy of the allocation per item), run as
// one loop and as a work.parallel_for of grain g, for n = 64, 128, 256
// and 512 (a 2 MiB block of single frames) and g = 8, 16, 32, 64 and 128
// (g < n); every copy must equal its source.  Best of 3 rounds each:
// "bench: migrate copy <n> frames serial <cycles> g8 <cycles> g16 ...".
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_a("bench: migrate copy \00")
  llvm.mlir.global internal constant @m_b(" frames serial \00")
  llvm.mlir.global internal constant @m_g(" g\00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")

  func.func private @copy_one(%dst: !llvm.ptr, %src: !llvm.ptr, %i: i64) {
    %c4096 = arith.constant 4096 : i64
    %o = arith.muli %i, %c4096 : i64
    %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.call @memcpy(%d, %s, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // Cycles of copying n frames, inline (g = 0) or by a parallel_for of
  // grain g; best of 3.
  func.func private @timed(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %max = arith.constant 9223372036854775807 : i64
    %inline = arith.cmpi eq, %g, %c0 : i64
    %best = scf.for %r = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %t0 = native.rdtsc
      scf.if %inline {
        scf.for %i = %c0 to %n step %c1 : i64 {
          func.call @copy_one(%dst, %src, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      } else {
        work.parallel_for %c0 to %n grain %g {
        ^bb0(%i: i64):
          func.call @copy_one(%dst, %src, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          work.parallel_yield
        }
      }
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %dt : i64
      scf.yield %b1 : i64
    }
    return %best : i64
  }

  func.func @test_migrate_copy_grain() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c5 = arith.constant 5 : i64
    %bytes = arith.constant 2097152 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ns = llvm.icmp "ne" %src, %z : !llvm.ptr
    %nd = llvm.icmp "ne" %dst, %z : !llvm.ptr
    %have = arith.andi %ns, %nd : i1
    %a0 = llvm.call @t_expect(%c0, %have, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %have -> (i64) {
      %v = arith.constant 165 : i8
      %x = llvm.call @memset(%src, %v, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %ma = llvm.mlir.addressof @m_a : !llvm.ptr
      %mb = llvm.mlir.addressof @m_b : !llvm.ptr
      %mg = llvm.mlir.addressof @m_g : !llvm.ptr
      %msp = llvm.mlir.addressof @m_sp : !llvm.ptr
      %mnl = llvm.mlir.addressof @m_nl : !llvm.ptr
      // n = 64 << s, s = 0..3; g = 8 << j, j = 0..4, g < n.
      %acc = scf.for %s = %c0 to %c4 step %c1 iter_args(%a = %a0) -> (i64) : i64 {
        %n = arith.shli %c64, %s : i64
        %z8 = arith.constant 0 : i8
        %y = llvm.call @memset(%dst, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %ser = func.call @timed(%dst, %src, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        llvm.call @puts(%ma) : (!llvm.ptr) -> ()
        llvm.call @putu64(%n) : (i64) -> ()
        llvm.call @puts(%mb) : (!llvm.ptr) -> ()
        llvm.call @putu64(%ser) : (i64) -> ()
        scf.for %j = %c0 to %c5 step %c1 : i64 {
          %g = arith.shli %c8, %j : i64
          %fits = arith.cmpi ult, %g, %n : i64
          scf.if %fits {
            %t = func.call @timed(%dst, %src, %n, %g) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            llvm.call @puts(%mg) : (!llvm.ptr) -> ()
            llvm.call @putu64(%g) : (i64) -> ()
            llvm.call @puts(%msp) : (!llvm.ptr) -> ()
            llvm.call @putu64(%t) : (i64) -> ()
          }
        }
        llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
        %c4096 = arith.constant 4096 : i64
        %len = arith.muli %n, %c4096 : i64
        %cmp = llvm.call @memcmp(%dst, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z32 = arith.constant 0 : i32
        %same = arith.cmpi eq, %cmp, %z32 : i32
        %code = arith.addi %s, %c2 : i64
        %a1 = llvm.call @t_expect(%a, %same, %code) : (i64, i1, i64) -> i64
        scf.yield %a1 : i64
      }
      scf.yield %acc : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
