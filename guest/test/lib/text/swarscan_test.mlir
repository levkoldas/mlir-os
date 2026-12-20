// swar_eq8 on "plain123": the lowest flagged byte is the first match
// ('a' at byte 2 -> bit 23, '1' at byte 5 -> bit 47); an absent byte gives
// an empty mask.
// test_mem_find_byte: mem_find_byte against a byte loop for every start
// offset 0..40 and length 0..100 of a buffer with the byte at a few
// places (also none), and never past `to`.
// test_mem_find_byte_bench: a 4 MiB buffer without the byte, scanned by a
// byte loop and by mem_find_byte (best of 3); prints
// "memfind: bytes <n> loop_ns <a> vector_ns <b>".
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @mem_find_byte(!llvm.ptr, i64, i64, i8) -> i64
  llvm.mlir.global internal constant @mf0("memfind: bytes \00")
  llvm.mlir.global internal constant @mf1(" loop_ns \00")
  llvm.mlir.global internal constant @mf2(" vector_ns \00")
  llvm.mlir.global internal constant @mf3("\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @swar_eq8(i64, i8) -> i64
  llvm.mlir.global internal constant @sw_ok("swarscan: ok\0A\00")
  llvm.mlir.global internal constant @sw_bad("swarscan: BAD\0A\00")
  llvm.mlir.global internal constant @sw_v("plain123") {alignment = 8 : i64}

  func.func @test_swarscan_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %c23 = arith.constant 23 : i64
    %c47 = arith.constant 47 : i64
    %a = arith.constant 97 : i8
    %one = arith.constant 49 : i8
    %z = arith.constant 122 : i8
    %g = llvm.mlir.addressof @sw_v : !llvm.ptr
    %w = llvm.load %g {alignment = 8 : i64} : !llvm.ptr -> i64
    %ma = llvm.call @swar_eq8(%w, %a) : (i64, i8) -> i64
    %m1 = llvm.call @swar_eq8(%w, %one) : (i64, i8) -> i64
    %mz = llvm.call @swar_eq8(%w, %z) : (i64, i8) -> i64
    %ta = math.cttz %ma : i64
    %t1 = math.cttz %m1 : i64
    %e1 = arith.cmpi eq, %ta, %c23 : i64
    %e2 = arith.cmpi eq, %t1, %c47 : i64
    %e3 = arith.cmpi eq, %mz, %c0 : i64
    %a1 = arith.andi %e1, %e2 : i1
    %pass = arith.andi %a1, %e3 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @sw_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @sw_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  // The byte loop mem_find_byte replaces.
  func.func private @loop_find(%p: !llvm.ptr, %from: i64, %to: i64, %b: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %r = scf.while (%i = %from) : (i64) -> i64 {
      %in = arith.cmpi ult, %i, %to : i64
      %go = scf.if %in -> (i1) {
        %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = llvm.load %q : !llvm.ptr -> i8
        %ne = arith.cmpi ne, %c, %b : i8
        scf.yield %ne : i1
      } else {
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    return %r : i64
  }

  func.func @test_mem_find_byte() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c41 = arith.constant 41 : i64
    %c101 = arith.constant 101 : i64
    %c256 = arith.constant 256 : i64
    %x = arith.constant 120 : i8
    %nl = arith.constant 10 : i8
    %buf = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
    // Placements: none, then the byte at 37, 70 and 200 (one by one,
    // cumulative), so a match sits in a block, in the tail and past `to`.
    %bad = scf.for %round = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %first = arith.cmpi eq, %round, %c0 : i64
      scf.if %first {
        %y = llvm.call @memset(%buf, %x, %c256) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      } else {
        %r1 = arith.cmpi eq, %round, %c1 : i64
        %c2 = arith.constant 2 : i64
        %r2 = arith.cmpi eq, %round, %c2 : i64
        %c37 = arith.constant 37 : i64
        %c70 = arith.constant 70 : i64
        %c200 = arith.constant 200 : i64
        %a0 = arith.select %r2, %c70, %c200 : i64
        %at = arith.select %r1, %c37, %a0 : i64
        %q = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %nl, %q : i8, !llvm.ptr
      }
      %b2 = scf.for %s = %c0 to %c41 step %c1 iter_args(%a2 = %acc) -> (i64) : i64 {
        %b3 = scf.for %l = %c0 to %c101 step %c1 iter_args(%a3 = %a2) -> (i64) : i64 {
          %to = arith.addi %s, %l : i64
          %want = func.call @loop_find(%buf, %s, %to, %nl) : (!llvm.ptr, i64, i64, i8) -> i64
          %got = llvm.call @mem_find_byte(%buf, %s, %to, %nl) : (!llvm.ptr, i64, i64, i8) -> i64
          %ne = arith.cmpi ne, %want, %got : i64
          %inc = arith.extui %ne : i1 to i64
          %a4 = arith.addi %a3, %inc : i64
          scf.yield %a4 : i64
        }
        scf.yield %b3 : i64
      }
      scf.yield %b2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %r = arith.select %ok, %c0, %bad : i64
    return %r : i64
  }

  func.func @test_mem_find_byte_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 4194304 : i64
    %big = arith.constant 9223372036854775807 : i64
    %x = arith.constant 120 : i8
    %nl = arith.constant 10 : i8
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %y = llvm.call @memset(%buf, %x, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t:3 = scf.for %k = %c0 to %c3 step %c1 iter_args(%bl = %big, %bv = %big, %bad = %c0) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %a = func.call @loop_find(%buf, %c0, %n, %nl) : (!llvm.ptr, i64, i64, i8) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %b = llvm.call @mem_find_byte(%buf, %c0, %n, %nl) : (!llvm.ptr, i64, i64, i8) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %bl2 = arith.minsi %bl, %dl : i64
      %bv2 = arith.minsi %bv, %dv : i64
      %ea = arith.cmpi ne, %a, %n : i64
      %eb = arith.cmpi ne, %b, %n : i64
      %e = arith.ori %ea, %eb : i1
      %ei = arith.extui %e : i1 to i64
      %bad2 = arith.addi %bad, %ei : i64
      scf.yield %bl2, %bv2, %bad2 : i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %m0 = llvm.mlir.addressof @mf0 : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m1 = llvm.mlir.addressof @mf1 : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#0) : (i64) -> ()
    %m2 = llvm.mlir.addressof @mf2 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#1) : (i64) -> ()
    %m3 = llvm.mlir.addressof @mf3 : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    return %t#2 : i64
  }
}
