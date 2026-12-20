// Tests for lib/hash/adler32.  Each test returns the 1-based index of the
// first failing check, 0 when all pass.
module {
  func.func private @adler32(i32, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @mix64(i64) -> i64
  llvm.mlir.global internal constant @wiki("\57\69\6B\69\70\65\64\69\61") {addr_space = 0 : i32}

  // adler32("Wikipedia") = 0x11E60398 (zlib); the empty message gives the initial value 1.
  func.func @test_adler32_known() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 1 : i32
    %t3a = llvm.mlir.addressof @wiki : !llvm.ptr
    %t4k = arith.constant 9 : i64
    %t1r = func.call @adler32(%t2k, %t3a, %t4k) : (i32, !llvm.ptr, i64) -> i32
    %t6k = arith.constant 300286872 : i32
    %t5c = arith.cmpi eq, %t1r, %t6k : i32
    %t7idx = arith.constant 1 : i64
    %t8z = arith.cmpi eq, %fail0, %c0 : i64
    %t9nok = arith.xori %t5c, %true : i1
    %t10b = arith.andi %t8z, %t9nok : i1
    %t11fail = arith.select %t10b, %t7idx, %fail0 : i64
    %t13k = arith.constant 1 : i32
    %t14a = llvm.mlir.addressof @wiki : !llvm.ptr
    %t15k = arith.constant 0 : i64
    %t12r = func.call @adler32(%t13k, %t14a, %t15k) : (i32, !llvm.ptr, i64) -> i32
    %t17k = arith.constant 1 : i32
    %t16c = arith.cmpi eq, %t12r, %t17k : i32
    %t18idx = arith.constant 2 : i64
    %t19z = arith.cmpi eq, %t11fail, %c0 : i64
    %t20nok = arith.xori %t16c, %true : i1
    %t21b = arith.andi %t19z, %t20nok : i1
    %t22fail = arith.select %t21b, %t18idx, %t11fail : i64
    return %t22fail : i64
  }

  // 20000 bytes of 0xFF (crosses several 5552-byte reduction blocks at the maximum byte value), one-shot and chained; expected from zlib.adler32.
  func.func @test_adler32_long() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %blen = arith.constant 20000 : i64
    %buf = func.call @alloc(%blen) : (i64) -> !llvm.ptr
    %ff8 = arith.constant -1 : i8
    %m = llvm.call @memset(%buf, %ff8, %blen) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t3k = arith.constant 1 : i32
    %t2r = func.call @adler32(%t3k, %buf, %blen) : (i32, !llvm.ptr, i64) -> i32
    %t5k = arith.constant -1622026652 : i32
    %t4c = arith.cmpi eq, %t2r, %t5k : i32
    %t6idx = arith.constant 1 : i64
    %t7z = arith.cmpi eq, %fail0, %c0 : i64
    %t8nok = arith.xori %t4c, %true : i1
    %t9b = arith.andi %t7z, %t8nok : i1
    %t10fail = arith.select %t9b, %t6idx, %fail0 : i64
    %t12k = arith.constant 1 : i32
    %t13k = arith.constant 7777 : i64
    %t11r = func.call @adler32(%t12k, %buf, %t13k) : (i32, !llvm.ptr, i64) -> i32
    %t14p = llvm.getelementptr %buf[7777] : (!llvm.ptr) -> !llvm.ptr, i8
    %t16k = arith.constant 12223 : i64
    %t15r = func.call @adler32(%t11r, %t14p, %t16k) : (i32, !llvm.ptr, i64) -> i32
    %t18k = arith.constant -1622026652 : i32
    %t17c = arith.cmpi eq, %t15r, %t18k : i32
    %t19idx = arith.constant 2 : i64
    %t20z = arith.cmpi eq, %t10fail, %c0 : i64
    %t21nok = arith.xori %t17c, %true : i1
    %t22b = arith.andi %t20z, %t21nok : i1
    %t23fail = arith.select %t22b, %t19idx, %t10fail : i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %t23fail : i64
  }

  // Every length 0..6000 at offsets 0..2 of mix64 bytes from a varying
  // start value against the byte-at-a-time definition (the vector kernel's
  // 16-byte blocks, its NMAX chunk boundary at 5552 and every tail length);
  // returns 1 + the first failing length.
  func.func @test_adler32_lengths() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c6001 = arith.constant 6001 : i64
    %c6004 = arith.constant 6004 : i64
    %mod = arith.constant 65521 : i64
    %buf = func.call @alloc(%c6004) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c6004 step %c1 : i64 {
      %h = func.call @mix64(%i) : (i64) -> i64
      %b = arith.trunci %h : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %r = scf.for %n = %c0 to %c6001 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %a2 = scf.for %o = %c0 to %c3 step %c1 iter_args(%f = %acc) -> (i64) : i64 {
        %q = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // Start value: a, b < 65521 from mix64(n + o).
        %no = arith.addi %n, %o : i64
        %h = func.call @mix64(%no) : (i64) -> i64
        %sa = arith.remui %h, %mod : i64
        %hb = arith.shrui %h, %c16 : i64
        %sb = arith.remui %hb, %mod : i64
        %ref:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %sa, %y = %sb) -> (i64, i64) : i64 {
          %p = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %p : !llvm.ptr -> i8
          %vz = arith.extui %v : i8 to i64
          %x0 = arith.addi %x, %vz : i64
          %x1 = arith.remui %x0, %mod : i64
          %y0 = arith.addi %y, %x1 : i64
          %y1 = arith.remui %y0, %mod : i64
          scf.yield %x1, %y1 : i64, i64
        }
        %bs = arith.shli %ref#1, %c16 : i64
        %want = arith.ori %bs, %ref#0 : i64
        %ss = arith.shli %sb, %c16 : i64
        %start64 = arith.ori %ss, %sa : i64
        %start = arith.trunci %start64 : i64 to i32
        %got32 = func.call @adler32(%start, %q, %n) : (i32, !llvm.ptr, i64) -> i32
        %got = arith.extui %got32 : i32 to i64
        %ok = arith.cmpi eq, %got, %want : i64
        %none = arith.cmpi eq, %f, %c0 : i64
        %n1 = arith.addi %n, %c1 : i64
        %e = arith.select %ok, %c0, %n1 : i64
        %f1 = arith.select %none, %e, %f : i64
        scf.yield %f1 : i64
      }
      scf.yield %a2 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
