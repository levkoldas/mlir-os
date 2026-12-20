// The parallel forms of fletcher16 and adler32 (pieces of @CHK_PIECE bytes
// combined in order, from @F16_PAR_MIN / @ADLER_PAR_MIN bytes on) against
// serial references, and their serial-versus-parallel timings.
//
// test_checksum_par: on 3 MiB + 123 pseudo-random bytes, for lengths
//   around the piece size and the cutoff and up to the whole buffer:
//   fletcher16 equals a bytewise mod-255 reference, adler32 (from 1 and
//   from a nonzero start) equals the chain of adler32 over 5000-byte
//   steps (each step below the cutoff, so the serial kernel).
// test_checksum_par_bench: 16 KiB .. 16 MiB, serial = the 64 KiB pieces
//   one after another in this task, parallel = one call.
module {
  func.func private @fletcher16(!llvm.ptr, i64) -> i16
  func.func private @adler32(i32, !llvm.ptr, i64) -> i32
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @lens(dense<[0, 1, 65535, 65536, 65537, 131071, 131072, 131073, 262144, 1000003, 3145851]> : tensor<11xi64>) : !llvm.array<11 x i64>
  llvm.mlir.global internal constant @n_f16("fletcher16\00")
  llvm.mlir.global internal constant @n_adler("adler32\00")

  func.func private @f16_ref(%p: !llvm.ptr, %n: i64) -> i16 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0, %b = %c0) -> (i64, i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %vz = arith.extui %v : i8 to i64
      %a0 = arith.addi %a, %vz : i64
      %a1 = arith.remui %a0, %c255 : i64
      %b0 = arith.addi %b, %a1 : i64
      %b1 = arith.remui %b0, %c255 : i64
      scf.yield %a1, %b1 : i64, i64
    }
    %hi = arith.shli %r#1, %c8 : i64
    %w = arith.ori %hi, %r#0 : i64
    %t = arith.trunci %w : i64 to i16
    return %t : i16
  }

  func.func private @adler_steps(%a0: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %step = arith.constant 5000 : i64
    %r = scf.for %lo = %c0 to %n step %step iter_args(%a = %a0) -> (i32) : i64 {
      %hi0 = arith.addi %lo, %step : i64
      %hi = arith.minui %hi0, %n : i64
      %len = arith.subi %hi, %lo : i64
      %q = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @adler32(%a, %q, %len) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %x : i32
    }
    return %r : i32
  }

  func.func @test_checksum_par() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %one = arith.constant 1 : i32
    %start = arith.constant 305419896 : i32
    %size = arith.constant 3145851 : i64
    %seed = arith.constant 88172645463325252 : i64
    %buf = func.call @alloc(%size) : (i64) -> !llvm.ptr
    func.call @t_fill_bytes(%buf, %size, %seed) : (!llvm.ptr, i64, i64) -> ()
    %lens = llvm.mlir.addressof @lens : !llvm.ptr
    %r = scf.for %k = %c0 to %c11 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %lp : !llvm.ptr -> i64
      %code0 = arith.muli %k, %c3 : i64
      %code = arith.addi %code0, %c1 : i64
      %h = func.call @fletcher16(%buf, %n) : (!llvm.ptr, i64) -> i16
      %hr = func.call @f16_ref(%buf, %n) : (!llvm.ptr, i64) -> i16
      %h64 = arith.extui %h : i16 to i64
      %hr64 = arith.extui %hr : i16 to i64
      %a1 = func.call @t_expect_eq(%acc, %h64, %hr64, %code) : (i64, i64, i64, i64) -> i64
      %ad = func.call @adler32(%one, %buf, %n) : (i32, !llvm.ptr, i64) -> i32
      %adr = func.call @adler_steps(%one, %buf, %n) : (i32, !llvm.ptr, i64) -> i32
      %ad64 = arith.extui %ad : i32 to i64
      %adr64 = arith.extui %adr : i32 to i64
      %code2 = arith.addi %code, %c1 : i64
      %a2 = func.call @t_expect_eq(%a1, %ad64, %adr64, %code2) : (i64, i64, i64, i64) -> i64
      %as = func.call @adler32(%start, %buf, %n) : (i32, !llvm.ptr, i64) -> i32
      %asr = func.call @adler_steps(%start, %buf, %n) : (i32, !llvm.ptr, i64) -> i32
      %as64 = arith.extui %as : i32 to i64
      %asr64 = arith.extui %asr : i32 to i64
      %code3 = arith.addi %code2, %c1 : i64
      %a3 = func.call @t_expect_eq(%a2, %as64, %asr64, %code3) : (i64, i64, i64, i64) -> i64
      scf.yield %a3 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Bench callbacks; ctx = {p, n}.
  func.func private @ctx_get(%ctx: !llvm.ptr) -> (!llvm.ptr, i64) {
    %p = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    return %p, %n : !llvm.ptr, i64
  }
  func.func private @f16_pieces(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %piece = arith.constant 65536 : i64
    %x:2 = func.call @ctx_get(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    scf.for %lo = %c0 to %x#1 step %piece : i64 {
      %hi0 = arith.addi %lo, %piece : i64
      %hi = arith.minui %hi0, %x#1 : i64
      %len = arith.subi %hi, %lo : i64
      %q = llvm.getelementptr %x#0[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h = func.call @fletcher16(%q, %len) : (!llvm.ptr, i64) -> i16
    }
    return
  }
  func.func private @f16_whole(%ctx: !llvm.ptr) {
    %x:2 = func.call @ctx_get(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %h = func.call @fletcher16(%x#0, %x#1) : (!llvm.ptr, i64) -> i16
    return
  }
  func.func private @adler_pieces(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i32
    %piece = arith.constant 65536 : i64
    %x:2 = func.call @ctx_get(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %r = scf.for %lo = %c0 to %x#1 step %piece iter_args(%a = %one) -> (i32) : i64 {
      %hi0 = arith.addi %lo, %piece : i64
      %hi = arith.minui %hi0, %x#1 : i64
      %len = arith.subi %hi, %lo : i64
      %q = llvm.getelementptr %x#0[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h = func.call @adler32(%a, %q, %len) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %h : i32
    }
    return
  }
  func.func private @adler_whole(%ctx: !llvm.ptr) {
    %one = arith.constant 1 : i32
    %x:2 = func.call @ctx_get(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %h = func.call @adler32(%one, %x#0, %x#1) : (i32, !llvm.ptr, i64) -> i32
    return
  }

  func.func @test_checksum_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %lo = arith.constant 16384 : i64
    %top = arith.constant 16777216 : i64
    %seed = arith.constant 2463534242 : i64
    %buf = func.call @alloc(%top) : (i64) -> !llvm.ptr
    func.call @t_fill_bytes(%buf, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %buf, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %fs = work.fn_addr @f16_pieces
    %fp = work.fn_addr @f16_whole
    %as = work.fn_addr @adler_pieces
    %ap = work.fn_addr @adler_whole
    %nf = llvm.mlir.addressof @n_f16 : !llvm.ptr
    %na = llvm.mlir.addressof @n_adler : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_ns(%fs, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%fp, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%nf, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_ns(%as, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%ap, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%na, %n, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
