// Chunk-parallel utf8_valid and base64 against their serial paths (the
// same call with preemption disabled, so sched_may_block is false) and
// known answers, and their timings.
//
// test_utf8_valid_par: 1 MiB + 5 bytes of well-formed UTF-8 (pseudo-random
//   code points of 1 to 4 bytes) is valid; each of these defects makes it
//   invalid on both paths: a continuation byte at offset 0, a lone
//   continuation byte right at a 64 KiB chunk start, a 4-byte sequence cut
//   short where it crosses a chunk start, 4 continuation bytes in a row
//   after a chunk start, an overlong 2-byte form in the middle of a chunk.
// test_base64_par: 1 MiB + 2 pseudo-random bytes: b64_encode equals its
//   serial path byte for byte, b64_decode gives the input back (also its
//   serial path), and a '*' in the middle, or '=' before the last quantum,
//   makes decoding fail.
// test_lcs_par: two 1500- and 1700-symbol sequences over 8 symbols (a
//   2.5 Mi-cell table, filled as a tile wavefront): lcs_script gives the
//   same script as its serial path, the script turns a into b, and its
//   length is na + nb - (kept symbols).
// test_text_par_bench: utf8_valid and base64 from 16 KiB to 8 MiB;
//   lcs_script from 128 x 128 to 2047 x 2047 symbols (sides x 3/2).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  func.func private @utf8_valid(!llvm.ptr, i64) -> i1
  func.func private @utf8_encode(i64, !llvm.ptr) -> i64
  func.func private @b64_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @b64_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @lcs_script(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @n_utf8("utf8_valid\00")
  llvm.mlir.global internal constant @n_b64e("b64_encode\00")
  llvm.mlir.global internal constant @n_b64d("b64_decode\00")
  llvm.mlir.global internal constant @n_lcs("lcs_script\00")

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i8) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %v, %q : i8, !llvm.ptr
    return
  }

  // n bytes (n >= 4) of well-formed UTF-8: code points from the generator,
  // 1 to 4 bytes each, the last ones ASCII to land exactly on n.
  func.func private @gen_utf8(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c127 = arith.constant 127 : i64
    %c2047 = arith.constant 2047 : i64
    %c65535 = arith.constant 65535 : i64
    %c1114111 = arith.constant 1114111 : i64
    %lim = arith.subi %n, %c4 : i64
    %end:2 = scf.while (%i = %c0, %x = %seed) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %lim : i64
      scf.condition(%more) %i, %x : i64, i64
    } do {
    ^bb0(%i: i64, %x: i64):
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %c = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %c : i64
      %kind = arith.andi %x3, %c3 : i64
      %v = arith.shrui %x3, %c20 : i64
      %is0 = arith.cmpi eq, %kind, %c0 : i64
      %is1 = arith.cmpi eq, %kind, %c1 : i64
      %c2 = arith.constant 2 : i64
      %is2 = arith.cmpi eq, %kind, %c2 : i64
      %m1 = arith.select %is2, %c65535, %c1114111 : i64
      %m2 = arith.select %is1, %c2047, %m1 : i64
      %m = arith.select %is0, %c127, %m2 : i64
      %cp0 = arith.andi %v, %m : i64
      // Surrogates are not scalar values: use ASCII instead.
      %sl = arith.constant 55296 : i64
      %sh = arith.constant 57343 : i64
      %s1 = arith.cmpi uge, %cp0, %sl : i64
      %s2 = arith.cmpi ule, %cp0, %sh : i64
      %sur = arith.andi %s1, %s2 : i1
      %big = arith.cmpi ugt, %cp0, %c1114111 : i64
      %bad = arith.ori %sur, %big : i1
      %c65 = arith.constant 65 : i64
      %cp = arith.select %bad, %c65, %cp0 : i64
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = func.call @utf8_encode(%cp, %q) : (i64, !llvm.ptr) -> i64
      %i1 = arith.addi %i, %w : i64
      scf.yield %i1, %x3 : i64, i64
    }
    %a = arith.constant 97 : i8
    scf.for %j = %end#0 to %n step %c1 : i64 {
      func.call @st8(%p, %j, %a) : (!llvm.ptr, i64, i8) -> ()
    }
    return
  }

  // (parallel, serial) answers of utf8_valid.
  func.func private @both_valid(%p: !llvm.ptr, %n: i64) -> (i1, i1) {
    %a = func.call @utf8_valid(%p, %n) : (!llvm.ptr, i64) -> i1
    llvm.call @preempt_disable() : () -> ()
    %b = func.call @utf8_valid(%p, %n) : (!llvm.ptr, i64) -> i1
    llvm.call @preempt_enable() : () -> ()
    return %a, %b : i1, i1
  }

  // Checks that p (a copy of the valid text) with the defect applied by
  // the caller is invalid on both paths, then restores it from src.
  func.func private @expect_bad(%acc: i64, %p: !llvm.ptr, %src: !llvm.ptr, %n: i64, %code: i64) -> i64 {
    %t = arith.constant true
    %v:2 = func.call @both_valid(%p, %n) : (!llvm.ptr, i64) -> (i1, i1)
    %nb0 = arith.xori %v#0, %t : i1
    %nb1 = arith.xori %v#1, %t : i1
    %both = arith.andi %nb0, %nb1 : i1
    %r = func.call @t_expect(%acc, %both, %code) : (i64, i1, i64) -> i64
    %u = llvm.call @memcpy(%p, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %r : i64
  }

  func.func @test_utf8_valid_par() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %n = arith.constant 1048581 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %p = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %seed = arith.constant 1234567 : i64
    func.call @gen_utf8(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %u = llvm.call @memcpy(%p, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %v:2 = func.call @both_valid(%p, %n) : (!llvm.ptr, i64) -> (i1, i1)
    %ok = arith.andi %v#0, %v#1 : i1
    %a1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %cont = arith.constant -128 : i8
    // continuation byte at 0
    func.call @st8(%p, %c0, %cont) : (!llvm.ptr, i64, i8) -> ()
    %a2 = func.call @expect_bad(%a1, %p, %src, %n, %c2) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // lone continuation at a chunk start, after ASCII
    %k1 = arith.constant 131072 : i64
    %k1m = arith.subi %k1, %c1 : i64
    %asc = arith.constant 120 : i8
    func.call @st8(%p, %k1m, %asc) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k1, %cont) : (!llvm.ptr, i64, i8) -> ()
    %k1p = arith.addi %k1, %c1 : i64
    func.call @st8(%p, %k1p, %asc) : (!llvm.ptr, i64, i8) -> ()
    %a3 = func.call @expect_bad(%a2, %p, %src, %n, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // F0 9F 98 cut short by ASCII at a chunk start + 1
    %k2 = arith.constant 196608 : i64
    %f0 = arith.constant -16 : i8
    %x9f = arith.constant -97 : i8
    %x98 = arith.constant -104 : i8
    %k2a = arith.subi %k2, %c2 : i64
    %k2b = arith.subi %k2, %c1 : i64
    %k2c = arith.addi %k2, %c1 : i64
    %k2d = arith.subi %k2, %c3 : i64
    func.call @st8(%p, %k2d, %asc) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k2a, %f0) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k2b, %x9f) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k2, %x98) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k2c, %asc) : (!llvm.ptr, i64, i8) -> ()
    %a4 = func.call @expect_bad(%a3, %p, %src, %n, %c4) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // ASCII then 4 continuation bytes from a chunk start
    %k3 = arith.constant 262144 : i64
    %k3m = arith.subi %k3, %c1 : i64
    func.call @st8(%p, %k3m, %asc) : (!llvm.ptr, i64, i8) -> ()
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %o = arith.addi %k3, %j : i64
      func.call @st8(%p, %o, %cont) : (!llvm.ptr, i64, i8) -> ()
    }
    %k3e = arith.addi %k3, %c4 : i64
    func.call @st8(%p, %k3e, %asc) : (!llvm.ptr, i64, i8) -> ()
    %a5 = func.call @expect_bad(%a4, %p, %src, %n, %c5) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // overlong C0 80 between ASCII in the middle of a chunk
    %k4 = arith.constant 500000 : i64
    %c0b = arith.constant -64 : i8
    %k4m = arith.subi %k4, %c1 : i64
    %k4p = arith.addi %k4, %c1 : i64
    %k4q = arith.addi %k4, %c2 : i64
    func.call @st8(%p, %k4m, %asc) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k4, %c0b) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k4p, %cont) : (!llvm.ptr, i64, i8) -> ()
    func.call @st8(%p, %k4q, %asc) : (!llvm.ptr, i64, i8) -> ()
    %a6 = func.call @expect_bad(%a5, %p, %src, %n, %c6) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  func.func @test_base64_par() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %cm1 = arith.constant -1 : i64
    %n = arith.constant 1048578 : i64
    %elen = arith.constant 1398104 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %e1 = llvm.call @alloc(%elen) : (i64) -> !llvm.ptr
    %e2 = llvm.call @alloc(%elen) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %seed = arith.constant 777 : i64
    func.call @t_fill_bytes(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %w1 = func.call @b64_encode(%src, %n, %e1) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @preempt_disable() : () -> ()
    %w2 = func.call @b64_encode(%src, %n, %e2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @preempt_enable() : () -> ()
    %a1 = func.call @t_expect_eq(%c0, %w1, %elen, %c1) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%e1, %e2, %elen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %same, %c2) : (i64, i1, i64) -> i64
    %d1 = func.call @b64_decode(%e1, %elen, %back) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %d1, %n, %c3) : (i64, i64, i64, i64) -> i64
    %rt = func.call @t_memeq(%back, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %rt, %c4) : (i64, i1, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %d2 = func.call @b64_decode(%e1, %elen, %back) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @preempt_enable() : () -> ()
    %a5 = func.call @t_expect_eq(%a4, %d2, %n, %c5) : (i64, i64, i64, i64) -> i64
    %mid = arith.constant 700001 : i64
    %star = arith.constant 42 : i8
    func.call @st8(%e2, %mid, %star) : (!llvm.ptr, i64, i8) -> ()
    %d3 = func.call @b64_decode(%e2, %elen, %back) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a6 = func.call @t_expect_eq(%a5, %d3, %cm1, %c6) : (i64, i64, i64, i64) -> i64
    %eq = arith.constant 61 : i8
    %q = arith.constant 400003 : i64
    func.call @st8(%e1, %q, %eq) : (!llvm.ptr, i64, i8) -> ()
    %d4 = func.call @b64_decode(%e1, %elen, %back) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a7 = func.call @t_expect_eq(%a6, %d4, %cm1, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%e1) : (!llvm.ptr) -> ()
    llvm.call @free(%e2) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  // ctx = {text, n, enc, back}
  func.func private @cx(%ctx: !llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) {
    %p = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %e = llvm.load %ep : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    return %p, %n, %e, %b : !llvm.ptr, i64, !llvm.ptr, !llvm.ptr
  }
  func.func private @b_utf8(%ctx: !llvm.ptr) {
    %x:4 = func.call @cx(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
    %v = func.call @utf8_valid(%x#0, %x#1) : (!llvm.ptr, i64) -> i1
    return
  }
  func.func private @b_enc(%ctx: !llvm.ptr) {
    %x:4 = func.call @cx(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
    %v = func.call @b64_encode(%x#0, %x#1, %x#2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return
  }
  func.func private @b_dec(%ctx: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %x:4 = func.call @cx(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
    %g = arith.divui %x#1, %c3 : i64
    %el = arith.muli %g, %c4 : i64
    %v = func.call @b64_decode(%x#2, %el, %x#3) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return
  }

  func.func @test_text_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %lo = arith.constant 16384 : i64
    %top = arith.constant 8388608 : i64
    %ecap = arith.constant 11184816 : i64
    %txt = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%ecap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %seed = arith.constant 99 : i64
    func.call @gen_utf8(%txt, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %txt, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %enc, %ep : !llvm.ptr, !llvm.ptr
    %bp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %back, %bp : !llvm.ptr, !llvm.ptr
    %fu = work.fn_addr @b_utf8
    %fe = work.fn_addr @b_enc
    %fd = work.fn_addr @b_dec
    %mu = llvm.mlir.addressof @n_utf8 : !llvm.ptr
    %me = llvm.mlir.addressof @n_b64e : !llvm.ptr
    %md = llvm.mlir.addressof @n_b64d : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      // utf8 on a prefix ending on a sequence boundary is not guaranteed:
      // only timing matters here, the answer is ignored.
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%fu, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%fu, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%mu, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_serial_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%me, %n, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %t5 = func.call @t_best3_serial_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t6 = func.call @t_best3_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%md, %n, %t5, %t6) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%txt) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // n symbols 0..7 from the generator.
  func.func private @gen_syms(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %bytes = arith.muli %n, %c8 : i64
    func.call @t_fill_bytes(%p, %bytes, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %q : !llvm.ptr -> i64
      %s = arith.andi %v, %c7 : i64
      llvm.store %s, %q : i64, !llvm.ptr
    }
    return
  }

  func.func @test_lcs_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %na = arith.constant 1500 : i64
    %nb = arith.constant 1700 : i64
    %ba = arith.muli %na, %c8 : i64
    %bb = arith.muli %nb, %c8 : i64
    %a = llvm.call @alloc(%ba) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%bb) : (i64) -> !llvm.ptr
    %nops = arith.addi %na, %nb : i64
    %o1 = llvm.call @alloc(%nops) : (i64) -> !llvm.ptr
    %o2 = llvm.call @alloc(%nops) : (i64) -> !llvm.ptr
    %s1 = arith.constant 1001 : i64
    %s2 = arith.constant 2002 : i64
    func.call @gen_syms(%a, %na, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @gen_syms(%b, %nb, %s2) : (!llvm.ptr, i64, i64) -> ()
    %n1 = func.call @lcs_script(%a, %na, %b, %nb, %o1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @preempt_disable() : () -> ()
    %n2 = func.call @lcs_script(%a, %na, %b, %nb, %o2) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @preempt_enable() : () -> ()
    %x1 = func.call @t_expect_eq(%c0, %n1, %n2, %c1) : (i64, i64, i64, i64) -> i64
    %pos = arith.cmpi sgt, %n1, %c0 : i64
    %x2 = func.call @t_expect(%x1, %pos, %c2) : (i64, i1, i64) -> i64
    %n1c = arith.maxsi %n1, %c0 : i64
    %same = func.call @t_memeq(%o1, %o2, %n1c) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x3 = func.call @t_expect(%x2, %same, %c3) : (i64, i1, i64) -> i64
    // Apply: keep copies a[i], insert copies b[j], delete skips a[i].
    %fin:4 = scf.for %k = %c0 to %n1c step %c1 iter_args(%i = %c0, %j = %c0, %o = %c0, %keeps = %c0) -> (i64, i64, i64, i64) : i64 {
      %op_p = llvm.getelementptr %o1[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.load %op_p : !llvm.ptr -> i8
      %op64 = arith.extui %op : i8 to i64
      %iskeep = arith.cmpi eq, %op64, %c0 : i64
      %isdel = arith.cmpi eq, %op64, %c1 : i64
      %r:4 = scf.if %iskeep -> (i64, i64, i64, i64) {
        %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %pa : !llvm.ptr -> i64
        %po = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %po : i64, !llvm.ptr
        %i2 = arith.addi %i, %c1 : i64
        %j2 = arith.addi %j, %c1 : i64
        %o2x = arith.addi %o, %c1 : i64
        %k2 = arith.addi %keeps, %c1 : i64
        scf.yield %i2, %j2, %o2x, %k2 : i64, i64, i64, i64
      } else {
        %r2:4 = scf.if %isdel -> (i64, i64, i64, i64) {
          %i2 = arith.addi %i, %c1 : i64
          scf.yield %i2, %j, %o, %keeps : i64, i64, i64, i64
        } else {
          %pb = llvm.getelementptr %b[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %pb : !llvm.ptr -> i64
          %po = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %v, %po : i64, !llvm.ptr
          %j2 = arith.addi %j, %c1 : i64
          %o2x = arith.addi %o, %c1 : i64
          scf.yield %i, %j2, %o2x, %keeps : i64, i64, i64, i64
        }
        scf.yield %r2#0, %r2#1, %r2#2, %r2#3 : i64, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
    }
    %ends = arith.cmpi eq, %fin#2, %nb : i64
    %ok1 = func.call @t_memeq(%out, %b, %bb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok = arith.andi %ends, %ok1 : i1
    %x4 = func.call @t_expect(%x3, %ok, %c4) : (i64, i1, i64) -> i64
    %tot = arith.subi %nops, %fin#3 : i64
    %x5 = func.call @t_expect_eq(%x4, %n1, %tot, %c5) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%o1) : (!llvm.ptr) -> ()
    llvm.call @free(%o2) : (!llvm.ptr) -> ()
    return %x5 : i64
  }

  // ctx = {a, b, ops, n}: lcs_script of n x n symbols.
  func.func private @b_lcs(%ctx: !llvm.ptr) {
    %a = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %op = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ops = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %r = func.call @lcs_script(%a, %n, %b, %n, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return
  }

  func.func @test_lcs_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %top = arith.constant 2047 : i64
    %bytes = arith.muli %top, %c8 : i64
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nops = arith.muli %top, %c2 : i64
    %ops = llvm.call @alloc(%nops) : (i64) -> !llvm.ptr
    %s1 = arith.constant 5 : i64
    %s2 = arith.constant 6 : i64
    func.call @gen_syms(%a, %top, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @gen_syms(%b, %top, %s2) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %a, %ctx : !llvm.ptr, !llvm.ptr
    %bp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %b, %bp : !llvm.ptr, !llvm.ptr
    %op = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ops, %op : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %fl = work.fn_addr @b_lcs
    %ml = llvm.mlir.addressof @n_lcs : !llvm.ptr
    %lo = arith.constant 128 : i64
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %cells = arith.muli %n, %n : i64
      %t1 = func.call @t_best3_serial_ns(%fl, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%fl, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%ml, %cells, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %n3h = arith.muli %n, %c3 : i64
      %n2 = arith.divui %n3h, %c2 : i64
      %last = arith.cmpi ult, %n, %top : i64
      %n3 = arith.minui %n2, %top : i64
      %top1 = arith.addi %top, %c1 : i64
      %n4 = arith.select %last, %n3, %top1 : i64
      scf.yield %n4 : i64
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%ops) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

}
