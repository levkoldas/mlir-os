// The data-parallel re_match (lib/text/regex.mlir) on texts of 2 MiB + 11
// bytes (8 speculative chunks) against its serial path (the same call
// with preemption disabled) and known answers, and its timing.
//
// test_regex_par: texts of letters a..o (the generator's bytes mod 15);
//   each case is (pattern, edit, expected answer):
//     1 [0-9]{3}       none                                 0
//     2 [0-9]{3}       "123" across the first chunk start   1 (only the
//                      fix-up's true state sees it)
//     3 q[a-o]*z$      'q' at 100, 'z' at the end           1 (a thread
//                      alive through every chunk: the lockstep never
//                      converges and gives up)
//     4 q[a-o]*z$      as 3 with a 'y' at 1 000 000         0
//     5 ^ab            text starting "ab"                   1
//     6 ^ab            text starting "ba"                   0 (F is dead)
//     7 xy             'x' last byte of chunk 3, 'y' first of chunk 4: 1
//     8 o{40}          none (o runs of 40 are absent)       0
//   Fails with the case number (+ 10 for a serial-path mismatch).
// test_regex_par_bench: [0-9]{3}x over a..o text from 128 KiB to 8 MiB
//   (no match: a full scan), serial path against parallel.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @re_compile(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @re_match(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @re_free(!llvm.ptr)
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  llvm.mlir.global internal constant @p1("[0-9]{3}")
  llvm.mlir.global internal constant @p3("q[a-o]*z$")
  llvm.mlir.global internal constant @p5("^ab")
  llvm.mlir.global internal constant @p7("xy")
  llvm.mlir.global internal constant @p8("o{40}")
  llvm.mlir.global internal constant @pb("[0-9]{3}x")
  llvm.mlir.global internal constant @n_re("re_match\00")

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }

  // n bytes a..o.
  func.func private @letters(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c97 = arith.constant 97 : i64
    func.call @t_fill_bytes(%p, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %v64 = arith.extui %v : i8 to i64
      %m = arith.remui %v64, %c15 : i64
      %ch = arith.addi %m, %c97 : i64
      func.call @st8(%p, %i, %ch) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Case: pattern (p, pl) on text t; 0 when parallel and serial answers
  // equal want, else code (parallel wrong) or code + 10 (serial wrong).
  func.func private @check(%p: !llvm.ptr, %pl: i64, %t: !llvm.ptr, %n: i64, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %re = llvm.call @re_compile(%p, %pl, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %a = llvm.call @re_match(%re, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %b = llvm.call @re_match(%re, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    llvm.call @re_free(%re) : (!llvm.ptr) -> ()
    %oka = arith.cmpi eq, %a, %want : i64
    %okb = arith.cmpi eq, %b, %want : i64
    %cs = arith.addi %code, %c10 : i64
    %r0 = arith.select %okb, %c0, %cs : i64
    %r = arith.select %oka, %r0, %code : i64
    return %r : i64
  }

  func.func private @first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = arith.cmpi eq, %a, %c0 : i64
    %r = arith.select %z, %b, %a : i64
    return %r : i64
  }

  func.func @test_regex_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %n = arith.constant 2097163 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %t = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %seed = arith.constant 1618033 : i64
    func.call @letters(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %u0 = llvm.call @memcpy(%t, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p1 = llvm.mlir.addressof @p1 : !llvm.ptr
    %p3 = llvm.mlir.addressof @p3 : !llvm.ptr
    %p5 = llvm.mlir.addressof @p5 : !llvm.ptr
    %p7 = llvm.mlir.addressof @p7 : !llvm.ptr
    %p8 = llvm.mlir.addressof @p8 : !llvm.ptr
    %r1 = func.call @check(%p1, %c8, %t, %n, %c0, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    // "123" across offset 262144 (the first chunk start)
    %k = arith.constant 262143 : i64
    %d1 = arith.constant 49 : i64
    %d2 = arith.constant 50 : i64
    %d3 = arith.constant 51 : i64
    %k1 = arith.addi %k, %c1 : i64
    %k2 = arith.addi %k, %c2 : i64
    func.call @st8(%t, %k, %d1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%t, %k1, %d2) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%t, %k2, %d3) : (!llvm.ptr, i64, i64) -> ()
    %r2 = func.call @check(%p1, %c8, %t, %n, %c1, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %u1 = llvm.call @memcpy(%t, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // q at 100, z at the end
    %c100 = arith.constant 100 : i64
    %q = arith.constant 113 : i64
    %zc = arith.constant 122 : i64
    %nm1 = arith.subi %n, %c1 : i64
    func.call @st8(%t, %c100, %q) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%t, %nm1, %zc) : (!llvm.ptr, i64, i64) -> ()
    %r3 = func.call @check(%p3, %c9, %t, %n, %c1, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %mid = arith.constant 1000000 : i64
    %yc = arith.constant 121 : i64
    func.call @st8(%t, %mid, %yc) : (!llvm.ptr, i64, i64) -> ()
    %r4 = func.call @check(%p3, %c9, %t, %n, %c0, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %u2 = llvm.call @memcpy(%t, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // ^ab
    %ca = arith.constant 97 : i64
    %cb = arith.constant 98 : i64
    func.call @st8(%t, %c0, %ca) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%t, %c1, %cb) : (!llvm.ptr, i64, i64) -> ()
    %c3l = arith.constant 3 : i64
    %r5 = func.call @check(%p5, %c3l, %t, %n, %c1, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    func.call @st8(%t, %c0, %cb) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%t, %c1, %ca) : (!llvm.ptr, i64, i64) -> ()
    %r6 = func.call @check(%p5, %c3l, %t, %n, %c0, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %u3 = llvm.call @memcpy(%t, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // x | y across the chunk 3 / 4 boundary (offset 1048576)
    %b4 = arith.constant 1048576 : i64
    %b4m = arith.subi %b4, %c1 : i64
    %xc = arith.constant 120 : i64
    func.call @st8(%t, %b4m, %xc) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%t, %b4, %yc) : (!llvm.ptr, i64, i64) -> ()
    %r7 = func.call @check(%p7, %c2, %t, %n, %c1, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %u4 = llvm.call @memcpy(%t, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %c5l = arith.constant 5 : i64
    %r8 = func.call @check(%p8, %c5l, %t, %n, %c0, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    %a1 = func.call @first(%r1, %r2) : (i64, i64) -> i64
    %a2 = func.call @first(%a1, %r3) : (i64, i64) -> i64
    %a3 = func.call @first(%a2, %r4) : (i64, i64) -> i64
    %a4 = func.call @first(%a3, %r5) : (i64, i64) -> i64
    %a5 = func.call @first(%a4, %r6) : (i64, i64) -> i64
    %a6 = func.call @first(%a5, %r7) : (i64, i64) -> i64
    %a7 = func.call @first(%a6, %r8) : (i64, i64) -> i64
    return %a7 : i64
  }

  // ctx = {re, text, n}
  func.func private @b_re(%ctx: !llvm.ptr) {
    %re = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %r = llvm.call @re_match(%re, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_regex_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %lo = arith.constant 131072 : i64
    %top = arith.constant 8388608 : i64
    %t = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %seed = arith.constant 5 : i64
    func.call @letters(%t, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pb = llvm.mlir.addressof @pb : !llvm.ptr
    %re = llvm.call @re_compile(%pb, %c9, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %ctx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %re, %ctx : !llvm.ptr, !llvm.ptr
    %tp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %f = work.fn_addr @b_re
    %m = llvm.mlir.addressof @n_re : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @re_free(%re) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
