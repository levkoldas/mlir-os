// Chunk-parallel twoway_search and ac_next (lib/text/twoway.mlir,
// ahocorasick.mlir) against their serial paths (the same calls with
// preemption disabled) and known answers, and their timings.
//
// test_search_par: 2 MiB + 3 bytes of letters a..o.
//   twoway: "xyzzy" absent (-1); planted at 600 000 and across the chunk
//   start 393 216 (-2 .. +3): 393 214; also "aaaa" in a text of 'a' only
//   (periodic needle, chunk 0's answer 0).
//   ac_next with patterns xyz, pqrs, yz, z over the text with xyz across
//   the chunk start 131 072, pqrs at 1 500 000 and a z at the end: every
//   (pattern, end) pair reported in order on both paths: (0, 131074),
//   (2, 131074), (3, 131074), (1, 1500003), (3, n); then -1.
//   Codes: 1..4 twoway, 5..6 ac (parallel path), +10 serial path.
// test_search_par_bench: both over letters with no match, 32 KiB to 8 MiB.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @twoway_search(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @ac_build(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @ac_next(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ac_free(!llvm.ptr)
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  llvm.mlir.global internal constant @needle("xyzzy")
  llvm.mlir.global internal constant @aaaa("aaaa")
  llvm.mlir.global internal constant @pa("xyz")
  llvm.mlir.global internal constant @pb("pqrs")
  llvm.mlir.global internal constant @pc("yz")
  llvm.mlir.global internal constant @pd("z")
  llvm.mlir.global internal constant @ac_want(dense<[0, 131074, 2, 131074, 3, 131074, 1, 1500004, 3, 0]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @n_tw("twoway_search\00")
  llvm.mlir.global internal constant @n_ac("ac_next\00")

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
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
  func.func private @plant(%t: !llvm.ptr, %at: i64, %s: !llvm.ptr, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %m step %c1 : i64 {
      %q = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %j = arith.addi %at, %i : i64
      %d = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %d : i8, !llvm.ptr
    }
    return
  }

  // twoway on both paths: 0 when both give want, else code / code + 10.
  func.func private @tw(%t: !llvm.ptr, %n: i64, %s: !llvm.ptr, %m: i64, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %a = llvm.call @twoway_search(%t, %n, %s, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %b = llvm.call @twoway_search(%t, %n, %s, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %oka = arith.cmpi eq, %a, %want : i64
    %okb = arith.cmpi eq, %b, %want : i64
    %cs = arith.addi %code, %c10 : i64
    %r0 = arith.select %okb, %c0, %cs : i64
    %r = arith.select %oka, %r0, %code : i64
    return %r : i64
  }

  // The (pattern, end) pairs of ac_next over t into out (2 words each)
  // until -1; returns their count (at most cap).
  func.func private @ac_all(%ac: !llvm.ptr, %t: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cur = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %c24 = arith.constant 24 : i64
    %u = llvm.call @memset(%cur, %z8, %c24) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %r:2 = scf.while (%k = %c0, %go = %c1) : (i64, i64) -> (i64, i64) {
      %g = arith.cmpi ne, %go, %c0 : i64
      %room = arith.cmpi ult, %k, %cap : i64
      %gg = arith.andi %g, %room : i1
      scf.condition(%gg) %k, %go : i64, i64
    } do {
    ^bb0(%k: i64, %go: i64):
      %pid = llvm.call @ac_next(%ac, %t, %n, %cur) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi sge, %pid, %c0 : i64
      %k1 = scf.if %found -> (i64) {
        %pos = llvm.load %cur : !llvm.ptr -> i64
        %k2 = arith.muli %k, %c2 : i64
        %k21 = arith.addi %k2, %c1 : i64
        %p0 = llvm.getelementptr %out[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p1 = llvm.getelementptr %out[%k21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pid, %p0 : i64, !llvm.ptr
        llvm.store %pos, %p1 : i64, !llvm.ptr
        %kk = arith.addi %k, %c1 : i64
        scf.yield %kk : i64
      } else {
        scf.yield %k : i64
      }
      %go1 = arith.extui %found : i1 to i64
      scf.yield %k1, %go1 : i64, i64
    }
    return %r#0 : i64
  }

  // True when the pairs are exactly the expected five.
  func.func private @ac_expect(%out: !llvm.ptr, %k: i64, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %w = llvm.alloca %c10 x i64 : (i64) -> !llvm.ptr
    %e1 = arith.constant 131075 : i64
    %e2 = arith.constant 1500004 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ok0 = arith.cmpi eq, %k, %c5 : i64
    %bad = scf.for %i = %c0 to %c10 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %vp = llvm.mlir.addressof @ac_want : !llvm.ptr
      %vq = llvm.getelementptr %vp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v0 = llvm.load %vq : !llvm.ptr -> i64
      %last = arith.constant 9 : i64
      %isl = arith.cmpi eq, %i, %last : i64
      %v = arith.select %isl, %n, %v0 : i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %p : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %x, %v : i64
      %d = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %d : i64
      scf.yield %b1 : i64
    }
    %ok1 = arith.cmpi eq, %bad, %c0 : i64
    %ok = arith.andi %ok0, %ok1 : i1
    return %ok : i1
  }

  func.func private @first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = arith.cmpi eq, %a, %c0 : i64
    %r = arith.select %z, %b, %a : i64
    return %r : i64
  }

  func.func @test_search_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %n = arith.constant 2097155 : i64
    %t = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %seed = arith.constant 4242 : i64
    func.call @letters(%t, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %nd = llvm.mlir.addressof @needle : !llvm.ptr
    %r1 = func.call @tw(%t, %n, %nd, %c5, %cm1, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %a600 = arith.constant 600000 : i64
    func.call @plant(%t, %a600, %nd, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %r2 = func.call @tw(%t, %n, %nd, %c5, %a600, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %ab = arith.constant 393214 : i64
    func.call @plant(%t, %ab, %nd, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %r3 = func.call @tw(%t, %n, %nd, %c5, %ab, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    // ac: fresh letters, xyz across 131072, pqrs at 1500000, z at the end.
    func.call @letters(%t, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %pa = llvm.mlir.addressof @pa : !llvm.ptr
    %pb = llvm.mlir.addressof @pb : !llvm.ptr
    %pc = llvm.mlir.addressof @pc : !llvm.ptr
    %pd = llvm.mlir.addressof @pd : !llvm.ptr
    %x0 = arith.constant 131072 : i64
    %x1 = arith.subi %x0, %c1 : i64
    func.call @plant(%t, %x1, %pa, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %q0 = arith.constant 1500000 : i64
    func.call @plant(%t, %q0, %pb, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %nm1 = arith.subi %n, %c1 : i64
    func.call @plant(%t, %nm1, %pd, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %pats = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %pp0 = llvm.getelementptr %pats[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %pp1 = llvm.getelementptr %pats[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %pp2 = llvm.getelementptr %pats[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %pp3 = llvm.getelementptr %pats[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %pa, %pp0 : !llvm.ptr, !llvm.ptr
    llvm.store %pb, %pp1 : !llvm.ptr, !llvm.ptr
    llvm.store %pc, %pp2 : !llvm.ptr, !llvm.ptr
    llvm.store %pd, %pp3 : !llvm.ptr, !llvm.ptr
    %lp0 = llvm.getelementptr %lens[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %lp2 = llvm.getelementptr %lens[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %lp3 = llvm.getelementptr %lens[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c3, %lp0 : i64, !llvm.ptr
    llvm.store %c4, %lp1 : i64, !llvm.ptr
    llvm.store %c2, %lp2 : i64, !llvm.ptr
    llvm.store %c1, %lp3 : i64, !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ac = llvm.call @ac_build(%pats, %lens, %c4, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %out = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %c8 = arith.constant 8 : i64
    %k1 = func.call @ac_all(%ac, %t, %n, %out, %c8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok1 = func.call @ac_expect(%out, %k1, %n) : (!llvm.ptr, i64, i64) -> i1
    %r5 = arith.select %ok1, %c0, %c5 : i64
    llvm.call @preempt_disable() : () -> ()
    %k2 = func.call @ac_all(%ac, %t, %n, %out, %c8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %ok2 = func.call @ac_expect(%out, %k2, %n) : (!llvm.ptr, i64, i64) -> i1
    %r6 = arith.select %ok2, %c0, %c15 : i64
    llvm.call @ac_free(%ac) : (!llvm.ptr) -> ()
    // Periodic needle in a periodic text.
    %ca = arith.constant 97 : i8
    %u = llvm.call @memset(%t, %ca, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %aa = llvm.mlir.addressof @aaaa : !llvm.ptr
    %r4 = func.call @tw(%t, %n, %aa, %c4, %c0, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    %a1 = func.call @first(%r1, %r2) : (i64, i64) -> i64
    %a2 = func.call @first(%a1, %r3) : (i64, i64) -> i64
    %a3 = func.call @first(%a2, %r4) : (i64, i64) -> i64
    %a4 = func.call @first(%a3, %r5) : (i64, i64) -> i64
    %a5 = func.call @first(%a4, %r6) : (i64, i64) -> i64
    return %a5 : i64
  }

  // ctx = {text, n, ac}
  func.func private @b_tw(%ctx: !llvm.ptr) {
    %c5 = arith.constant 5 : i64
    %t = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %nd = llvm.mlir.addressof @needle : !llvm.ptr
    %r = llvm.call @twoway_search(%t, %n, %nd, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return
  }
  func.func private @b_ac(%ctx: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %t = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ap = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ac = llvm.load %ap : !llvm.ptr -> !llvm.ptr
    %cur = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %c24 = arith.constant 24 : i64
    %u = llvm.call @memset(%cur, %z8, %c24) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %r = llvm.call @ac_next(%ac, %t, %n, %cur) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return
  }

  func.func @test_search_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %lo = arith.constant 32768 : i64
    %top = arith.constant 8388608 : i64
    %t = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %seed = arith.constant 77 : i64
    func.call @letters(%t, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %pats = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %pa = llvm.mlir.addressof @pa : !llvm.ptr
    %pb = llvm.mlir.addressof @pb : !llvm.ptr
    %pp1 = llvm.getelementptr %pats[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %pa, %pats : !llvm.ptr, !llvm.ptr
    llvm.store %pb, %pp1 : !llvm.ptr, !llvm.ptr
    %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c3, %lens : i64, !llvm.ptr
    llvm.store %c4, %lp1 : i64, !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ac = llvm.call @ac_build(%pats, %lens, %c2, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %ctx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %t, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ap = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ac, %ap : !llvm.ptr, !llvm.ptr
    %f1 = work.fn_addr @b_tw
    %f2 = work.fn_addr @b_ac
    %m1 = llvm.mlir.addressof @n_tw : !llvm.ptr
    %m2 = llvm.mlir.addressof @n_ac : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%f1, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%f1, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m1, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_serial_ns(%f2, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%f2, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m2, %n, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @ac_free(%ac) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
