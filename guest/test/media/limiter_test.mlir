// Lookahead limiter (media/limiter.mlir).  Failure codes name the step.
//   test_limiter_ceiling      stereo, L = 96, ceiling 0.891 (-1 dBFS),
//       release 2400 frames, fed in calls of 1, 7, 960, 13 and 4000 frames:
//       48000 frames of a full-scale square wave (period 200) with +8.0
//       impulses every 977 frames, -20.0 every 1500, and on the right
//       channel +30.0 every 333 over a 0.1 x square: no output sample
//       exceeds the ceiling (1), and the square still comes through near
//       it (peak above 0.8 ceiling: the gain is not just closed) (2)
//   test_limiter_transparent  pseudo-random input within +-ceiling, in
//       place: the output is the input delayed by exactly L frames, bit for
//       bit, after L zero frames (3); au_limiter_latency = L (4); bad
//       arguments give null (5)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @au_limiter_new(i64, i64, f64, f64) -> !llvm.ptr
  llvm.func @au_limiter_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_limiter_latency(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_lbench("limiter: stereo 960 cycles per frame x100 \00")
  llvm.mlir.global internal constant @m_lnl("\0A\00")

  llvm.mlir.global internal constant @chunks(dense<[1, 7, 960, 13, 4000]> : tensor<5xi64>) : !llvm.array<5 x i64>

  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }
  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }

  func.func @test_limiter_ceiling() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %c333 = arith.constant 333 : i64
    %c977 = arith.constant 977 : i64
    %c1500 = arith.constant 1500 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 48000 : i64
    %bytes = arith.constant 384000 : i64
    %look = arith.constant 96 : i64
    %ceil = arith.constant 0.89125093813374556 : f64
    %rel = arith.constant 2400.0 : f64
    %one = arith.constant 1.0 : f32
    %mone = arith.constant -1.0 : f32
    %eight = arith.constant 8.0 : f32
    %m20 = arith.constant -20.0 : f32
    %thirty = arith.constant 30.0 : f32
    %tenth = arith.constant 0.1 : f32
    %x = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %h = arith.divui %i, %c100 : i64
      %odd0 = arith.andi %h, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      %sq = arith.select %odd, %one, %mone : f32
      %r977 = arith.remui %i, %c977 : i64
      %r1500 = arith.remui %i, %c1500 : i64
      %i977 = arith.cmpi eq, %r977, %c0 : i64
      %i1500 = arith.cmpi eq, %r1500, %c3 : i64
      %v0 = arith.select %i977, %eight, %sq : f32
      %v = arith.select %i1500, %m20, %v0 : f32
      %r333 = arith.remui %i, %c333 : i64
      %i333 = arith.cmpi eq, %r333, %c0 : i64
      %small = arith.mulf %v, %tenth : f32
      %w = arith.select %i333, %thirty, %small : f32
      %l = arith.muli %i, %c2 : i64
      %r = arith.addi %l, %c1 : i64
      func.call @stf(%x, %l, %v) : (!llvm.ptr, i64, f32) -> ()
      func.call @stf(%x, %r, %w) : (!llvm.ptr, i64, f32) -> ()
    }
    %lim = llvm.call @au_limiter_new(%c2, %look, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    %cg = llvm.mlir.addressof @chunks : !llvm.ptr
    %end:2 = scf.while (%pos = %c0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %pos, %n : i64
      scf.condition(%more) %pos, %k : i64, i64
    } do {
    ^bb0(%p1: i64, %k1: i64):
      %ki = arith.remui %k1, %c5 : i64
      %cp = llvm.getelementptr %cg[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %want = llvm.load %cp : !llvm.ptr -> i64
      %left = arith.subi %n, %p1 : i64
      %cnt = arith.minsi %want, %left : i64
      %o = arith.muli %p1, %c2 : i64
      %xp = llvm.getelementptr %x[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %yp = llvm.getelementptr %y[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.call @au_limiter_run(%lim, %xp, %yp, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %p2 = arith.addi %p1, %cnt : i64
      %k2 = arith.addi %k1, %c1 : i64
      scf.yield %p2, %k2 : i64, i64
    }
    %zero = arith.constant 0.0 : f32
    %count = arith.muli %n, %c2 : i64
    %peak = scf.for %i = %c0 to %count step %c1 iter_args(%m = %zero) -> (f32) : i64 {
      %v = func.call @ldf(%y, %i) : (!llvm.ptr, i64) -> f32
      %a = math.absf %v : f32
      %m1 = arith.maximumf %m, %a : f32
      scf.yield %m1 : f32
    }
    %cf = arith.truncf %ceil : f64 to f32
    %under = arith.cmpf ole, %peak, %cf : f32
    %e1 = func.call @t_expect(%c0, %under, %c1) : (i64, i1, i64) -> i64
    %k08 = arith.constant 0.8 : f32
    %floor = arith.mulf %cf, %k08 : f32
    %open = arith.cmpf oge, %peak, %floor : f32
    %e2 = func.call @t_expect(%e1, %open, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%lim) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  func.func @test_limiter_transparent() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %n = arith.constant 9600 : i64
    %bytes = arith.constant 76800 : i64
    %look = arith.constant 96 : i64
    %ceil = arith.constant 0.89125093813374556 : f64
    %rel = arith.constant 2400.0 : f64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %one = arith.constant 1.0 : f32
    %x = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %cf = arith.truncf %ceil : f64 to f32
    %count = arith.muli %n, %c2 : i64
    %seed = arith.constant 77 : i64
    %s = scf.for %i = %c0 to %count step %c1 iter_args(%st = %seed) -> (i64) : i64 {
      %m = arith.muli %st, %mul : i64
      %s2 = arith.addi %m, %inc : i64
      %top = arith.shrui %s2, %c40 : i64
      %f = arith.uitofp %top : i64 to f32
      %u = arith.mulf %f, %scale : f32
      %v0 = arith.subf %u, %one : f32
      %v = arith.mulf %v0, %cf : f32
      func.call @stf(%x, %i, %v) : (!llvm.ptr, i64, f32) -> ()
      scf.yield %s2 : i64
    }
    %cp = llvm.call @memcpy(%y, %x, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %lim = llvm.call @au_limiter_new(%c2, %look, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    llvm.call @au_limiter_run(%lim, %y, %y, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // y[L ..] = x[.. n - L], y[.. L] = 0.
    %lb = arith.muli %look, %c8 : i64
    %ys = llvm.getelementptr %y[%lb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rest = arith.subi %bytes, %lb : i64
    %d = llvm.call @memcmp(%ys, %x, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %zb = llvm.call @alloc_zeroed(%lb) : (i64) -> !llvm.ptr
    %d0 = llvm.call @memcmp(%y, %zb, %lb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %silent = arith.cmpi eq, %d0, %z32 : i32
    %ok = arith.andi %same, %silent : i1
    %e1 = func.call @t_expect(%c0, %ok, %c3) : (i64, i1, i64) -> i64
    %lat = llvm.call @au_limiter_latency(%lim) : (!llvm.ptr) -> i64
    %lok = arith.cmpi eq, %lat, %look : i64
    %e2 = func.call @t_expect(%e1, %lok, %c4) : (i64, i1, i64) -> i64
    // Bad arguments: no channels, no lookahead, ceiling 0.
    %zero = arith.constant 0.0 : f64
    %n1 = llvm.call @au_limiter_new(%c0, %look, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    %n2 = llvm.call @au_limiter_new(%c2, %c0, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    %n3 = llvm.call @au_limiter_new(%c2, %look, %zero, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %z1 = llvm.icmp "eq" %n1, %null : !llvm.ptr
    %z2 = llvm.icmp "eq" %n2, %null : !llvm.ptr
    %z3 = llvm.icmp "eq" %n3, %null : !llvm.ptr
    %z12 = arith.andi %z1, %z2 : i1
    %zall = arith.andi %z12, %z3 : i1
    %e3 = func.call @t_expect(%e2, %zall, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%lim) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    llvm.call @free(%zb) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_limiter_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %n = arith.constant 960 : i64
    %bytes = arith.constant 7680 : i64
    %look = arith.constant 96 : i64
    %ceil = arith.constant 0.89125093813374556 : f64
    %rel = arith.constant 2400.0 : f64
    %hi = arith.constant 1.78 : f32
    %lo = arith.constant -1.78 : f32
    %x = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %count = arith.muli %n, %c2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nx = llvm.icmp "eq" %x, %null : !llvm.ptr
    %ny = llvm.icmp "eq" %y, %null : !llvm.ptr
    %missing = arith.ori %nx, %ny : i1
    cf.cond_br %missing, ^free(%c1 : i64), ^fill
  ^fill:
    scf.for %i = %c0 to %count step %c1 : i64 {
      %q = arith.divui %i, %look : i64
      %odd = arith.andi %q, %c1 : i64
      %up = arith.cmpi eq, %odd, %c0 : i64
      %v = arith.select %up, %hi, %lo : f32
      func.call @stf(%x, %i, %v) : (!llvm.ptr, i64, f32) -> ()
    }
    %lim = llvm.call @au_limiter_new(%c2, %look, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    %none = llvm.icmp "eq" %lim, %null : !llvm.ptr
    cf.cond_br %none, ^free(%c1 : i64), ^run
  ^run:
    %big = arith.constant 9223372036854775807 : i64
    %best = scf.for %k = %c0 to %c200 step %c1 iter_args(%b = %big) -> (i64) : i64 {
      %t0 = native.rdtsc
      llvm.call @au_limiter_run(%lim, %x, %y, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %dt : i64
      scf.yield %b1 : i64
    }
    %s = arith.muli %best, %c100 : i64
    %per = arith.divui %s, %n : i64
    %m = llvm.mlir.addressof @m_lbench : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_lnl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    %cf = arith.truncf %ceil : f64 to f32
    %neg = arith.negf %cf : f32
    %eps = arith.constant 1.0e-6 : f32
    %zero = arith.constant 0.0 : f32
    %err = scf.for %i = %c0 to %count step %c1 iter_args(%max = %zero) -> (f32) : i64 {
      %q = arith.divui %i, %look : i64
      %odd = arith.andi %q, %c1 : i64
      %up = arith.cmpi eq, %odd, %c0 : i64
      %target = arith.select %up, %cf, %neg : f32
      %v = func.call @ldf(%y, %i) : (!llvm.ptr, i64) -> f32
      %delta = arith.subf %v, %target : f32
      %d = math.absf %delta : f32
      %m1 = arith.maximumf %max, %d : f32
      scf.yield %m1 : f32
    }
    %ok = arith.cmpf ole, %err, %eps : f32
    %result = func.call @t_expect(%c0, %ok, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%lim) : (!llvm.ptr) -> ()
    cf.br ^free(%result : i64)
  ^free(%rc: i64):
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    return %rc : i64
  }
}
