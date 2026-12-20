// Drift estimator (media/drift.mlir) on synthetic device clocks.  A device
// at 48 kHz x (1 + ppm 1e-6) completes 960-frame periods; every 20 ms of
// guest time (plus up to 1 ms of wake-up jitter) the player reads the
// completion count and the time of the last completion, which carries up
// to 100 us of interrupt latency (both jitters from a 64-bit LCG).
//   test_drift_converge  +300 ppm and -300 ppm: from period 500 (10 s) on,
//       every estimate is within 5 ppm (codes 1, 2); drift_new(0) is null
//       (3)
//   test_drift_outlier   locked at +300 ppm: one completion time torn by a
//       whole period moves the estimate by under 1 ppm (4); a lasting 0.5 s
//       shift of the device timeline (a VM pause) relocks to within 5 ppm
//       within 500 periods (5)
//   test_drift_stalls    0 ppm and +300 ppm with the device stalled in a
//       quarter of the periods (QEMU's audio timer starved on a loaded
//       host): the device lags by up to 150 ms and its completions are
//       recorded that late, then it catches up; from period 500 on every
//       estimate is within 5 ppm (codes 1, 2).  The delay-locked loop
//       this estimator replaced ran to its +-1 % clamp under such delays.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @drift_new(f64) -> !llvm.ptr
  llvm.func @drift_update(!llvm.ptr, i64, i64) -> f64
  llvm.func @drift_free(!llvm.ptr)

  // Next LCG state and a uniform value in [0, 1).
  func.func private @lcg(%s: i64) -> (i64, f64) {
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %c11 = arith.constant 11 : i64
    %scale = arith.constant 1.1102230246251565e-16 : f64
    %m = arith.muli %s, %mul : i64
    %s2 = arith.addi %m, %inc : i64
    %top = arith.shrui %s2, %c11 : i64
    %f = arith.uitofp %top : i64 to f64
    %u = arith.mulf %f, %scale : f64
    return %s2, %u : i64, f64
  }

  // Runs periods [k0, k1) of a device at `ppm` whose timeline is shifted by
  // `shift` ns, with the completion time of period `torn` (if reached)
  // pushed one period late and, when `stall` > 0, a quarter of the periods
  // stalled: the device lags up to `stall` ns behind and records its
  // completions that late.  State (rng, completions seen) is threaded
  // through; returns it with the worst |estimate - ppm| (ppm) over periods
  // >= `from`, and the estimate after the last period.
  func.func private @drive(%d: !llvm.ptr, %ppm: f64, %k0: i64, %k1: i64, %shift: f64, %torn: i64, %from: i64, %rng0: i64, %done0: i64, %stall: f64) -> (i64, i64, f64, f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %million = arith.constant 1.0e6 : f64
    %period = arith.constant 2.0e7 : f64
    %wake = arith.constant 1.0e6 : f64
    %irq = arith.constant 1.0e5 : f64
    %start = arith.constant 5.0e5 : f64
    %frames = arith.constant 960 : i64
    // Device period: 960 frames at 48 kHz (1 + ppm 1e-6).
    %rel = arith.divf %ppm, %million : f64
    %fast = arith.addf %one, %rel : f64
    %pf = arith.divf %period, %fast : f64
    %r:4 = scf.for %k = %k0 to %k1 step %c1 iter_args(%rng = %rng0, %done = %done0, %worst = %zero, %est = %one) -> (i64, i64, f64, f64) : i64 {
      %rng1, %u1 = func.call @lcg(%rng) : (i64) -> (i64, f64)
      %rng2, %u2 = func.call @lcg(%rng1) : (i64) -> (i64, f64)
      %rng3, %u3 = func.call @lcg(%rng2) : (i64) -> (i64, f64)
      %rng4, %u4 = func.call @lcg(%rng3) : (i64) -> (i64, f64)
      %quarter = arith.constant 0.25 : f64
      %stalled = arith.cmpf olt, %u3, %quarter : f64
      %lagv = arith.mulf %u4, %stall : f64
      %lag = arith.select %stalled, %lagv, %zero : f64
      %kf = arith.sitofp %k : i64 to f64
      %tk = arith.mulf %kf, %period : f64
      %jw = arith.mulf %u1, %wake : f64
      %t = arith.addf %tk, %jw : f64
      // Completed periods by guest time t.
      %el0 = arith.subf %t, %start : f64
      %el1a = arith.subf %el0, %shift : f64
      %el1 = arith.subf %el1a, %lag : f64
      %el = arith.maximumf %el1, %zero : f64
      %cq = arith.divf %el, %pf : f64
      // A lagging device does not take back completions it reported.
      %comp0 = arith.fptosi %cq : f64 to i64
      %comp = arith.maxsi %comp0, %done : i64
      %compf = arith.sitofp %comp : i64 to f64
      %at0 = arith.mulf %compf, %pf : f64
      %at1 = arith.addf %at0, %start : f64
      %at2a = arith.addf %at1, %shift : f64
      %at2 = arith.addf %at2a, %lag : f64
      %ji = arith.mulf %u2, %irq : f64
      %at3 = arith.addf %at2, %ji : f64
      %is_torn = arith.cmpi eq, %k, %torn : i64
      %at4 = arith.addf %at3, %period : f64
      %at = arith.select %is_torn, %at4, %at3 : f64
      %ati = arith.fptosi %at : f64 to i64
      %dn = arith.subi %comp, %done : i64
      %n = arith.muli %dn, %frames : i64
      %e = llvm.call @drift_update(%d, %n, %ati) : (!llvm.ptr, i64, i64) -> f64
      %dev = arith.subf %e, %one : f64
      %got = arith.mulf %dev, %million : f64
      %err0 = arith.subf %got, %ppm : f64
      %err = math.absf %err0 : f64
      %count = arith.cmpi sge, %k, %from : i64
      %w1 = arith.maximumf %worst, %err : f64
      %w = arith.select %count, %w1, %worst : f64
      scf.yield %rng4, %comp, %w, %e : i64, i64, f64, f64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, f64, f64
  }

  func.func private @converge(%ppm: f64, %seed: i64, %stall: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c500 = arith.constant 500 : i64
    %c1500 = arith.constant 1500 : i64
    %never = arith.constant -1 : i64
    %zero = arith.constant 0.0 : f64
    %rate = arith.constant 48000.0 : f64
    %d = llvm.call @drift_new(%rate) : (f64) -> !llvm.ptr
    %rng, %done, %worst, %est = func.call @drive(%d, %ppm, %c0, %c1500, %zero, %never, %c500, %seed, %c0, %stall) : (!llvm.ptr, f64, i64, i64, f64, i64, i64, i64, i64, f64) -> (i64, i64, f64, f64)
    llvm.call @drift_free(%d) : (!llvm.ptr) -> ()
    return %worst : f64
  }

  func.func @test_drift_converge() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %p300 = arith.constant 300.0 : f64
    %m300 = arith.constant -300.0 : f64
    %five = arith.constant 5.0 : f64
    %s1 = arith.constant 11 : i64
    %s2 = arith.constant 23 : i64
    %none = arith.constant 0.0 : f64
    %w1 = func.call @converge(%p300, %s1, %none) : (f64, i64, f64) -> f64
    %w2 = func.call @converge(%m300, %s2, %none) : (f64, i64, f64) -> f64
    %ok1 = arith.cmpf olt, %w1, %five : f64
    %ok2 = arith.cmpf olt, %w2, %five : f64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %zero = arith.constant 0.0 : f64
    %bad = llvm.call @drift_new(%zero) : (f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %bad, %null : !llvm.ptr
    %e3 = func.call @t_expect(%e2, %isnull, %c3) : (i64, i1, i64) -> i64
    return %e3 : i64
  }

  func.func @test_drift_outlier() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c1000 = arith.constant 1000 : i64
    %c1001 = arith.constant 1001 : i64
    %c1002 = arith.constant 1002 : i64
    %c1500 = arith.constant 1500 : i64
    %c2000 = arith.constant 2000 : i64
    %never = arith.constant -1 : i64
    %ppm = arith.constant 300.0 : f64
    %zero = arith.constant 0.0 : f64
    %million = arith.constant 1.0e6 : f64
    %pause = arith.constant 5.0e8 : f64
    %rate = arith.constant 48000.0 : f64
    %seed = arith.constant 99 : i64
    %d = llvm.call @drift_new(%rate) : (f64) -> !llvm.ptr
    // Lock, then one torn completion time at period 1001.
    %r1:4 = func.call @drive(%d, %ppm, %c0, %c1001, %zero, %never, %c1000, %seed, %c0, %zero) : (!llvm.ptr, f64, i64, i64, f64, i64, i64, i64, i64, f64) -> (i64, i64, f64, f64)
    %r2:4 = func.call @drive(%d, %ppm, %c1001, %c1002, %zero, %c1001, %c1001, %r1#0, %r1#1, %zero) : (!llvm.ptr, f64, i64, i64, f64, i64, i64, i64, i64, f64) -> (i64, i64, f64, f64)
    %moved0 = arith.subf %r2#3, %r1#3 : f64
    %moved1 = arith.mulf %moved0, %million : f64
    %moved = math.absf %moved1 : f64
    %one = arith.constant 1.0 : f64
    %ok4 = arith.cmpf olt, %moved, %one : f64
    %e1 = func.call @t_expect(%c0, %ok4, %c4) : (i64, i1, i64) -> i64
    // The device timeline jumps 0.5 s late for good; within 500 periods
    // the loop is back within 5 ppm.
    %r3:4 = func.call @drive(%d, %ppm, %c1002, %c2000, %pause, %never, %c1500, %r2#0, %r2#1, %zero) : (!llvm.ptr, f64, i64, i64, f64, i64, i64, i64, i64, f64) -> (i64, i64, f64, f64)
    %five = arith.constant 5.0 : f64
    %ok5 = arith.cmpf olt, %r3#2, %five : f64
    %e2 = func.call @t_expect(%e1, %ok5, %c5) : (i64, i1, i64) -> i64
    llvm.call @drift_free(%d) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  func.func @test_drift_stalls() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %p0 = arith.constant 0.0 : f64
    %p300 = arith.constant 300.0 : f64
    %five = arith.constant 5.0 : f64
    %stall = arith.constant 1.5e8 : f64
    %s1 = arith.constant 7 : i64
    %s2 = arith.constant 31 : i64
    %w1 = func.call @converge(%p0, %s1, %stall) : (f64, i64, f64) -> f64
    %w2 = func.call @converge(%p300, %s2, %stall) : (f64, i64, f64) -> f64
    %ok1 = arith.cmpf olt, %w1, %five : f64
    %ok2 = arith.cmpf olt, %w2, %five : f64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }
}
