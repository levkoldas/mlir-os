// Clock-steered playback chain (media/source.mlir au_chain_steer), the
// `play --net` path: a 48 kHz stereo source into a 48 kHz stereo sink
// (unopened: renders only fill its period buffer).  The source is a test
// pull of a 1 kHz sine at 0.5 (right channel = -left) whose clock fn reads
// a value the test sets, standing in for netsrc_clock.
//   test_chain_steer  equal rates make no resampler (1); au_chain_steer
//       adds one (2); with the source clock at 1.004 for 1000 periods
//       (20 s), the source frames pulled per device frame over periods
//       50..999 are 1.004 within 0.0015 (3: the chain consumes the faster
//       sender's frames, so a jitter buffer would keep its level; the
//       tolerance is the chain's FIFO, up to one 960-frame block, over
//       912000 frames; an unsteered chain gives 1.000); the clock then
//       drops to 0.996 for 1000 periods: 0.996 within 0.0015 over periods
//       50..999 of that phase (4); over both phases
//       and the switch no S16 sample-to-sample step on the left channel
//       exceeds the sine's own maximum 2 A sin(pi f' / fs) at the
//       highest pitch f' = 1004 Hz plus 1 for rounding, i.e. 2152 (5: a
//       ratio change at a block boundary is phase continuous, no click),
//       and right = -left (6)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_pcm(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_chain_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @au_chain_render(!llvm.ptr) -> i64
  llvm.func @au_chain_resampler(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_chain_steer(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @au_chain_free(!llvm.ptr)

  // ctx: {frames pulled i64, phase f64, clock f64}.
  func.func private @sine_pull(%ctx: !llvm.ptr, %out: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %amp = arith.constant 0.5 : f64
    %w = arith.constant 0.1308996938995747 : f64
    %twopi = arith.constant 6.283185307179586 : f64
    %pp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ph0 = llvm.load %pp : !llvm.ptr -> f64
    %ph = scf.for %i = %c0 to %frames step %c1 iter_args(%p = %ph0) -> (f64) : i64 {
      %s = math.sin %p : f64
      %v = arith.mulf %s, %amp : f64
      %v32 = arith.truncf %v : f64 to f32
      %nv = arith.negf %v32 : f32
      %l = arith.muli %i, %c2 : i64
      %r = arith.addi %l, %c1 : i64
      %lp = llvm.getelementptr %out[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %rp = llvm.getelementptr %out[%r] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %v32, %lp : f32, !llvm.ptr
      llvm.store %nv, %rp : f32, !llvm.ptr
      %p1 = arith.addf %p, %w : f64
      %wrap = arith.cmpf oge, %p1, %twopi : f64
      %p2 = arith.subf %p1, %twopi : f64
      %p3 = arith.select %wrap, %p2, %p1 : f64
      scf.yield %p3 : f64
    }
    llvm.store %ph, %pp : f64, !llvm.ptr
    %n0 = llvm.load %ctx : !llvm.ptr -> i64
    %n1 = arith.addi %n0, %frames : i64
    llvm.store %n1, %ctx : i64, !llvm.ptr
    return %frames : i64
  }

  func.func private @clock_of(%ctx: !llvm.ptr) -> f64 {
    %cp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %c = llvm.load %cp : !llvm.ptr -> f64
    return %c : f64
  }

  // Renders n periods; (worst left step, right = -left everywhere, last
  // left sample, errors).
  func.func private @run(%chain: !llvm.ptr, %pcm: !llvm.ptr, %n: i64, %prev0: i16, %skip: i64) -> (i64, i1, i16, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %period = arith.constant 960 : i64
    %true = arith.constant true
    %r:4 = scf.for %k = %c0 to %n step %c1 iter_args(%worst = %c0, %ok = %true, %prev = %prev0, %err = %c0) -> (i64, i1, i16, i64) : i64 {
      %g = llvm.call @au_chain_render(%chain) : (!llvm.ptr) -> i64
      %bad = arith.cmpi ne, %g, %c1 : i64
      %e1 = arith.select %bad, %c1, %c0 : i64
      %err1 = arith.addi %err, %e1 : i64
      %count = arith.cmpi sge, %k, %skip : i64
      %s:3 = scf.for %i = %c0 to %period step %c1 iter_args(%w = %worst, %o = %ok, %p = %prev) -> (i64, i1, i16) : i64 {
        %l = arith.muli %i, %c2 : i64
        %ri = arith.addi %l, %c1 : i64
        %lp = llvm.getelementptr %pcm[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %rp = llvm.getelementptr %pcm[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %lv = llvm.load %lp : !llvm.ptr -> i16
        %rv = llvm.load %rp : !llvm.ptr -> i16
        %l64 = arith.extsi %lv : i16 to i64
        %r64 = arith.extsi %rv : i16 to i64
        %p64 = arith.extsi %p : i16 to i64
        %d = arith.subi %l64, %p64 : i64
        %nd = arith.subi %c0, %d : i64
        %ad = arith.maxsi %d, %nd : i64
        %w1 = arith.maxsi %w, %ad : i64
        %w2 = arith.select %count, %w1, %w : i64
        %sum = arith.addi %l64, %r64 : i64
        // -32768 has no positive S16 counterpart; the sine stays inside.
        %neg = arith.cmpi eq, %sum, %c0 : i64
        %o1 = arith.andi %o, %neg : i1
        scf.yield %w2, %o1, %lv : i64, i1, i16
      }
      scf.yield %s#0, %s#1, %s#2, %err1 : i64, i1, i16, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i1, i16, i64
  }

  func.func @test_chain_steer() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c24 = arith.constant 24 : i64
    %s16 = arith.constant 5 : i64
    %rate = arith.constant 48000 : i64
    %period = arith.constant 960 : i64
    %fast = arith.constant 1.004 : f64
    %slow = arith.constant 0.996 : f64
    %tol = arith.constant 1.5e-3 : f64
    %c50 = arith.constant 50 : i64
    %c950 = arith.constant 950 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ctx = llvm.call @alloc_zeroed(%c24) : (i64) -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fast, %cp : f64, !llvm.ptr
    %pull = work.fn_addr @sine_pull
    %clock = work.fn_addr @clock_of
    %sink = llvm.call @au_sink_new(%rate, %c2, %period) : (i64, i64, i64) -> !llvm.ptr
    %order2 = arith.constant 2 : i64
    %chain = llvm.call @au_chain_new(%pull, %z, %ctx, %rate, %c2, %s16, %sink, %c0, %c0, %order2, %z, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %rs0 = llvm.call @au_chain_resampler(%chain) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %rs0, %z : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %none, %c1) : (i64, i1, i64) -> i64
    %st = llvm.call @au_chain_steer(%chain, %clock) : (!llvm.ptr, !llvm.ptr) -> i64
    %rs1 = llvm.call @au_chain_resampler(%chain) : (!llvm.ptr) -> !llvm.ptr
    %some = llvm.icmp "ne" %rs1, %z : !llvm.ptr
    %sok = arith.cmpi eq, %st, %c0 : i64
    %ok2 = arith.andi %some, %sok : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %z16 = arith.constant 0 : i16
    %w:4 = func.call @run(%chain, %pcm, %c50, %z16, %c3) : (!llvm.ptr, !llvm.ptr, i64, i16, i64) -> (i64, i1, i16, i64)
    %p0 = llvm.load %ctx : !llvm.ptr -> i64
    %d:4 = func.call @run(%chain, %pcm, %c950, %w#2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i16, i64) -> (i64, i1, i16, i64)
    %p1 = llvm.load %ctx : !llvm.ptr -> i64
    %dev1 = arith.muli %c950, %period : i64
    %dp1 = arith.subi %p1, %p0 : i64
    %q1n = arith.sitofp %dp1 : i64 to f64
    %q1d = arith.sitofp %dev1 : i64 to f64
    %q1 = arith.divf %q1n, %q1d : f64
    %x1 = arith.subf %q1, %fast : f64
    %a1 = math.absf %x1 : f64
    %ok3 = arith.cmpf ole, %a1, %tol : f64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.store %slow, %cp : f64, !llvm.ptr
    %w2:4 = func.call @run(%chain, %pcm, %c50, %d#2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i16, i64) -> (i64, i1, i16, i64)
    %p1b = llvm.load %ctx : !llvm.ptr -> i64
    %d2:4 = func.call @run(%chain, %pcm, %c950, %w2#2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i16, i64) -> (i64, i1, i16, i64)
    %p2 = llvm.load %ctx : !llvm.ptr -> i64
    %dp = arith.subi %p2, %p1b : i64
    %q2n = arith.sitofp %dp : i64 to f64
    %q2 = arith.divf %q2n, %q1d : f64
    %x2 = arith.subf %q2, %slow : f64
    %a2 = math.absf %x2 : f64
    %ok4 = arith.cmpf ole, %a2, %tol : f64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %wa = arith.maxsi %w#0, %w2#0 : i64
    %wb = arith.maxsi %d#0, %d2#0 : i64
    %worst = arith.maxsi %wa, %wb : i64
    %bound = arith.constant 2152 : i64
    %ok5 = arith.cmpi sle, %worst, %bound : i64
    %erra = arith.addi %w#3, %w2#3 : i64
    %errb = arith.addi %d#3, %d2#3 : i64
    %errs = arith.addi %erra, %errb : i64
    %noerr = arith.cmpi eq, %errs, %c0 : i64
    %ok5b = arith.andi %ok5, %noerr : i1
    %e5 = func.call @t_expect(%e4, %ok5b, %c5) : (i64, i1, i64) -> i64
    %ok6a = arith.andi %d#1, %d2#1 : i1
    %ok6b = arith.andi %w#1, %w2#1 : i1
    %ok6 = arith.andi %ok6a, %ok6b : i1
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    llvm.call @au_chain_free(%chain) : (!llvm.ptr) -> ()
    llvm.call @free(%sink) : (!llvm.ptr) -> ()
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    return %e6 : i64
  }
}
