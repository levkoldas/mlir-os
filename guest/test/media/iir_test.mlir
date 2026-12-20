// Recursive (IIR) filters (guest/media/iir.mlir).
//   test_iir_design  |H(e^jw)|^2 evaluated from a node's sections at 50 Hz
//       .. 20 kHz (48 kHz) is the prewarped analog magnitude 1 / (1 +
//       eps^2 T_N(x)^2), x = tan(w/2) / tan(w0/2) (inverted for the
//       high-pass), within 1e-9, with ceil(N / 2) sections: Butterworth
//       high-pass N = 8 at 1 kHz, low-pass N = 4 at 2 kHz, high-pass N = 5
//       and low-pass N = 1 at 1 kHz, Chebyshev I low-pass N = 6 at 1 kHz
//       with 1 dB ripple and high-pass N = 7 at 2.5 kHz with 0.5 dB.
//       Invalid parameters give null: order 0 and 9, kind 4, f0 at 0 and
//       at Nyquist, Chebyshev without ripple, no channels, block -2, 257
//       or longer than max_frames, max_frames 0.  The form rule (block -1)
//       for a 4th-order filter picks block length 40 for calls of up to 960 frames, 42 for 882,
//       32 for 4096, 37 for 37 and 40 for 61; serial for 19.
//   test_iir_response  steady-state sine amplitudes through nodes of the
//       form rule (block -1): an eighth-order Butterworth low-pass at 1 kHz
//       passes 250 Hz within 1% and leaves 4 kHz below -80 dB; a
//       fifth-order Butterworth high-pass at 1 kHz passes 8 kHz within 1%
//       and leaves 125 Hz below -80 dB; a sixth-order Chebyshev I low-pass
//       at 1 kHz with 1 dB ripple keeps 500 Hz between -1.01 dB and 0 dB
//       and leaves 2 kHz below -50 dB.
//   test_iir_forms  the serial form and the block form (L = 16) of a
//       seventh-order Chebyshev I high-pass give the same stereo output
//       within 2e-6 when fed noise in place in calls of 37 frames (two
//       blocks and a serial tail per call).
//   test_iir_block_direct  the block form (GEMMs) against an f64
//       direct-form cascade over pseudo-random stereo input, in place,
//       calls of 960, 960, 37, 500, 2000 (more than max_frames: two GEMM
//       passes) and 20 frames (tails run the serial form on the shared
//       state): every output within 1e-5 of the reference's peak, for the
//       system graph's 8th-order 30 Hz Butterworth high-pass (block 40), a
//       4th-order 2 kHz Butterworth low-pass (block 50: edge tiles in the
//       GEMMs, a tail in every 960-frame call) and a 7th-order 2.5 kHz
//       Chebyshev I high-pass (block 16, an odd order's first-order
//       section); prints the worst error in units of 1e-9 of the peak.
//   test_iir_carry  a mono node's state carried to a stereo node
//       (au_iir_carry) continues the mono output on both channels of the
//       same input within 1e-5 of the peak; stereo -> mono takes the
//       channels' mean; a different order, and the same order at another
//       cutoff or of another kind, are -EINVAL.
//   test_iir_bench  for Butterworth low-passes of order 1..8 at 3 kHz in
//       calls of 960 frames mono and stereo (the system graph's and the
//       playback chain's) and of 4096 frames mono, planned nodes (block
//       -1) each run one trial interleaved with a serial node and a node of
//       the block form with the rule's block length (40 for 960 frames, 32
//       for 4096), all timed (TSC cycles per frame): each round two calls
//       of the serial node, two of the block node (the second timed: like
//       the trial's measured calls it follows a call of its own form, and
//       it is repeated when interrupted), then the planned node until its
//       trial counts a measurement, until the planned node commits.  A
//       form's cost is the median of its node's timed calls in the rounds
//       in which the trial measured that form, the planner's own estimate
//       (media/iir.mlir).  Prints
//         bench: iir order N channels C frames F serial S block L B cycles/frame
//       for each trial.  A trial passes when the planned node committed,
//       after measuring each form IIR_PLAN_TRIALS times, to serial or to
//       the block form with the rule's L, its pick at most 25% slower than
//       the faster form; trials run until two pass (the test then passes)
//       or two fail (at most three).  The reference calls run next to the
//       trial's own: the forms' costs, and which one is faster, change from
//       one moment to the next when the vCPU moves between the host's
//       performance and efficiency cores, so measurements before or after
//       the trial need not describe the conditions the trial measured in.
//       Even next to each other, at host load 49 on 20 CPUs, the planner's
//       four calls of a form and the reference's four disagreed by up to
//       30% (and by more after host preemptions), so a single trial near
//       the crossover can commit to a form 1.3x slower than its
//       references; two of three independent trials must pass.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @au_iir_new(i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_iir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_iir_carry(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @median_u64(!llvm.ptr, i64) -> i64
  func.func private @sched_run_mark(!llvm.ptr)
  func.func private @sched_run_intact(!llvm.ptr) -> i1

  llvm.mlir.global internal constant @m_err("iir: block vs direct max error (1e-9 of peak) \00")
  llvm.mlir.global internal constant @m_order("bench: iir order \00")
  llvm.mlir.global internal constant @m_channels(" channels \00")
  llvm.mlir.global internal constant @m_frames(" frames \00")
  llvm.mlir.global internal constant @m_serial(" serial \00")
  llvm.mlir.global internal constant @m_block(" block \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_unit(" cycles/frame\0A\00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  // Call sizes of test_iir_block_direct.
  llvm.mlir.global internal constant @calls(dense<[960, 960, 37, 500, 2000, 20]> : tensor<6xi64>) : !llvm.array<6 x i64>

  //===-- helpers -------------------------------------------------------===//

  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }
  func.func private @ldd(%b: !llvm.ptr, %i: i64) -> f64 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @std(%b: !llvm.ptr, %i: i64, %v: f64) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    llvm.store %v, %p : f64, !llvm.ptr
    return
  }
  // A node's section coefficients (nsec x b0 b1 b2 a1 a2 f64).
  func.func private @sections(%node: !llvm.ptr) -> !llvm.ptr {
    %o = layout.load %node, @au_iir::@sos : !llvm.ptr -> i64
    %p = llvm.getelementptr %node[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // n pseudo-random f32 in [-amp, amp) (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%b: !llvm.ptr, %n: i64, %seed: i64, %amp: f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %half = arith.constant 8388608 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c40 : i64
      %s = arith.subi %h, %half : i64
      %f = arith.sitofp %s : i64 to f32
      %u = arith.mulf %f, %scale : f32
      %v = arith.mulf %u, %amp : f32
      func.call @stf(%b, %i, %v) : (!llvm.ptr, i64, f32) -> ()
      scf.yield %x2 : i64
    }
    return
  }
  // n f32 samples of noise in [-0.5, 0.5), allocated.
  func.func private @noise_buf(%n: i64, %seed: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %amp = arith.constant 0.5 : f32
    %bytes = arith.muli %n, %c4 : i64
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    func.call @noise(%buf, %n, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
    return %buf : !llvm.ptr
  }
  // v / 100 with two decimals.
  func.func private @put_cents(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %q = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%q) : (i64) -> ()
    %dot = arith.constant 46 : i8
    llvm.call @putc(%dot) : (i8) -> ()
    %t = arith.divui %r, %c10 : i64
    %o = arith.remui %r, %c10 : i64
    %t48 = arith.addi %t, %c48 : i64
    %o48 = arith.addi %o, %c48 : i64
    %t8 = arith.trunci %t48 : i64 to i8
    %o8 = arith.trunci %o48 : i64 to i8
    llvm.call @putc(%t8) : (i8) -> ()
    llvm.call @putc(%o8) : (i8) -> ()
    return
  }
  func.func private @within(%v: f64, %lo: f64, %hi: f64) -> i1 {
    %a = arith.cmpf oge, %v, %lo : f64
    %b = arith.cmpf ole, %v, %hi : f64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  //===-- reference: the f64 direct-form cascade ------------------------===//

  // Interleaved frames through nsec sections per channel; z holds
  // channels x 2 nsec states.
  func.func private @ref_run(%sos: !llvm.ptr, %nsec: i64, %z: !llvm.ptr, %ch: i64, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %p = arith.muli %nsec, %c2 : i64
    scf.for %f = %c0 to %frames step %c1 : i64 {
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %i0 = arith.muli %f, %ch : i64
        %i = arith.addi %i0, %c : i64
        %xf = func.call @ldf(%in, %i) : (!llvm.ptr, i64) -> f32
        %x = arith.extf %xf : f32 to f64
        %zc = arith.muli %c, %p : i64
        %y = scf.for %s = %c0 to %nsec step %c1 iter_args(%v = %x) -> (f64) : i64 {
          %o = arith.muli %s, %c5 : i64
          %o1 = arith.addi %o, %c1 : i64
          %o2 = arith.addi %o, %c2 : i64
          %o3 = arith.addi %o, %c3 : i64
          %o4 = arith.addi %o, %c4 : i64
          %b0 = func.call @ldd(%sos, %o) : (!llvm.ptr, i64) -> f64
          %b1 = func.call @ldd(%sos, %o1) : (!llvm.ptr, i64) -> f64
          %b2 = func.call @ldd(%sos, %o2) : (!llvm.ptr, i64) -> f64
          %a1 = func.call @ldd(%sos, %o3) : (!llvm.ptr, i64) -> f64
          %a2 = func.call @ldd(%sos, %o4) : (!llvm.ptr, i64) -> f64
          %zs = arith.muli %s, %c2 : i64
          %zi = arith.addi %zc, %zs : i64
          %zj = arith.addi %zi, %c1 : i64
          %z1 = func.call @ldd(%z, %zi) : (!llvm.ptr, i64) -> f64
          %z2 = func.call @ldd(%z, %zj) : (!llvm.ptr, i64) -> f64
          %bx0 = arith.mulf %b0, %v : f64
          %yy = arith.addf %bx0, %z1 : f64
          %bx1 = arith.mulf %b1, %v : f64
          %ay1 = arith.mulf %a1, %yy : f64
          %t1 = arith.subf %bx1, %ay1 : f64
          %nz1 = arith.addf %t1, %z2 : f64
          %bx2 = arith.mulf %b2, %v : f64
          %ay2 = arith.mulf %a2, %yy : f64
          %nz2 = arith.subf %bx2, %ay2 : f64
          func.call @std(%z, %zi, %nz1) : (!llvm.ptr, i64, f64) -> ()
          func.call @std(%z, %zj, %nz2) : (!llvm.ptr, i64, f64) -> ()
          scf.yield %yy : f64
        }
        %yf = arith.truncf %y : f64 to f32
        func.call @stf(%out, %i, %yf) : (!llvm.ptr, i64, f32) -> ()
      }
    }
    return
  }

  // max |a[i] - b[i]| and max |b[i]| over n samples.
  func.func private @diff(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> (f64, f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %zero, %m = %zero) -> (f64, f64) : i64 {
      %x = func.call @ldf(%a, %i) : (!llvm.ptr, i64) -> f32
      %y = func.call @ldf(%b, %i) : (!llvm.ptr, i64) -> f32
      %xd = arith.extf %x : f32 to f64
      %yd = arith.extf %y : f32 to f64
      %d = arith.subf %xd, %yd : f64
      %ad = math.absf %d : f64
      %ay = math.absf %yd : f64
      %e1 = arith.maximumf %e, %ad : f64
      %m1 = arith.maximumf %m, %ay : f64
      scf.yield %e1, %m1 : f64, f64
    }
    return %r#0, %r#1 : f64, f64
  }

  //===-- design --------------------------------------------------------===//

  // |H(e^jw)|^2 of nsec sections.
  func.func private @mag2(%sos: !llvm.ptr, %nsec: i64, %w: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %one = arith.constant 1.0 : f64
    %two = arith.constant 2.0 : f64
    %c = math.cos %w : f64
    %s = math.sin %w : f64
    %w2 = arith.mulf %w, %two : f64
    %c2w = math.cos %w2 : f64
    %s2w = math.sin %w2 : f64
    %r = scf.for %k = %c0 to %nsec step %c1 iter_args(%acc = %one) -> (f64) : i64 {
      %o = arith.muli %k, %c5 : i64
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      %o4 = arith.addi %o, %c4 : i64
      %b0 = func.call @ldd(%sos, %o) : (!llvm.ptr, i64) -> f64
      %b1 = func.call @ldd(%sos, %o1) : (!llvm.ptr, i64) -> f64
      %b2 = func.call @ldd(%sos, %o2) : (!llvm.ptr, i64) -> f64
      %a1 = func.call @ldd(%sos, %o3) : (!llvm.ptr, i64) -> f64
      %a2 = func.call @ldd(%sos, %o4) : (!llvm.ptr, i64) -> f64
      // b0 + b1 e^-jw + b2 e^-2jw
      %nr0 = arith.mulf %b1, %c : f64
      %nr1 = arith.mulf %b2, %c2w : f64
      %nr2 = arith.addf %b0, %nr0 : f64
      %nr = arith.addf %nr2, %nr1 : f64
      %ni0 = arith.mulf %b1, %s : f64
      %ni1 = arith.mulf %b2, %s2w : f64
      %ni = arith.addf %ni0, %ni1 : f64
      %dr0 = arith.mulf %a1, %c : f64
      %dr1 = arith.mulf %a2, %c2w : f64
      %dr2 = arith.addf %one, %dr0 : f64
      %dr = arith.addf %dr2, %dr1 : f64
      %di0 = arith.mulf %a1, %s : f64
      %di1 = arith.mulf %a2, %s2w : f64
      %di = arith.addf %di0, %di1 : f64
      %nn0 = arith.mulf %nr, %nr : f64
      %nn1 = arith.mulf %ni, %ni : f64
      %nn = arith.addf %nn0, %nn1 : f64
      %dd0 = arith.mulf %dr, %dr : f64
      %dd1 = arith.mulf %di, %di : f64
      %dd = arith.addf %dd0, %dd1 : f64
      %q = arith.divf %nn, %dd : f64
      %a = arith.mulf %acc, %q : f64
      scf.yield %a : f64
    }
    return %r : f64
  }

  // T_n(x) (Chebyshev polynomial, three-term recurrence).
  func.func private @cheb_t(%n: i64, %x: f64) -> f64 {
    %c1 = arith.constant 1 : i64
    %one = arith.constant 1.0 : f64
    %two = arith.constant 2.0 : f64
    %tx = arith.mulf %x, %two : f64
    %r:2 = scf.for %k = %c1 to %n step %c1 iter_args(%t0 = %one, %t1 = %x) -> (f64, f64) : i64 {
      %m = arith.mulf %tx, %t1 : f64
      %t2 = arith.subf %m, %t0 : f64
      scf.yield %t1, %t2 : f64, f64
    }
    return %r#1 : f64
  }

  // A node of the design at 48 kHz has ceil(order / 2) sections and
  // |mag2 - 1 / (1 + eps^2 T_n(x)^2)| <= 1e-9 at 12 frequencies from
  // 50 Hz up by factors of 1.8.
  func.func private @design_ok(%kind: i64, %order: i64, %f0: f64, %ripple: f64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %half = arith.constant 0.5 : f64
    %ln10_10 = arith.constant 0.23025850929940458 : f64
    %ratef = arith.constant 48000.0 : f64
    %twopi = arith.constant 6.283185307179586 : f64
    %ratio = arith.constant 1.8 : f64
    %fstart = arith.constant 50.0 : f64
    %tol = arith.constant 1.0e-9 : f64
    %rate = arith.constant 48000 : i64
    %false = arith.constant false
    %node = llvm.call @au_iir_new(%kind, %order, %rate, %f0, %ripple, %c1, %c0, %c1) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %node, %null : !llvm.ptr
    %ok = scf.if %none -> (i1) {
      scf.yield %false : i1
    } else {
      %sos = func.call @sections(%node) : (!llvm.ptr) -> !llvm.ptr
      %nsec = layout.load %node, @au_iir::@nsec : !llvm.ptr -> i64
      %o1 = arith.addi %order, %c1 : i64
      %want_n = arith.divui %o1, %c2 : i64
      %nok = arith.cmpi eq, %nsec, %want_n : i64
      %hp1 = arith.andi %kind, %c1 : i64
      %hp = arith.cmpi ne, %hp1, %c0 : i64
      %cheb = arith.cmpi uge, %kind, %c2 : i64
      %rx = arith.mulf %ripple, %ln10_10 : f64
      %ex = math.exp %rx : f64
      %ce2 = arith.subf %ex, %one : f64
      %eps2 = arith.select %cheb, %ce2, %one : f64
      %w00 = arith.mulf %twopi, %f0 : f64
      %w0 = arith.divf %w00, %ratef : f64
      %h0 = arith.mulf %w0, %half : f64
      %s0 = math.sin %h0 : f64
      %k0 = math.cos %h0 : f64
      %t0 = arith.divf %s0, %k0 : f64
      %r:2 = scf.for %i = %c0 to %c12 step %c1 iter_args(%e = %zero, %f = %fstart) -> (f64, f64) : i64 {
        %ww = arith.mulf %twopi, %f : f64
        %w = arith.divf %ww, %ratef : f64
        %m = func.call @mag2(%sos, %nsec, %w) : (!llvm.ptr, i64, f64) -> f64
        %hw = arith.mulf %w, %half : f64
        %sw = math.sin %hw : f64
        %cw = math.cos %hw : f64
        %tw = arith.divf %sw, %cw : f64
        %lp = arith.divf %tw, %t0 : f64
        %hpr = arith.divf %t0, %tw : f64
        %x = arith.select %hp, %hpr, %lp : f64
        // Butterworth: T^2 = x^2n; Chebyshev: T_n(x)^2.
        %x2 = arith.mulf %x, %x : f64
        %pw = scf.for %j = %c0 to %order step %c1 iter_args(%a = %one) -> (f64) : i64 {
          %a1 = arith.mulf %a, %x2 : f64
          scf.yield %a1 : f64
        }
        %t = func.call @cheb_t(%order, %x) : (i64, f64) -> f64
        %t2 = arith.mulf %t, %t : f64
        %tt = arith.select %cheb, %t2, %pw : f64
        %et = arith.mulf %eps2, %tt : f64
        %den = arith.addf %one, %et : f64
        %want = arith.divf %one, %den : f64
        %d = arith.subf %m, %want : f64
        %ad = math.absf %d : f64
        %e1 = arith.maximumf %e, %ad : f64
        %f1 = arith.mulf %f, %ratio : f64
        scf.yield %e1, %f1 : f64, f64
      }
      llvm.call @free(%node) : (!llvm.ptr) -> ()
      %eok = arith.cmpf ole, %r#0, %tol : f64
      %all = arith.andi %nok, %eok : i1
      scf.yield %all : i1
    }
    return %ok : i1
  }

  // au_iir_new rejects the parameters (null); a node made anyway is freed.
  func.func private @rejects(%kind: i64, %order: i64, %f0: f64, %ripple: f64, %ch: i64, %blk: i64, %maxf: i64) -> i1 {
    %rate = arith.constant 48000 : i64
    %node = llvm.call @au_iir_new(%kind, %order, %rate, %f0, %ripple, %ch, %blk, %maxf) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %node, %null : !llvm.ptr
    %made = llvm.icmp "ne" %node, %null : !llvm.ptr
    scf.if %made {
      llvm.call @free(%node) : (!llvm.ptr) -> ()
    }
    return %none : i1
  }

  func.func @test_iir_design() -> i64 attributes {test.pure} {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %c257 = arith.constant 257 : i64
    %cm2 = arith.constant -2 : i64
    %none = arith.constant 0.0 : f64
    %db1 = arith.constant 1.0 : f64
    %db05 = arith.constant 0.5 : f64
    %f1k = arith.constant 1000.0 : f64
    %f2k = arith.constant 2000.0 : f64
    %f25k = arith.constant 2500.0 : f64
    %fnyq = arith.constant 24000.0 : f64
    %d1 = func.call @design_ok(%c1, %c8, %f1k, %none) : (i64, i64, f64, f64) -> i1
    %a1 = func.call @t_expect(%c0, %d1, %c1) : (i64, i1, i64) -> i64
    %d2 = func.call @design_ok(%c0, %c4, %f2k, %none) : (i64, i64, f64, f64) -> i1
    %a2 = func.call @t_expect(%a1, %d2, %c2) : (i64, i1, i64) -> i64
    %d3 = func.call @design_ok(%c1, %c5, %f1k, %none) : (i64, i64, f64, f64) -> i1
    %a3 = func.call @t_expect(%a2, %d3, %c3) : (i64, i1, i64) -> i64
    %d4 = func.call @design_ok(%c0, %c1, %f1k, %none) : (i64, i64, f64, f64) -> i1
    %a4 = func.call @t_expect(%a3, %d4, %c4) : (i64, i1, i64) -> i64
    %d5 = func.call @design_ok(%c2, %c6, %f1k, %db1) : (i64, i64, f64, f64) -> i1
    %a5 = func.call @t_expect(%a4, %d5, %c5) : (i64, i1, i64) -> i64
    %d6 = func.call @design_ok(%c3, %c7, %f25k, %db05) : (i64, i64, f64, f64) -> i1
    %a6 = func.call @t_expect(%a5, %d6, %c6) : (i64, i1, i64) -> i64
    // Rejected parameters.
    %r1 = func.call @rejects(%c0, %c0, %f1k, %none, %c1, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a7 = func.call @t_expect(%a6, %r1, %c7) : (i64, i1, i64) -> i64
    %r2 = func.call @rejects(%c0, %c9, %f1k, %none, %c1, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a8 = func.call @t_expect(%a7, %r2, %c8) : (i64, i1, i64) -> i64
    %r3 = func.call @rejects(%c4, %c4, %f1k, %none, %c1, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a9 = func.call @t_expect(%a8, %r3, %c9) : (i64, i1, i64) -> i64
    %r4 = func.call @rejects(%c0, %c4, %none, %none, %c1, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a10 = func.call @t_expect(%a9, %r4, %c10) : (i64, i1, i64) -> i64
    %r5 = func.call @rejects(%c0, %c4, %fnyq, %none, %c1, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a11 = func.call @t_expect(%a10, %r5, %c11) : (i64, i1, i64) -> i64
    %r6 = func.call @rejects(%c2, %c4, %f1k, %none, %c1, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a12 = func.call @t_expect(%a11, %r6, %c12) : (i64, i1, i64) -> i64
    %r7 = func.call @rejects(%c0, %c4, %f1k, %none, %c0, %c0, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a13 = func.call @t_expect(%a12, %r7, %c13) : (i64, i1, i64) -> i64
    %r8 = func.call @rejects(%c0, %c4, %f1k, %none, %c1, %cm2, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a14 = func.call @t_expect(%a13, %r8, %c14) : (i64, i1, i64) -> i64
    %big = arith.constant 4096 : i64
    %r9 = func.call @rejects(%c0, %c4, %f1k, %none, %c1, %c257, %big) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a15 = func.call @t_expect(%a14, %r9, %c15) : (i64, i1, i64) -> i64
    %c65 = arith.constant 65 : i64
    %r10 = func.call @rejects(%c0, %c4, %f1k, %none, %c1, %c65, %c64) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a16 = func.call @t_expect(%a15, %r10, %c16) : (i64, i1, i64) -> i64
    %cm1 = arith.constant -1 : i64
    %r11 = func.call @rejects(%c0, %c4, %f1k, %none, %c1, %cm1, %c0) : (i64, i64, f64, f64, i64, i64, i64) -> i1
    %a17 = func.call @t_expect(%a16, %r11, %c17) : (i64, i1, i64) -> i64
    // The form rule's block lengths.
    %m960 = arith.constant 960 : i64
    %m882 = arith.constant 882 : i64
    %m4096 = arith.constant 4096 : i64
    %m19 = arith.constant 19 : i64
    %m37 = arith.constant 37 : i64
    %m61 = arith.constant 61 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c42 = arith.constant 42 : i64
    %l1 = func.call @rule_len(%m960) : (i64) -> i64
    %l2 = func.call @rule_len(%m882) : (i64) -> i64
    %l3 = func.call @rule_len(%m4096) : (i64) -> i64
    %l4 = func.call @rule_len(%m19) : (i64) -> i64
    %l5 = func.call @rule_len(%m37) : (i64) -> i64
    %l6 = func.call @rule_len(%m61) : (i64) -> i64
    %q1 = arith.cmpi eq, %l1, %c40 : i64
    %q2 = arith.cmpi eq, %l2, %c42 : i64
    %q3 = arith.cmpi eq, %l3, %c32 : i64
    %q4 = arith.cmpi eq, %l4, %c0 : i64
    %q5 = arith.cmpi eq, %l5, %m37 : i64
    %q6 = arith.cmpi eq, %l6, %c40 : i64
    %q12 = arith.andi %q1, %q2 : i1
    %q34 = arith.andi %q3, %q4 : i1
    %q56 = arith.andi %q5, %q6 : i1
    %q14 = arith.andi %q12, %q34 : i1
    %qall = arith.andi %q14, %q56 : i1
    %a18 = func.call @t_expect(%a17, %qall, %c18) : (i64, i1, i64) -> i64
    return %a18 : i64
  }

  // The block length au_iir_new's rule builds for calls of up to maxf
  // frames (0: none, serial only), or -1 without a node.
  func.func private @rule_len(%maxf: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %rate = arith.constant 48000 : i64
    %f0 = arith.constant 1000.0 : f64
    %none = arith.constant 0.0 : f64
    %node = llvm.call @au_iir_new(%c1, %c4, %rate, %f0, %none, %c1, %cm1, %maxf) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none_n = llvm.icmp "eq" %node, %null : !llvm.ptr
    %r = scf.if %none_n -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %l = layout.load %node, @au_iir::@blen : !llvm.ptr -> i64
      llvm.call @free(%node) : (!llvm.ptr) -> ()
      scf.yield %l : i64
    }
    return %r : i64
  }

  //===-- sine response -------------------------------------------------===//

  // Amplitude (RMS x sqrt 2) over frames [n/2, n) of filter f fed a unit
  // sine at hz (48 kHz, mono, one call); every test frequency has a whole
  // number of periods there.
  func.func private @peak(%f: !llvm.ptr, %hz: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 9600 : i64
    %half = arith.constant 4800 : i64
    %c4 = arith.constant 4 : i64
    %zero = arith.constant 0.0 : f64
    %twopi = arith.constant 6.283185307179586 : f64
    %rate = arith.constant 48000.0 : f64
    %bytes = arith.muli %n, %c4 : i64
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %w0 = arith.mulf %twopi, %hz : f64
    %w = arith.divf %w0, %rate : f64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %fi = arith.sitofp %i : i64 to f64
      %ph = arith.mulf %w, %fi : f64
      %s = math.sin %ph : f64
      %s32 = arith.truncf %s : f64 to f32
      func.call @stf(%buf, %i, %s32) : (!llvm.ptr, i64, f32) -> ()
    }
    llvm.call @au_iir_run(%f, %buf, %buf, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %ss = scf.for %i = %half to %n step %c1 iter_args(%m = %zero) -> (f64) : i64 {
      %v32 = func.call @ldf(%buf, %i) : (!llvm.ptr, i64) -> f32
      %v = arith.extf %v32 : f32 to f64
      %sq = arith.mulf %v, %v : f64
      %m2 = arith.addf %m, %sq : f64
      scf.yield %m2 : f64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %hf = arith.sitofp %half : i64 to f64
    %ms = arith.divf %ss, %hf : f64
    %two = arith.constant 2.0 : f64
    %ms2 = arith.mulf %ms, %two : f64
    %pk = math.sqrt %ms2 : f64
    return %pk : f64
  }

  // Peak of a fresh filter (kind, order, f0, ripple; the form rule) at hz.
  func.func private @resp(%kind: i64, %order: i64, %f0: f64, %rip: f64, %hz: f64) -> f64 {
    %c1 = arith.constant 1 : i64
    %rule = arith.constant -1 : i64
    %rate = arith.constant 48000 : i64
    %maxf = arith.constant 9600 : i64
    %f = llvm.call @au_iir_new(%kind, %order, %rate, %f0, %rip, %c1, %rule, %maxf) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %pk = func.call @peak(%f, %hz) : (!llvm.ptr, f64) -> f64
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return %pk : f64
  }

  func.func @test_iir_response() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %none = arith.constant 0.0 : f64
    %db1 = arith.constant 1.0 : f64
    %k1 = arith.constant 1000.0 : f64
    %lo99 = arith.constant 0.99 : f64
    %hi01 = arith.constant 1.01 : f64
    %db80 = arith.constant 1.0e-4 : f64
    %db50 = arith.constant 3.1622776601683795e-3 : f64
    %m1db = arith.constant 0.8903 : f64
    %one = arith.constant 1.0005 : f64
    %zero = arith.constant 0.0 : f64
    %h250 = arith.constant 250.0 : f64
    %h4k = arith.constant 4000.0 : f64
    %h8k = arith.constant 8000.0 : f64
    %h125 = arith.constant 125.0 : f64
    %h500 = arith.constant 500.0 : f64
    %h2k = arith.constant 2000.0 : f64
    %p0 = func.call @resp(%c0, %c8, %k1, %none, %h250) : (i64, i64, f64, f64, f64) -> f64
    %ok0 = func.call @within(%p0, %lo99, %hi01) : (f64, f64, f64) -> i1
    %a0 = func.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %p1 = func.call @resp(%c0, %c8, %k1, %none, %h4k) : (i64, i64, f64, f64, f64) -> f64
    %ok1 = func.call @within(%p1, %zero, %db80) : (f64, f64, f64) -> i1
    %a1 = func.call @t_expect(%a0, %ok1, %c2) : (i64, i1, i64) -> i64
    %p2 = func.call @resp(%c1, %c5, %k1, %none, %h8k) : (i64, i64, f64, f64, f64) -> f64
    %ok2 = func.call @within(%p2, %lo99, %hi01) : (f64, f64, f64) -> i1
    %a2 = func.call @t_expect(%a1, %ok2, %c3) : (i64, i1, i64) -> i64
    %p3 = func.call @resp(%c1, %c5, %k1, %none, %h125) : (i64, i64, f64, f64, f64) -> f64
    %ok3 = func.call @within(%p3, %zero, %db80) : (f64, f64, f64) -> i1
    %a3 = func.call @t_expect(%a2, %ok3, %c4) : (i64, i1, i64) -> i64
    %p4 = func.call @resp(%c2, %c6, %k1, %db1, %h500) : (i64, i64, f64, f64, f64) -> f64
    %ok4 = func.call @within(%p4, %m1db, %one) : (f64, f64, f64) -> i1
    %a4 = func.call @t_expect(%a3, %ok4, %c5) : (i64, i1, i64) -> i64
    %p5 = func.call @resp(%c2, %c6, %k1, %db1, %h2k) : (i64, i64, f64, f64, f64) -> f64
    %ok5 = func.call @within(%p5, %zero, %db50) : (f64, f64, f64) -> i1
    %a5 = func.call @t_expect(%a4, %ok5, %c6) : (i64, i1, i64) -> i64
    return %a5 : i64
  }

  //===-- serial vs block -----------------------------------------------===//

  // Runs f over frames of buf (ch channels) in place in calls of `step`
  // frames.
  func.func private @run_split(%f: !llvm.ptr, %buf: !llvm.ptr, %frames: i64, %ch: i64, %step: i64) {
    %c0 = arith.constant 0 : i64
    scf.for %i = %c0 to %frames step %step : i64 {
      %rest = arith.subi %frames, %i : i64
      %k = arith.minui %rest, %step : i64
      %o = arith.muli %i, %ch : i64
      %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.call @au_iir_run(%f, %p, %p, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @test_iir_forms() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c37 = arith.constant 37 : i64
    %frames = arith.constant 2000 : i64
    %rate = arith.constant 48000 : i64
    %seed = arith.constant 23 : i64
    %f0 = arith.constant 2500.0 : f64
    %rip = arith.constant 0.5 : f64
    %tol = arith.constant 2.0e-6 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = arith.muli %frames, %c2 : i64
    %x1 = func.call @noise_buf(%n, %seed) : (i64, i64) -> !llvm.ptr
    %x2 = func.call @noise_buf(%n, %seed) : (i64, i64) -> !llvm.ptr
    // Seventh-order Chebyshev high-pass, stereo, both forms.
    %fs = llvm.call @au_iir_new(%c3, %c7, %rate, %f0, %rip, %c2, %c0, %c37) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %fb = llvm.call @au_iir_new(%c3, %c7, %rate, %f0, %rip, %c2, %c16, %c37) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %ms = llvm.icmp "ne" %fs, %null : !llvm.ptr
    %mb = llvm.icmp "ne" %fb, %null : !llvm.ptr
    %made = arith.andi %ms, %mb : i1
    %a0 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %made -> (i64) {
      func.call @run_split(%fs, %x1, %frames, %c2, %c37) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      func.call @run_split(%fb, %x2, %frames, %c2, %c37) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %d:2 = func.call @diff(%x1, %x2, %n) : (!llvm.ptr, !llvm.ptr, i64) -> (f64, f64)
      %ok = arith.cmpf ole, %d#0, %tol : f64
      %a1 = func.call @t_expect(%a0, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @free(%fs) : (!llvm.ptr) -> ()
    llvm.call @free(%fb) : (!llvm.ptr) -> ()
    llvm.call @free(%x1) : (!llvm.ptr) -> ()
    llvm.call @free(%x2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- block vs direct -----------------------------------------------===//

  // Max error / peak of one design over the call sequence (stereo), or a
  // negative value when the node cannot be made.
  func.func private @block_vs_direct(%kind: i64, %order: i64, %f0: f64, %rip: f64, %blk: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c960 = arith.constant 960 : i64
    %total = arith.constant 4477 : i64
    %rate = arith.constant 48000 : i64
    %amp = arith.constant 0.5 : f32
    %seed = arith.constant 77 : i64
    %neg = arith.constant -1.0 : f64
    %node = llvm.call @au_iir_new(%kind, %order, %rate, %f0, %rip, %c2, %blk, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %bad = llvm.icmp "eq" %node, %null : !llvm.ptr
    %r = scf.if %bad -> (f64) {
      scf.yield %neg : f64
    } else {
      %sos = func.call @sections(%node) : (!llvm.ptr) -> !llvm.ptr
      %nsec = layout.load %node, @au_iir::@nsec : !llvm.ptr -> i64
      %n = arith.muli %total, %c2 : i64
      %nb = arith.muli %n, %c4 : i64
      %x = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %y = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ref = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %zb = arith.constant 512 : i64
      %z = llvm.call @alloc_zeroed(%zb) : (i64) -> !llvm.ptr
      func.call @noise(%x, %n, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
      %cp = llvm.call @memcpy(%y, %x, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @ref_run(%sos, %nsec, %z, %c2, %x, %ref, %total) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      %cg = llvm.mlir.addressof @calls : !llvm.ptr
      %end = scf.for %k = %c0 to %c6 step %c1 iter_args(%f = %c0) -> (i64) : i64 {
        %cpk = llvm.getelementptr %cg[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %len = llvm.load %cpk : !llvm.ptr -> i64
        %off = arith.muli %f, %c2 : i64
        %p = llvm.getelementptr %y[%off] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.call @au_iir_run(%node, %p, %p, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %f1 = arith.addi %f, %len : i64
        scf.yield %f1 : i64
      }
      %e:2 = func.call @diff(%y, %ref, %n) : (!llvm.ptr, !llvm.ptr, i64) -> (f64, f64)
      %q = arith.divf %e#0, %e#1 : f64
      llvm.call @free(%x) : (!llvm.ptr) -> ()
      llvm.call @free(%y) : (!llvm.ptr) -> ()
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      llvm.call @free(%z) : (!llvm.ptr) -> ()
      llvm.call @free(%node) : (!llvm.ptr) -> ()
      scf.yield %q : f64
    }
    return %r : f64
  }

  func.func private @put_err(%q: f64) {
    %scale = arith.constant 1.0e9 : f64
    %m = llvm.mlir.addressof @m_err : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %s = arith.mulf %q, %scale : f64
    %i = arith.fptoui %s : f64 to i64
    llvm.call @putu64(%i) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // 0 <= q <= 1e-5 (printed first).
  func.func private @err_ok(%q: f64) -> i1 {
    %zero = arith.constant 0.0 : f64
    %tol = arith.constant 1.0e-5 : f64
    func.call @put_err(%q) : (f64) -> ()
    %ok = func.call @within(%q, %zero, %tol) : (f64, f64, f64) -> i1
    return %ok : i1
  }

  func.func @test_iir_block_direct() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %none = arith.constant 0.0 : f64
    %rip = arith.constant 0.5 : f64
    %f30 = arith.constant 30.0 : f64
    %f2k = arith.constant 2000.0 : f64
    %f25k = arith.constant 2500.0 : f64
    %q1 = func.call @block_vs_direct(%c1, %c8, %f30, %none, %c40) : (i64, i64, f64, f64, i64) -> f64
    %ok1 = func.call @err_ok(%q1) : (f64) -> i1
    %a1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %q2 = func.call @block_vs_direct(%c0, %c4, %f2k, %none, %c50) : (i64, i64, f64, f64, i64) -> f64
    %ok2 = func.call @err_ok(%q2) : (f64) -> i1
    %a2 = func.call @t_expect(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    %q3 = func.call @block_vs_direct(%c3, %c7, %f25k, %rip, %c16) : (i64, i64, f64, f64, i64) -> f64
    %ok3 = func.call @err_ok(%q3) : (f64) -> i1
    %a3 = func.call @t_expect(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    return %a3 : i64
  }

  //===-- carry ---------------------------------------------------------===//

  func.func @test_iir_carry() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c960 = arith.constant 960 : i64
    %rate = arith.constant 48000 : i64
    %einval = arith.constant -22 : i64
    %f30 = arith.constant 30.0 : f64
    %none = arith.constant 0.0 : f64
    %tol = arith.constant 1.0e-5 : f64
    %amp = arith.constant 0.5 : f32
    %seed = arith.constant 5 : i64
    %mono = llvm.call @au_iir_new(%c1, %c8, %rate, %f30, %none, %c1, %c40, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %st = llvm.call @au_iir_new(%c1, %c8, %rate, %f30, %none, %c2, %c40, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %low = llvm.call @au_iir_new(%c1, %c4, %rate, %f30, %none, %c1, %c40, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    // 2 x 960 mono frames: the first half primes the mono node.
    %n = arith.constant 1920 : i64
    %nb = arith.muli %n, %c4 : i64
    %x = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %ym = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %sb = arith.muli %nb, %c2 : i64
    %xs = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    func.call @noise(%x, %n, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
    llvm.call @au_iir_run(%mono, %x, %ym, %c960) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %r1 = llvm.call @au_iir_carry(%st, %mono) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %a1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Second half: mono continues; the stereo node gets it on both channels.
    %x2 = llvm.getelementptr %x[%c960] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %y2 = llvm.getelementptr %ym[%c960] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    scf.for %i = %c0 to %c960 step %c1 : i64 {
      %v = func.call @ldf(%x2, %i) : (!llvm.ptr, i64) -> f32
      %j0 = arith.muli %i, %c2 : i64
      %j1 = arith.addi %j0, %c1 : i64
      func.call @stf(%xs, %j0, %v) : (!llvm.ptr, i64, f32) -> ()
      func.call @stf(%xs, %j1, %v) : (!llvm.ptr, i64, f32) -> ()
    }
    llvm.call @au_iir_run(%mono, %x2, %y2, %c960) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @au_iir_run(%st, %xs, %xs, %c960) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %zero = arith.constant 0.0 : f64
    %w:2 = scf.for %i = %c0 to %c960 step %c1 iter_args(%e = %zero, %m = %zero) -> (f64, f64) : i64 {
      %want = func.call @ldf(%y2, %i) : (!llvm.ptr, i64) -> f32
      %j0 = arith.muli %i, %c2 : i64
      %j1 = arith.addi %j0, %c1 : i64
      %l = func.call @ldf(%xs, %j0) : (!llvm.ptr, i64) -> f32
      %r = func.call @ldf(%xs, %j1) : (!llvm.ptr, i64) -> f32
      %wd = arith.extf %want : f32 to f64
      %ld = arith.extf %l : f32 to f64
      %rd = arith.extf %r : f32 to f64
      %dl = arith.subf %ld, %wd : f64
      %dr = arith.subf %rd, %wd : f64
      %al = math.absf %dl : f64
      %ar = math.absf %dr : f64
      %aw = math.absf %wd : f64
      %e1 = arith.maximumf %e, %al : f64
      %e2 = arith.maximumf %e1, %ar : f64
      %m1 = arith.maximumf %m, %aw : f64
      scf.yield %e2, %m1 : f64, f64
    }
    %lim = arith.mulf %w#1, %tol : f64
    %ok2 = arith.cmpf ole, %w#0, %lim : f64
    %a2 = func.call @t_expect(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Stereo -> mono: the mean of equal channels is the mono state again.
    %r3 = llvm.call @au_iir_carry(%mono, %st) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %r3, %c0 : i64
    %a3 = func.call @t_expect(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    %r4 = llvm.call @au_iir_carry(%low, %mono) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok4 = arith.cmpi eq, %r4, %einval : i64
    %a4a = func.call @t_expect(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
    // Same order and channels, another design: a 40 Hz high-pass and a
    // 30 Hz low-pass.
    %f40 = arith.constant 40.0 : f64
    %c0k = arith.constant 0 : i64
    %other = llvm.call @au_iir_new(%c1, %c8, %rate, %f40, %none, %c1, %c40, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %lp = llvm.call @au_iir_new(%c0k, %c8, %rate, %f30, %none, %c1, %c40, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %r5 = llvm.call @au_iir_carry(%other, %mono) : (!llvm.ptr, !llvm.ptr) -> i64
    %r6 = llvm.call @au_iir_carry(%lp, %mono) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok5 = arith.cmpi eq, %r5, %einval : i64
    %ok6 = arith.cmpi eq, %r6, %einval : i64
    %ok56 = arith.andi %ok5, %ok6 : i1
    %c5k = arith.constant 5 : i64
    %a4 = func.call @t_expect(%a4a, %ok56, %c5k) : (i64, i1, i64) -> i64
    llvm.call @free(%other) : (!llvm.ptr) -> ()
    llvm.call @free(%lp) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%ym) : (!llvm.ptr) -> ()
    llvm.call @free(%xs) : (!llvm.ptr) -> ()
    llvm.call @free(%mono) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    llvm.call @free(%low) : (!llvm.ptr) -> ()
    return %a4 : i64
  }

  //===-- benchmark -----------------------------------------------------===//

  // A Butterworth low-pass at 3 kHz of `order` in form `blk` (0 serial, L
  // block, -1 planned) for calls of `frames` x ch.
  func.func private @bench_node(%order: i64, %blk: i64, %ch: i64, %frames: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %rate = arith.constant 48000 : i64
    %f0 = arith.constant 3000.0 : f64
    %none = arith.constant 0.0 : f64
    %f = llvm.call @au_iir_new(%c0, %order, %rate, %f0, %none, %ch, %blk, %frames) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    return %f : !llvm.ptr
  }

  // One call of node f over buf in place: TSC cycles per frame x 100.
  func.func private @timed(%f: !llvm.ptr, %buf: !llvm.ptr, %frames: i64) -> i64 {
    %c100 = arith.constant 100 : i64
    %t0 = native.rdtsc
    llvm.call @au_iir_run(%f, %buf, %buf, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %t1 = native.rdtsc
    %dt = arith.subi %t1, %t0 : i64
    %s = arith.muli %dt, %c100 : i64
    %per = arith.divui %s, %frames : i64
    return %per : i64
  }

  // A call of node f timed as the planner times its measured calls: an
  // interrupted call (sched_run_intact) is repeated, up to
  // IIR_PLAN_TRIALS times.
  func.func private @timed_intact(%f: !llvm.ptr, %buf: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %msz = layout.size @run_mark
    %m = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tries = layout.constant @IIR_PLAN_TRIALS
    %r:3 = scf.while (%n = %c0, %ok = %false, %c = %c0) : (i64, i1, i64) -> (i64, i1, i64) {
      %more = arith.cmpi ule, %n, %tries : i64
      %true = arith.constant true
      %bad = arith.xori %ok, %true : i1
      %go = arith.andi %more, %bad : i1
      scf.condition(%go) %n, %ok, %c : i64, i1, i64
    } do {
    ^bb0(%n: i64, %ok: i1, %c: i64):
      func.call @sched_run_mark(%m) : (!llvm.ptr) -> ()
      %c1v = func.call @timed(%f, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %i = func.call @sched_run_intact(%m) : (!llvm.ptr) -> i1
      %n1 = arith.addi %n, %c1 : i64
      scf.yield %n1, %i, %c1v : i64, i1, i64
    }
    return %r#2 : i64
  }

  // One planner trial for test_iir_bench, in rounds until the planned node
  // commits (at most 3 IIR_PLAN_TRIALS rounds): two calls of the serial
  // node sn and two of the block node bn, the second of each timed (it
  // follows a call of its own form, as the trial's measured calls do, and
  // is repeated when interrupted, @timed_intact), then
  // calls of a new planned node until the trial counts one as a
  // measurement (its odd count of calls left drops by one: no warm-up, not
  // discarded; at most 2 + IIR_PLAN_TRIALS calls).  Returns, for the
  // serial and the block form, the median of its node's timed calls in the
  // rounds in which the trial measured that form (-1 unless the trial
  // measured each form IIR_PLAN_TRIALS times), then the planned node's
  // form and its trial calls left.
  func.func private @trial(%sn: !llvm.ptr, %bn: !llvm.ptr, %order: i64, %ch: i64, %buf: !llvm.ptr, %frames: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %max = arith.constant -1 : i64
    %pn = func.call @bench_node(%order, %max, %ch, %frames) : (i64, i64, i64, i64) -> !llvm.ptr
    %trials = layout.constant @IIR_PLAN_TRIALS
    %rounds = arith.muli %trials, %c3 : i64
    %calls = arith.addi %trials, %c2 : i64
    // Reference samples: serial at ss[0 ..), block at bs[0 ..).
    %ss = llvm.alloca %rounds x i64 : (i64) -> !llvm.ptr
    %bs = llvm.alloca %rounds x i64 : (i64) -> !llvm.ptr
    %w:3 = scf.while (%k = %c0, %ns = %c0, %nb = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %tr = layout.load %pn, @au_iir::@trial : !llvm.ptr -> i64
      %open = arith.cmpi ne, %tr, %c0 : i64
      %room = arith.cmpi ult, %k, %rounds : i64
      %go = arith.andi %open, %room : i1
      scf.condition(%go) %k, %ns, %nb : i64, i64, i64
    } do {
    ^bb0(%k: i64, %ns: i64, %nb: i64):
      %s0 = func.call @timed(%sn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %cs = func.call @timed_intact(%sn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b0 = func.call @timed(%bn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %cb = func.call @timed_intact(%bn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      // The planned node until a counted measurement: its form then (0
      // serial, 1 block), -1 none.
      %pm:2 = scf.while (%j = %c0, %got = %max) : (i64, i64) -> (i64, i64) {
        %none = arith.cmpi eq, %got, %max : i64
        %more = arith.cmpi ult, %j, %calls : i64
        %tr = layout.load %pn, @au_iir::@trial : !llvm.ptr -> i64
        %open = arith.cmpi ne, %tr, %c0 : i64
        %g0 = arith.andi %none, %more : i1
        %go = arith.andi %g0, %open : i1
        scf.condition(%go) %j, %got : i64, i64
      } do {
      ^bb0(%j: i64, %got: i64):
        %pf = layout.load %pn, @au_iir::@block : !llvm.ptr -> i64
        %isb = arith.cmpi ne, %pf, %c0 : i64
        %fi = arith.extui %isb : i1 to i64
        %tr0 = layout.load %pn, @au_iir::@trial : !llvm.ptr -> i64
        %cp = func.call @timed(%pn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %tr1 = layout.load %pn, @au_iir::@trial : !llvm.ptr -> i64
        %odd0 = arith.andi %tr0, %c1 : i64
        %odd = arith.cmpi ne, %odd0, %c0 : i64
        %tr1p = arith.addi %tr1, %c1 : i64
        %took = arith.cmpi eq, %tr1p, %tr0 : i64
        %counted = arith.andi %odd, %took : i1
        %g1 = arith.select %counted, %fi, %max : i64
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1, %g1 : i64, i64
      }
      %cnts = arith.cmpi eq, %pm#1, %c0 : i64
      %cntb = arith.cmpi eq, %pm#1, %c1 : i64
      %sp = llvm.getelementptr %ss[%ns] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bp = llvm.getelementptr %bs[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cs, %sp : i64, !llvm.ptr
      llvm.store %cb, %bp : i64, !llvm.ptr
      %is = arith.extui %cnts : i1 to i64
      %ib = arith.extui %cntb : i1 to i64
      %ns1 = arith.addi %ns, %is : i64
      %nb1 = arith.addi %nb, %ib : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %ns1, %nb1 : i64, i64, i64
    }
    %pl = layout.load %pn, @au_iir::@block : !llvm.ptr -> i64
    %left = layout.load %pn, @au_iir::@trial : !llvm.ptr -> i64
    llvm.call @free(%pn) : (!llvm.ptr) -> ()
    %fs = arith.cmpi eq, %w#1, %trials : i64
    %fb = arith.cmpi eq, %w#2, %trials : i64
    %full = arith.andi %fs, %fb : i1
    %res:2 = scf.if %full -> (i64, i64) {
      %ms = llvm.call @median_u64(%ss, %trials) : (!llvm.ptr, i64) -> i64
      %mb = llvm.call @median_u64(%bs, %trials) : (!llvm.ptr, i64) -> i64
      scf.yield %ms, %mb : i64, i64
    } else {
      scf.yield %max, %max : i64, i64
    }
    return %res#0, %res#1, %pl, %left : i64, i64, i64, i64
  }

  // Runs a planner trial (@trial) with the serial and the block reference
  // nodes sn and bn and prints
  //   bench: iir order N channels C frames F serial S block L B cycles/frame
  // (S and B the reference nodes' median costs in the trial's rounds of
  // each form; -1 when the trial did not measure each form
  // IIR_PLAN_TRIALS times).  True when the planned node committed to serial
  // or to the block form with the rule's length l, its pick at most 25%
  // slower than the faster form (4 pick <= 5 best).
  func.func private @judge(%sn: !llvm.ptr, %bn: !llvm.ptr, %order: i64, %ch: i64, %buf: !llvm.ptr, %frames: i64, %l: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %r:4 = func.call @trial(%sn, %bn, %order, %ch, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64, i64, i64)
    %m0 = llvm.mlir.addressof @m_order : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_channels : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_frames : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_serial : !llvm.ptr
    %m4 = llvm.mlir.addressof @m_block : !llvm.ptr
    %m5 = llvm.mlir.addressof @m_sp : !llvm.ptr
    %m6 = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%order) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ch) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%frames) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    func.call @put_cents(%r#0) : (i64) -> ()
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%l) : (i64) -> ()
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    func.call @put_cents(%r#1) : (i64) -> ()
    llvm.call @puts(%m6) : (!llvm.ptr) -> ()
    %committed = arith.cmpi eq, %r#3, %c0 : i64
    %isser = arith.cmpi eq, %r#2, %c0 : i64
    %isblk = arith.cmpi eq, %r#2, %l : i64
    %known = arith.ori %isser, %isblk : i1
    %form = arith.andi %committed, %known : i1
    %pick = arith.select %isser, %r#0, %r#1 : i64
    %best = arith.minui %r#0, %r#1 : i64
    %p4 = arith.muli %pick, %c4 : i64
    %b5 = arith.muli %best, %c5 : i64
    %fast = arith.cmpi ule, %p4, %b5 : i64
    %ok = arith.andi %form, %fast : i1
    return %ok : i1
  }

  // Judges independent planner trials (@judge) until two pass or two fail
  // (at most three); code unless two passed.
  func.func private @bench_one(%acc: i64, %order: i64, %ch: i64, %buf: !llvm.ptr, %frames: i64, %l: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sn = func.call @bench_node(%order, %c0, %ch, %frames) : (i64, i64, i64, i64) -> !llvm.ptr
    %bn = func.call @bench_node(%order, %l, %ch, %frames) : (i64, i64, i64, i64) -> !llvm.ptr
    // Warm-up calls (cold caches, the first touch of the block areas).
    %ws = func.call @timed(%sn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %wb = func.call @timed(%bn, %buf, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %v:2 = scf.while (%pass = %c0, %fail = %c0) : (i64, i64) -> (i64, i64) {
      %p = arith.cmpi ult, %pass, %c2 : i64
      %f = arith.cmpi ult, %fail, %c2 : i64
      %go = arith.andi %p, %f : i1
      scf.condition(%go) %pass, %fail : i64, i64
    } do {
    ^bb0(%pass: i64, %fail: i64):
      %ok = func.call @judge(%sn, %bn, %order, %ch, %buf, %frames, %l) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i1
      %oi = arith.extui %ok : i1 to i64
      %p1 = arith.addi %pass, %oi : i64
      %bad = arith.subi %c1, %oi : i64
      %f1 = arith.addi %fail, %bad : i64
      scf.yield %p1, %f1 : i64, i64
    }
    llvm.call @free(%sn) : (!llvm.ptr) -> ()
    llvm.call @free(%bn) : (!llvm.ptr) -> ()
    %won = arith.cmpi eq, %v#0, %c2 : i64
    %res = func.call @t_expect(%acc, %won, %code) : (i64, i1, i64) -> i64
    return %res : i64
  }

  func.func @test_iir_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c1920 = arith.constant 1920 : i64
    %c960 = arith.constant 960 : i64
    %c4096 = arith.constant 4096 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %seed = arith.constant 11 : i64
    %mbuf = func.call @noise_buf(%c4096, %seed) : (i64, i64) -> !llvm.ptr
    %sbuf = func.call @noise_buf(%c1920, %seed) : (i64, i64) -> !llvm.ptr
    %acc = scf.for %o = %c1 to %c9 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %code = arith.muli %o, %c10 : i64
      %k1 = arith.addi %code, %c1 : i64
      %k2 = arith.addi %code, %c2 : i64
      %k3 = arith.addi %code, %c3 : i64
      %a1 = func.call @bench_one(%a, %o, %c1, %mbuf, %c960, %c40, %k1) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      %a2 = func.call @bench_one(%a1, %o, %c2, %sbuf, %c960, %c40, %k2) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      %a3 = func.call @bench_one(%a2, %o, %c1, %mbuf, %c4096, %c32, %k3) : (i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %a3 : i64
    }
    llvm.call @free(%mbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%sbuf) : (!llvm.ptr) -> ()
    return %acc : i64
  }
}
