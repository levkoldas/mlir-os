// Device clock drift estimation (spec 18.2, 42.3): how fast an audio
// device really consumes frames, measured against the guest monotonic
// clock, so a player can steer its resampling ratio instead of letting
// a nominal 48 kHz label drift against guest time.
//
//   drift_new(nominal_hz f64) -> d | null   (null for nominal_hz <= 0 or
//       no memory)
//   drift_update(d, frames_consumed, mono_ns) -> ratio f64   the device
//       consumed frames_consumed more frames, the last of them at guest
//       time mono_ns; returns the estimated actual/nominal rate ratio
//       (1.0 until the observations span DRIFT_MIN_SPAN_S (5) seconds of
//       nominal device frames).  frames_consumed <= 0 carries no information and returns
//       the current estimate.
//   drift_free(d)
//   skew_envelope(h, v, head, n, cap, hull) -> slope f64   the shared
//       lower-envelope fit (also media/netsrc.mlir's RTP sender clock):
//       the n points (h, v) at slots (head + k) mod cap of the f64 rings h
//       and v, h increasing with k; the slope dv/dh of the edge of their
//       lower convex hull spanning the mean h; 0.0 for n < 2.  hull: n i64
//       of scratch.  O(n).
//
// Estimator.  The device reaches frame count c at time t, and the reader
// observes the point (c, t') with t' >= t: a completion is seen only after
// the device's own scheduling (QEMU's audio timer), the interrupt and the
// reader's wake-up, delays that are never negative and on a loaded host
// reach a hundred milliseconds, in bursts (several periods completing at
// once after the device's timer was starved).  A delay-locked loop or a
// least-squares fit averages that one-sided noise into the rate: a
// delay-locked loop (F. Adriaensen, "Using a DLL to filter time", LAC
// 2005; 1 Hz narrowing to 0.05 Hz, outlier rejection) ran to a +-1 %
// clamp on loaded shell boots (the boot chime's "drift ppm 10101" and
// "-9901", host load 46 .. 113 on 20 CPUs) although device and guest run
// on the same host clock (true drift 0).  The skew is instead the slope of the points' lower envelope:
// the line below every point that minimises the summed distance to them
// (S. B. Moon, P. Skelly and D. Towsley, "Estimation and Removal of Clock
// Skew from Network Delay Measurements", IEEE INFOCOM 1999), whose optimum
// is the edge of the points' lower convex hull spanning their mean x (L.
// Zhang, Z. Liu and C. H. Xia, "Clock Synchronization Algorithms for
// Network Measurements", IEEE INFOCOM 2002).  Delayed points lie above
// the envelope and do not move it; only the least-delayed points do.
// Window: the last DRIFT_WINDOW (384) observations, 7.7 s at one per
// 20 ms period, so a real change of rate or a lasting shift of the device
// timeline (a VM pause) leaves the estimate once its points have left the
// window.  An estimate needs the window to span DRIFT_MIN_SPAN_S (5) s:
// the least-delayed points still carry the device timer's granularity
// (QEMU's audio timer runs every 10 ms), and over the boot chime's 1.6 s
// of completions the envelope's ends differed by 1.4 ms, an estimate of
// 1417 ppm for a true 0; over 5 s of 20 ms periods the ends' minimum
// delays are well under 0.25 ms, 50 ppm.  The hull is rebuilt over the window at every update by
// Andrew's monotone chain (A. M. Andrew, "Another efficient algorithm for
// convex hulls in two dimensions", IPL 9(5), 1979; x increases along the
// ring), with coordinates relative to the oldest point in f64 (frames
// and nanoseconds since the first observation are exact below 2^53).  The estimate is kept within 1 % of nominal: audio clocks
// are crystals within a few hundred ppm.  Cost O(DRIFT_WINDOW) per update
// (a few hundred multiply-subtracts), O(DRIFT_WINDOW) space.
// Production user: the deadline player (media/mediasched.mlir), which
// feeds it the virtio-sound completion count and time every period.
// State: @au_drift (guest/layout/dsp.mlir), then the ring's x (frames,
// f64) and t (ns since base, f64) arrays and the hull's slot indices,
// DRIFT_WINDOW 8-byte words each.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func private @ld64(%b: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%b: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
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

  // Ring slot of the k-th point from head (k < cap).
  func.func private @slot(%head: i64, %k: i64, %cap: i64) -> i64 {
    %s0 = arith.addi %head, %k : i64
    %wrap = arith.cmpi uge, %s0, %cap : i64
    %s1 = arith.subi %s0, %cap : i64
    %s = arith.select %wrap, %s1, %s0 : i64
    return %s : i64
  }

  // Point at ring slot s relative to (h0, v0).
  func.func private @pt(%h: !llvm.ptr, %v: !llvm.ptr, %s: i64, %h0: f64, %v0: f64) -> (f64, f64) {
    %a = func.call @ldd(%h, %s) : (!llvm.ptr, i64) -> f64
    %b = func.call @ldd(%v, %s) : (!llvm.ptr, i64) -> f64
    %x = arith.subf %a, %h0 : f64
    %y = arith.subf %b, %v0 : f64
    return %x, %y : f64, f64
  }

  func.func @skew_envelope(%h: !llvm.ptr, %v: !llvm.ptr, %head: i64, %n: i64, %cap: i64, %hull: !llvm.ptr) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zero = arith.constant 0.0 : f64
    %few = arith.cmpi slt, %n, %c2 : i64
    cf.cond_br %few, ^ret(%zero : f64), ^fit
  ^fit:
    %h0 = func.call @ldd(%h, %head) : (!llvm.ptr, i64) -> f64
    %v0 = func.call @ldd(%v, %head) : (!llvm.ptr, i64) -> f64
    // Lower hull (Andrew): a point pops the hull's last vertex while that
    // vertex is not strictly below the chord from the one before it to
    // the point.  The mean h comes along.
    %hl:2 = scf.for %k = %c0 to %n step %c1 iter_args(%len = %c0, %sh = %zero) -> (i64, f64) : i64 {
      %s = func.call @slot(%head, %k, %cap) : (i64, i64, i64) -> i64
      %px, %py = func.call @pt(%h, %v, %s, %h0, %v0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> (f64, f64)
      %len1 = scf.while (%m = %len) : (i64) -> i64 {
        %two = arith.cmpi sge, %m, %c2 : i64
        %pop = scf.if %two -> (i1) {
          %m1 = arith.subi %m, %c1 : i64
          %m2 = arith.subi %m, %c2 : i64
          %a = func.call @ld64(%hull, %m2) : (!llvm.ptr, i64) -> i64
          %b = func.call @ld64(%hull, %m1) : (!llvm.ptr, i64) -> i64
          %ax, %ay = func.call @pt(%h, %v, %a, %h0, %v0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> (f64, f64)
          %bx, %by = func.call @pt(%h, %v, %b, %h0, %v0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> (f64, f64)
          // cross(b - a, p - a) <= 0: b is not below the chord a -> p.
          %ux = arith.subf %bx, %ax : f64
          %uy = arith.subf %by, %ay : f64
          %wx = arith.subf %px, %ax : f64
          %wy = arith.subf %py, %ay : f64
          %l = arith.mulf %ux, %wy : f64
          %r = arith.mulf %uy, %wx : f64
          %cr = arith.subf %l, %r : f64
          %le = arith.cmpf ole, %cr, %zero : f64
          scf.yield %le : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%pop) %m : i64
      } do {
      ^bb0(%m: i64):
        %m1 = arith.subi %m, %c1 : i64
        scf.yield %m1 : i64
      }
      func.call @st64(%hull, %len1, %s) : (!llvm.ptr, i64, i64) -> ()
      %len2 = arith.addi %len1, %c1 : i64
      %sh1 = arith.addf %sh, %px : f64
      scf.yield %len2, %sh1 : i64, f64
    }
    // The hull edge spanning the mean h (Moon et al.'s optimum); the hull
    // runs from the first point to the last, so one does.
    %nf = arith.sitofp %n : i64 to f64
    %mean = arith.divf %hl#1, %nf : f64
    %last = arith.subi %hl#0, %c1 : i64
    %e = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi slt, %i, %last : i64
      %go = scf.if %more -> (i1) {
        %i1 = arith.addi %i, %c1 : i64
        %b = func.call @ld64(%hull, %i1) : (!llvm.ptr, i64) -> i64
        %bx, %by = func.call @pt(%h, %v, %b, %h0, %v0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> (f64, f64)
        %below = arith.cmpf olt, %bx, %mean : f64
        scf.yield %below : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %e1 = arith.addi %e, %c1 : i64
    %a = func.call @ld64(%hull, %e) : (!llvm.ptr, i64) -> i64
    %b = func.call @ld64(%hull, %e1) : (!llvm.ptr, i64) -> i64
    %ax, %ay = func.call @pt(%h, %v, %a, %h0, %v0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> (f64, f64)
    %bx, %by = func.call @pt(%h, %v, %b, %h0, %v0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> (f64, f64)
    %dx = arith.subf %bx, %ax : f64
    %dy = arith.subf %by, %ay : f64
    %slope = arith.divf %dy, %dx : f64
    cf.br ^ret(%slope : f64)
  ^ret(%r: f64):
    return %r : f64
  }

  // The x ring, the t ring and the hull, DRIFT_WINDOW words each.
  func.func private @arrays(%d: !llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) {
    %w = layout.constant @DRIFT_WINDOW
    %hdr = layout.size @au_drift
    %xs = llvm.getelementptr %d[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ts = llvm.getelementptr %xs[%w] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %hull = llvm.getelementptr %ts[%w] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    return %xs, %ts, %hull : !llvm.ptr, !llvm.ptr, !llvm.ptr
  }

  func.func @drift_new(%nominal_hz: f64) -> !llvm.ptr {
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %ns = arith.constant 1.0e9 : f64
    %c24 = arith.constant 24 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = arith.cmpf ogt, %nominal_hz, %zero : f64
    cf.cond_br %ok, ^make, ^ret(%null : !llvm.ptr)
  ^make:
    %w = layout.constant @DRIFT_WINDOW
    %hdr = layout.size @au_drift
    %tail = arith.muli %w, %c24 : i64
    %sz = arith.addi %hdr, %tail : i64
    %d = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^init
  ^init:
    %t0 = arith.divf %ns, %nominal_hz : f64
    %secsi = layout.constant @DRIFT_MIN_SPAN_S
    %secs = arith.sitofp %secsi : i64 to f64
    %spanhz = arith.mulf %nominal_hz, %secs : f64
    %spanf = math.ceil %spanhz : f64
    %span = arith.fptosi %spanf : f64 to i64
    layout.store %t0, %d, @au_drift::@nominal : f64, !llvm.ptr
    layout.store %one, %d, @au_drift::@ratio : f64, !llvm.ptr
    layout.store %span, %d, @au_drift::@min_span : i64, !llvm.ptr
    cf.br ^ret(%d : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @drift_free(%d: !llvm.ptr) {
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  func.func @drift_update(%d: !llvm.ptr, %frames: i64, %now: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ratio0 = layout.load %d, @au_drift::@ratio : !llvm.ptr -> f64
    %started = layout.load %d, @au_drift::@started : !llvm.ptr -> i64
    %first = arith.cmpi eq, %started, %c0 : i64
    scf.if %first {
      // The first observation is the time origin.
      layout.store %now, %d, @au_drift::@base : i64, !llvm.ptr
      layout.store %c1, %d, @au_drift::@started : i64, !llvm.ptr
    }
    %none = arith.cmpi sle, %frames, %c0 : i64
    cf.cond_br %none, ^ret(%ratio0 : f64), ^add
  ^add:
    %w = layout.constant @DRIFT_WINDOW
    %xs, %ts, %hull = func.call @arrays(%d) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr)
    %base = layout.load %d, @au_drift::@base : !llvm.ptr -> i64
    %f0 = layout.load %d, @au_drift::@frames : !llvm.ptr -> i64
    %x = arith.addi %f0, %frames : i64
    layout.store %x, %d, @au_drift::@frames : i64, !llvm.ptr
    %t = arith.subi %now, %base : i64
    // Append; a full window drops its oldest point.
    %n0 = layout.load %d, @au_drift::@count : !llvm.ptr -> i64
    %h0 = layout.load %d, @au_drift::@head : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n0, %w : i64
    %tail = func.call @slot(%h0, %n0, %w) : (i64, i64, i64) -> i64
    %h1 = func.call @slot(%h0, %c1, %w) : (i64, i64, i64) -> i64
    %n1 = arith.addi %n0, %c1 : i64
    %at = arith.select %full, %h0, %tail : i64
    %head = arith.select %full, %h1, %h0 : i64
    %n = arith.select %full, %n0, %n1 : i64
    %xf = arith.sitofp %x : i64 to f64
    %tf = arith.sitofp %t : i64 to f64
    func.call @std(%xs, %at, %xf) : (!llvm.ptr, i64, f64) -> ()
    func.call @std(%ts, %at, %tf) : (!llvm.ptr, i64, f64) -> ()
    layout.store %head, %d, @au_drift::@head : i64, !llvm.ptr
    layout.store %n, %d, @au_drift::@count : i64, !llvm.ptr
    %xo = func.call @ldd(%xs, %head) : (!llvm.ptr, i64) -> f64
    %spanf = arith.subf %xf, %xo : f64
    %span = arith.fptosi %spanf : f64 to i64
    %need = layout.load %d, @au_drift::@min_span : !llvm.ptr -> i64
    %short = arith.cmpi slt, %span, %need : i64
    cf.cond_br %short, ^ret(%ratio0 : f64), ^fit
  ^fit:
    // ns per frame along the envelope; ratio = nominal period / measured
    // period, kept within 1 % of 1.
    %slope = func.call @skew_envelope(%xs, %ts, %head, %n, %w, %hull) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> f64
    %t0 = layout.load %d, @au_drift::@nominal : !llvm.ptr -> f64
    %r0 = arith.divf %t0, %slope : f64
    %lo = arith.constant 0.9900990099009901 : f64
    %hi = arith.constant 1.0101010101010102 : f64
    %r2 = arith.maximumf %r0, %lo : f64
    %r = arith.minimumf %r2, %hi : f64
    layout.store %r, %d, @au_drift::@ratio : f64, !llvm.ptr
    cf.br ^ret(%r : f64)
  ^ret(%v: f64):
    return %v : f64
  }
}
