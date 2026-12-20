// Animation timing (docs/DESIGN.md Motion): cubic-Bézier timing curves and the
// animations of a layer's placement and opacity on the compositor's 60 Hz
// grid (render/compositor.mlir compositor_layer_animate).
//
// A timing curve is CSS cubic-bezier(x1, y1, x2, y2) (CSS Easing Functions
// Level 1, §3.2): B(t) = 3 (1 - t)^2 t P1 + 3 (1 - t) t^2 P2 + t^3 from
// (0, 0) to (1, 1), x1 and x2 in [0, 1], so x(t) increases; ease(x) = y(t)
// where x(t) = x.  The solver is Chromium's gfx::CubicBezier
// (ui/gfx/geometry/cubic_bezier.cc, after WebKit's UnitBezier): x(t) and
// y(t) in Horner form ((a t + b) t + c) t with c = 3 p1, b = 3 (p2 - p1)
// - c, a = 1 - c - b; an initial guess from 11 samples of x(t) at t = i /
// 10, linearly interpolated in the sample interval [t0, t1] holding x;
// at most 4 Newton-Raphson steps t -= (x(t) - x) / x'(t) while |x(t) - x|
// >= 1e-7 and |x'(t)| >= 1e-7; then, when Newton has not converged (a
// flat spot of x(t), where x'(t) vanishes), bisection of [t0, t1] until
// |x(t) - x| < 1e-7 (at most 64 halvings: the interval reaches one ulp
// first).  Newton converges quadratically from the interpolated guess, so
// the usual cost is the 11 samples and one or two steps: O(1), about 60
// floating-point operations; the result is a pure function of its
// arguments (IEEE binary64, no reassociation), hence deterministic.
//
// An animation (@comp_anim, guest/layout/render.mlir) takes COMP_VALUES
// integer values (a placement x, y, w, h and an opacity) from @from to
// @to over @ms milliseconds from grid tick @k0.  Tick k lies (k - k0) *
// 50 / 3 ms after the start (the compositor's ticks are t0 + k * 50 ms /
// 3), so the progress is p = min(1, (k - k0) * 50 / (3 ms)) (1 for ms =
// 0, 0 before k0) and value i is from_i + round((to_i - from_i) *
// ease(p)) (nearest, halves up), exactly to_i once p = 1: a pure function
// of (k0, ms, curve, from, to, k), never of a clock read, so frames stay
// deterministic.
//
//   bezier_ease(x1, y1, x2, y2, x) -> y    x clamped to [0, 1]
//   anim_curve_ok(curve) -> i1             CURVE_LINEAR,
//       CURVE_EASE_OUT_QUINT = cubic-bezier(0.22, 1, 0.36, 1),
//       CURVE_EASE_IN_OUT_CUBIC = cubic-bezier(0.65, 0, 0.35, 1)
//   anim_ease(curve, x) -> y               the curve's ease (linear: x),
//       x clamped to [0, 1]; curve must be valid
//   anim_start(a, from, to, k0, ms, curve, flags)   from, to: COMP_VALUES
//       words each; a's completion fields are left as they are
//   anim_at(a, k, out) -> i1               out (COMP_VALUES words) = the
//       values at tick k; true when the animation has landed (p = 1)
// O(1) each; no shared state.
module {
  // {x1, y1, x2, y2} of CURVE_EASE_OUT_QUINT, then CURVE_EASE_IN_OUT_CUBIC.
  llvm.mlir.global internal constant @anim_curves(dense<[0.22, 1.0, 0.36, 1.0, 0.65, 0.0, 0.35, 1.0]> : tensor<8xf64>) {alignment = 8 : i64} : !llvm.array<8 x f64>

  // ((a t + b) t + c) t.
  func.func private @poly(%a: f64, %b: f64, %c: f64, %t: f64) -> f64 {
    %u = arith.mulf %a, %t : f64
    %u1 = arith.addf %u, %b : f64
    %v = arith.mulf %u1, %t : f64
    %v1 = arith.addf %v, %c : f64
    %r = arith.mulf %v1, %t : f64
    return %r : f64
  }
  // (3 a t + 2 b) t + c.
  func.func private @dpoly(%a: f64, %b: f64, %c: f64, %t: f64) -> f64 {
    %three = arith.constant 3.0 : f64
    %two = arith.constant 2.0 : f64
    %a3 = arith.mulf %a, %three : f64
    %b2 = arith.mulf %b, %two : f64
    %u = arith.mulf %a3, %t : f64
    %u1 = arith.addf %u, %b2 : f64
    %v = arith.mulf %u1, %t : f64
    %r = arith.addf %v, %c : f64
    return %r : f64
  }
  // Horner coefficients (a, b, c) of control coordinates p1, p2.
  func.func private @coeffs(%p1: f64, %p2: f64) -> (f64, f64, f64) {
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %c = arith.mulf %p1, %three : f64
    %d = arith.subf %p2, %p1 : f64
    %d3 = arith.mulf %d, %three : f64
    %b = arith.subf %d3, %c : f64
    %a0 = arith.subf %one, %c : f64
    %a = arith.subf %a0, %b : f64
    return %a, %b, %c : f64, f64, f64
  }

  func.func @bezier_ease(%x1: f64, %y1: f64, %x2: f64, %y2: f64, %x0: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %half = arith.constant 0.5 : f64
    %tenth = arith.constant 0.1 : f64
    %eps = arith.constant 1.0e-7 : f64
    %true = arith.constant true
    %false = arith.constant false
    %lo = arith.maximumf %x0, %zero : f64
    %x = arith.minimumf %lo, %one : f64
    %ax, %bx, %cx = func.call @coeffs(%x1, %x2) : (f64, f64) -> (f64, f64, f64)
    %ay, %by, %cy = func.call @coeffs(%y1, %y2) : (f64, f64) -> (f64, f64, f64)
    // The first sample interval [t0, t1] with x <= x(t1) (x(1) = 1, so i
    // stops at 10 at the latest).
    %i = scf.while (%k = %c1) : (i64) -> i64 {
      %kf = arith.sitofp %k : i64 to f64
      %t = arith.mulf %kf, %tenth : f64
      %xs = func.call @poly(%ax, %bx, %cx, %t) : (f64, f64, f64, f64) -> f64
      %below = arith.cmpf olt, %xs, %x : f64
      %more = arith.cmpi slt, %k, %c10 : i64
      %go = arith.andi %below, %more : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    %if = arith.sitofp %i : i64 to f64
    %t1 = arith.mulf %if, %tenth : f64
    %im = arith.subi %i, %c1 : i64
    %imf = arith.sitofp %im : i64 to f64
    %t0 = arith.mulf %imf, %tenth : f64
    %s0 = func.call @poly(%ax, %bx, %cx, %t0) : (f64, f64, f64, f64) -> f64
    %s1 = func.call @poly(%ax, %bx, %cx, %t1) : (f64, f64, f64, f64) -> f64
    %ds = arith.subf %s1, %s0 : f64
    %dx = arith.subf %x, %s0 : f64
    %dt = arith.subf %t1, %t0 : f64
    %flat = arith.cmpf oeq, %ds, %zero : f64
    %q = arith.divf %dx, %ds : f64
    %qt = arith.mulf %q, %dt : f64
    %g0 = arith.addf %t0, %qt : f64
    %guess = arith.select %flat, %t0, %g0 : f64
    // Newton-Raphson: at most 4 steps.
    %nw:3 = scf.while (%n = %c0, %t = %guess, %done = %false) : (i64, f64, i1) -> (i64, f64, i1) {
      %more = arith.cmpi slt, %n, %c4 : i64
      %nd = arith.xori %done, %true : i1
      %go = arith.andi %more, %nd : i1
      scf.condition(%go) %n, %t, %done : i64, f64, i1
    } do {
    ^bb0(%n: i64, %t: f64, %done: i1):
      %xt = func.call @poly(%ax, %bx, %cx, %t) : (f64, f64, f64, f64) -> f64
      %e = arith.subf %xt, %x : f64
      %ae = math.absf %e : f64
      %conv = arith.cmpf olt, %ae, %eps : f64
      %d = func.call @dpoly(%ax, %bx, %cx, %t) : (f64, f64, f64, f64) -> f64
      %ad = math.absf %d : f64
      %stuck = arith.cmpf olt, %ad, %eps : f64
      %step = arith.divf %e, %d : f64
      %tn = arith.subf %t, %step : f64
      %stop = arith.ori %conv, %stuck : i1
      %t2 = arith.select %stop, %t, %tn : f64
      %n1 = arith.addi %n, %c1 : i64
      // A stuck derivative ends Newton unconverged (bisection follows).
      %c4b = arith.constant 4 : i64
      %nn = arith.select %stuck, %c4b, %n1 : i64
      scf.yield %nn, %t2, %conv : i64, f64, i1
    }
    %xn = func.call @poly(%ax, %bx, %cx, %nw#1) : (f64, f64, f64, f64) -> f64
    %en = arith.subf %xn, %x : f64
    %aen = math.absf %en : f64
    %good = arith.cmpf olt, %aen, %eps : f64
    %tsol = scf.if %good -> (f64) {
      scf.yield %nw#1 : f64
    } else {
      // Bisection of the sample interval, from its midpoint.
      %mid0 = arith.addf %t0, %t1 : f64
      %mid = arith.mulf %mid0, %half : f64
      %bs:5 = scf.while (%n = %c0, %a = %t0, %b = %t1, %t = %mid, %done = %false) : (i64, f64, f64, f64, i1) -> (i64, f64, f64, f64, i1) {
        %more = arith.cmpi slt, %n, %c64 : i64
        %open = arith.cmpf olt, %a, %b : f64
        %nd = arith.xori %done, %true : i1
        %mo = arith.andi %more, %open : i1
        %go = arith.andi %mo, %nd : i1
        scf.condition(%go) %n, %a, %b, %t, %done : i64, f64, f64, f64, i1
      } do {
      ^bb0(%n: i64, %a: f64, %b: f64, %t: f64, %done: i1):
        %xt = func.call @poly(%ax, %bx, %cx, %t) : (f64, f64, f64, f64) -> f64
        %e = arith.subf %xt, %x : f64
        %ae = math.absf %e : f64
        %conv = arith.cmpf olt, %ae, %eps : f64
        %right = arith.cmpf ogt, %x, %xt : f64
        %na = arith.select %right, %t, %a : f64
        %nb = arith.select %right, %b, %t : f64
        %s = arith.addf %na, %nb : f64
        %nt0 = arith.mulf %s, %half : f64
        %nt = arith.select %conv, %t, %nt0 : f64
        %n1 = arith.addi %n, %c1 : i64
        scf.yield %n1, %na, %nb, %nt, %conv : i64, f64, f64, f64, i1
      }
      scf.yield %bs#3 : f64
    }
    %y = func.call @poly(%ay, %by, %cy, %tsol) : (f64, f64, f64, f64) -> f64
    return %y : f64
  }

  func.func @anim_curve_ok(%curve: i64) -> i1 {
    %lin = layout.constant @CURVE_LINEAR
    %last = layout.constant @CURVE_EASE_IN_OUT_CUBIC
    %a = arith.cmpi sge, %curve, %lin : i64
    %b = arith.cmpi sle, %curve, %last : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @anim_ease(%curve: i64, %x0: f64) -> f64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %lin = layout.constant @CURVE_LINEAR
    %lo = arith.maximumf %x0, %zero : f64
    %x = arith.minimumf %lo, %one : f64
    %islin = arith.cmpi eq, %curve, %lin : i64
    %r = scf.if %islin -> (f64) {
      scf.yield %x : f64
    } else {
      %tab = llvm.mlir.addressof @anim_curves : !llvm.ptr
      %k = arith.subi %curve, %c1 : i64
      %o = arith.muli %k, %c4 : i64
      %p0 = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, f64
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, f64
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, f64
      %x1 = llvm.load %p0 : !llvm.ptr -> f64
      %y1 = llvm.load %p1 : !llvm.ptr -> f64
      %x2 = llvm.load %p2 : !llvm.ptr -> f64
      %y2 = llvm.load %p3 : !llvm.ptr -> f64
      %y = func.call @bezier_ease(%x1, %y1, %x2, %y2, %x) : (f64, f64, f64, f64, f64) -> f64
      scf.yield %y : f64
    }
    return %r : f64
  }

  func.func @anim_start(%a: !llvm.ptr, %from: !llvm.ptr, %to: !llvm.ptr, %k0: i64, %ms: i64, %curve: i64, %flags: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @COMP_VALUES
    layout.store %k0, %a, @comp_anim::@k0 : i64, !llvm.ptr
    layout.store %ms, %a, @comp_anim::@ms : i64, !llvm.ptr
    layout.store %curve, %a, @comp_anim::@curve : i64, !llvm.ptr
    layout.store %flags, %a, @comp_anim::@flags : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %fp = llvm.getelementptr %from[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tp = llvm.getelementptr %to[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %fp : !llvm.ptr -> i64
      %t = llvm.load %tp : !llvm.ptr -> i64
      layout.store %f, %a, @comp_anim::@from[%i] : i64, !llvm.ptr
      layout.store %t, %a, @comp_anim::@to[%i] : i64, !llvm.ptr
    }
    return
  }

  // Nearest integer to v, halves up: floor(v + 1/2).
  func.func private @nearest(%v: f64) -> i64 {
    %c1 = arith.constant 1 : i64
    %half = arith.constant 0.5 : f64
    %u = arith.addf %v, %half : f64
    %t = arith.fptosi %u : f64 to i64
    %tf = arith.sitofp %t : i64 to f64
    %over = arith.cmpf ogt, %tf, %u : f64
    %t1 = arith.subi %t, %c1 : i64
    %r = arith.select %over, %t1, %t : i64
    return %r : i64
  }

  func.func @anim_at(%a: !llvm.ptr, %k: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c50 = arith.constant 50 : i64
    %n = layout.constant @COMP_VALUES
    %k0 = layout.load %a, @comp_anim::@k0 : !llvm.ptr -> i64
    %ms = layout.load %a, @comp_anim::@ms : !llvm.ptr -> i64
    %curve = layout.load %a, @comp_anim::@curve : !llvm.ptr -> i64
    %dk0 = arith.subi %k, %k0 : i64
    %dk = arith.maxsi %dk0, %c0 : i64
    // Landed when (k - k0) 50 >= 3 ms (also for ms = 0).
    %num = arith.muli %dk, %c50 : i64
    %den = arith.muli %ms, %c3 : i64
    %landed = arith.cmpi sge, %num, %den : i64
    %nf = arith.sitofp %num : i64 to f64
    %df = arith.sitofp %den : i64 to f64
    %p = arith.divf %nf, %df : f64
    %e = scf.if %landed -> (f64) {
      %one = arith.constant 1.0 : f64
      scf.yield %one : f64
    } else {
      %y = func.call @anim_ease(%curve, %p) : (i64, f64) -> f64
      scf.yield %y : f64
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %f = layout.load %a, @comp_anim::@from[%i] : !llvm.ptr -> i64
      %t = layout.load %a, @comp_anim::@to[%i] : !llvm.ptr -> i64
      %d = arith.subi %t, %f : i64
      %dfl = arith.sitofp %d : i64 to f64
      %m = arith.mulf %dfl, %e : f64
      %r = func.call @nearest(%m) : (f64) -> i64
      %v0 = arith.addi %f, %r : i64
      %v = arith.select %landed, %t, %v0 : i64
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %op : i64, !llvm.ptr
    }
    return %landed : i1
  }
}
