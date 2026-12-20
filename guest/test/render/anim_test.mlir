// Animation timing tests (guest/render/anim.mlir), pure.
//
// test_anim_bezier checks bezier_ease against reference values (the
// curve solved by exact rational bisection on the host, 80 halvings) for
// ease-out-quint (0.22, 1, 0.36, 1), ease-in-out-cubic (0.65, 0, 0.35,
// 1), CSS `ease` (0.25, 0.1, 0.25, 1) and (1, 0, 0, 1), whose x'(t)
// vanishes at t = 1/2 (Newton stalls; bisection takes over), within
// 2e-6 (the solver's 1e-7 in x times the curve's slope); x just past the
// flat spot within 1e-3; the endpoints exactly; anim_ease of every curve
// monotonic over 101 steps; anim_curve_ok on the three ids only.
// test_anim_retarget checks anim_at on the 60 Hz grid: an animation of
// {x, y, w, h, opacity} from {0, 0, 100, 100, 0} to {300, 0, 100, 100,
// 255} over 100 ms linear from tick 10 is at its start at tick 10 (and
// before), at one third (x 100, opacity 85) at tick 12 (33.3 ms), at half
// (x 150, opacity 128: halves up) at tick 13, landed (exactly the target)
// at tick 16 and after; retargeted at tick 13 back to the start over 100
// ms it starts exactly where the first was (continuity) and lands at
// tick 19; a zero duration lands at its start tick.  Failure codes name
// the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @bezier_ease(f64, f64, f64, f64, f64) -> f64
  llvm.func @anim_ease(i64, f64) -> f64
  llvm.func @anim_curve_ok(i64) -> i1
  llvm.func @anim_start(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @anim_at(!llvm.ptr, i64, !llvm.ptr) -> i1

  // {x1, y1, x2, y2} of four curves, then per curve the references at x =
  // 0.1, 0.25, 0.5, 0.75, 0.9.
  llvm.mlir.global internal constant @curves(dense<[0.22, 1.0, 0.36, 1.0, 0.65, 0.0, 0.35, 1.0, 0.25, 0.1, 0.25, 1.0, 1.0, 0.0, 0.0, 1.0]> : tensor<16xf64>) {alignment = 8 : i64} : !llvm.array<16 x f64>
  llvm.mlir.global internal constant @refs(dense<[0.4010968955, 0.7648647191, 0.9613825478, 0.9968942173, 0.9998395259, 0.0089425032, 0.0707967039, 0.5, 0.9292032961, 0.9910574968, 0.0947963057, 0.4085105914, 0.8024033876, 0.9604589783, 0.9943164775, 0.0037616750, 0.0297246055, 0.5, 0.9702753945, 0.9962383250]> : tensor<20xf64>) {alignment = 8 : i64} : !llvm.array<20 x f64>
  llvm.mlir.global internal constant @xs(dense<[0.1, 0.25, 0.5, 0.75, 0.9]> : tensor<5xf64>) {alignment = 8 : i64} : !llvm.array<5 x f64>

  func.func private @f(%g: !llvm.ptr, %i: i64) -> f64 {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }

  func.func @test_anim_bezier() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c101 = arith.constant 101 : i64
    %tol = arith.constant 2.0e-6 : f64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %cv = llvm.mlir.addressof @curves : !llvm.ptr
    %rf = llvm.mlir.addressof @refs : !llvm.ptr
    %xs = llvm.mlir.addressof @xs : !llvm.ptr
    %true = arith.constant true
    %all = scf.for %k = %c0 to %c4 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %b = arith.muli %k, %c4 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %b3 = arith.addi %b, %c3 : i64
      %x1 = func.call @f(%cv, %b) : (!llvm.ptr, i64) -> f64
      %y1 = func.call @f(%cv, %b1) : (!llvm.ptr, i64) -> f64
      %x2 = func.call @f(%cv, %b2) : (!llvm.ptr, i64) -> f64
      %y2 = func.call @f(%cv, %b3) : (!llvm.ptr, i64) -> f64
      %inner = scf.for %j = %c0 to %c5 step %c1 iter_args(%ok2 = %ok) -> (i1) : i64 {
        %x = func.call @f(%xs, %j) : (!llvm.ptr, i64) -> f64
        %ri0 = arith.muli %k, %c5 : i64
        %ri = arith.addi %ri0, %j : i64
        %want = func.call @f(%rf, %ri) : (!llvm.ptr, i64) -> f64
        %got = llvm.call @bezier_ease(%x1, %y1, %x2, %y2, %x) : (f64, f64, f64, f64, f64) -> f64
        %d = arith.subf %got, %want : f64
        %ad = math.absf %d : f64
        %near = arith.cmpf olt, %ad, %tol : f64
        %ok3 = arith.andi %ok2, %near : i1
        scf.yield %ok3 : i1
      }
      // Endpoints.
      %y0 = llvm.call @bezier_ease(%x1, %y1, %x2, %y2, %zero) : (f64, f64, f64, f64, f64) -> f64
      %yn = llvm.call @bezier_ease(%x1, %y1, %x2, %y2, %one) : (f64, f64, f64, f64, f64) -> f64
      %e0 = arith.cmpf oeq, %y0, %zero : f64
      %e1 = arith.cmpf oeq, %yn, %one : f64
      %e01 = arith.andi %e0, %e1 : i1
      %ok4 = arith.andi %inner, %e01 : i1
      scf.yield %ok4 : i1
    }
    %r1 = func.call @t_expect(%c0, %all, %c1) : (i64, i1, i64) -> i64
    // Just past the flat spot of (1, 0, 0, 1): Newton stalls (x'(t)
    // ~ 1e-10), bisection finds t with |x(t) - x| < 1e-7.
    %xf = arith.constant 0.5000001 : f64
    %yf = llvm.call @bezier_ease(%one, %zero, %zero, %one, %xf) : (f64, f64, f64, f64, f64) -> f64
    %reff = arith.constant 0.504386 : f64
    %df = arith.subf %yf, %reff : f64
    %adf = math.absf %df : f64
    %tolf = arith.constant 1.0e-3 : f64
    %nearf = arith.cmpf olt, %adf, %tolf : f64
    %r2 = func.call @t_expect(%r1, %nearf, %c2) : (i64, i1, i64) -> i64
    // anim_ease monotonic for every curve.
    %ncurves = arith.constant 3 : i64
    %hundred = arith.constant 100.0 : f64
    %mono = scf.for %c = %c0 to %ncurves step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %r:2 = scf.for %i = %c0 to %c101 step %c1 iter_args(%prev = %zero, %okm = %ok) -> (f64, i1) : i64 {
        %fi = arith.sitofp %i : i64 to f64
        %x = arith.divf %fi, %hundred : f64
        %y = llvm.call @anim_ease(%c, %x) : (i64, f64) -> f64
        %ge = arith.cmpf oge, %y, %prev : f64
        %okn = arith.andi %okm, %ge : i1
        scf.yield %y, %okn : f64, i1
      }
      %last1 = arith.cmpf oeq, %r#0, %one : f64
      %okl = arith.andi %r#1, %last1 : i1
      scf.yield %okl : i1
    }
    %r3 = func.call @t_expect(%r2, %mono, %c3) : (i64, i1, i64) -> i64
    %m1 = arith.constant -1 : i64
    %v0 = llvm.call @anim_curve_ok(%c0) : (i64) -> i1
    %v2 = llvm.call @anim_curve_ok(%c2) : (i64) -> i1
    %v3 = llvm.call @anim_curve_ok(%c3) : (i64) -> i1
    %vm = llvm.call @anim_curve_ok(%m1) : (i64) -> i1
    %f = arith.constant false
    %n3 = arith.cmpi eq, %v3, %f : i1
    %nm = arith.cmpi eq, %vm, %f : i1
    %v02 = arith.andi %v0, %v2 : i1
    %n3m = arith.andi %n3, %nm : i1
    %vok = arith.andi %v02, %n3m : i1
    %r4 = func.call @t_expect(%r3, %vok, %c4) : (i64, i1, i64) -> i64
    return %r4 : i64
  }

  // The 5 words at p as (x, opacity).
  func.func private @xo(%p: !llvm.ptr) -> (i64, i64) {
    %x = llvm.load %p : !llvm.ptr -> i64
    %op = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %o = llvm.load %op : !llvm.ptr -> i64
    return %x, %o : i64, i64
  }
  // Whether anim_at(a, k) gives x and opacity o, landed or not as given.
  func.func private @at(%a: !llvm.ptr, %k: i64, %x: i64, %o: i64, %landed: i1) -> i1 {
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %l = llvm.call @anim_at(%a, %k, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %gx, %go = func.call @xo(%out) : (!llvm.ptr) -> (i64, i64)
    %ex = arith.cmpi eq, %gx, %x : i64
    %eo = arith.cmpi eq, %go, %o : i64
    %el = arith.cmpi eq, %l, %landed : i1
    %a0 = arith.andi %ex, %eo : i1
    %r = arith.andi %a0, %el : i1
    return %r : i1
  }
  // Five words {x, 0, 100, 100, o} into p.
  func.func private @vals(%p: !llvm.ptr, %x: i64, %o: i64) {
    %c0 = arith.constant 0 : i64
    %c100 = arith.constant 100 : i64
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %p : i64, !llvm.ptr
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %c100, %p2 : i64, !llvm.ptr
    llvm.store %c100, %p3 : i64, !llvm.ptr
    llvm.store %o, %p4 : i64, !llvm.ptr
    return
  }

  func.func @test_anim_retarget() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c85 = arith.constant 85 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %c150 = arith.constant 150 : i64
    %c255 = arith.constant 255 : i64
    %c300 = arith.constant 300 : i64
    %t = arith.constant true
    %f = arith.constant false
    %lin = layout.constant @CURVE_LINEAR
    %asz = layout.size @comp_anim
    %a = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %b = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %from = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %to = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %cur = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    func.call @vals(%from, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @vals(%to, %c300, %c255) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @anim_start(%a, %from, %to, %c10, %c100, %lin, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %q1a = func.call @at(%a, %c10, %c0, %c0, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %q1b = func.call @at(%a, %c7, %c0, %c0, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %q1 = arith.andi %q1a, %q1b : i1
    %e1 = func.call @t_expect(%c0, %q1, %c1) : (i64, i1, i64) -> i64
    %q2 = func.call @at(%a, %c12, %c100, %c85, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %e2 = func.call @t_expect(%e1, %q2, %c2) : (i64, i1, i64) -> i64
    %q3 = func.call @at(%a, %c13, %c150, %c128, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %e3 = func.call @t_expect(%e2, %q3, %c3) : (i64, i1, i64) -> i64
    %q4a = func.call @at(%a, %c16, %c300, %c255, %t) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %q4b = func.call @at(%a, %c19, %c300, %c255, %t) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %q4c = func.call @at(%a, %c15, %c300, %c255, %t) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %q4ab = arith.andi %q4a, %q4b : i1
    %nq4c = arith.xori %q4c, %t : i1
    %q4 = arith.andi %q4ab, %nq4c : i1
    %e4 = func.call @t_expect(%e3, %q4, %c4) : (i64, i1, i64) -> i64
    // Retarget at tick 13 from the values there, back to the start.
    %l = llvm.call @anim_at(%a, %c13, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    llvm.call @anim_start(%b, %cur, %from, %c13, %c100, %lin, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %q5 = func.call @at(%b, %c13, %c150, %c128, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %e5 = func.call @t_expect(%e4, %q5, %c5) : (i64, i1, i64) -> i64
    %q6a = func.call @at(%b, %c19, %c0, %c0, %t) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %q6b = func.call @at(%b, %c16, %c0, %c0, %t) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %nq6b = arith.xori %q6b, %t : i1
    %q6 = arith.andi %q6a, %nq6b : i1
    %e6 = func.call @t_expect(%e5, %q6, %c6) : (i64, i1, i64) -> i64
    // A zero duration lands at once.
    llvm.call @anim_start(%a, %from, %to, %c10, %c0, %lin, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %q7 = func.call @at(%a, %c10, %c300, %c255, %t) : (!llvm.ptr, i64, i64, i64, i1) -> i1
    %e7 = func.call @t_expect(%e6, %q7, %c7) : (i64, i1, i64) -> i64
    return %e7 : i64
  }
}
