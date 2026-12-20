// Axis tick labels for a value axis that starts at zero: J. Talbot, S. Lin,
// P. Hanrahan, "An Extension of Wilkinson's Algorithm for Positioning Tick
// Labels on Axes", IEEE TVCG 16(6) (InfoVis 2010), the labeling that
// improves on Heckbert's nice numbers (P. Heckbert, "Nice Numbers for
// Graph Labels", Graphics Gems, 1990: one fixed step rule, no trade-off
// between label count and coverage) and on Wilkinson's original search
// (The Grammar of Graphics, 1999) in the paper's user study, and the
// default of R's labeling::extended and of ggplot2.
//
// A labeling is k labels 0, s, 2 s, .., (k - 1) s with step
// s = j q 10^z (q from the preference-ordered nice numbers Q = [1, 5, 2,
// 2.5, 4, 3], skip j >= 1).  It is scored as the paper does, with its
// weights (0.25, 0.2, 0.5, 0.05):
//   simplicity  1 - i / (|Q| - 1) - j + v   (i: q's 0-based index in Q;
//               v = 1: zero is a label, always so here)
//   coverage    1 - 0.5 (dmax - lmax)^2 / (0.1 dmax)^2   (lmin = dmin = 0)
//   density     2 - max(r / rt, rt / r) with r = (k - 1) / lmax and
//               rt = (m - 1) / max(lmax, dmax) = (m - 1) / lmax: m the
//               target label count, so 2 - max((k-1)/(m-1), (m-1)/(k-1))
//   legibility  1 (one format for every label)
// The search is the paper's, restricted to labelings that start at zero
// and cover the data (lmax >= dmax: a monitor's series are non-negative
// and never leave the plot): for each j, q and k the smallest z whose
// step covers dmax (a larger z only lowers coverage, the other terms are
// independent of z), keeping the first best score in the order j, q, k.
// The loop over j ends as the paper's does, when the best score a larger
// skip could reach, 0.25 (2 - j) + 0.2 + 0.5 + 0.05, is below the best
// found.  With `integral` only whole steps of at least 1 are allowed
// (counts).
//
// API:
//   ticks_extended(dmax, m, kmax, integral, step) -> k | -EINVAL
//       dmax > 0 (finite binary64), 2 <= m <= kmax: the best labeling
//       0, s, .., (k - 1) s with 2 <= k <= kmax; step (binary64 *) gets s
//
// Complexity: O(J * |Q| * kmax * log10 range) with J the skips tried
// (j stops once 0.25 (2 - j) + 0.75 is below the best score: a handful);
// no allocation.
module {
  llvm.mlir.global internal constant @ticks_q(dense<[1.0, 5.0, 2.0, 2.5, 4.0, 3.0]> : tensor<6xf64>) : !llvm.array<6 x f64>

  // Smallest step base * 10^z >= target (within 1e-10 relative), and with
  // `integral` a whole number of at least 1.
  func.func private @cover(%base: f64, %target: f64, %integral: i1) -> f64 {
    %one = arith.constant 1.0 : f64
    %ten = arith.constant 10.0 : f64
    %slack = arith.constant 0.9999999999 : f64
    %t = arith.mulf %target, %slack : f64
    // Up: multiply until the step covers the target.
    %up = scf.while (%s = %base) : (f64) -> f64 {
      %short = arith.cmpf olt, %s, %t : f64
      scf.condition(%short) %s : f64
    } do {
    ^bb0(%s: f64):
      %s1 = arith.mulf %s, %ten : f64
      scf.yield %s1 : f64
    }
    // Down: divide while a tenth still covers it.
    %down = scf.while (%s = %up) : (f64) -> f64 {
      %d = arith.divf %s, %ten : f64
      %covers = arith.cmpf oge, %d, %t : f64
      %fl = math.floor %d : f64
      %whole = arith.cmpf oeq, %fl, %d : f64
      %big = arith.cmpf oge, %d, %one : f64
      %wb = arith.andi %whole, %big : i1
      %true = arith.constant true
      %nint = arith.xori %integral, %true : i1
      %okint = arith.ori %nint, %wb : i1
      %go = arith.andi %covers, %okint : i1
      scf.condition(%go) %s : f64
    } do {
    ^bb0(%s: f64):
      %d = arith.divf %s, %ten : f64
      scf.yield %d : f64
    }
    // Integral: 2.5 (or 25 j / 10 ...) at the bottom moves up a decade.
    %fl = math.floor %down : f64
    %whole = arith.cmpf oeq, %fl, %down : f64
    %big = arith.cmpf oge, %down, %one : f64
    %wb = arith.andi %whole, %big : i1
    %true = arith.constant true
    %bad = arith.xori %wb, %true : i1
    %fix = arith.andi %integral, %bad : i1
    %up10 = arith.mulf %down, %ten : f64
    %r = arith.select %fix, %up10, %down : f64
    return %r : f64
  }

  func.func @ticks_extended(%dmax: f64, %m: i64, %kmax: i64, %integral: i64, %step: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %zf = arith.constant 0.0 : f64
    %inf = arith.constant 0x7FF0000000000000 : f64
    %pos = arith.cmpf ogt, %dmax, %zf : f64
    %fin = arith.cmpf olt, %dmax, %inf : f64
    %m2 = arith.cmpi sge, %m, %c2 : i64
    %mk = arith.cmpi sle, %m, %kmax : i64
    %a = arith.andi %pos, %fin : i1
    %b = arith.andi %m2, %mk : i1
    %ok = arith.andi %a, %b : i1
    cf.cond_br %ok, ^search, ^bad
  ^bad:
    return %einval : i64
  ^search:
    %w0 = arith.constant 0.25 : f64
    %w1 = arith.constant 0.2 : f64
    %w2 = arith.constant 0.5 : f64
    %w3 = arith.constant 0.05 : f64
    %one = arith.constant 1.0 : f64
    %two = arith.constant 2.0 : f64
    %half = arith.constant 0.5 : f64
    %tenth = arith.constant 0.1 : f64
    %fifth = arith.constant 5.0 : f64
    %ninf = arith.constant 0xFFF0000000000000 : f64
    %int = arith.cmpi ne, %integral, %c0 : i64
    %qs = llvm.mlir.addressof @ticks_q : !llvm.ptr
    %mf0 = arith.subi %m, %c1 : i64
    %mf = arith.sitofp %mf0 : i64 to f64
    %cd = arith.mulf %tenth, %dmax : f64
    %cd2 = arith.mulf %cd, %cd : f64
    %kend = arith.addi %kmax, %c1 : i64
    // Best so far: score, k, step; j from 1 while a skip can still win.
    %res:4 = scf.while (%j = %c1, %best = %ninf, %bk = %c2, %bs = %dmax) : (i64, f64, i64, f64) -> (i64, f64, i64, f64) {
      %jf = arith.sitofp %j : i64 to f64
      %sm = arith.subf %two, %jf : f64
      %b0 = arith.mulf %w0, %sm : f64
      %b1 = arith.addf %b0, %w1 : f64
      %b2 = arith.addf %b1, %w2 : f64
      %bound = arith.addf %b2, %w3 : f64
      %go = arith.cmpf oge, %bound, %best : f64
      scf.condition(%go) %j, %best, %bk, %bs : i64, f64, i64, f64
    } do {
    ^bb0(%j: i64, %best: f64, %bk: i64, %bs: f64):
      %jf = arith.sitofp %j : i64 to f64
      %r:3 = scf.for %i = %c0 to %c6 step %c1 iter_args(%b1 = %best, %k1 = %bk, %s1 = %bs) -> (f64, i64, f64) : i64 {
        %qp = llvm.getelementptr %qs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %q = llvm.load %qp : !llvm.ptr -> f64
        %if = arith.sitofp %i : i64 to f64
        %ir = arith.divf %if, %fifth : f64
        %s0 = arith.subf %two, %ir : f64
        %simp = arith.subf %s0, %jf : f64
        %base = arith.mulf %jf, %q : f64
        %r2:3 = scf.for %k = %c2 to %kend step %c1 iter_args(%b2 = %b1, %k2 = %k1, %s2 = %s1) -> (f64, i64, f64) : i64 {
          %km1 = arith.subi %k, %c1 : i64
          %kf = arith.sitofp %km1 : i64 to f64
          %target = arith.divf %dmax, %kf : f64
          %s = func.call @cover(%base, %target, %int) : (f64, f64, i1) -> f64
          %lmax = arith.mulf %kf, %s : f64
          %gap = arith.subf %dmax, %lmax : f64
          %g2 = arith.mulf %gap, %gap : f64
          %gr = arith.divf %g2, %cd2 : f64
          %gh = arith.mulf %half, %gr : f64
          %cov = arith.subf %one, %gh : f64
          %ra = arith.divf %kf, %mf : f64
          %rb = arith.divf %mf, %kf : f64
          %rm = arith.maximumf %ra, %rb : f64
          %dens = arith.subf %two, %rm : f64
          %t0 = arith.mulf %w0, %simp : f64
          %t1 = arith.mulf %w1, %cov : f64
          %t2 = arith.mulf %w2, %dens : f64
          %t01 = arith.addf %t0, %t1 : f64
          %t012 = arith.addf %t01, %t2 : f64
          %score = arith.addf %t012, %w3 : f64
          %better = arith.cmpf ogt, %score, %b2 : f64
          %nb = arith.select %better, %score, %b2 : f64
          %nk = arith.select %better, %k, %k2 : i64
          %ns = arith.select %better, %s, %s2 : f64
          scf.yield %nb, %nk, %ns : f64, i64, f64
        }
        scf.yield %r2#0, %r2#1, %r2#2 : f64, i64, f64
      }
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1, %r#0, %r#1, %r#2 : i64, f64, i64, f64
    }
    llvm.store %res#3, %step : f64, !llvm.ptr
    return %res#2 : i64
  }
}
