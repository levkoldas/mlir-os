// Largest-Triangle-Three-Buckets downsampling of a uniformly sampled
// series (S. Steinarsson, "Downsampling Time Series for Visual
// Representation", MSc thesis, University of Iceland, 2013; the
// downsampler of Grafana, Plotly-Resampler and Prometheus' UI, and the
// second stage of MinMaxLTTB, J. Van Der Donckt et al., IEEE VIS 2023).
//
// The first and last points are kept; the n - 2 points between them are
// cut into m - 2 buckets, bucket i (0-based) holding the indices
// [floor(i (n - 2) / (m - 2)) + 1, floor((i + 1) (n - 2) / (m - 2)) + 1)
// (exact integer division, the thesis' floor(i * every) + 1).  From the
// first bucket on, each bucket keeps the point j that spans the largest
// triangle with the point kept last (a) and the mean c of the next bucket
// (the last point for the last bucket): |(a.x - c.x)(y_j - a.y) -
// (a.x - j)(c.y - a.y)|, the first such j on ties.  x is the sample index.
// Values are read from a ring: sample i at ys[i mod cap] (cap = n for a
// plain array), so a scrolling graph picks straight from its sample ring
// (desktop/graph.mlir keeps buckets aligned to absolute sample indices and
// fixes each bucket's pick once the next bucket is complete).
//
// The bucket loop itself lives in its user, which keeps its buckets on
// absolute sample indices and fixes each pick once the next bucket is
// complete; this module provides the two per-bucket steps.
//
// API:
//   lttb_mean(ys, cap, lo, hi) -> mean of the samples lo..hi-1 (lo < hi;
//       binary64)
//   lttb_pick(ys, cap, lo, hi, ax, ay, cx, cy) -> j: the index in
//       [lo, hi) (lo < hi) spanning the largest triangle with (ax, ay)
//       and (cx, cy)
//
// Complexity: lttb_mean and lttb_pick O(hi - lo), O(1) space.
module {
  func.func private @at(%ys: !llvm.ptr, %cap: i64, %i: i64) -> f64 {
    %s = arith.remui %i, %cap : i64
    %p = llvm.getelementptr %ys[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %f = arith.sitofp %v : i64 to f64
    return %f : f64
  }

  func.func @lttb_mean(%ys: !llvm.ptr, %cap: i64, %lo: i64, %hi: i64) -> f64 {
    %c1 = arith.constant 1 : i64
    %zf = arith.constant 0.0 : f64
    %sum = scf.for %i = %lo to %hi step %c1 iter_args(%a = %zf) -> (f64) : i64 {
      %v = func.call @at(%ys, %cap, %i) : (!llvm.ptr, i64, i64) -> f64
      %a1 = arith.addf %a, %v : f64
      scf.yield %a1 : f64
    }
    %n = arith.subi %hi, %lo : i64
    %nf = arith.sitofp %n : i64 to f64
    %m = arith.divf %sum, %nf : f64
    return %m : f64
  }

  func.func @lttb_pick(%ys: !llvm.ptr, %cap: i64, %lo: i64, %hi: i64, %ax: f64, %ay: f64, %cx: f64, %cy: f64) -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1.0 : f64
    %dx = arith.subf %ax, %cx : f64
    %dy = arith.subf %cy, %ay : f64
    %r:2 = scf.for %j = %lo to %hi step %c1 iter_args(%best = %m1, %bj = %lo) -> (f64, i64) : i64 {
      %y = func.call @at(%ys, %cap, %j) : (!llvm.ptr, i64, i64) -> f64
      %jf = arith.sitofp %j : i64 to f64
      %ey = arith.subf %y, %ay : f64
      %ex = arith.subf %ax, %jf : f64
      %p0 = arith.mulf %dx, %ey : f64
      %p1 = arith.mulf %ex, %dy : f64
      %d = arith.subf %p0, %p1 : f64
      %area = math.absf %d : f64
      %more = arith.cmpf ogt, %area, %best : f64
      %nb = arith.select %more, %area, %best : f64
      %nj = arith.select %more, %j, %bj : i64
      scf.yield %nb, %nj : f64, i64
    }
    return %r#1 : i64
  }
}
