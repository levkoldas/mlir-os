// Plot algorithms (lib/plot): extended Wilkinson labelings from zero
// against a reference implementation of the same search (Talbot, Lin and
// Hanrahan's scoring, weights 0.25 / 0.2 / 0.5 / 0.05, Q = [1, 5, 2,
// 2.5, 4, 3], computed in Python), including the classic 0..100 by 25 and
// 0..1 by 0.25, a skip (0.4 = 2 x 2 / 10) and whole steps for counts, and
// argument errors (test_ticks_extended); LTTB indices of a 40-sample
// pseudo-random series against Steinarsson's reference algorithm at two
// thresholds, picked bucket by bucket with lttb_mean / lttb_pick as
// desktop/graph.mlir does (test_lttb).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @ticks_extended(f64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @lttb_mean(!llvm.ptr, i64, i64, i64) -> f64
  llvm.func @lttb_pick(!llvm.ptr, i64, i64, i64, f64, f64, f64, f64) -> i64

  // Cases {dmax, m, kmax, integral, k, step}.
  llvm.mlir.global internal constant @pt_cases(dense<[
      100.0, 5.0, 8.0, 0.0, 5.0, 25.0,
      1.0, 5.0, 8.0, 0.0, 5.0, 0.25,
      1.05, 3.0, 8.0, 0.0, 4.0, 0.4,
      73.0, 4.0, 8.0, 0.0, 4.0, 25.0,
      0.37, 3.0, 6.0, 0.0, 3.0, 0.2,
      7.0, 3.0, 6.0, 1.0, 3.0, 4.0,
      1000.0, 3.0, 6.0, 0.0, 3.0, 500.0,
      123456.0, 4.0, 8.0, 0.0, 6.0, 25000.0,
      3.0, 5.0, 8.0, 1.0, 4.0, 1.0,
      1.0, 3.0, 6.0, 1.0, 2.0, 1.0]> : tensor<60xf64>) : !llvm.array<60 x f64>

  llvm.mlir.global internal constant @pt_ys(dense<[331, 970, 154, 404, 666, 49, 74, 840, 548, 96, 374, 596, 59, 931, 519, 219, 38, 88, 444, 428, 71, 246, 92, 564, 434, 60, 846, 579, 126, 970, 228, 645, 642, 596, 970, 63, 590, 599, 406, 50]> : tensor<40xi64>) : !llvm.array<40 x i64>
  llvm.mlir.global internal constant @pt_m10(dense<[0, 1, 5, 13, 16, 23, 25, 29, 34, 39]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @pt_m7(dense<[0, 1, 9, 22, 29, 34, 39]> : tensor<7xi64>) : !llvm.array<7 x i64>

  func.func private @ldf(%p: !llvm.ptr, %i: i64) -> f64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %q : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_ticks_extended() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %einval = arith.constant -22 : i64
    %tol = arith.constant 1.0e-9 : f64
    %cases = llvm.mlir.addressof @pt_cases : !llvm.ptr
    %step = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
    %e = scf.for %i = %c0 to %c10 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c6 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %b3 = arith.addi %b, %c3 : i64
      %b4 = arith.addi %b, %c4 : i64
      %b5 = arith.addi %b, %c5 : i64
      %dmax = func.call @ldf(%cases, %b) : (!llvm.ptr, i64) -> f64
      %mf = func.call @ldf(%cases, %b1) : (!llvm.ptr, i64) -> f64
      %kf = func.call @ldf(%cases, %b2) : (!llvm.ptr, i64) -> f64
      %intf = func.call @ldf(%cases, %b3) : (!llvm.ptr, i64) -> f64
      %wkf = func.call @ldf(%cases, %b4) : (!llvm.ptr, i64) -> f64
      %ws = func.call @ldf(%cases, %b5) : (!llvm.ptr, i64) -> f64
      %m = arith.fptosi %mf : f64 to i64
      %kmax = arith.fptosi %kf : f64 to i64
      %int = arith.fptosi %intf : f64 to i64
      %wk = arith.fptosi %wkf : f64 to i64
      %k = llvm.call @ticks_extended(%dmax, %m, %kmax, %int, %step) : (f64, i64, i64, i64, !llvm.ptr) -> i64
      %s = llvm.load %step : !llvm.ptr -> f64
      %d = arith.subf %s, %ws : f64
      %ad = math.absf %d : f64
      %rel = arith.mulf %ws, %tol : f64
      %close = arith.cmpf ole, %ad, %rel : f64
      %code = arith.addi %c100, %i : i64
      %a1 = func.call @t_expect_eq(%acc, %k, %wk, %code) : (i64, i64, i64, i64) -> i64
      %a2 = func.call @t_expect(%a1, %close, %code) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %r0 = llvm.call @ticks_extended(%zero, %c3, %c6, %c0, %step) : (f64, i64, i64, i64, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%e, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @ticks_extended(%one, %c1, %c6, %c0, %step) : (f64, i64, i64, i64, !llvm.ptr) -> i64
    %e2 = func.call @t_expect_eq(%e1, %r1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @ticks_extended(%one, %c6, %c5, %c0, %step) : (f64, i64, i64, i64, !llvm.ptr) -> i64
    %e3 = func.call @t_expect_eq(%e2, %r2, %einval, %c3) : (i64, i64, i64, i64) -> i64
    return %e3 : i64
  }

  // Bucket edge i of n samples into m - 2 buckets: floor(i (n - 2) /
  // (m - 2)) + 1.
  func.func private @edge(%i: i64, %n: i64, %m: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n2 = arith.subi %n, %c2 : i64
    %m2 = arith.subi %m, %c2 : i64
    %p = arith.muli %i, %n2 : i64
    %q = arith.divui %p, %m2 : i64
    %e = arith.addi %q, %c1 : i64
    return %e : i64
  }

  // Steinarsson's loop over lttb_mean / lttb_pick: the m kept indices of
  // ys[0, n) (3 <= m < n) into out.
  func.func private @down(%ys: !llvm.ptr, %n: i64, %m: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %half = arith.constant 0.5 : f64
    llvm.store %c0, %out : i64, !llvm.ptr
    %nb = arith.subi %m, %c2 : i64
    %last = arith.subi %n, %c1 : i64
    %af = scf.for %i = %c0 to %nb step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %lo = func.call @edge(%i, %n, %m) : (i64, i64, i64) -> i64
      %hi = func.call @edge(%i1, %n, %m) : (i64, i64, i64) -> i64
      %nhi0 = func.call @edge(%i2, %n, %m) : (i64, i64, i64) -> i64
      %nhi = arith.minsi %nhi0, %n : i64
      %cy = llvm.call @lttb_mean(%ys, %n, %hi, %nhi) : (!llvm.ptr, i64, i64, i64) -> f64
      %xs = arith.addi %hi, %nhi : i64
      %xs1 = arith.subi %xs, %c1 : i64
      %xsf = arith.sitofp %xs1 : i64 to f64
      %cx = arith.mulf %xsf, %half : f64
      %ax = arith.sitofp %a : i64 to f64
      %ayi = func.call @ld(%ys, %a) : (!llvm.ptr, i64) -> i64
      %ay = arith.sitofp %ayi : i64 to f64
      %j = llvm.call @lttb_pick(%ys, %n, %lo, %hi, %ax, %ay, %cx, %cy) : (!llvm.ptr, i64, i64, i64, f64, f64, f64, f64) -> i64
      %p = llvm.getelementptr %out[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %j, %p : i64, !llvm.ptr
      scf.yield %j : i64
    }
    %m1 = arith.subi %m, %c1 : i64
    %pl = llvm.getelementptr %out[%m1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %last, %pl : i64, !llvm.ptr
    return
  }

  func.func @test_lttb() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %ys = llvm.mlir.addressof @pt_ys : !llvm.ptr
    %w10 = llvm.mlir.addressof @pt_m10 : !llvm.ptr
    %w7 = llvm.mlir.addressof @pt_m7 : !llvm.ptr
    %out = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    func.call @down(%ys, %c40, %c10, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %e1 = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %g = func.call @ld(%out, %i) : (!llvm.ptr, i64) -> i64
      %w = func.call @ld(%w10, %i) : (!llvm.ptr, i64) -> i64
      %code = arith.addi %c100, %i : i64
      %a1 = func.call @t_expect_eq(%a, %g, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a1 : i64
    }
    func.call @down(%ys, %c40, %c7, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %e3 = scf.for %i = %c0 to %c7 step %c1 iter_args(%a = %e1) -> (i64) : i64 {
      %g = func.call @ld(%out, %i) : (!llvm.ptr, i64) -> i64
      %w = func.call @ld(%w7, %i) : (!llvm.ptr, i64) -> i64
      %code = arith.addi %c200, %i : i64
      %a1 = func.call @t_expect_eq(%a, %g, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a1 : i64
    }
    return %e3 : i64
  }
}
