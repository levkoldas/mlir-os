// Windowed min filter (lib/algo/slidmax.mlir).
//   test_slidmax_steps   a hand-traced sequence (window 100): second and
//       third choices taken at a quarter window, promotion when the best
//       ages out, restart when every sample is stale, a new minimum.
//       Codes 1..7.
//   test_slidmax_random  2000 samples at random gaps 1..20 with random
//       values, window 100: every result is a sample of the window
//       (time >= t - 100), no larger than the new sample and no smaller
//       than the exact window minimum (brute force).  Codes 11..13.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wmin_reset(!llvm.ptr, i64, i64)
  llvm.func @wmin_update(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @wmin_get(!llvm.ptr) -> i64

  func.func @test_slidmax_steps() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %win = arith.constant 100 : i64
    %sz = layout.size @winmin
    %f = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %t0 = arith.constant 0 : i64
    %v50 = arith.constant 50 : i64
    llvm.call @wmin_reset(%f, %t0, %v50) : (!llvm.ptr, i64, i64) -> ()
    %g1 = llvm.call @wmin_get(%f) : (!llvm.ptr) -> i64
    %e1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %g1, %v50, %e1) : (i64, i64, i64, i64) -> i64
    %t10 = arith.constant 10 : i64
    %v60 = arith.constant 60 : i64
    %g2 = llvm.call @wmin_update(%f, %win, %t10, %v60) : (!llvm.ptr, i64, i64, i64) -> i64
    %e2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %g2, %v50, %e2) : (i64, i64, i64, i64) -> i64
    // 30 > win/4 with no second choice: (30, 70) becomes second and third.
    %t30 = arith.constant 30 : i64
    %v70 = arith.constant 70 : i64
    %g3 = llvm.call @wmin_update(%f, %win, %t30, %v70) : (!llvm.ptr, i64, i64, i64) -> i64
    %e3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %g3, %v50, %e3) : (i64, i64, i64, i64) -> i64
    // 55 <= second (70): (40, 55) replaces second and third.
    %t40 = arith.constant 40 : i64
    %v55 = arith.constant 55 : i64
    %g4 = llvm.call @wmin_update(%f, %win, %t40, %v55) : (!llvm.ptr, i64, i64, i64) -> i64
    %e4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %g4, %v50, %e4) : (i64, i64, i64, i64) -> i64
    // At 105 the best (0, 50) left the window: (40, 55) takes over.
    %t105 = arith.constant 105 : i64
    %v80 = arith.constant 80 : i64
    %g5 = llvm.call @wmin_update(%f, %win, %t105, %v80) : (!llvm.ptr, i64, i64, i64) -> i64
    %e5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %g5, %v55, %e5) : (i64, i64, i64, i64) -> i64
    // Every stored sample is stale at 300: restart with (300, 90).
    %t300 = arith.constant 300 : i64
    %v90 = arith.constant 90 : i64
    %g6 = llvm.call @wmin_update(%f, %win, %t300, %v90) : (!llvm.ptr, i64, i64, i64) -> i64
    %e6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %g6, %v90, %e6) : (i64, i64, i64, i64) -> i64
    // A new minimum wins at once.
    %t301 = arith.constant 301 : i64
    %v40 = arith.constant 40 : i64
    %u7 = llvm.call @wmin_update(%f, %win, %t301, %v40) : (!llvm.ptr, i64, i64, i64) -> i64
    %g7 = llvm.call @wmin_get(%f) : (!llvm.ptr) -> i64
    %e7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %g7, %v40, %e7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  func.func @test_slidmax_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c19 = arith.constant 19 : i64
    %c33 = arith.constant 33 : i64
    %c1000 = arith.constant 1000 : i64
    %n = arith.constant 2000 : i64
    %win = arith.constant 100 : i64
    %max = arith.constant 9223372036854775807 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %e11 = arith.constant 11 : i64
    %e12 = arith.constant 12 : i64
    %e13 = arith.constant 13 : i64
    %sz = layout.size @winmin
    %f = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %bytes = arith.shli %n, %c3 : i64
    %ts = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %vs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0, %x = %c1, %t = %c0) -> (i64, i64, i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c33 : i64
      %v = arith.remui %h, %c1000 : i64
      %g0 = arith.andi %h, %c19 : i64
      %g = arith.addi %g0, %c1 : i64
      %tn = arith.addi %t, %g : i64
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %tn, %tp : i64, !llvm.ptr
      %vp = llvm.getelementptr %vs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %vp : i64, !llvm.ptr
      %first = arith.cmpi eq, %i, %c0 : i64
      %m = scf.if %first -> (i64) {
        llvm.call @wmin_reset(%f, %tn, %v) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %v : i64
      } else {
        %u = llvm.call @wmin_update(%f, %win, %tn, %v) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %u : i64
      }
      // Brute force over the samples j <= i with t_j >= tn - win.
      %lo = arith.subi %tn, %win : i64
      %i1 = arith.addi %i, %c1 : i64
      %b:2 = scf.for %j = %c0 to %i1 step %c1 iter_args(%mn = %max, %seen = %c0) -> (i64, i64) : i64 {
        %tjp = llvm.getelementptr %ts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tj = llvm.load %tjp : !llvm.ptr -> i64
        %vjp = llvm.getelementptr %vs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %vj = llvm.load %vjp : !llvm.ptr -> i64
        %inw = arith.cmpi sge, %tj, %lo : i64
        %lt = arith.cmpi slt, %vj, %mn : i64
        %take = arith.andi %inw, %lt : i1
        %mn1 = arith.select %take, %vj, %mn : i64
        %same = arith.cmpi eq, %vj, %m : i64
        %hit = arith.andi %inw, %same : i1
        %hi = arith.extui %hit : i1 to i64
        %seen1 = arith.ori %seen, %hi : i64
        scf.yield %mn1, %seen1 : i64, i64
      }
      %insample = arith.cmpi ne, %b#1, %c0 : i64
      %a1 = func.call @t_expect(%acc, %insample, %e11) : (i64, i1, i64) -> i64
      %le = arith.cmpi sle, %m, %v : i64
      %a2 = func.call @t_expect(%a1, %le, %e12) : (i64, i1, i64) -> i64
      %ge = arith.cmpi sge, %m, %b#0 : i64
      %a3 = func.call @t_expect(%a2, %ge, %e13) : (i64, i1, i64) -> i64
      scf.yield %a3, %x2, %tn : i64, i64, i64
    }
    llvm.call @free(%vs) : (!llvm.ptr) -> ()
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return %r#0 : i64
  }
}
