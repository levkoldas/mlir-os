// Aggregates evaluated directly on run-length-encoded columns, without
// expanding them (the "operate on compressed data" technique of D. Abadi,
// S. Madden and M. Ferreira, "Integrating Compression and Execution in
// Column-Oriented Database Systems", SIGMOD 2006): a column is n runs, run k
// being value vals[k] repeated counts[k] times (i64 arrays).
//
// API:
//   run_total(counts, n) -> rows                 sum of counts
//   run_sum(vals, counts, n) -> sum of the rows  sum of vals[k] * counts[k]
//   run_range_count(vals, counts, n, lo, hi) -> rows with lo <= value <= hi
//   run_pick(vals, counts, n, row, *out) -> 0 with *out = value of row (0-
//       based), or -1 when row >= run_total
// Arithmetic wraps.  Complexity: O(n) runs each, O(1) space.
//
// run_total, run_sum and run_range_count are work.parallel_reduce (addi)
// over the runs with grain @RUNAGG_GRAIN: wrapping addition is associative
// and commutative, so the result equals the serial sum; an array below
// @RUNAGG_PAR_MIN runs, or a caller that may not block (grain = n), runs
// inline as the serial loop.  Measured (test_algo_par_bench, run_sum, method
// in guest/layout/libpar.mlir; speedup = serial / parallel time by input
// size): 16K 1.00, 32K 0.91, 64K 0.58, 128K 0.82, 256K 0.74, 512K 1.19, 1M
// 1.06, 2M 1.28, 4M 1.02. Crossover, the cutoff: 512 Ki runs
// (@RUNAGG_PAR_MIN).  Span O(n / P + @RUNAGG_GRAIN).  run_pick stops at the
// first run reaching the row and stays a serial scan.
module {
  llvm.func @sched_may_block() -> i1

  // The reduction grain for n runs (header).
  func.func private @grain(%n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %g = layout.constant @RUNAGG_GRAIN
    %min = layout.constant @RUNAGG_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = llvm.call @sched_may_block() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %n1 = arith.maxui %n, %c1 : i64
    %r = arith.select %par, %g, %n1 : i64
    return %r : i64
  }

  func.func private @at(%p: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @run_total(%counts: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = func.call @grain(%n) : (i64) -> i64
    %s = work.parallel_reduce addi %c0 to %n grain %g {
    ^bb0(%k: i64):
      %c = func.call @at(%counts, %k) : (!llvm.ptr, i64) -> i64
      work.reduce_yield %c
    }
    return %s : i64
  }

  func.func @run_sum(%vals: !llvm.ptr, %counts: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = func.call @grain(%n) : (i64) -> i64
    %s = work.parallel_reduce addi %c0 to %n grain %g {
    ^bb0(%k: i64):
      %v = func.call @at(%vals, %k) : (!llvm.ptr, i64) -> i64
      %c = func.call @at(%counts, %k) : (!llvm.ptr, i64) -> i64
      %m = arith.muli %v, %c : i64
      work.reduce_yield %m
    }
    return %s : i64
  }

  func.func @run_range_count(%vals: !llvm.ptr, %counts: !llvm.ptr, %n: i64, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = func.call @grain(%n) : (i64) -> i64
    %s = work.parallel_reduce addi %c0 to %n grain %g {
    ^bb0(%k: i64):
      %v = func.call @at(%vals, %k) : (!llvm.ptr, i64) -> i64
      %c = func.call @at(%counts, %k) : (!llvm.ptr, i64) -> i64
      %ge = arith.cmpi sge, %v, %lo : i64
      %le = arith.cmpi sle, %v, %hi : i64
      %in = arith.andi %ge, %le : i1
      %add = arith.select %in, %c, %c0 : i64
      work.reduce_yield %add
    }
    return %s : i64
  }

  func.func @run_pick(%vals: !llvm.ptr, %counts: !llvm.ptr, %n: i64, %row: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    // (rows before run k, index of the run holding row or -1)
    %r:2 = scf.for %k = %c0 to %n step %c1 iter_args(%before = %c0, %hit = %cm1) -> (i64, i64) : i64 {
      %c = func.call @at(%counts, %k) : (!llvm.ptr, i64) -> i64
      %after = arith.addi %before, %c : i64
      %none = arith.cmpi slt, %hit, %c0 : i64
      %ge = arith.cmpi uge, %row, %before : i64
      %lt = arith.cmpi ult, %row, %after : i64
      %inside0 = arith.andi %ge, %lt : i1
      %inside = arith.andi %inside0, %none : i1
      %h = arith.select %inside, %k, %hit : i64
      scf.yield %after, %h : i64, i64
    }
    %found = arith.cmpi sge, %r#1, %c0 : i64
    scf.if %found {
      %v = func.call @at(%vals, %r#1) : (!llvm.ptr, i64) -> i64
      llvm.store %v, %out : i64, !llvm.ptr
    }
    %res = arith.select %found, %c0, %cm1 : i64
    return %res : i64
  }
}
