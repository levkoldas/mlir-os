// Accurate floating-point summation over a caller array of f64.
//
//   kahan_sum_f64(p, n)     compensated summation, Neumaier's variant of
//                           Kahan's algorithm (W. Kahan, CACM 8(1), 1965;
//                           A. Neumaier, ZAMM 54, 1974): the correction also
//                           holds when an addend is larger than the running
//                           sum.  Error bound O(eps * sum |x_i|) + eps|s|,
//                           independent of n.
// n = 0 gives +0.0.  Only reads the array; no global state.
//
// Parallel form, from @FSUM_PAR_MIN elements (smaller arrays, and callers
// that may not block or find no parallel width (sched_parallel_ok), run the serial loop, which is also every block's):
// blocks of @FSUM_BLOCK elements each give a Neumaier pair (s, c) in
// parallel; the pairs are combined in block order by compensated addition
// of the s and summation of the c (the cascaded form of T. Ogita, S. M.
// Rump, S. Oishi, "Accurate Sum and Dot Product", SIAM J. Sci. Comput.
// 26(6), 2005, Sum2), which keeps the O(eps sum |x_i|) bound; the block
// size is fixed, so the result does not depend on the CPU count.
// Measured (test_algo_par_bench, kahan_sum_f64, RR-pinned vCPUs, method in
// guest/layout/libpar.mlir; speedup = serial / parallel time by input size,
// median of 3 boots): 8K 0.98, 16K 1.15, 32K 1.53, 64K 2.15, 128K 2.48,
// 256K 2.71, 512K 3.62, 1M 3.79, 2M 3.81, 4M 3.82.  Crossover, the
// cutoff: 16 Ki elements (@FSUM_PAR_MIN).
// Time O(n), span O(n / P + n / @FSUM_BLOCK); space O(1) serial,
// O(n / @FSUM_BLOCK) partial sums parallel.
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  // True when n elements take the parallel form.
  func.func private @fsum_par(%n: i64) -> i1 {
    %min = layout.constant @FSUM_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = func.call @sched_parallel_ok() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %par : i1
  }

  // One Neumaier step: (s, c) + x.
  func.func private @neu(%s: f64, %c: f64, %x: f64) -> (f64, f64) {
    %zero = arith.constant 0.0 : f64
    %t = arith.addf %s, %x : f64
    %ns = arith.negf %s : f64
    %nx = arith.negf %x : f64
    %sneg = arith.cmpf olt, %s, %zero : f64
    %xneg = arith.cmpf olt, %x, %zero : f64
    %as = arith.select %sneg, %ns, %s : f64
    %ax = arith.select %xneg, %nx, %x : f64
    %big = arith.cmpf oge, %as, %ax : f64
    // Low-order bits lost from whichever operand is smaller.
    %d1 = arith.subf %s, %t : f64
    %e1 = arith.addf %d1, %x : f64
    %d2 = arith.subf %x, %t : f64
    %e2 = arith.addf %d2, %s : f64
    %e = arith.select %big, %e1, %e2 : f64
    %c1 = arith.addf %c, %e : f64
    return %t, %c1 : f64, f64
  }

  // Neumaier pair (s, c) of [p, p + n).
  func.func private @kahan_run(%p: !llvm.ptr, %n: i64) -> (f64, f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero, %c = %zero) -> (f64, f64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %x = llvm.load %q : !llvm.ptr -> f64
      %r:2 = func.call @neu(%s, %c, %x) : (f64, f64, f64) -> (f64, f64)
      scf.yield %r#0, %r#1 : f64, f64
    }
    return %res#0, %res#1 : f64, f64
  }

  // Blocked compensated sum (header); ok false without memory.
  func.func private @kahan_par(%p: !llvm.ptr, %n: i64) -> (f64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %blk = layout.constant @FSUM_BLOCK
    %nb0 = arith.addi %n, %blk : i64
    %nb1 = arith.subi %nb0, %c1 : i64
    %nb = arith.divui %nb1, %blk : i64
    %bytes = arith.muli %nb, %c16 : i64
    %v = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %ok -> (f64) {
      work.parallel_for %c0 to %nb grain %c1 {
      ^bb0(%b: i64):
        %lo = arith.muli %b, %blk : i64
        %hi0 = arith.addi %lo, %blk : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %q = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %sc:2 = func.call @kahan_run(%q, %len) : (!llvm.ptr, i64) -> (f64, f64)
        %b2 = arith.shli %b, %c1 : i64
        %b3 = arith.addi %b2, %c1 : i64
        %ps = llvm.getelementptr %v[%b2] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %pc = llvm.getelementptr %v[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %sc#0, %ps : f64, !llvm.ptr
        llvm.store %sc#1, %pc : f64, !llvm.ptr
        work.parallel_yield
      }
      %t:2 = scf.for %b = %c0 to %nb step %c1 iter_args(%s = %zero, %c = %zero) -> (f64, f64) : i64 {
        %b2 = arith.shli %b, %c1 : i64
        %b3 = arith.addi %b2, %c1 : i64
        %ps = llvm.getelementptr %v[%b2] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %pc = llvm.getelementptr %v[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %sb = llvm.load %ps : !llvm.ptr -> f64
        %cb = llvm.load %pc : !llvm.ptr -> f64
        %x:2 = func.call @neu(%s, %c, %sb) : (f64, f64, f64) -> (f64, f64)
        %c2 = arith.addf %x#1, %cb : f64
        scf.yield %x#0, %c2 : f64, f64
      }
      llvm.call @free(%v) : (!llvm.ptr) -> ()
      %sum = arith.addf %t#0, %t#1 : f64
      scf.yield %sum : f64
    } else {
      scf.yield %zero : f64
    }
    return %r, %ok : f64, i1
  }

  func.func @kahan_sum_f64(%p: !llvm.ptr, %n: i64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %par = func.call @fsum_par(%n) : (i64) -> i1
    %pr:2 = scf.if %par -> (f64, i1) {
      %x:2 = func.call @kahan_par(%p, %n) : (!llvm.ptr, i64) -> (f64, i1)
      scf.yield %x#0, %x#1 : f64, i1
    } else {
      %f = arith.constant false
      scf.yield %zero, %f : f64, i1
    }
    %r = scf.if %pr#1 -> (f64) {
      scf.yield %pr#0 : f64
    } else {
      %x:2 = func.call @kahan_run(%p, %n) : (!llvm.ptr, i64) -> (f64, f64)
      %s = arith.addf %x#0, %x#1 : f64
      scf.yield %s : f64
    }
    return %r : f64
  }
}
