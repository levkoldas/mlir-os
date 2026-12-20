// In-place prefix sums over a caller array of i64 (wrapping two's-
// complement addition).
//
//   scan_inclusive_i64(p, n)  p[i] = x[0] + ... + x[i]
//   scan_exclusive_i64(p, n)  p[i] = x[0] + ... + x[i-1]  (p[0] = 0)
// Both return the total x[0] + ... + x[n-1] (for the exclusive scan this
// is the value that would follow the last element, e.g. the size of a
// bucket array built from counts).
//
// Arrays of at least @SCAN_PAR_MIN elements are scanned in three phases
// over blocks of @SCAN_BLOCK elements (G. E. Blelloch, "Prefix sums and
// their applications", CMU-CS-90-190, 1990, the blocked form of section
// 1.2): (1) work.parallel_for sums every block; (2) an exclusive scan of
// the ceil(n / @SCAN_BLOCK) block sums in this task; (3) work.parallel_for
// rescans every block in place from its block's offset.  Addition wraps,
// so it is associative and the result equals the serial left-to-right
// scan bit for bit.  Smaller arrays, and callers that may not block or find no parallel width (sched_parallel_ok), run
// the serial loop, which is also each block's kernel.  Measured
// (test_algo_par_bench, RR-pinned vCPUs, method in guest/layout/libpar.mlir;
// speedup = serial / parallel time by input size, median of 3 boots): 16K
// 0.72, 32K 0.53, 64K 0.71, 128K 1.13, 256K 1.16, 512K 1.05, 1M 1.26, 2M
// 1.34, 4M 1.23 (two passes over memory against one: at most about 1.3x).
// Crossover, the cutoff: 128 Ki elements (@SCAN_PAR_MIN).
// Work O(n) (two reads and one write per element on the parallel path),
// span O(n / P + n / @SCAN_BLOCK); space O(n / @SCAN_BLOCK) block sums on
// the parallel path, O(1) otherwise; no global state.
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  // Serial scan of [p, p + n) from `base`: inclusive or exclusive; returns
  // base + the block's sum.
  func.func private @scan_run(%p: !llvm.ptr, %n: i64, %base: i64, %incl: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %total = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %base) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %q : !llvm.ptr -> i64
      %s = arith.addi %acc, %x : i64
      %w = arith.select %incl, %s, %acc : i64
      llvm.store %w, %q : i64, !llvm.ptr
      scf.yield %s : i64
    }
    return %total : i64
  }

  func.func private @block_sum(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %q : !llvm.ptr -> i64
      %a = arith.addi %acc, %x : i64
      scf.yield %a : i64
    }
    return %s : i64
  }

  // The three-phase scan (header); ok false when the block sums could not
  // be allocated (array untouched).
  func.func private @scan_par(%p: !llvm.ptr, %n: i64, %incl: i1) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %blk = layout.constant @SCAN_BLOCK
    %nb0 = arith.addi %n, %blk : i64
    %nb1 = arith.subi %nb0, %c1 : i64
    %nb = arith.divui %nb1, %blk : i64
    %bytes = arith.muli %nb, %c8 : i64
    %sums = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %sums, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      work.parallel_for %c0 to %nb grain %c1 {
      ^bb0(%b: i64):
        %lo = arith.muli %b, %blk : i64
        %hi0 = arith.addi %lo, %blk : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %q = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = func.call @block_sum(%q, %len) : (!llvm.ptr, i64) -> i64
        %sp = llvm.getelementptr %sums[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %s, %sp : i64, !llvm.ptr
        work.parallel_yield
      }
      %false = arith.constant false
      %tot = func.call @scan_run(%sums, %nb, %c0, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      work.parallel_for %c0 to %nb grain %c1 {
      ^bb0(%b: i64):
        %lo = arith.muli %b, %blk : i64
        %hi0 = arith.addi %lo, %blk : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %q = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sp = llvm.getelementptr %sums[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %base = llvm.load %sp : !llvm.ptr -> i64
        %e = func.call @scan_run(%q, %len, %base, %incl) : (!llvm.ptr, i64, i64, i1) -> i64
        work.parallel_yield
      }
      llvm.call @free(%sums) : (!llvm.ptr) -> ()
      scf.yield %tot : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r, %ok : i64, i1
  }

  func.func private @scan(%p: !llvm.ptr, %n: i64, %incl: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %min = layout.constant @SCAN_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = func.call @sched_parallel_ok() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %pr:2 = scf.if %par -> (i64, i1) {
      %x:2 = func.call @scan_par(%p, %n, %incl) : (!llvm.ptr, i64, i1) -> (i64, i1)
      scf.yield %x#0, %x#1 : i64, i1
    } else {
      %f = arith.constant false
      scf.yield %c0, %f : i64, i1
    }
    %r = scf.if %pr#1 -> (i64) {
      scf.yield %pr#0 : i64
    } else {
      %x = func.call @scan_run(%p, %n, %c0, %incl) : (!llvm.ptr, i64, i64, i1) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @scan_inclusive_i64(%p: !llvm.ptr, %n: i64) -> i64 {
    %t = arith.constant true
    %r = func.call @scan(%p, %n, %t) : (!llvm.ptr, i64, i1) -> i64
    return %r : i64
  }

  func.func @scan_exclusive_i64(%p: !llvm.ptr, %n: i64) -> i64 {
    %f = arith.constant false
    %r = func.call @scan(%p, %n, %f) : (!llvm.ptr, i64, i1) -> i64
    return %r : i64
  }
}
