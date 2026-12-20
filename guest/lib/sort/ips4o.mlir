// In-place parallel super scalar samplesort (IPS4o) of unsigned 64-bit
// keys, ascending: the target of `algo.sort` (M. Axtmann, S. Witt,
// D. Ferizovic, P. Sanders, "In-Place Parallel Super Scalar Samplesort
// (IPSSSSo)", ESA 2017; "Engineering In-place (Shared-memory) Sorting
// Algorithms", ACM TOPC 9(1), 2022).
//
//   sort_u64_par(ptr a, i64 n)
//   sort_u64_par_width(ptr a, i64 n, i64 w)   the same with the top level's
//                                             parallel width w given (0:
//                                             sched_parallel_width())
//
// A (sub)problem of n keys is split over T = min(w, n / @IPS_STRIPE_MIN)
// batch tasks, w = sched_parallel_width() read at that level
// (sched/width.mlir: the calling CPU plus the CPUs idle or searching for
// work, 1 while the host steals at least 20 % of the vCPUs' time), so the
// cutoff adapts to the CPUs actually free at call time: fewer than two
// (no free CPU, an oversubscribed host), or recursion depth
// @IPS_MAX_DEPTH reached, and sort_u64 sorts it.  Per level:
//   1 sampling: alpha k keys (alpha = max(1, floor(0.2 log2 n)), k =
//     @IPS_K) are swapped to the front at random positions and sorted;
//     every alpha-th is a splitter.  Duplicate splitters are dropped and
//     turn on equality buckets: bucket 2i holds (s_i-1, s_i), bucket 2i+1
//     the keys equal to s_i, which need no further sorting (many equal
//     keys cost O(n) per level).  The k-1 splitters, padded with the
//     largest, form an implicit (Eytzinger) search tree;
//   2 local classification: each task walks its block-aligned stripe and
//     descends the tree branch-free (i = 2i + (x > tree[i]), log2 k steps,
//     four keys interleaved for instruction-level parallelism) into one
//     buffer block of b = @IPS_BLOCK keys per bucket; a full buffer is
//     written back over the stripe's already-read prefix, so the stripe
//     becomes full blocks followed by empty space;
//   3 the bucket sizes give the bucket boundaries d_i; full blocks behind
//     the first F block slots (F = all full blocks) are moved into the
//     empty slots before them, every task moving an equal share of the
//     pairs;
//   4 block permutation: each bucket's block-aligned region [ceil(d_i),
//     ceil(d_i+1)) gets a write pointer w and a read pointer r packed into
//     one word (w << 32 | r) updated by cmpxchg / fetch-add, plus a
//     reader count.  Each task starts at its own bucket, takes an unread
//     block (r > w: r -= 1), classifies its first key and claims the
//     destination's next slot (w += 1); a slot still holding an unread
//     block is swapped with the block in hand, an empty one is written
//     after the bucket's readers are done with it.  The one slot crossing
//     the array's end goes to an overflow block;
//   5 cleanup: the parts of each bucket outside full blocks (its head
//     before ceil(d_i), its tail after the last written block) are filled
//     from the tasks' partial buffers and from the bucket's last block
//     where it overhangs into the next bucket (those overhangs are saved
//     first, so the tasks clean disjoint bucket ranges in parallel);
//   6 recursion: buckets of at least 2 @IPS_STRIPE_MIN keys become
//     parallel subproblems of their own, smaller ones are grouped into
//     tasks of about @IPS_STRIPE_MIN keys sorted by sort_u64; equality
//     buckets are skipped.
// Below the threshold of 2 @IPS_STRIPE_MIN = 128 Ki keys (the smallest
// size test_sort_par_bench measures: with 4 vCPUs pinned to host E-cores
// 16-19 running SCHED_RR, i.e. without steal, IPS4o split 4 ways took
// 1.18x-1.31x of sort_u64's speed at 128 Ki random keys, 2.21x-2.59x at
// 256 Ki, 2.25x-2.37x at 512 Ki, 2.02x-2.09x at 1 Mi, 2.02x-2.30x at 2 Mi
// and 2.01x-3.39x at 4 Mi in 3 runs; sort_u64 being the O(n) radix
// sort there), with one CPU, or when the level's buffers
// (about T * 2k * b words plus 2k * b for the saved overhangs) cannot be
// allocated, sort_u64 sorts in place instead; so it does where the
// caller may not block on the tasks (sched_may_block: no current task,
// interrupts disabled or preemption disabled, e.g. boot-time and
// interrupt-time sorts), and a continuation's algo.sort calls sort_u64
// directly (ring0-lower-library).
// Work O(n log n) (O(n log_k n) classification, O(n) per level for the
// permutation); span O(n / T + k b T) per level.  Space: the buffers above
// per active level, O(1) beyond them on the array.  Not stable.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sort_u64(!llvm.ptr, i64)
  func.func private @sched_may_block() -> i1
  func.func private @sched_parallel_width() -> i64

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  // Copies m keys.
  func.func private @copy(%dst: !llvm.ptr, %src: !llvm.ptr, %m: i64) {
    %c8 = arith.constant 8 : i64
    %b = arith.muli %m, %c8 : i64
    %r = llvm.call @memcpy(%dst, %src, %b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }
  // x rounded up to a multiple of the block size.
  func.func private @ceil_blk(%x: i64) -> i64 {
    %blk = layout.constant @IPS_BLOCK
    %c1 = arith.constant 1 : i64
    %m = arith.subi %blk, %c1 : i64
    %y = arith.addi %x, %m : i64
    %c0 = arith.constant 0 : i64
    %mask = arith.subi %c0, %blk : i64
    %r = arith.andi %y, %mask : i64
    return %r : i64
  }

  //===-- classification ------------------------------------------------===//

  // Bucket of x: the tree descent gives j = #splitters < x; with equality
  // buckets (eqs = 1) 2j + (x == split[j]) (split[k-1] = split[k-2] < x
  // whenever j = k-1, so the last bucket never takes the equality bit).
  func.func private @classify(%tree: !llvm.ptr, %split: !llvm.ptr, %eqs: i64, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = layout.constant @IPS_K
    %lk = layout.constant @IPS_LOG_K
    %j = scf.for %l = %c0 to %lk step %c1 iter_args(%i = %c1) -> (i64) : i64 {
      %t = func.call @ld(%tree, %i) : (!llvm.ptr, i64) -> i64
      %gt = arith.cmpi ugt, %x, %t : i64
      %g = arith.extui %gt : i1 to i64
      %i2 = arith.shli %i, %c1 : i64
      %i3 = arith.addi %i2, %g : i64
      scf.yield %i3 : i64
    }
    %b = arith.subi %j, %k : i64
    %s = func.call @ld(%split, %b) : (!llvm.ptr, i64) -> i64
    %e = arith.cmpi eq, %x, %s : i64
    %ei = arith.extui %e : i1 to i64
    %ee = arith.andi %ei, %eqs : i64
    %bs = arith.shli %b, %eqs : i64
    %r = arith.addi %bs, %ee : i64
    return %r : i64
  }

  // classify of four keys with the four descents interleaved.
  func.func private @classify4(%tree: !llvm.ptr, %split: !llvm.ptr, %eqs: i64, %x0: i64, %x1: i64, %x2: i64, %x3: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = layout.constant @IPS_K
    %lk = layout.constant @IPS_LOG_K
    %j:4 = scf.for %l = %c0 to %lk step %c1 iter_args(%i0 = %c1, %i1 = %c1, %i2 = %c1, %i3 = %c1) -> (i64, i64, i64, i64) : i64 {
      %t0 = func.call @ld(%tree, %i0) : (!llvm.ptr, i64) -> i64
      %t1 = func.call @ld(%tree, %i1) : (!llvm.ptr, i64) -> i64
      %t2 = func.call @ld(%tree, %i2) : (!llvm.ptr, i64) -> i64
      %t3 = func.call @ld(%tree, %i3) : (!llvm.ptr, i64) -> i64
      %g0 = arith.cmpi ugt, %x0, %t0 : i64
      %g1 = arith.cmpi ugt, %x1, %t1 : i64
      %g2 = arith.cmpi ugt, %x2, %t2 : i64
      %g3 = arith.cmpi ugt, %x3, %t3 : i64
      %e0 = arith.extui %g0 : i1 to i64
      %e1 = arith.extui %g1 : i1 to i64
      %e2 = arith.extui %g2 : i1 to i64
      %e3 = arith.extui %g3 : i1 to i64
      %s0 = arith.shli %i0, %c1 : i64
      %s1 = arith.shli %i1, %c1 : i64
      %s2 = arith.shli %i2, %c1 : i64
      %s3 = arith.shli %i3, %c1 : i64
      %n0 = arith.addi %s0, %e0 : i64
      %n1 = arith.addi %s1, %e1 : i64
      %n2 = arith.addi %s2, %e2 : i64
      %n3 = arith.addi %s3, %e3 : i64
      scf.yield %n0, %n1, %n2, %n3 : i64, i64, i64, i64
    }
    %b0 = func.call @leaf(%split, %eqs, %k, %j#0, %x0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %b1 = func.call @leaf(%split, %eqs, %k, %j#1, %x1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %b2 = func.call @leaf(%split, %eqs, %k, %j#2, %x2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %b3 = func.call @leaf(%split, %eqs, %k, %j#3, %x3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %b0, %b1, %b2, %b3 : i64, i64, i64, i64
  }
  // Bucket of x from its leaf j (k <= j < 2k), as in classify.
  func.func private @leaf(%split: !llvm.ptr, %eqs: i64, %k: i64, %j: i64, %x: i64) -> i64 {
    %b = arith.subi %j, %k : i64
    %s = func.call @ld(%split, %b) : (!llvm.ptr, i64) -> i64
    %e = arith.cmpi eq, %x, %s : i64
    %ei = arith.extui %e : i1 to i64
    %ee = arith.andi %ei, %eqs : i64
    %bs = arith.shli %b, %eqs : i64
    %r = arith.addi %bs, %ee : i64
    return %r : i64
  }

  // Appends x to bucket b's buffer; a full buffer is written to a[w].
  // Returns the new write position.
  func.func private @push(%a: !llvm.ptr, %buf: !llvm.ptr, %cnt: !llvm.ptr, %full: !llvm.ptr, %w: i64, %b: i64, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %blk = layout.constant @IPS_BLOCK
    %c = func.call @ld(%cnt, %b) : (!llvm.ptr, i64) -> i64
    %base = arith.muli %b, %blk : i64
    %slot = arith.addi %base, %c : i64
    func.call @st(%buf, %slot, %x) : (!llvm.ptr, i64, i64) -> ()
    %c2 = arith.addi %c, %c1 : i64
    %isfull = arith.cmpi eq, %c2, %blk : i64
    %w2 = scf.if %isfull -> (i64) {
      %dst = llvm.getelementptr %a[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %src = llvm.getelementptr %buf[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @copy(%dst, %src, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @st(%cnt, %b, %c0) : (!llvm.ptr, i64, i64) -> ()
      %f = func.call @ld(%full, %b) : (!llvm.ptr, i64) -> i64
      %f1 = arith.addi %f, %c1 : i64
      func.call @st(%full, %b, %f1) : (!llvm.ptr, i64, i64) -> ()
      %wn = arith.addi %w, %blk : i64
      scf.yield %wn : i64
    } else {
      func.call @st(%cnt, %b, %c2) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %w : i64
    }
    return %w2 : i64
  }

  // Phase 0: classifies the task's stripe.  Writes never pass the reads:
  // after r keys read, w + (keys buffered) = begin + r.
  func.func private @phase_classify(%c: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %tree = layout.load %c, @ips_ctx::@tree : !llvm.ptr -> !llvm.ptr
    %split = layout.load %c, @ips_ctx::@split : !llvm.ptr -> !llvm.ptr
    %eqs = layout.load %c, @ips_ctx::@eq : !llvm.ptr -> i64
    %nb = layout.load %c, @ips_ctx::@nb : !llvm.ptr -> i64
    %begin = layout.load %t, @ips_task::@begin : !llvm.ptr -> i64
    %end = layout.load %t, @ips_task::@end : !llvm.ptr -> i64
    %cnt = layout.load %t, @ips_task::@cnt : !llvm.ptr -> !llvm.ptr
    %full = layout.load %t, @ips_task::@full : !llvm.ptr -> !llvm.ptr
    %buf = layout.load %t, @ips_task::@buf : !llvm.ptr -> !llvm.ptr
    %nbb = arith.muli %nb, %c8 : i64
    %z1 = llvm.call @memset(%cnt, %z8, %nbb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %z2 = llvm.call @memset(%full, %z8, %nbb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %len = arith.subi %end, %begin : i64
    %l4 = arith.divui %len, %c4 : i64
    %l4n = arith.muli %l4, %c4 : i64
    %e4 = arith.addi %begin, %l4n : i64
    %w4 = scf.for %i = %begin to %e4 step %c4 iter_args(%w = %begin) -> (i64) : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %i3 = arith.addi %i, %c3 : i64
      %x0 = func.call @ld(%a, %i) : (!llvm.ptr, i64) -> i64
      %x1 = func.call @ld(%a, %i1) : (!llvm.ptr, i64) -> i64
      %x2 = func.call @ld(%a, %i2) : (!llvm.ptr, i64) -> i64
      %x3 = func.call @ld(%a, %i3) : (!llvm.ptr, i64) -> i64
      %b:4 = func.call @classify4(%tree, %split, %eqs, %x0, %x1, %x2, %x3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %w0 = func.call @push(%a, %buf, %cnt, %full, %w, %b#0, %x0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %w1 = func.call @push(%a, %buf, %cnt, %full, %w0, %b#1, %x1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %w2 = func.call @push(%a, %buf, %cnt, %full, %w1, %b#2, %x2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %w3 = func.call @push(%a, %buf, %cnt, %full, %w2, %b#3, %x3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %w3 : i64
    }
    %wend = scf.for %i = %e4 to %end step %c1 iter_args(%w = %w4) -> (i64) : i64 {
      %x = func.call @ld(%a, %i) : (!llvm.ptr, i64) -> i64
      %b = func.call @classify(%tree, %split, %eqs, %x) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %wn = func.call @push(%a, %buf, %cnt, %full, %w, %b, %x) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %wn : i64
    }
    layout.store %wend, %t, @ips_task::@wend : i64, !llvm.ptr
    return
  }

  //===-- empty block movement -------------------------------------------===//

  // Task s's slots (block indices) of one kind: kind 0 the empty slots
  // before F, kind 1 the full slots from F on.  Returns [first, limit).
  func.func private @slots(%c: !llvm.ptr, %s: i64, %kind: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %blk = layout.constant @IPS_BLOCK
    %f = layout.load %c, @ips_ctx::@nfull : !llvm.ptr -> i64
    %tasks = layout.load %c, @ips_ctx::@tasks : !llvm.ptr -> !llvm.ptr
    %tsz = layout.size @ips_task
    %off = arith.muli %s, %tsz : i64
    %t = llvm.getelementptr %tasks[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %begin = layout.load %t, @ips_task::@begin : !llvm.ptr -> i64
    %end = layout.load %t, @ips_task::@end : !llvm.ptr -> i64
    %wend = layout.load %t, @ips_task::@wend : !llvm.ptr -> i64
    %bb = arith.divui %begin, %blk : i64
    %be = arith.divui %end, %blk : i64
    %bw = arith.divui %wend, %blk : i64
    %empty = arith.cmpi eq, %kind, %c0 : i64
    %e_hi = arith.minui %be, %f : i64
    %e_hi2 = arith.maxui %e_hi, %bw : i64
    %f_lo = arith.maxui %bb, %f : i64
    %f_lo2 = arith.minui %f_lo, %bw : i64
    %lo = arith.select %empty, %bw, %f_lo2 : i64
    %hi = arith.select %empty, %e_hi2, %bw : i64
    return %lo, %hi : i64, i64
  }

  // The j-th slot of a kind, in task order.
  func.func private @nth_slot(%c: !llvm.ptr, %kind: i64, %j: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nt = layout.load %c, @ips_ctx::@ntask : !llvm.ptr -> i64
    %r:2 = scf.for %s = %c0 to %nt step %c1 iter_args(%rest = %j, %found = %c0) -> (i64, i64) : i64 {
      %sl:2 = func.call @slots(%c, %s, %kind) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %m = arith.subi %sl#1, %sl#0 : i64
      %here = arith.cmpi ult, %rest, %m : i64
      %neg = arith.constant -1 : i64
      %open = arith.cmpi sge, %rest, %c0 : i64
      %take = arith.andi %here, %open : i1
      %at = arith.addi %sl#0, %rest : i64
      %f2 = arith.select %take, %at, %found : i64
      %r1 = arith.subi %rest, %m : i64
      %r2 = arith.select %take, %neg, %r1 : i64
      %r3 = arith.select %open, %r2, %rest : i64
      scf.yield %r3, %f2 : i64, i64
    }
    return %r#1 : i64
  }

  // Phase 1: moves the task's share of the (empty before F, full from F)
  // slot pairs.
  func.func private @phase_move(%c: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %blk = layout.constant @IPS_BLOCK
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %nt = layout.load %c, @ips_ctx::@ntask : !llvm.ptr -> i64
    %id = layout.load %t, @ips_task::@id : !llvm.ptr -> i64
    %pairs = scf.for %s = %c0 to %nt step %c1 iter_args(%p = %c0) -> (i64) : i64 {
      %sl:2 = func.call @slots(%c, %s, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %m = arith.subi %sl#1, %sl#0 : i64
      %p1 = arith.addi %p, %m : i64
      scf.yield %p1 : i64
    }
    %lo0 = arith.muli %pairs, %id : i64
    %lo = arith.divui %lo0, %nt : i64
    %id1 = arith.addi %id, %c1 : i64
    %hi0 = arith.muli %pairs, %id1 : i64
    %hi = arith.divui %hi0, %nt : i64
    scf.for %j = %lo to %hi step %c1 : i64 {
      %e = func.call @nth_slot(%c, %c0, %j) : (!llvm.ptr, i64, i64) -> i64
      %f = func.call @nth_slot(%c, %c1, %j) : (!llvm.ptr, i64, i64) -> i64
      %eo = arith.muli %e, %blk : i64
      %fo = arith.muli %f, %blk : i64
      %dst = llvm.getelementptr %a[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %src = llvm.getelementptr %a[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @copy(%dst, %src, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- block permutation ----------------------------------------------===//

  // Bucket i's pointer word (w << 32 | r, block indices) and reader count.
  func.func private @bucket_ptrs(%c: !llvm.ptr, %i: i64) -> (!llvm.ptr, !llvm.ptr) {
    %c8 = arith.constant 8 : i64
    %bp = layout.load %c, @ips_ctx::@bptr : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %c8 : i64
    %w = llvm.getelementptr %bp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %rd = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i64
    return %w, %rd : !llvm.ptr, !llvm.ptr
  }

  // Claims bucket i's last unread block (r -= 1 while r > w) and registers
  // as its reader.  Returns its block index, or -1 (no unread block left;
  // not registered).
  func.func private @claim_read(%wp: !llvm.ptr, %rd: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %lo32 = arith.constant 4294967295 : i64
    %true = arith.constant true
    %false = arith.constant false
    %r0 = llvm.atomicrmw add %rd, %c1 acq_rel : !llvm.ptr, i64
    %first = llvm.load %wp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    // (current word, result, retry)
    %res:2 = scf.while (%old = %first) : (i64) -> (i64, i64) {
      %w = arith.shrui %old, %c32 : i64
      %r = arith.andi %old, %lo32 : i64
      %have = arith.cmpi ugt, %r, %w : i64
      %o:3 = scf.if %have -> (i1, i64, i64) {
        %new = arith.subi %old, %c1 : i64
        %x = llvm.cmpxchg %wp, %old, %new acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %seen = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
        %ok = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %rm = arith.subi %r, %c1 : i64
        %retry = arith.xori %ok, %true : i1
        scf.yield %retry, %seen, %rm : i1, i64, i64
      } else {
        scf.yield %false, %old, %cm1 : i1, i64, i64
      }
      scf.condition(%o#0) %o#1, %o#2 : i64, i64
    } do {
    ^bb0(%seen: i64, %unused: i64):
      scf.yield %seen : i64
    }
    %none = arith.cmpi eq, %res#1, %cm1 : i64
    scf.if %none {
      %r1 = llvm.atomicrmw sub %rd, %c1 release : !llvm.ptr, i64
    }
    return %res#1 : i64
  }

  // Claims bucket i's next write slot (w += 1).  Returns (slot, it still
  // holds an unread block).
  func.func private @claim_write(%wp: !llvm.ptr) -> (i64, i1) {
    %c32 = arith.constant 32 : i64
    %one = arith.constant 4294967296 : i64
    %lo32 = arith.constant 4294967295 : i64
    %old = llvm.atomicrmw add %wp, %one acq_rel : !llvm.ptr, i64
    %w = arith.shrui %old, %c32 : i64
    %r = arith.andi %old, %lo32 : i64
    %unread = arith.cmpi ult, %w, %r : i64
    return %w, %unread : i64, i1
  }

  // Writes the block at src to slot s (the overflow block if the slot
  // crosses the end of the array).
  func.func private @write_slot(%c: !llvm.ptr, %s: i64, %src: !llvm.ptr) {
    %blk = layout.constant @IPS_BLOCK
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ips_ctx::@n : !llvm.ptr -> i64
    %over = layout.load %c, @ips_ctx::@over : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %s, %blk : i64
    %e = arith.addi %o, %blk : i64
    %cross = arith.cmpi ugt, %e, %n : i64
    %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %dst = llvm.select %cross, %over, %p : i1, !llvm.ptr
    func.call @copy(%dst, %src, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Phase 2: block permutation, starting at bucket id * nb / ntask.
  func.func private @phase_permute(%c: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c0i = arith.constant 0 : i64
    %blk = layout.constant @IPS_BLOCK
    %false = arith.constant false
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %tree = layout.load %c, @ips_ctx::@tree : !llvm.ptr -> !llvm.ptr
    %split = layout.load %c, @ips_ctx::@split : !llvm.ptr -> !llvm.ptr
    %eqs = layout.load %c, @ips_ctx::@eq : !llvm.ptr -> i64
    %nb = layout.load %c, @ips_ctx::@nb : !llvm.ptr -> i64
    %nt = layout.load %c, @ips_ctx::@ntask : !llvm.ptr -> i64
    %id = layout.load %t, @ips_task::@id : !llvm.ptr -> i64
    %h0 = layout.load %t, @ips_task::@hand : !llvm.ptr -> !llvm.ptr
    %h1 = llvm.getelementptr %h0[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p0 = arith.muli %id, %nb : i64
    %primary = arith.divui %p0, %nt : i64
    scf.for %step = %c0 to %nb step %c1 : i64 {
      %ii = arith.addi %primary, %step : i64
      %i = arith.remui %ii, %nb : i64
      %ptrs:2 = func.call @bucket_ptrs(%c, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr)
      scf.while : () -> () {
        %blkno = func.call @claim_read(%ptrs#0, %ptrs#1) : (!llvm.ptr, !llvm.ptr) -> i64
        %got = arith.cmpi sge, %blkno, %c0 : i64
        scf.if %got {
          %o = arith.muli %blkno, %blk : i64
          %src = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          func.call @copy(%h0, %src, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %r1 = llvm.atomicrmw sub %ptrs#1, %c1 release : !llvm.ptr, i64
          // Carry the block in hand to its bucket until it lands in an
          // empty slot.
          %fin:2 = scf.while (%hand = %h0, %spare = %h1) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
            %x = llvm.load %hand : !llvm.ptr -> i64
            %d = func.call @classify(%tree, %split, %eqs, %x) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %dp:2 = func.call @bucket_ptrs(%c, %d) : (!llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr)
            %ws:2 = func.call @claim_write(%dp#0) : (!llvm.ptr) -> (i64, i1)
            scf.if %ws#1 {
              %so = arith.muli %ws#0, %blk : i64
              %slot = llvm.getelementptr %a[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              func.call @copy(%spare, %slot, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
              func.call @copy(%slot, %hand, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            } else {
              // The slot was read (or never held a block): wait until no
              // reader of the bucket may still be copying it out.
              scf.while : () -> () {
                %readers = llvm.load %dp#1 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
                %busy = arith.cmpi ne, %readers, %c0i : i64
                scf.condition(%busy)
              } do {
                native.pause
                scf.yield
              }
              func.call @write_slot(%c, %ws#0, %hand) : (!llvm.ptr, i64, !llvm.ptr) -> ()
            }
            scf.condition(%ws#1) %spare, %hand : !llvm.ptr, !llvm.ptr
          } do {
          ^bb0(%nh: !llvm.ptr, %ns: !llvm.ptr):
            scf.yield %nh, %ns : !llvm.ptr, !llvm.ptr
          }
        }
        scf.condition(%got)
      } do {
        scf.yield
      }
    }
    return
  }

  //===-- cleanup --------------------------------------------------------===//

  // Bucket i's written blocks end (elements) and its overhang beyond its
  // own range: (written end, overhang start, overhang length).
  func.func private @overhang(%c: !llvm.ptr, %i: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %blk = layout.constant @IPS_BLOCK
    %bound = layout.load %c, @ips_ctx::@bound : !llvm.ptr -> !llvm.ptr
    %d0 = func.call @ld(%bound, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %d1 = func.call @ld(%bound, %i1) : (!llvm.ptr, i64) -> i64
    %start = func.call @ceil_blk(%d0) : (i64) -> i64
    %ptrs:2 = func.call @bucket_ptrs(%c, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr)
    %word = llvm.load %ptrs#0 : !llvm.ptr -> i64
    %wb = arith.shrui %word, %c32 : i64
    %wend = arith.muli %wb, %blk : i64
    %ostart = arith.maxui %d1, %start : i64
    %ol = arith.subi %wend, %ostart : i64
    %has = arith.cmpi sgt, %ol, %c0 : i64
    %olen = arith.select %has, %ol, %c0 : i64
    return %wend, %ostart, %olen : i64, i64, i64
  }

  // Copies every bucket's overhang to ovh[i * b] (sequential, before the
  // parallel cleanup overwrites the next buckets' heads).  The one block
  // crossing the end of the array is read from the overflow block.
  func.func private @save_overhangs(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %blk = layout.constant @IPS_BLOCK
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ips_ctx::@n : !llvm.ptr -> i64
    %nb = layout.load %c, @ips_ctx::@nb : !llvm.ptr -> i64
    %over = layout.load %c, @ips_ctx::@over : !llvm.ptr -> !llvm.ptr
    %ovh = layout.load %c, @ips_ctx::@ovh : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %nb step %c1 : i64 {
      %o:3 = func.call @overhang(%c, %i) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %some = arith.cmpi ne, %o#2, %c0 : i64
      scf.if %some {
        %ovf = arith.cmpi ugt, %o#0, %n : i64
        %lastb = arith.subi %o#0, %blk : i64
        %inblk = arith.subi %o#1, %lastb : i64
        %ps = llvm.getelementptr %over[%inblk] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pa = llvm.getelementptr %a[%o#1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %src = llvm.select %ovf, %ps, %pa : i1, !llvm.ptr
        %doff = arith.muli %i, %blk : i64
        %dst = llvm.getelementptr %ovh[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        func.call @copy(%dst, %src, %o#2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Copies m keys from src into bucket [d0, d1)'s free positions from p
  // on: the head [d0, hend), then the tail [wend, d1).  Returns the next
  // position.
  func.func private @fill(%a: !llvm.ptr, %p0: i64, %hend: i64, %wend: i64, %d1: i64, %src0: !llvm.ptr, %m0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r:3 = scf.while (%p = %p0, %src = %src0, %m = %m0) : (i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64) {
      %more = arith.cmpi ugt, %m, %c0 : i64
      scf.condition(%more) %p, %src, %m : i64, !llvm.ptr, i64
    } do {
    ^bb0(%p: i64, %src: !llvm.ptr, %m: i64):
      %inhead = arith.cmpi ult, %p, %hend : i64
      %pt = arith.maxui %p, %wend : i64
      %p2 = arith.select %inhead, %p, %pt : i64
      %lim = arith.select %inhead, %hend, %d1 : i64
      %room = arith.subi %lim, %p2 : i64
      %take = arith.minui %room, %m : i64
      %dst = llvm.getelementptr %a[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @copy(%dst, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %pn = arith.addi %p2, %take : i64
      %sn = llvm.getelementptr %src[%take] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %mn = arith.subi %m, %take : i64
      scf.yield %pn, %sn, %mn : i64, !llvm.ptr, i64
    }
    return %r#0 : i64
  }

  // Phase 3: completes buckets [blo, bhi): the written part of a block
  // crossing the array's end comes back from the overflow block, then the
  // saved overhang and every task's buffered keys of the bucket fill its
  // head and tail.
  func.func private @phase_cleanup(%c: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %blk = layout.constant @IPS_BLOCK
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ips_ctx::@n : !llvm.ptr -> i64
    %nt = layout.load %c, @ips_ctx::@ntask : !llvm.ptr -> i64
    %bound = layout.load %c, @ips_ctx::@bound : !llvm.ptr -> !llvm.ptr
    %over = layout.load %c, @ips_ctx::@over : !llvm.ptr -> !llvm.ptr
    %ovh = layout.load %c, @ips_ctx::@ovh : !llvm.ptr -> !llvm.ptr
    %tasks = layout.load %c, @ips_ctx::@tasks : !llvm.ptr -> !llvm.ptr
    %tsz = layout.size @ips_task
    %blo = layout.load %t, @ips_task::@blo : !llvm.ptr -> i64
    %bhi = layout.load %t, @ips_task::@bhi : !llvm.ptr -> i64
    scf.for %i = %blo to %bhi step %c1 : i64 {
      %d0 = func.call @ld(%bound, %i) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %d1 = func.call @ld(%bound, %i1) : (!llvm.ptr, i64) -> i64
      %start = func.call @ceil_blk(%d0) : (i64) -> i64
      %o:3 = func.call @overhang(%c, %i) : (!llvm.ptr, i64) -> (i64, i64, i64)
      // Only a bucket with written blocks can own the slot crossing the
      // end (an empty bucket's region may start past it).
      %past = arith.cmpi ugt, %o#0, %n : i64
      %wrote = arith.cmpi ugt, %o#0, %start : i64
      %ovf = arith.andi %past, %wrote : i1
      scf.if %ovf {
        %lastb = arith.subi %o#0, %blk : i64
        %keep = arith.subi %o#1, %lastb : i64
        %dst = llvm.getelementptr %a[%lastb] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        func.call @copy(%dst, %over, %keep) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %hend = arith.minui %start, %d1 : i64
      %soff = arith.muli %i, %blk : i64
      %saved = llvm.getelementptr %ovh[%soff] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = func.call @fill(%a, %d0, %hend, %o#0, %d1, %saved, %o#2) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %pe = scf.for %s = %c0 to %nt step %c1 iter_args(%p = %p1) -> (i64) : i64 {
        %toff = arith.muli %s, %tsz : i64
        %ts = llvm.getelementptr %tasks[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cnt = layout.load %ts, @ips_task::@cnt : !llvm.ptr -> !llvm.ptr
        %buf = layout.load %ts, @ips_task::@buf : !llvm.ptr -> !llvm.ptr
        %m = func.call @ld(%cnt, %i) : (!llvm.ptr, i64) -> i64
        %src = llvm.getelementptr %buf[%soff] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pn = func.call @fill(%a, %p, %hend, %o#0, %d1, %src, %m) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %pn : i64
      }
    }
    return
  }

  //===-- driver ---------------------------------------------------------===//

  // Task body of the phases: arg -> @ips_task.
  func.func private @ips_worker(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c = layout.load %t, @ips_task::@ctx : !llvm.ptr -> !llvm.ptr
    %ph = layout.load %c, @ips_ctx::@phase : !llvm.ptr -> i64
    %phi = arith.index_cast %ph : i64 to index
    scf.index_switch %phi
    case 0 {
      func.call @phase_classify(%c, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 1 {
      func.call @phase_move(%c, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 2 {
      func.call @phase_permute(%c, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    default {
      func.call @phase_cleanup(%c, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    return %c0 : i64
  }

  // Runs a phase on every task: tasks 1.. as batch tasks, task 0 here
  // (a task that cannot be spawned runs here too), then joins them.
  func.func private @run_phase(%c: !llvm.ptr, %phase: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %phase, %c, @ips_ctx::@phase : i64, !llvm.ptr
    %nt = layout.load %c, @ips_ctx::@ntask : !llvm.ptr -> i64
    %tasks = layout.load %c, @ips_ctx::@tasks : !llvm.ptr -> !llvm.ptr
    %hs = layout.load %c, @ips_ctx::@handles : !llvm.ptr -> !llvm.ptr
    %tsz = layout.size @ips_task
    scf.for %s = %c1 to %nt step %c1 : i64 {
      %off = arith.muli %s, %tsz : i64
      %t = llvm.getelementptr %tasks[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h = work.spawn @ips_worker(%t) batch
      %hp = llvm.getelementptr %hs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
      %none = llvm.icmp "eq" %h, %null : !llvm.ptr
      scf.if %none {
        %r = func.call @ips_worker(%t) : (!llvm.ptr) -> i64
      }
    }
    %r0 = func.call @ips_worker(%tasks) : (!llvm.ptr) -> i64
    scf.for %s = %c1 to %nt step %c1 : i64 {
      %hp = llvm.getelementptr %hs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %h, %null : !llvm.ptr
      scf.if %some {
        %j = work.join %h
      }
    }
    return
  }

  // Sample, splitters and decision tree of ctx's array.
  func.func private @choose_splitters(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c63 = arith.constant 63 : i64
    %golden = arith.constant -7046029254386353131 : i64
    %k = layout.constant @IPS_K
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ips_ctx::@n : !llvm.ptr -> i64
    %split = layout.load %c, @ips_ctx::@split : !llvm.ptr -> !llvm.ptr
    %tree = layout.load %c, @ips_ctx::@tree : !llvm.ptr -> !llvm.ptr
    %lz = math.ctlz %n : i64
    %lg = arith.subi %c63, %lz : i64
    %al0 = arith.divui %lg, %c5 : i64
    %alpha = arith.maxui %al0, %c1 : i64
    %ns = arith.muli %alpha, %k : i64
    // Partial Fisher-Yates: a random sample to the front (xorshift64).
    %ai = llvm.ptrtoint %a : !llvm.ptr to i64
    %s0 = arith.xori %ai, %n : i64
    %s1 = arith.muli %s0, %golden : i64
    %seed = arith.ori %s1, %c1 : i64
    %unused = scf.for %i = %c0 to %ns step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %x1 = arith.shli %s, %c13 : i64
      %y1 = arith.xori %s, %x1 : i64
      %x2 = arith.shrui %y1, %c7 : i64
      %y2 = arith.xori %y1, %x2 : i64
      %x3 = arith.shli %y2, %c9 : i64
      %y3 = arith.xori %y2, %x3 : i64
      %rest = arith.subi %n, %i : i64
      %off = arith.remui %y3, %rest : i64
      %j = arith.addi %i, %off : i64
      %vi = func.call @ld(%a, %i) : (!llvm.ptr, i64) -> i64
      %vj = func.call @ld(%a, %j) : (!llvm.ptr, i64) -> i64
      func.call @st(%a, %i, %vj) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%a, %j, %vi) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %y3 : i64
    }
    llvm.call @sort_u64(%a, %ns) : (!llvm.ptr, i64) -> ()
    // Every alpha-th sample key, without repeats.
    %km1 = arith.subi %k, %c1 : i64
    %m = scf.for %j = %c0 to %km1 step %c1 iter_args(%u = %c0) -> (i64) : i64 {
      %j1 = arith.addi %j, %c1 : i64
      %p0 = arith.muli %j1, %alpha : i64
      %p = arith.subi %p0, %c1 : i64
      %v = func.call @ld(%a, %p) : (!llvm.ptr, i64) -> i64
      %first = arith.cmpi eq, %u, %c0 : i64
      %keep = scf.if %first -> (i1) {
        %t = arith.constant true
        scf.yield %t : i1
      } else {
        %um = arith.subi %u, %c1 : i64
        %last = func.call @ld(%split, %um) : (!llvm.ptr, i64) -> i64
        %ne = arith.cmpi ne, %v, %last : i64
        scf.yield %ne : i1
      }
      %u1 = scf.if %keep -> (i64) {
        func.call @st(%split, %u, %v) : (!llvm.ptr, i64, i64) -> ()
        %un = arith.addi %u, %c1 : i64
        scf.yield %un : i64
      } else {
        scf.yield %u : i64
      }
      scf.yield %u1 : i64
    }
    %dups = arith.cmpi ult, %m, %km1 : i64
    %eq = arith.extui %dups : i1 to i64
    %nb = arith.shli %k, %eq : i64
    layout.store %eq, %c, @ips_ctx::@eq : i64, !llvm.ptr
    layout.store %nb, %c, @ips_ctx::@nb : i64, !llvm.ptr
    // Pad with the largest splitter, including split[k-1].
    %mm = arith.subi %m, %c1 : i64
    %top = func.call @ld(%split, %mm) : (!llvm.ptr, i64) -> i64
    scf.for %j = %m to %k step %c1 : i64 {
      func.call @st(%split, %j, %top) : (!llvm.ptr, i64, i64) -> ()
    }
    // tree[i], i at level L = floor(log2 i):
    // split[(2 (i - 2^L) + 1) k / 2^(L+1) - 1].
    scf.for %i = %c1 to %k step %c1 : i64 {
      %lzi = math.ctlz %i : i64
      %l = arith.subi %c63, %lzi : i64
      %pw = arith.shli %c1, %l : i64
      %r = arith.subi %i, %pw : i64
      %r2 = arith.muli %r, %c2 : i64
      %r3 = arith.addi %r2, %c1 : i64
      %l1 = arith.addi %l, %c1 : i64
      %step = arith.shrui %k, %l1 : i64
      %ix0 = arith.muli %r3, %step : i64
      %ix = arith.subi %ix0, %c1 : i64
      %v = func.call @ld(%split, %ix) : (!llvm.ptr, i64) -> i64
      func.call @st(%tree, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Bump allocation of a 64-byte aligned piece: (piece, next offset).
  func.func private @carve(%base: !llvm.ptr, %off: i64, %bytes: i64) -> (!llvm.ptr, i64) {
    %c63 = arith.constant 63 : i64
    %m64 = arith.constant -64 : i64
    %p = llvm.getelementptr %base[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e = arith.addi %off, %bytes : i64
    %e1 = arith.addi %e, %c63 : i64
    %e2 = arith.andi %e1, %m64 : i64
    return %p, %e2 : !llvm.ptr, i64
  }

  // Recursion task: arg -> @ips_job; sorts the job's buckets.
  func.func private @ips_job_task(%j: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c = layout.load %j, @ips_job::@ctx : !llvm.ptr -> !llvm.ptr
    %lo = layout.load %j, @ips_job::@lo : !llvm.ptr -> i64
    %hi = layout.load %j, @ips_job::@hi : !llvm.ptr -> i64
    %a = layout.load %c, @ips_ctx::@a : !llvm.ptr -> !llvm.ptr
    %bound = layout.load %c, @ips_ctx::@bound : !llvm.ptr -> !llvm.ptr
    %eqs = layout.load %c, @ips_ctx::@eq : !llvm.ptr -> i64
    %depth = layout.load %c, @ips_ctx::@depth : !llvm.ptr -> i64
    %d1 = arith.addi %depth, %c1 : i64
    scf.for %i = %lo to %hi step %c1 : i64 {
      %size = func.call @bucket_size(%bound, %eqs, %i) : (!llvm.ptr, i64, i64) -> i64
      %some = arith.cmpi uge, %size, %c2 : i64
      scf.if %some {
        %d = func.call @ld(%bound, %i) : (!llvm.ptr, i64) -> i64
        %sub = llvm.getelementptr %a[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %auto = arith.constant 0 : i64
        func.call @ips_sort(%sub, %size, %d1, %auto) : (!llvm.ptr, i64, i64, i64) -> ()
      }
    }
    return %c0 : i64
  }

  // Keys of bucket i still to sort (0 for an equality bucket).
  func.func private @bucket_size(%bound: !llvm.ptr, %eqs: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d0 = func.call @ld(%bound, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %d1 = func.call @ld(%bound, %i1) : (!llvm.ptr, i64) -> i64
    %size = arith.subi %d1, %d0 : i64
    %odd = arith.andi %i, %eqs : i64
    %isq = arith.cmpi ne, %odd, %c0 : i64
    %r = arith.select %isq, %c0, %size : i64
    return %r : i64
  }

  // Spawns a recursion job for buckets [lo, hi) (run here if no task can
  // be made).  Returns the number of jobs.
  func.func private @emit_job(%c: !llvm.ptr, %nj: i64, %lo: i64, %hi: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jobs = layout.load %c, @ips_ctx::@jobs : !llvm.ptr -> !llvm.ptr
    %hs = layout.load %c, @ips_ctx::@handles : !llvm.ptr -> !llvm.ptr
    %jsz = layout.size @ips_job
    %off = arith.muli %nj, %jsz : i64
    %j = llvm.getelementptr %jobs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %c, %j, @ips_job::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %lo, %j, @ips_job::@lo : i64, !llvm.ptr
    layout.store %hi, %j, @ips_job::@hi : i64, !llvm.ptr
    %h = work.spawn @ips_job_task(%j) batch
    %hp = llvm.getelementptr %hs[%nj] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
    %none = llvm.icmp "eq" %h, %null : !llvm.ptr
    scf.if %none {
      %r = func.call @ips_job_task(%j) : (!llvm.ptr) -> i64
    }
    %n1 = arith.addi %nj, %c1 : i64
    return %n1 : i64
  }

  // One level on a[0, n) at recursion depth `depth` (see the header).
  // `w0`: the parallel width to use, 0 for sched_parallel_width().
  func.func private @ips_sort(%a: !llvm.ptr, %n: i64, %depth: i64, %w0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %k = layout.constant @IPS_K
    %blk = layout.constant @IPS_BLOCK
    %smin = layout.constant @IPS_STRIPE_MIN
    %maxd = layout.constant @IPS_MAX_DEPTH
    %given = arith.cmpi ne, %w0, %c0 : i64
    %width = scf.if %given -> (i64) {
      scf.yield %w0 : i64
    } else {
      %w = func.call @sched_parallel_width() : () -> i64
      scf.yield %w : i64
    }
    %byn = arith.divui %n, %smin : i64
    %nt = arith.minui %width, %byn : i64
    %few = arith.cmpi ult, %nt, %c2 : i64
    %deep = arith.cmpi uge, %depth, %maxd : i64
    %seq = arith.ori %few, %deep : i1
    // Sizes for up to 2k buckets.
    %nbm = arith.muli %k, %c2 : i64
    %w_nb = arith.muli %nbm, %c8 : i64
    %w_blk = arith.muli %blk, %c8 : i64
    %w_bufs = arith.muli %nbm, %w_blk : i64
    %w_k = arith.muli %k, %c8 : i64
    %nb1 = arith.addi %nbm, %c1 : i64
    %w_bound = arith.muli %nb1, %c8 : i64
    %w_bptr = arith.muli %nbm, %c64 : i64
    %jsz = layout.size @ips_job
    %w_jobs = arith.muli %nbm, %jsz : i64
    %csz = layout.size @ips_ctx
    %tsz = layout.size @ips_task
    %w_tasks = arith.muli %nt, %tsz : i64
    %w_hand = arith.muli %w_blk, %c2 : i64
    // Upper bound of the carved total: every piece padded by 64.
    %per0 = arith.addi %w_nb, %w_nb : i64
    %per1 = arith.addi %per0, %w_bufs : i64
    %per2 = arith.addi %per1, %w_hand : i64
    %per = arith.addi %per2, %c64 : i64
    %c4k = arith.constant 4096 : i64
    %fix0 = arith.addi %csz, %w_k : i64
    %fix1 = arith.addi %fix0, %w_k : i64
    %fix2 = arith.addi %fix1, %w_bound : i64
    %fix3 = arith.addi %fix2, %w_bptr : i64
    %fix4 = arith.addi %fix3, %w_blk : i64
    %fix5 = arith.addi %fix4, %w_bufs : i64
    %fix6 = arith.addi %fix5, %w_tasks : i64
    %fix7 = arith.addi %fix6, %w_jobs : i64
    %fix8 = arith.addi %fix7, %w_nb : i64
    %fix = arith.addi %fix8, %c4k : i64
    %pert = arith.muli %per, %nt : i64
    %total = arith.addi %fix, %pert : i64
    %mem = scf.if %seq -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %m = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
      scf.yield %m : !llvm.ptr
    }
    %nomem = llvm.icmp "eq" %mem, %null : !llvm.ptr
    scf.if %nomem {
      // Small, one CPU, deep, or no memory for the buffers.
      llvm.call @sort_u64(%a, %n) : (!llvm.ptr, i64) -> ()
    } else {
      %cx:2 = func.call @carve(%mem, %c0, %csz) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %c = llvm.getelementptr %mem[0] : (!llvm.ptr) -> !llvm.ptr, i8
      %q1:2 = func.call @carve(%mem, %cx#1, %w_k) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q2:2 = func.call @carve(%mem, %q1#1, %w_k) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q3:2 = func.call @carve(%mem, %q2#1, %w_bound) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q4:2 = func.call @carve(%mem, %q3#1, %w_bptr) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q5:2 = func.call @carve(%mem, %q4#1, %w_blk) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q6:2 = func.call @carve(%mem, %q5#1, %w_bufs) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q7:2 = func.call @carve(%mem, %q6#1, %w_tasks) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q8:2 = func.call @carve(%mem, %q7#1, %w_jobs) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %q9:2 = func.call @carve(%mem, %q8#1, %w_nb) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      layout.store %a, %c, @ips_ctx::@a : !llvm.ptr, !llvm.ptr
      layout.store %n, %c, @ips_ctx::@n : i64, !llvm.ptr
      layout.store %nt, %c, @ips_ctx::@ntask : i64, !llvm.ptr
      layout.store %depth, %c, @ips_ctx::@depth : i64, !llvm.ptr
      layout.store %q1#0, %c, @ips_ctx::@tree : !llvm.ptr, !llvm.ptr
      layout.store %q2#0, %c, @ips_ctx::@split : !llvm.ptr, !llvm.ptr
      layout.store %q3#0, %c, @ips_ctx::@bound : !llvm.ptr, !llvm.ptr
      layout.store %q4#0, %c, @ips_ctx::@bptr : !llvm.ptr, !llvm.ptr
      layout.store %q5#0, %c, @ips_ctx::@over : !llvm.ptr, !llvm.ptr
      layout.store %q6#0, %c, @ips_ctx::@ovh : !llvm.ptr, !llvm.ptr
      layout.store %q7#0, %c, @ips_ctx::@tasks : !llvm.ptr, !llvm.ptr
      layout.store %q8#0, %c, @ips_ctx::@jobs : !llvm.ptr, !llvm.ptr
      layout.store %q9#0, %c, @ips_ctx::@handles : !llvm.ptr, !llvm.ptr
      // Block-aligned stripes of ceil(n / T) keys.
      %ntm = arith.subi %nt, %c1 : i64
      %nr = arith.addi %n, %ntm : i64
      %per_t = arith.divui %nr, %nt : i64
      %ss = func.call @ceil_blk(%per_t) : (i64) -> i64
      %tend = scf.for %s = %c0 to %nt step %c1 iter_args(%off = %q9#1) -> (i64) : i64 {
        %toff = arith.muli %s, %tsz : i64
        %t = llvm.getelementptr %q7#0[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p1:2 = func.call @carve(%mem, %off, %w_nb) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
        %p2:2 = func.call @carve(%mem, %p1#1, %w_nb) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
        %p3:2 = func.call @carve(%mem, %p2#1, %w_bufs) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
        %p4:2 = func.call @carve(%mem, %p3#1, %w_hand) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
        %b0 = arith.muli %s, %ss : i64
        %s1 = arith.addi %s, %c1 : i64
        %e0 = arith.muli %s1, %ss : i64
        %b = arith.minui %b0, %n : i64
        %e = arith.minui %e0, %n : i64
        layout.store %c, %t, @ips_task::@ctx : !llvm.ptr, !llvm.ptr
        layout.store %s, %t, @ips_task::@id : i64, !llvm.ptr
        layout.store %b, %t, @ips_task::@begin : i64, !llvm.ptr
        layout.store %e, %t, @ips_task::@end : i64, !llvm.ptr
        layout.store %p1#0, %t, @ips_task::@cnt : !llvm.ptr, !llvm.ptr
        layout.store %p2#0, %t, @ips_task::@full : !llvm.ptr, !llvm.ptr
        layout.store %p3#0, %t, @ips_task::@buf : !llvm.ptr, !llvm.ptr
        layout.store %p4#0, %t, @ips_task::@hand : !llvm.ptr, !llvm.ptr
        scf.yield %p4#1 : i64
      }
      func.call @choose_splitters(%c) : (!llvm.ptr) -> ()
      %nb = layout.load %c, @ips_ctx::@nb : !llvm.ptr -> i64
      func.call @run_phase(%c, %c0) : (!llvm.ptr, i64) -> ()
      // Bucket boundaries and the full block count.
      func.call @st(%q3#0, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %fsum:2 = scf.for %i = %c0 to %nb step %c1 iter_args(%d = %c0, %f = %c0) -> (i64, i64) : i64 {
        %sz:2 = scf.for %s = %c0 to %nt step %c1 iter_args(%e = %c0, %g = %c0) -> (i64, i64) : i64 {
          %toff = arith.muli %s, %tsz : i64
          %t = llvm.getelementptr %q7#0[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %cnt = layout.load %t, @ips_task::@cnt : !llvm.ptr -> !llvm.ptr
          %full = layout.load %t, @ips_task::@full : !llvm.ptr -> !llvm.ptr
          %cv = func.call @ld(%cnt, %i) : (!llvm.ptr, i64) -> i64
          %fv = func.call @ld(%full, %i) : (!llvm.ptr, i64) -> i64
          %fk = arith.muli %fv, %blk : i64
          %e1 = arith.addi %e, %cv : i64
          %e2 = arith.addi %e1, %fk : i64
          %g1 = arith.addi %g, %fv : i64
          scf.yield %e2, %g1 : i64, i64
        }
        %dn = arith.addi %d, %sz#0 : i64
        %i1 = arith.addi %i, %c1 : i64
        func.call @st(%q3#0, %i1, %dn) : (!llvm.ptr, i64, i64) -> ()
        %fn = arith.addi %f, %sz#1 : i64
        scf.yield %dn, %fn : i64, i64
      }
      layout.store %fsum#1, %c, @ips_ctx::@nfull : i64, !llvm.ptr
      %c1i = arith.constant 1 : i64
      func.call @run_phase(%c, %c1i) : (!llvm.ptr, i64) -> ()
      // Bucket pointers: w = ceil(d_i) / b, r = clamp(ceil(d_i+1) / b, w, F).
      %c32 = arith.constant 32 : i64
      scf.for %i = %c0 to %nb step %c1 : i64 {
        %d0 = func.call @ld(%q3#0, %i) : (!llvm.ptr, i64) -> i64
        %i1 = arith.addi %i, %c1 : i64
        %d1 = func.call @ld(%q3#0, %i1) : (!llvm.ptr, i64) -> i64
        %s0 = func.call @ceil_blk(%d0) : (i64) -> i64
        %s1 = func.call @ceil_blk(%d1) : (i64) -> i64
        %w = arith.divui %s0, %blk : i64
        %r0 = arith.divui %s1, %blk : i64
        %r1 = arith.minui %r0, %fsum#1 : i64
        %r = arith.maxui %r1, %w : i64
        %wh = arith.shli %w, %c32 : i64
        %word = arith.ori %wh, %r : i64
        %ptrs:2 = func.call @bucket_ptrs(%c, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr)
        llvm.store %word, %ptrs#0 : i64, !llvm.ptr
        llvm.store %c0, %ptrs#1 : i64, !llvm.ptr
      }
      %c2i = arith.constant 2 : i64
      func.call @run_phase(%c, %c2i) : (!llvm.ptr, i64) -> ()
      func.call @save_overhangs(%c) : (!llvm.ptr) -> ()
      scf.for %s = %c0 to %nt step %c1 : i64 {
        %toff = arith.muli %s, %tsz : i64
        %t = llvm.getelementptr %q7#0[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l0 = arith.muli %s, %nb : i64
        %lo = arith.divui %l0, %nt : i64
        %s1 = arith.addi %s, %c1 : i64
        %h0 = arith.muli %s1, %nb : i64
        %hi = arith.divui %h0, %nt : i64
        layout.store %lo, %t, @ips_task::@blo : i64, !llvm.ptr
        layout.store %hi, %t, @ips_task::@bhi : i64, !llvm.ptr
      }
      %c3i = arith.constant 3 : i64
      func.call @run_phase(%c, %c3i) : (!llvm.ptr, i64) -> ()
      // Recursion: a bucket of 2 stripes or more alone (a parallel
      // subproblem), smaller ones in groups of about one stripe.
      %eqs = layout.load %c, @ips_ctx::@eq : !llvm.ptr -> i64
      %big = arith.muli %smin, %c2 : i64
      %grp:3 = scf.for %i = %c0 to %nb step %c1 iter_args(%lo = %c0, %acc = %c0, %nj = %c0) -> (i64, i64, i64) : i64 {
        %size = func.call @bucket_size(%q3#0, %eqs, %i) : (!llvm.ptr, i64, i64) -> i64
        %i1 = arith.addi %i, %c1 : i64
        %alone = arith.cmpi uge, %size, %big : i64
        %res:3 = scf.if %alone -> (i64, i64, i64) {
          %pend = arith.cmpi ult, %lo, %i : i64
          %nj1 = scf.if %pend -> (i64) {
            %x = func.call @emit_job(%c, %nj, %lo, %i) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %nj : i64
          }
          %nj2 = func.call @emit_job(%c, %nj1, %i, %i1) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %i1, %c0, %nj2 : i64, i64, i64
        } else {
          %acc1 = arith.addi %acc, %size : i64
          %enough = arith.cmpi uge, %acc1, %smin : i64
          %r:3 = scf.if %enough -> (i64, i64, i64) {
            %nj1 = func.call @emit_job(%c, %nj, %lo, %i1) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %i1, %c0, %nj1 : i64, i64, i64
          } else {
            scf.yield %lo, %acc1, %nj : i64, i64, i64
          }
          scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
        }
        scf.yield %res#0, %res#1, %res#2 : i64, i64, i64
      }
      %rest = arith.cmpi ult, %grp#0, %nb : i64
      %njobs = scf.if %rest -> (i64) {
        %x = func.call @emit_job(%c, %grp#2, %grp#0, %nb) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %grp#2 : i64
      }
      scf.for %j = %c0 to %njobs step %c1 : i64 {
        %hp = llvm.getelementptr %q9#0[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %some = llvm.icmp "ne" %h, %null : !llvm.ptr
        scf.if %some {
          %r = work.join %h
        }
      }
      llvm.call @free(%mem) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @sort_u64_par(%a: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    func.call @sort_u64_par_width(%a, %n, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @sort_u64_par_width(%a: !llvm.ptr, %n: i64, %w: i64) {
    %c0 = arith.constant 0 : i64
    %ok = func.call @sched_may_block() : () -> i1
    scf.if %ok {
      func.call @ips_sort(%a, %n, %c0, %w) : (!llvm.ptr, i64, i64, i64) -> ()
    } else {
      llvm.call @sort_u64(%a, %n) : (!llvm.ptr, i64) -> ()
    }
    return
  }
}
