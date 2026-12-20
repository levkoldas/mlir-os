// DDSketch: quantiles with a relative-error guarantee, fully mergeable
// (C. Masson, J. E. Rim, H. K. Lee, "DDSketch: A Fast and Fully-Mergeable
// Quantile Sketch with Relative-Error Guarantees", PVLDB 12(12), 2019).
//
// Values are unsigned 64-bit samples.  With alpha = 1% and gamma =
// (1 + alpha) / (1 - alpha), a positive value x goes to bucket
// i = ceil(log_gamma x) = ceil(log2(x) / log2(gamma)), which holds
// (gamma^(i-1), gamma^i]; 0 has its own count.  The store is dense:
// DDS_BUCKETS = 2219 u64 counters cover every positive u64 (64-bit counters,
// not 32-bit ones: a sketch of one-in-64 sampled interrupt latencies at
// 10^6 interrupts per second would wrap a 32-bit bucket in about 3 days).
// The quantile of rank r is estimated from the bucket i holding the r-th
// smallest sample as 2 gamma^i / (gamma + 1), which is within relative
// error alpha of every value in the bucket (paper, Proposition 3); the
// result is rounded to an integer and clamped to the exact minimum and
// maximum.  Merging adds the counts, so a merged sketch equals the sketch
// of the concatenated streams.
//
// Indexing.  Samples are buffered per sketch (DDS_PEND = 4) and indexed four
// at a time with one `math.log2 fastmath<afn> : vector<4xf64>`, which
// ring0-lower-math lowers to its division-free approximation with absolute
// error <= 1.4e-8 in log2 units.  An index can therefore be off by one only
// for values within 2^(1.4e-8) of a bucket boundary, i.e. the sketch
// behaves as if each sample were perturbed by a relative 1e-8: the
// guarantee becomes |estimate - x| <= (alpha + 1e-8) x (plus 1/2 from the
// rounding to an integer).  The buffer is indexed when full and before
// every query.
//
// Concurrency.  One owner writes a sketch (dds_add, dds_reset,
// dds_quantile); every field is accessed with relaxed atomic loads and
// stores, so a merge and dds_count may read a sketch on another CPU while
// its owner writes it: the copy is not a snapshot (samples in flight may be
// missed), but every value read is one the owner wrote.
//
// API (s: a @dds block, guest/layout/sketch.mlir; all-zero = empty):
//   dds_reset(s)                     empties s
//   dds_add(s, x)                    adds sample x (u64)
//   dds_count(s) -> n                samples added
//   dst += src (src read relaxed, its buffered samples included), in two
//   steps so the buckets of a merge of many sketches can be split between
//   tasks (core/trace.mlir):
//   dds_merge_bins(dst, src, lo, hi) the buckets [lo, hi)
//   dds_merge_rest(dst, src, n)      the rest, after every bucket range;
//                                    n = dds_count(src) read before them
//   dds_quantile(s, permille) -> x | -1 (empty)
//       the sample of rank max(1, ceil(n * permille / 1000)); permille >=
//       1000 is the exact maximum.  Flushes s first (owner only).
// Complexity: dds_add amortised O(1) (one vector log2 per 4 samples);
// dds_quantile, a whole merge and dds_reset O(DDS_BUCKETS).  Space: 17856
// bytes per sketch.
module {
  // Index of x >= 1 for each lane: ceil(log2(x) / log2(gamma)), clamped
  // to [0, DDS_BUCKETS - 1].
  func.func private @dds_index4(%v: vector<4xi64>) -> vector<4xi64> {
    %k = arith.constant dense<34.656203751888334> : vector<4xf64>
    %one = arith.constant dense<1> : vector<4xi64>
    %zero = arith.constant dense<0> : vector<4xi64>
    %top = arith.constant dense<2218> : vector<4xi64>
    %f = arith.uitofp %v : vector<4xi64> to vector<4xf64>
    %l = math.log2 %f fastmath<afn> : vector<4xf64>
    %y = arith.mulf %l, %k : vector<4xf64>
    %t = arith.fptosi %y : vector<4xf64> to vector<4xi64>
    %tf = arith.sitofp %t : vector<4xi64> to vector<4xf64>
    %up = arith.cmpf olt, %tf, %y : vector<4xf64>
    %inc = arith.select %up, %one, %zero : vector<4xi1>, vector<4xi64>
    %i = arith.addi %t, %inc : vector<4xi64>
    %lo = arith.maxsi %i, %zero : vector<4xi64>
    %r = arith.minsi %lo, %top : vector<4xi64>
    return %r : vector<4xi64>
  }

  func.func private @dds_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @dds_st(%p: !llvm.ptr, %v: i64) {
    llvm.store %v, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // *p += d (owner only: a relaxed load and store, not a read-modify-write).
  func.func private @dds_bump(%p: !llvm.ptr, %d: i64) {
    %v = func.call @dds_ld(%p) : (!llvm.ptr) -> i64
    %v1 = arith.addi %v, %d : i64
    func.call @dds_st(%p, %v1) : (!llvm.ptr, i64) -> ()
    return
  }

  // Indexes the buffered samples.
  func.func private @dds_flush(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = layout.addr %s, @dds::@npend : !llvm.ptr
    %n = func.call @dds_ld(%np) : (!llvm.ptr) -> i64
    %any = arith.cmpi ne, %n, %c0 : i64
    scf.if %any {
      %init = arith.constant dense<1> : vector<4xi64>
      %vec = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %init) -> (vector<4xi64>) : i64 {
        %pp = layout.addr %s, @dds::@pend[%j] : !llvm.ptr
        %x = func.call @dds_ld(%pp) : (!llvm.ptr) -> i64
        %ji = arith.index_cast %j : i64 to index
        %a1 = vector.insert %x, %acc[%ji] : i64 into vector<4xi64>
        scf.yield %a1 : vector<4xi64>
      }
      %idx = func.call @dds_index4(%vec) : (vector<4xi64>) -> vector<4xi64>
      scf.for %j = %c0 to %n step %c1 : i64 {
        %ji = arith.index_cast %j : i64 to index
        %b = vector.extract %idx[%ji] : i64 from vector<4xi64>
        %bp = layout.addr %s, @dds::@bins[%b] : !llvm.ptr
        func.call @dds_bump(%bp, %c1) : (!llvm.ptr, i64) -> ()
      }
      func.call @dds_st(%np, %c0) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Counts x in the zero bucket or buffers it for indexing (count, min and
  // max are the caller's).
  func.func private @dds_push(%s: !llvm.ptr, %x: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %isz = arith.cmpi eq, %x, %c0 : i64
    scf.if %isz {
      %zp = layout.addr %s, @dds::@zero : !llvm.ptr
      func.call @dds_bump(%zp, %c1) : (!llvm.ptr, i64) -> ()
    } else {
      %np = layout.addr %s, @dds::@npend : !llvm.ptr
      %n = func.call @dds_ld(%np) : (!llvm.ptr) -> i64
      %pp = layout.addr %s, @dds::@pend[%n] : !llvm.ptr
      func.call @dds_st(%pp, %x) : (!llvm.ptr, i64) -> ()
      %n1 = arith.addi %n, %c1 : i64
      func.call @dds_st(%np, %n1) : (!llvm.ptr, i64) -> ()
      %w = layout.constant @DDS_PEND
      %full = arith.cmpi eq, %n1, %w : i64
      scf.if %full {
        func.call @dds_flush(%s) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // count += n, min/max widened to [lo, hi] (n > 0).
  func.func private @dds_extend(%s: !llvm.ptr, %n: i64, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %cp = layout.addr %s, @dds::@count : !llvm.ptr
    %minp = layout.addr %s, @dds::@min : !llvm.ptr
    %maxp = layout.addr %s, @dds::@max : !llvm.ptr
    %cnt = func.call @dds_ld(%cp) : (!llvm.ptr) -> i64
    %empty = arith.cmpi eq, %cnt, %c0 : i64
    %mn = func.call @dds_ld(%minp) : (!llvm.ptr) -> i64
    %mx = func.call @dds_ld(%maxp) : (!llvm.ptr) -> i64
    %mn1 = arith.minui %mn, %lo : i64
    %mx1 = arith.maxui %mx, %hi : i64
    %mn2 = arith.select %empty, %lo, %mn1 : i64
    %mx2 = arith.select %empty, %hi, %mx1 : i64
    func.call @dds_st(%minp, %mn2) : (!llvm.ptr, i64) -> ()
    func.call @dds_st(%maxp, %mx2) : (!llvm.ptr, i64) -> ()
    %cnt1 = arith.addi %cnt, %n : i64
    func.call @dds_st(%cp, %cnt1) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @dds_add(%s: !llvm.ptr, %x: i64) {
    %c1 = arith.constant 1 : i64
    func.call @dds_extend(%s, %c1, %x, %x) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @dds_push(%s, %x) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @dds_count(%s: !llvm.ptr) -> i64 {
    %cp = layout.addr %s, @dds::@count : !llvm.ptr
    %n = func.call @dds_ld(%cp) : (!llvm.ptr) -> i64
    return %n : i64
  }

  func.func @dds_reset(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nb = layout.constant @DDS_BUCKETS
    scf.for %i = %c0 to %nb step %c1 : i64 {
      %bp = layout.addr %s, @dds::@bins[%i] : !llvm.ptr
      func.call @dds_st(%bp, %c0) : (!llvm.ptr, i64) -> ()
    }
    %zp = layout.addr %s, @dds::@zero : !llvm.ptr
    func.call @dds_st(%zp, %c0) : (!llvm.ptr, i64) -> ()
    %np = layout.addr %s, @dds::@npend : !llvm.ptr
    func.call @dds_st(%np, %c0) : (!llvm.ptr, i64) -> ()
    %cp = layout.addr %s, @dds::@count : !llvm.ptr
    func.call @dds_st(%cp, %c0) : (!llvm.ptr, i64) -> ()
    return
  }

  // dst.bins[lo..hi) += src.bins[lo..hi): the bucket ranges of one merge
  // are independent, so a merge of many sketches may split the buckets
  // between tasks (core/trace.mlir).  Indexed counts go before the rest
  // (dds_merge_rest): a sample the owner indexes meanwhile is missed
  // rather than counted twice.
  func.func @dds_merge_bins(%dst: !llvm.ptr, %src: !llvm.ptr, %lo: i64, %hi: i64) {
    %c1 = arith.constant 1 : i64
    scf.for %i = %lo to %hi step %c1 : i64 {
      %sp = layout.addr %src, @dds::@bins[%i] : !llvm.ptr
      %v = func.call @dds_ld(%sp) : (!llvm.ptr) -> i64
      %dp = layout.addr %dst, @dds::@bins[%i] : !llvm.ptr
      func.call @dds_bump(%dp, %v) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The rest of dst += src after its buckets: zeros, buffered samples and
  // the extremes, with `n` = dds_count(src) read before the buckets.
  func.func @dds_merge_rest(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %any = arith.cmpi ne, %n, %c0 : i64
    scf.if %any {
      %szp = layout.addr %src, @dds::@zero : !llvm.ptr
      %z = func.call @dds_ld(%szp) : (!llvm.ptr) -> i64
      %dzp = layout.addr %dst, @dds::@zero : !llvm.ptr
      func.call @dds_bump(%dzp, %z) : (!llvm.ptr, i64) -> ()
      %snp = layout.addr %src, @dds::@npend : !llvm.ptr
      %np0 = func.call @dds_ld(%snp) : (!llvm.ptr) -> i64
      %w = layout.constant @DDS_PEND
      %np = arith.minui %np0, %w : i64
      scf.for %j = %c0 to %np step %c1 : i64 {
        %pp = layout.addr %src, @dds::@pend[%j] : !llvm.ptr
        %x = func.call @dds_ld(%pp) : (!llvm.ptr) -> i64
        func.call @dds_push(%dst, %x) : (!llvm.ptr, i64) -> ()
      }
      %minp = layout.addr %src, @dds::@min : !llvm.ptr
      %maxp = layout.addr %src, @dds::@max : !llvm.ptr
      %lo = func.call @dds_ld(%minp) : (!llvm.ptr) -> i64
      %hi = func.call @dds_ld(%maxp) : (!llvm.ptr) -> i64
      func.call @dds_extend(%dst, %n, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }

  func.func @dds_quantile(%s: !llvm.ptr, %permille: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c999 = arith.constant 999 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    func.call @dds_flush(%s) : (!llvm.ptr) -> ()
    %nb = layout.constant @DDS_BUCKETS
    %zp = layout.addr %s, @dds::@zero : !llvm.ptr
    %z = func.call @dds_ld(%zp) : (!llvm.ptr) -> i64
    %n = scf.for %i = %c0 to %nb step %c1 iter_args(%acc = %z) -> (i64) : i64 {
      %bp = layout.addr %s, @dds::@bins[%i] : !llvm.ptr
      %v = func.call @dds_ld(%bp) : (!llvm.ptr) -> i64
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    %minp = layout.addr %s, @dds::@min : !llvm.ptr
    %maxp = layout.addr %s, @dds::@max : !llvm.ptr
    %lo = func.call @dds_ld(%minp) : (!llvm.ptr) -> i64
    %hi = func.call @dds_ld(%maxp) : (!llvm.ptr) -> i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %exact = arith.cmpi uge, %permille, %c1000 : i64
    %direct = arith.ori %empty, %exact : i1
    %r = scf.if %direct -> (i64) {
      %v = arith.select %empty, %cm1, %hi : i64
      scf.yield %v : i64
    } else {
      // rank = ceil(n * permille / 1000) without overflow: n = 1000 a + b.
      %a = arith.divui %n, %c1000 : i64
      %b = arith.remui %n, %c1000 : i64
      %ap = arith.muli %a, %permille : i64
      %bp = arith.muli %b, %permille : i64
      %bp1 = arith.addi %bp, %c999 : i64
      %bq = arith.divui %bp1, %c1000 : i64
      %rank0 = arith.addi %ap, %bq : i64
      %rank = arith.maxui %rank0, %c1 : i64
      %inzero = arith.cmpi ule, %rank, %z : i64
      %q = scf.if %inzero -> (i64) {
        scf.yield %c0 : i64
      } else {
        %found:2 = scf.while (%i = %c0, %cum = %z) : (i64, i64) -> (i64, i64) {
          %bpp = layout.addr %s, @dds::@bins[%i] : !llvm.ptr
          %v = func.call @dds_ld(%bpp) : (!llvm.ptr) -> i64
          %cum1 = arith.addi %cum, %v : i64
          %short = arith.cmpi ult, %cum1, %rank : i64
          %last = arith.subi %nb, %c1 : i64
          %room = arith.cmpi ult, %i, %last : i64
          %go = arith.andi %short, %room : i1
          scf.condition(%go) %i, %cum1 : i64, i64
        } do {
        ^bb0(%bi: i64, %bc: i64):
          %ni = arith.addi %bi, %c1 : i64
          scf.yield %ni, %bc : i64, i64
        }
        // 2 gamma^i / (gamma + 1) = 2^(i log2 gamma) * 2 / (gamma + 1).
        %lg = arith.constant 0.028854862672184987 : f64
        %scale = arith.constant 0.9900000000000001 : f64
        %half = arith.constant 0.5 : f64
        %fi = arith.uitofp %found#0 : i64 to f64
        %e = arith.mulf %fi, %lg : f64
        %p = math.exp2 %e : f64
        %est = arith.mulf %p, %scale : f64
        %est1 = arith.addf %est, %half : f64
        // Below 2^64 (the largest double that converts).
        %fmax = arith.constant 18446744073709549568.0 : f64
        %est2 = arith.minimumf %est1, %fmax : f64
        %iv = arith.fptoui %est2 : f64 to i64
        scf.yield %iv : i64
      }
      %q1 = arith.maxui %q, %lo : i64
      %q2 = arith.minui %q1, %hi : i64
      scf.yield %q2 : i64
    }
    return %r : i64
  }
}
