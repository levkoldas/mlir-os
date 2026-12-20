// KLL quantile sketch: rank-error quantiles of a u64 stream in bounded
// memory (Z. Karnin, K. Lang, E. Liberty, "Optimal Quantile Approximation
// in Streams", FOCS 2016), in the practical form of Apache DataSketches'
// KllSketch (one compactor per level, capacities from the top down).
//
// Compactors.  Level h holds items of weight 2^h.  With H levels, level h
// has capacity max(KLL_M, round(k c^(H-1-h))), k = KLL_K = 256, c = 2/3,
// KLL_M = 8: the top level k, each level below 2/3 of the one above, so
// the total is below 3k + KLL_M H.  When the items held reach the total
// capacity, the lowest level at or above its capacity is compacted: it is
// sorted (levels >= 1 are kept sorted; level 0 is an unsorted buffer), an
// odd item is kept, and of the remaining 2p sorted items those at a random
// offset o in {0, 1} (pcg32, lib/math/pcg32.mlir), o, o + 2, ..., move up
// one level with twice the weight, merged into its sorted items; the total
// weight is unchanged.  Compacting the top level adds a level.  The random
// offset makes each compaction's rank error zero-mean, so errors add up as
// a random walk instead of linearly.
//
// Storage.  One array of KLL_ITEMS = 1184 items (the largest total
// capacity for <= KLL_MAX_LEVELS levels), level h = items[lvl[h],
// lvl[h + 1]), lvl[H] = KLL_ITEMS, free space below lvl[0]: an insertion
// takes the slot below level 0.  A compaction works in place: the promoted
// items are packed to the bottom of their level (ascending, never
// overtaking an unread item), then forward-merged with the next level into
// the space that ends where that level ends, and the lower levels slide up
// over the freed space.  No allocation after kll_init.
//
// Queries.  rank(x) = sum over levels of 2^h times the number of items <=
// x (binary search per sorted level; level 0 is sorted first).  The
// quantile of rank r = max(1, ceil(n permille / 1000)) is the smallest
// integer x in [min, max] with rank(x) >= r, found by binary search on x
// (64 steps).  Rank error: with probability 1 - delta, |rank(x) - true
// rank| <= eps n with eps = O(sqrt(log(1/delta)) / k) (paper, Theorem 1);
// for k = 256 DataSketches measures eps = 1.3% at 99% confidence for any
// two-sided query (KllSketch.getNormalizedRankError(256, true)).
//
// API (s: a @kll block, guest/layout/sketch.mlir, owned by one writer; the
// caller serialises queries with writes):
//   kll_init(s, seed)                empty sketch, compaction coins from
//                                    pcg32 seeded with seed
//   kll_add(s, x)                    adds x (u64)
//   kll_count(s) -> n                values added
//   kll_quantile(s, permille) -> x | -1 (empty); permille >= 1000 is the
//       exact maximum, 0 the exact minimum.  Sorts level 0 in place.
// Complexity: kll_add amortised O(log k) (each item is compacted O(1)
// times per level on average, a compaction sorts level 0 in O(k log k) and
// merges in O(k)); kll_quantile O(64 H log k + k log k).  Space: 10024
// bytes per sketch.
module {
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.func @pcg32_seed(!llvm.ptr, i64, i64)
  llvm.func @pcg32_step(!llvm.ptr) -> i64

  func.func private @kll_lvl(%s: !llvm.ptr, %h: i64) -> i64 {
    %p = layout.addr %s, @kll::@lvl[%h] : !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @kll_set_lvl(%s: !llvm.ptr, %h: i64, %v: i64) {
    %p = layout.addr %s, @kll::@lvl[%h] : !llvm.ptr
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  func.func private @kll_item(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %s, @kll::@items[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Capacity of level h of H: max(KLL_M, round(KLL_K (2/3)^(H-1-h))).
  func.func private @kll_cap(%nlev: i64, %h: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c30 = arith.constant 30 : i64
    %k = layout.constant @KLL_K
    %m = layout.constant @KLL_M
    %top = arith.subi %nlev, %c1 : i64
    %d = arith.subi %top, %h : i64
    %deep = arith.cmpi ugt, %d, %c30 : i64
    %r = scf.if %deep -> (i64) {
      scf.yield %m : i64
    } else {
      // k 2^d / 3^d rounded; k 2^30 and 3^30 fit in 63 bits.
      %pw:2 = scf.for %i = %c1 to %d step %c1 iter_args(%a = %c2, %b = %c3) -> (i64, i64) : i64 {
        %a1 = arith.muli %a, %c2 : i64
        %b1 = arith.muli %b, %c3 : i64
        scf.yield %a1, %b1 : i64, i64
      }
      %zero = arith.constant 0 : i64
      %d0 = arith.cmpi eq, %d, %zero : i64
      %two = arith.select %d0, %c1, %pw#0 : i64
      %three = arith.select %d0, %c1, %pw#1 : i64
      %num = arith.muli %k, %two : i64
      %half = arith.shrui %three, %c1 : i64
      %num1 = arith.addi %num, %half : i64
      %q = arith.divui %num1, %three : i64
      %v = arith.maxui %q, %m : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @kll_init(%s: !llvm.ptr, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %items = layout.constant @KLL_ITEMS
    layout.store %c0, %s, @kll::@n : i64, !llvm.ptr
    layout.store %c0, %s, @kll::@min : i64, !llvm.ptr
    layout.store %c0, %s, @kll::@max : i64, !llvm.ptr
    layout.store %c1, %s, @kll::@levels : i64, !llvm.ptr
    func.call @kll_set_lvl(%s, %c0, %items) : (!llvm.ptr, i64, i64) -> ()
    func.call @kll_set_lvl(%s, %c1, %items) : (!llvm.ptr, i64, i64) -> ()
    %rng = layout.addr %s, @kll::@rng : !llvm.ptr
    %stream = arith.constant 1442695040888963407 : i64
    llvm.call @pcg32_seed(%rng, %seed, %stream) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @kll_count(%s: !llvm.ptr) -> i64 {
    %n = layout.load %s, @kll::@n : !llvm.ptr -> i64
    return %n : i64
  }

  // Compacts level h (not the top level, at least 2 items).
  func.func private @kll_compact(%s: !llvm.ptr, %h: i64) {
    %true_c = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %h1 = arith.addi %h, %c1 : i64
    %h2 = arith.addi %h, %c2 : i64
    %a = func.call @kll_lvl(%s, %h) : (!llvm.ptr, i64) -> i64
    %b = func.call @kll_lvl(%s, %h1) : (!llvm.ptr, i64) -> i64
    %c = func.call @kll_lvl(%s, %h2) : (!llvm.ptr, i64) -> i64
    %size = arith.subi %b, %a : i64
    %isz = arith.cmpi eq, %h, %c0 : i64
    scf.if %isz {
      %p = func.call @kll_item(%s, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @sort_u64(%p, %size) : (!llvm.ptr, i64) -> ()
    }
    %odd = arith.andi %size, %c1 : i64
    %keepp = func.call @kll_item(%s, %a) : (!llvm.ptr, i64) -> !llvm.ptr
    %keep = llvm.load %keepp : !llvm.ptr -> i64
    %a1 = arith.addi %a, %odd : i64
    %even = arith.subi %size, %odd : i64
    %p = arith.shrui %even, %c1 : i64
    %rng = layout.addr %s, @kll::@rng : !llvm.ptr
    %coin = llvm.call @pcg32_step(%rng) : (!llvm.ptr) -> i64
    %o = arith.andi %coin, %c1 : i64
    // Pack items a1 + o + 2i to a1 + i, ascending.
    scf.for %i = %c0 to %p step %c1 : i64 {
      %i2 = arith.shli %i, %c1 : i64
      %src0 = arith.addi %a1, %o : i64
      %src = arith.addi %src0, %i2 : i64
      %dst = arith.addi %a1, %i : i64
      %sp = func.call @kll_item(%s, %src) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %sp : !llvm.ptr -> i64
      %dp = func.call @kll_item(%s, %dst) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %dp : i64, !llvm.ptr
    }
    // Forward merge of [a1, a1 + p) and level h + 1 = [b, c) into
    // [a1 + p, c): the write index a1 + p + i + j never passes b + j.
    %aend = arith.addi %a1, %p : i64
    %q = arith.subi %c, %b : i64
    %total = arith.addi %p, %q : i64
    %fin:2 = scf.for %w = %c0 to %total step %c1 iter_args(%i = %c0, %j = %c0) -> (i64, i64) : i64 {
      %ai = arith.addi %a1, %i : i64
      %bj = arith.addi %b, %j : i64
      %aleft = arith.cmpi ult, %i, %p : i64
      %bleft = arith.cmpi ult, %j, %q : i64
      %aic = arith.minui %ai, %aend : i64
      %aic1 = arith.subi %aic, %c1 : i64
      %aidx = arith.select %aleft, %ai, %aic1 : i64
      %last = arith.subi %c, %c1 : i64
      %bidx = arith.select %bleft, %bj, %last : i64
      %ap = func.call @kll_item(%s, %aidx) : (!llvm.ptr, i64) -> !llvm.ptr
      %bp = func.call @kll_item(%s, %bidx) : (!llvm.ptr, i64) -> !llvm.ptr
      %av = llvm.load %ap : !llvm.ptr -> i64
      %bv = llvm.load %bp : !llvm.ptr -> i64
      %ale = arith.cmpi ule, %av, %bv : i64
      %bnone = arith.xori %bleft, %true_c : i1
      %takea0 = arith.andi %aleft, %ale : i1
      %takea1 = arith.andi %aleft, %bnone : i1
      %takea = arith.ori %takea0, %takea1 : i1
      %v = arith.select %takea, %av, %bv : i64
      %wi = arith.addi %aend, %w : i64
      %wp = func.call @kll_item(%s, %wi) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %wp : i64, !llvm.ptr
      %ti = arith.extui %takea : i1 to i64
      %i1 = arith.addi %i, %ti : i64
      %nt = arith.xori %takea, %true_c : i1
      %tj = arith.extui %nt : i1 to i64
      %j1 = arith.addi %j, %tj : i64
      scf.yield %i1, %j1 : i64, i64
    }
    // Level h keeps the odd item just below level h + 1; the levels below
    // slide up by p.
    %newb = arith.addi %a1, %p : i64
    %newa = arith.subi %newb, %odd : i64
    %hasodd = arith.cmpi ne, %odd, %c0 : i64
    scf.if %hasodd {
      %kp = func.call @kll_item(%s, %newa) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %keep, %kp : i64, !llvm.ptr
    }
    %base = func.call @kll_lvl(%s, %c0) : (!llvm.ptr, i64) -> i64
    %below = arith.subi %a, %base : i64
    scf.for %t = %c0 to %below step %c1 : i64 {
      %from0 = arith.subi %a, %c1 : i64
      %from = arith.subi %from0, %t : i64
      %to = arith.addi %from, %p : i64
      %fp = func.call @kll_item(%s, %from) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %fp : !llvm.ptr -> i64
      %tp = func.call @kll_item(%s, %to) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %tp : i64, !llvm.ptr
    }
    scf.for %l = %c0 to %h step %c1 : i64 {
      %v = func.call @kll_lvl(%s, %l) : (!llvm.ptr, i64) -> i64
      %v1 = arith.addi %v, %p : i64
      func.call @kll_set_lvl(%s, %l, %v1) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @kll_set_lvl(%s, %h, %newa) : (!llvm.ptr, i64, i64) -> ()
    func.call @kll_set_lvl(%s, %h1, %newb) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Makes room for one item: when the items fill the total capacity,
  // compacts the lowest level at or over its capacity (adding a level
  // when that is the top one).
  func.func private @kll_room(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %items = layout.constant @KLL_ITEMS
    %nlev = layout.load %s, @kll::@levels : !llvm.ptr -> i64
    %base = func.call @kll_lvl(%s, %c0) : (!llvm.ptr, i64) -> i64
    %held = arith.subi %items, %base : i64
    %total = scf.for %h = %c0 to %nlev step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %cap = func.call @kll_cap(%nlev, %h) : (i64, i64) -> i64
      %a = arith.addi %acc, %cap : i64
      scf.yield %a : i64
    }
    %full = arith.cmpi uge, %held, %total : i64
    scf.if %full {
      %h = scf.while (%l = %c0) : (i64) -> i64 {
        %lo = func.call @kll_lvl(%s, %l) : (!llvm.ptr, i64) -> i64
        %l1 = arith.addi %l, %c1 : i64
        %hi = func.call @kll_lvl(%s, %l1) : (!llvm.ptr, i64) -> i64
        %sz = arith.subi %hi, %lo : i64
        %cap = func.call @kll_cap(%nlev, %l) : (i64, i64) -> i64
        %under = arith.cmpi ult, %sz, %cap : i64
        scf.condition(%under) %l : i64
      } do {
      ^bb0(%bl: i64):
        %n = arith.addi %bl, %c1 : i64
        scf.yield %n : i64
      }
      %top = arith.subi %nlev, %c1 : i64
      %grow = arith.cmpi eq, %h, %top : i64
      scf.if %grow {
        %nl = arith.addi %nlev, %c1 : i64
        layout.store %nl, %s, @kll::@levels : i64, !llvm.ptr
        func.call @kll_set_lvl(%s, %nl, %items) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @kll_compact(%s, %h) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @kll_add(%s: !llvm.ptr, %x: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @kll_room(%s) : (!llvm.ptr) -> ()
    %base = func.call @kll_lvl(%s, %c0) : (!llvm.ptr, i64) -> i64
    %nb = arith.subi %base, %c1 : i64
    %p = func.call @kll_item(%s, %nb) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %x, %p : i64, !llvm.ptr
    func.call @kll_set_lvl(%s, %c0, %nb) : (!llvm.ptr, i64, i64) -> ()
    %n = layout.load %s, @kll::@n : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %mn = layout.load %s, @kll::@min : !llvm.ptr -> i64
    %mx = layout.load %s, @kll::@max : !llvm.ptr -> i64
    %mn1 = arith.minui %mn, %x : i64
    %mx1 = arith.maxui %mx, %x : i64
    %mn2 = arith.select %empty, %x, %mn1 : i64
    %mx2 = arith.select %empty, %x, %mx1 : i64
    layout.store %mn2, %s, @kll::@min : i64, !llvm.ptr
    layout.store %mx2, %s, @kll::@max : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %s, @kll::@n : i64, !llvm.ptr
    return
  }

  // Number of items <= x in the sorted run items[lo, hi).
  func.func private @kll_upper(%s: !llvm.ptr, %lo: i64, %hi: i64, %x: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r:2 = scf.while (%l = %lo, %h = %hi) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %l, %h : i64
      scf.condition(%more) %l, %h : i64, i64
    } do {
    ^bb0(%bl: i64, %bh: i64):
      %d = arith.subi %bh, %bl : i64
      %half = arith.shrui %d, %c1 : i64
      %mid = arith.addi %bl, %half : i64
      %mp = func.call @kll_item(%s, %mid) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %mp : !llvm.ptr -> i64
      %le = arith.cmpi ule, %v, %x : i64
      %mid1 = arith.addi %mid, %c1 : i64
      %nl = arith.select %le, %mid1, %bl : i64
      %nh = arith.select %le, %bh, %mid : i64
      scf.yield %nl, %nh : i64, i64
    }
    %cnt = arith.subi %r#0, %lo : i64
    return %cnt : i64
  }

  // Estimated rank of x: the weight of the items <= x.
  func.func private @kll_rank(%s: !llvm.ptr, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nlev = layout.load %s, @kll::@levels : !llvm.ptr -> i64
    %r = scf.for %h = %c0 to %nlev step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lo = func.call @kll_lvl(%s, %h) : (!llvm.ptr, i64) -> i64
      %h1 = arith.addi %h, %c1 : i64
      %hi = func.call @kll_lvl(%s, %h1) : (!llvm.ptr, i64) -> i64
      %cnt = func.call @kll_upper(%s, %lo, %hi, %x) : (!llvm.ptr, i64, i64, i64) -> i64
      %w = arith.shli %cnt, %h : i64
      %a = arith.addi %acc, %w : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  func.func @kll_quantile(%s: !llvm.ptr, %permille: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c999 = arith.constant 999 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.load %s, @kll::@n : !llvm.ptr -> i64
    %lo = layout.load %s, @kll::@min : !llvm.ptr -> i64
    %hi = layout.load %s, @kll::@max : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %exact = arith.cmpi uge, %permille, %c1000 : i64
    %least = arith.cmpi eq, %permille, %c0 : i64
    %ends = arith.ori %exact, %least : i1
    %direct = arith.ori %empty, %ends : i1
    %r = scf.if %direct -> (i64) {
      %e = arith.select %exact, %hi, %lo : i64
      %v = arith.select %empty, %cm1, %e : i64
      scf.yield %v : i64
    } else {
      %b0 = func.call @kll_lvl(%s, %c0) : (!llvm.ptr, i64) -> i64
      %b1 = func.call @kll_lvl(%s, %c1) : (!llvm.ptr, i64) -> i64
      %n0 = arith.subi %b1, %b0 : i64
      %p0 = func.call @kll_item(%s, %b0) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @sort_u64(%p0, %n0) : (!llvm.ptr, i64) -> ()
      // rank = ceil(n * permille / 1000) without overflow: n = 1000 a + b.
      %a = arith.divui %n, %c1000 : i64
      %b = arith.remui %n, %c1000 : i64
      %ap = arith.muli %a, %permille : i64
      %bp = arith.muli %b, %permille : i64
      %bp1 = arith.addi %bp, %c999 : i64
      %bq = arith.divui %bp1, %c1000 : i64
      %rank0 = arith.addi %ap, %bq : i64
      %rank = arith.maxui %rank0, %c1 : i64
      %fin:2 = scf.while (%l = %lo, %h = %hi) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %l, %h : i64
        scf.condition(%more) %l, %h : i64, i64
      } do {
      ^bb0(%bl: i64, %bh: i64):
        %d = arith.subi %bh, %bl : i64
        %half = arith.shrui %d, %c1 : i64
        %mid = arith.addi %bl, %half : i64
        %rk = func.call @kll_rank(%s, %mid) : (!llvm.ptr, i64) -> i64
        %enough = arith.cmpi uge, %rk, %rank : i64
        %mid1 = arith.addi %mid, %c1 : i64
        %nl = arith.select %enough, %bl, %mid1 : i64
        %nh = arith.select %enough, %mid, %bh : i64
        scf.yield %nl, %nh : i64, i64
      }
      scf.yield %fin#0 : i64
    }
    return %r : i64
  }
}
