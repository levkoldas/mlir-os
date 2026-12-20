// Range set: the union of half-open ranges [lo, hi) of signed 64-bit
// values, kept as disjoint, non-adjacent ranges (touching or overlapping
// insertions merge).  It is the one range set of the system: TCP
// out-of-order reassembly (net/tcp_rbuf.mlir), QUIC received packet
// numbers (RFC 9000 §13.2.3) and QUIC stream acknowledgement,
// retransmission and reassembly ranges (net/quic/stream.mlir).
//
// Representation: two growable parallel arrays, the lo values and the hi
// values, both sorted (guest/layout/rangetree.mlir; ranges are disjoint, so
// sorting by lo sorts the hi values too).  Every lookup is the branch-free
// lower bound lb_lower (lib/sort/lowerbound.mlir) on one of the two
// arrays; keeping lo and hi apart halves the bytes each probe's cache line
// spends on the other bound.  A sorted array rather than a
// balanced tree (Linux keeps the TCP out-of-order queue in an rbtree,
// net/ipv4/tcp_input.c:tcp_data_queue_ofo): both workloads insert almost
// always at or near the top (sequence numbers and packet numbers grow), so
// the memmove behind an insertion is short in the common case, and a
// contiguous array searches with one cache miss per probe instead of one
// per node (Khuong & Morin, "Array Layouts for Comparison-Based
// Searching", ACM JEA 22, 2017).
//
// The array starts at min(limit, 8) entries and doubles up to `limit`.
// An insertion that needs one more entry when the set holds `limit` ranges,
// or when growing the array fails, applies the instance's policy:
//   RT_MERGE  the two neighbouring ranges with the smallest gap become one
//             (the set over-approximates: right for retransmission sets,
//             where resending acknowledged bytes is harmless)
//   RT_DROP   the lowest range is discarded (received packet numbers: the
//             oldest are no longer acknowledged)
//   RT_FAIL   the operation returns -1 and the set is unchanged (sets that
//             must be exact; TCP drops the segment)
//
// API (empty ranges, lo >= hi, are ignored):
//   rt_new(limit, policy) -> rt | null (out of memory); limit >= 1
//   rt_free(rt)                       null is ignored
//   rt_add(rt, lo, hi) -> 0 | -1      union with [lo, hi); -1: no entry free
//                                     under the policy, set unchanged
//   rt_remove(rt, lo, hi) -> 0 | -1   subtract [lo, hi); -1 only when a split
//                                     needs an entry the policy cannot free
//   rt_drop_below(rt, v)              subtract everything below v
//   rt_count(rt); rt_lo(rt, i); rt_hi(rt, i)   ranges in increasing order
//   rt_next(rt, x) -> first index whose range ends above x (count if none)
//   rt_end_from(rt, v) -> hi of the range containing v, else v
//   rt_contains(rt, v) -> i1
//   rt_covers(rt, lo, hi) -> i1       [lo, hi) lies inside one range
// Values in one set must differ by less than 2^63 (gaps are subtracted).
//
// Complexity (n ranges): lookups O(log n); rt_add / rt_remove /
// rt_drop_below O(log n) search plus an O(n - i) memmove for a change at
// index i; growth amortised O(1) per insertion; the merge policy scans the
// n - 1 gaps, O(n), only when the set is full.  Space 48 + 16 x cap bytes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @lb_lower(!llvm.ptr, i64, i64) -> i64

  //===-- entries -------------------------------------------------------===//

  func.func private @los(%rt: !llvm.ptr) -> !llvm.ptr {
    %a = layout.load %rt, @rangetree::@los : !llvm.ptr -> !llvm.ptr
    return %a : !llvm.ptr
  }
  func.func private @his(%rt: !llvm.ptr) -> !llvm.ptr {
    %a = layout.load %rt, @rangetree::@his : !llvm.ptr -> !llvm.ptr
    return %a : !llvm.ptr
  }
  func.func private @lo_at(%rt: !llvm.ptr, %i: i64) -> i64 {
    %a = func.call @los(%rt) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @hi_at(%rt: !llvm.ptr, %i: i64) -> i64 {
    %a = func.call @his(%rt) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @set_lo(%rt: !llvm.ptr, %i: i64, %v: i64) {
    %a = func.call @los(%rt) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @set_ent(%rt: !llvm.ptr, %i: i64, %lo: i64, %hi: i64) {
    func.call @set_lo(%rt, %i, %lo) : (!llvm.ptr, i64, i64) -> ()
    %a = func.call @his(%rt) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %hi, %p : i64, !llvm.ptr
    return
  }
  // Moves elements [from, n) of array a to start at index `to`.
  func.func private @shift_arr(%a: !llvm.ptr, %from: i64, %to: i64, %n: i64) {
    %c3 = arith.constant 3 : i64
    %cnt = arith.subi %n, %from : i64
    %src = llvm.getelementptr %a[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %dst = llvm.getelementptr %a[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %bytes = arith.shli %cnt, %c3 : i64
    %m = llvm.call @memmove(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }
  // Moves entries [from, n) to start at index `to`; the caller updates
  // the count.
  func.func private @shift(%rt: !llvm.ptr, %from: i64, %to: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %cnt = arith.subi %n, %from : i64
    %some = arith.cmpi sgt, %cnt, %c0 : i64
    %moved = arith.cmpi ne, %from, %to : i64
    %go = arith.andi %some, %moved : i1
    scf.if %go {
      %l = func.call @los(%rt) : (!llvm.ptr) -> !llvm.ptr
      func.call @shift_arr(%l, %from, %to, %n) : (!llvm.ptr, i64, i64, i64) -> ()
      %h = func.call @his(%rt) : (!llvm.ptr) -> !llvm.ptr
      func.call @shift_arr(%h, %from, %to, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }

  // First index whose key (hi when %by_hi, else lo) is above x, or at or
  // above x when %incl; count when none: the lower bound of x (incl) or
  // of x + 1 (nothing lies above the largest i64).
  func.func private @search(%rt: !llvm.ptr, %x: i64, %by_hi: i1, %incl: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %t = arith.constant true
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    %l = func.call @los(%rt) : (!llvm.ptr) -> !llvm.ptr
    %h = func.call @his(%rt) : (!llvm.ptr) -> !llvm.ptr
    %a = arith.select %by_hi, %h, %l : !llvm.ptr
    %strict = arith.xori %incl, %t : i1
    %top = arith.cmpi eq, %x, %max : i64
    %none = arith.andi %strict, %top : i1
    %r = scf.if %none -> (i64) {
      scf.yield %n : i64
    } else {
      %x1 = arith.addi %x, %c1 : i64
      %key = arith.select %incl, %x, %x1 : i64
      %i = llvm.call @lb_lower(%a, %n, %key) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %i : i64
    }
    return %r : i64
  }

  //===-- capacity ------------------------------------------------------===//

  // Makes room for one more entry by growing the array (doubling, capped
  // at limit); false when the set is at its limit or allocation failed.
  func.func private @reserve(%rt: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    %cap = layout.load %rt, @rangetree::@cap : !llvm.ptr -> i64
    %lim = layout.load %rt, @rangetree::@limit : !llvm.ptr -> i64
    %free = arith.cmpi slt, %n, %cap : i64
    %r = scf.if %free -> (i1) {
      scf.yield %t : i1
    } else {
      %grow = arith.cmpi slt, %cap, %lim : i64
      %g = scf.if %grow -> (i1) {
        %dbl = arith.shli %cap, %c1 : i64
        %ncap = arith.minsi %dbl, %lim : i64
        %c4 = arith.constant 4 : i64
        %bytes = arith.shli %ncap, %c4 : i64
        %na = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %na, %null : !llvm.ptr
        scf.if %ok {
          %c3 = arith.constant 3 : i64
          %ol = func.call @los(%rt) : (!llvm.ptr) -> !llvm.ptr
          %oh = func.call @his(%rt) : (!llvm.ptr) -> !llvm.ptr
          %nh = llvm.getelementptr %na[%ncap] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %used = arith.shli %n, %c3 : i64
          %m = llvm.call @memcpy(%na, %ol, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %m2 = llvm.call @memcpy(%nh, %oh, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%ol) : (!llvm.ptr) -> ()
          layout.store %na, %rt, @rangetree::@los : !llvm.ptr, !llvm.ptr
          layout.store %nh, %rt, @rangetree::@his : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %rt, @rangetree::@cap : i64, !llvm.ptr
        }
        scf.yield %ok : i1
      } else {
        scf.yield %f : i1
      }
      scf.yield %g : i1
    }
    return %r : i1
  }

  // Frees one entry of a set that cannot grow, by its policy; false for
  // RT_FAIL (or too few ranges to merge or drop).
  func.func private @evict(%rt: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant true
    %f = arith.constant false
    %max = arith.constant 9223372036854775807 : i64
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    %pol = layout.load %rt, @rangetree::@policy : !llvm.ptr -> i64
    %kdrop = layout.constant @RT_DROP
    %kmerge = layout.constant @RT_MERGE
    %isdrop = arith.cmpi eq, %pol, %kdrop : i64
    %ismerge = arith.cmpi eq, %pol, %kmerge : i64
    %one = arith.cmpi sge, %n, %c1 : i64
    %two = arith.cmpi sge, %n, %c2 : i64
    %candrop = arith.andi %isdrop, %one : i1
    %canmerge = arith.andi %ismerge, %two : i1
    %r = scf.if %candrop -> (i1) {
      func.call @shift(%rt, %c1, %c0, %n) : (!llvm.ptr, i64, i64, i64) -> ()
      %n1 = arith.subi %n, %c1 : i64
      layout.store %n1, %rt, @rangetree::@count : i64, !llvm.ptr
      scf.yield %t : i1
    } else {
      %m = scf.if %canmerge -> (i1) {
        // Smallest gap: between entries k and k + 1.
        %last = arith.subi %n, %c1 : i64
        %best:2 = scf.for %k = %c0 to %last step %c1 iter_args(%bk = %c0, %bg = %max) -> (i64, i64) : i64 {
          %k1 = arith.addi %k, %c1 : i64
          %h = func.call @hi_at(%rt, %k) : (!llvm.ptr, i64) -> i64
          %l = func.call @lo_at(%rt, %k1) : (!llvm.ptr, i64) -> i64
          %g = arith.subi %l, %h : i64
          %better = arith.cmpi slt, %g, %bg : i64
          %nk = arith.select %better, %k, %bk : i64
          %ng = arith.select %better, %g, %bg : i64
          scf.yield %nk, %ng : i64, i64
        }
        %b1 = arith.addi %best#0, %c1 : i64
        %lo = func.call @lo_at(%rt, %best#0) : (!llvm.ptr, i64) -> i64
        %hi = func.call @hi_at(%rt, %b1) : (!llvm.ptr, i64) -> i64
        func.call @set_ent(%rt, %best#0, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> ()
        %b2 = arith.addi %best#0, %c2 : i64
        func.call @shift(%rt, %b2, %b1, %n) : (!llvm.ptr, i64, i64, i64) -> ()
        %n1 = arith.subi %n, %c1 : i64
        layout.store %n1, %rt, @rangetree::@count : i64, !llvm.ptr
        scf.yield %t : i1
      } else {
        scf.yield %f : i1
      }
      scf.yield %m : i1
    }
    return %r : i1
  }

  //===-- API -----------------------------------------------------------===//

  func.func @rt_new(%limit: i64, %policy: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lim = arith.maxsi %limit, %c1 : i64
    %cap = arith.minsi %lim, %c8 : i64
    %hsz = layout.size @rangetree
    %rt = llvm.call @alloc(%hsz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %rt, %null : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      %c4 = arith.constant 4 : i64
      %bytes = arith.shli %cap, %c4 : i64
      %arr = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %aok = llvm.icmp "ne" %arr, %null : !llvm.ptr
      %rr = scf.if %aok -> (!llvm.ptr) {
        %hs = llvm.getelementptr %arr[%cap] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        layout.store %arr, %rt, @rangetree::@los : !llvm.ptr, !llvm.ptr
        layout.store %hs, %rt, @rangetree::@his : !llvm.ptr, !llvm.ptr
        layout.store %c0, %rt, @rangetree::@count : i64, !llvm.ptr
        layout.store %cap, %rt, @rangetree::@cap : i64, !llvm.ptr
        layout.store %lim, %rt, @rangetree::@limit : i64, !llvm.ptr
        layout.store %policy, %rt, @rangetree::@policy : i64, !llvm.ptr
        scf.yield %rt : !llvm.ptr
      } else {
        llvm.call @free(%rt) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @rt_free(%rt: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %rt, %null : !llvm.ptr
    scf.if %some {
      %arr = func.call @los(%rt) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
      llvm.call @free(%rt) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @rt_count(%rt: !llvm.ptr) -> i64 {
    %v = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rt_lo(%rt: !llvm.ptr, %i: i64) -> i64 {
    %v = func.call @lo_at(%rt, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func @rt_hi(%rt: !llvm.ptr, %i: i64) -> i64 {
    %v = func.call @hi_at(%rt, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func @rt_next(%rt: !llvm.ptr, %x: i64) -> i64 {
    %t = arith.constant true
    %f = arith.constant false
    %i = func.call @search(%rt, %x, %t, %f) : (!llvm.ptr, i64, i1, i1) -> i64
    return %i : i64
  }

  func.func @rt_add(%rt: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %empty = arith.cmpi sge, %lo, %hi : i64
    cf.cond_br %empty, ^done, ^go
  ^done:
    return %c0 : i64
  ^go:
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    // Entries i..j-1 overlap or touch [lo, hi): hi_k >= lo and lo_k <= hi.
    %i = func.call @search(%rt, %lo, %t, %t) : (!llvm.ptr, i64, i1, i1) -> i64
    %j = func.call @search(%rt, %hi, %f, %f) : (!llvm.ptr, i64, i1, i1) -> i64
    %none = arith.cmpi eq, %i, %j : i64
    cf.cond_br %none, ^insert, ^merge
  ^merge:
    %li = func.call @lo_at(%rt, %i) : (!llvm.ptr, i64) -> i64
    %jl = arith.subi %j, %c1 : i64
    %hj = func.call @hi_at(%rt, %jl) : (!llvm.ptr, i64) -> i64
    %nlo = arith.minsi %lo, %li : i64
    %nhi = arith.maxsi %hi, %hj : i64
    func.call @set_ent(%rt, %i, %nlo, %nhi) : (!llvm.ptr, i64, i64, i64) -> ()
    %i1 = arith.addi %i, %c1 : i64
    func.call @shift(%rt, %j, %i1, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %gone = arith.subi %j, %i1 : i64
    %nn = arith.subi %n, %gone : i64
    layout.store %nn, %rt, @rangetree::@count : i64, !llvm.ptr
    return %c0 : i64
  ^insert:
    %room = func.call @reserve(%rt) : (!llvm.ptr) -> i1
    cf.cond_br %room, ^place, ^evict
  ^evict:
    // Eviction renumbers the entries: search again.
    %ok = func.call @evict(%rt) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^retry, ^fail
  ^retry:
    %r = func.call @rt_add(%rt, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  ^fail:
    return %m1 : i64
  ^place:
    %i2 = arith.addi %i, %c1 : i64
    func.call @shift(%rt, %i, %i2, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_ent(%rt, %i, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> ()
    %n2 = arith.addi %n, %c1 : i64
    layout.store %n2, %rt, @rangetree::@count : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @rt_remove(%rt: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %empty = arith.cmpi sge, %lo, %hi : i64
    cf.cond_br %empty, ^done, ^go
  ^done:
    return %c0 : i64
  ^go:
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    // Entries i..j-1 overlap [lo, hi): hi_k > lo and lo_k < hi.
    %i = func.call @search(%rt, %lo, %t, %f) : (!llvm.ptr, i64, i1, i1) -> i64
    %j = func.call @search(%rt, %hi, %f, %t) : (!llvm.ptr, i64, i1, i1) -> i64
    %none = arith.cmpi sge, %i, %j : i64
    cf.cond_br %none, ^done, ^cut
  ^cut:
    %li = func.call @lo_at(%rt, %i) : (!llvm.ptr, i64) -> i64
    %jl = arith.subi %j, %c1 : i64
    %hj = func.call @hi_at(%rt, %jl) : (!llvm.ptr, i64) -> i64
    %keepl = arith.cmpi slt, %li, %lo : i64
    %keepr = arith.cmpi sgt, %hj, %hi : i64
    %both = arith.andi %keepl, %keepr : i1
    %span = arith.subi %j, %i : i64
    %single = arith.cmpi eq, %span, %c1 : i64
    %split = arith.andi %both, %single : i1
    cf.cond_br %split, ^split, ^trim
  ^split:
    // One range [li, hj) loses its middle: it needs one more entry.
    %room = func.call @reserve(%rt) : (!llvm.ptr) -> i1
    cf.cond_br %room, ^dosplit, ^evict
  ^evict:
    %ok = func.call @evict(%rt) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^retry, ^fail
  ^retry:
    %r = func.call @rt_remove(%rt, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  ^fail:
    return %m1 : i64
  ^dosplit:
    %i1 = arith.addi %i, %c1 : i64
    %i2 = arith.addi %i, %c2 : i64
    func.call @shift(%rt, %i1, %i2, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_ent(%rt, %i, %li, %lo) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_ent(%rt, %i1, %hi, %hj) : (!llvm.ptr, i64, i64, i64) -> ()
    %n2 = arith.addi %n, %c1 : i64
    layout.store %n2, %rt, @rangetree::@count : i64, !llvm.ptr
    return %c0 : i64
  ^trim:
    // Keep the left part of entry i and the right part of entry j-1;
    // everything in between goes.
    %kl = arith.extui %keepl : i1 to i64
    %kr = arith.extui %keepr : i1 to i64
    %w = arith.addi %i, %kl : i64
    scf.if %keepl {
      func.call @set_ent(%rt, %i, %li, %lo) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    scf.if %keepr {
      func.call @set_ent(%rt, %w, %hi, %hj) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %w2 = arith.addi %w, %kr : i64
    func.call @shift(%rt, %j, %w2, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %removed = arith.subi %j, %w2 : i64
    %nn = arith.subi %n, %removed : i64
    layout.store %nn, %rt, @rangetree::@count : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @rt_drop_below(%rt: !llvm.ptr, %v: i64) {
    %c0 = arith.constant 0 : i64
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    // Entries before i end at or below v; entry i may start below v.
    %i = func.call @rt_next(%rt, %v) : (!llvm.ptr, i64) -> i64
    %in = arith.cmpi slt, %i, %n : i64
    scf.if %in {
      %l = func.call @lo_at(%rt, %i) : (!llvm.ptr, i64) -> i64
      %below = arith.cmpi slt, %l, %v : i64
      scf.if %below {
        func.call @set_lo(%rt, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    func.call @shift(%rt, %i, %c0, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    %nn = arith.subi %n, %i : i64
    layout.store %nn, %rt, @rangetree::@count : i64, !llvm.ptr
    return
  }

  func.func @rt_end_from(%rt: !llvm.ptr, %v: i64) -> i64 {
    %n = layout.load %rt, @rangetree::@count : !llvm.ptr -> i64
    %i = func.call @rt_next(%rt, %v) : (!llvm.ptr, i64) -> i64
    %in = arith.cmpi slt, %i, %n : i64
    %r = scf.if %in -> (i64) {
      %l = func.call @lo_at(%rt, %i) : (!llvm.ptr, i64) -> i64
      %h = func.call @hi_at(%rt, %i) : (!llvm.ptr, i64) -> i64
      %inside = arith.cmpi sle, %l, %v : i64
      %e = arith.select %inside, %h, %v : i64
      scf.yield %e : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @rt_contains(%rt: !llvm.ptr, %v: i64) -> i1 {
    %e = func.call @rt_end_from(%rt, %v) : (!llvm.ptr, i64) -> i64
    %c = arith.cmpi sgt, %e, %v : i64
    return %c : i1
  }

  func.func @rt_covers(%rt: !llvm.ptr, %lo: i64, %hi: i64) -> i1 {
    %empty = arith.cmpi sge, %lo, %hi : i64
    %e = func.call @rt_end_from(%rt, %lo) : (!llvm.ptr, i64) -> i64
    %c = arith.cmpi sge, %e, %hi : i64
    %r = arith.ori %empty, %c : i1
    return %r : i1
  }
}
