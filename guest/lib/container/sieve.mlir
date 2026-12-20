// SIEVE cache eviction over i64 keys (Yazhuo Zhang, Juncheng Yang, Yao
// Yue, Ymir Vigfusson, K. V. Rashmi, "SIEVE is Simpler than LRU: an
// Efficient Turn-Key Eviction Algorithm for Web Caches", NSDI 2024,
// Algorithm 1).  One FIFO queue of resident keys, newest at the head, each
// with a visited bit, plus a hand:
//   hit   -> sets the key's visited bit; the queue is not reordered
//   miss  -> when full, evicts one key (below); the key enters at the head
//            with visited clear
//   evict -> starting at the hand (the tail when the hand is unset) and
//            moving toward the head, clears visited bits and evicts the
//            first unvisited key; past the head the hand wraps to the tail.
//            The hand is left at the evicted key's newer neighbour (unset
//            when it was the head) and persists across evictions.
// Survivors keep their queue position, so hot keys settle at the old end
// while one-hit wonders entering at the head are swept out quickly.
//
// Keys are located through a hashmap (lib/container/hashmap.mlir) from key
// to node slot, created for cap keys and never holding more, so it never
// allocates after sieve_create (tombstones are purged in place).  Nodes
// live in one array of `cap` @sieve_node entries {key, visited, older,
// newer} linked by slot index (-1 = none); an evicted node's slot is
// reused by the key that caused the eviction, so no free list is needed.
//
// Eviction reporting: every evicted key is passed to the optional callback
// fn(ctx, key) after the instance has forgotten it (an access to it inside
// the callback would miss).  The callback runs inside sieve_access and
// must not call back into the same instance.
//
// Records: @sieve and @sieve_node (guest/layout/cachepol.mlir).
//
// API (same shape as lib/container/s3fifo.mlir; every operation takes the
// instance first):
//   sieve_create(capacity) -> ptr     capacity in [1, 2^40]; null otherwise
//                                     or when out of memory
//   sieve_destroy(self)
//   sieve_access(self, key) -> i64    1 hit; 0 miss (the key is then
//                                     inserted, evicting one key when full)
//   sieve_set_evict(self, fn, ctx)    installs the eviction callback (null fn
//                                     disables it); keys cached = misses -
//                                     keys reported (<= capacity)
//   sieve_victim(self, out) -> i64    1 with *out = the key the next
//                                     insertion would evict (the hand is
//                                     left on it), 0 when not full
//   sieve_flag(self, key) -> ptr      the key's visited word (an i64), null
//                                     when absent: a hit may store 1 there
//                                     atomically without the caller's lock
//                                     (store/cache.mlir's lock-free hits);
//                                     visited words are read and written
//                                     atomically
//
// Complexity: sieve_access and sieve_victim O(1) expected amortised (a
// sweep clears at most cap visited bits, each set by an earlier hit).
// Space: 32 cap + the hashmap (17 bytes per slot, slots < 2.6 cap) + 72
// bytes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64

  // Node `slot`.
  func.func private @sv_node(%self: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %nodes = layout.load %self, @sieve::@nodes : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @sieve_node
    %o = arith.muli %slot, %sz : i64
    %p = llvm.getelementptr %nodes[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Visited word of node `slot`: atomic (sieve_flag hands its address to
  // callers that set it without the instance's lock).
  func.func private @sv_vget(%self: !llvm.ptr, %slot: i64) -> i64 {
    %n = func.call @sv_node(%self, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %n, @sieve_node::@visited atomic monotonic : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sv_vset(%self: !llvm.ptr, %slot: i64, %v: i64) {
    %n = func.call @sv_node(%self, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %v, %n, @sieve_node::@visited atomic monotonic : i64, !llvm.ptr
    return
  }

  // Passes an evicted key to the eviction callback, if any.
  func.func private @sv_report(%self: !llvm.ptr, %key: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %fn = layout.load %self, @sieve::@evfn : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %self, @sieve::@evctx : !llvm.ptr -> !llvm.ptr
    %set = llvm.icmp "ne" %fn, %null : !llvm.ptr
    scf.if %set {
      llvm.call %fn(%ctx, %key) : !llvm.ptr, (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Runs the hand from its position (the tail when unset) towards the
  // head, wrapping to the tail, clearing visited bits up to the first
  // unvisited node, which it returns.  The queue is not empty.
  func.func private @sv_sweep(%self: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %nil = arith.constant -1 : i64
    %tail = layout.load %self, @sieve::@tail : !llvm.ptr -> i64
    %hand = layout.load %self, @sieve::@hand : !llvm.ptr -> i64
    %unset = arith.cmpi eq, %hand, %nil : i64
    %h0 = arith.select %unset, %tail, %hand : i64
    %victim = scf.while (%h = %h0) : (i64) -> i64 {
      %v = func.call @sv_vget(%self, %h) : (!llvm.ptr, i64) -> i64
      %vis = arith.cmpi ne, %v, %c0 : i64
      scf.condition(%vis) %h : i64
    } do {
    ^bb0(%hj: i64):
      func.call @sv_vset(%self, %hj, %c0) : (!llvm.ptr, i64, i64) -> ()
      %nd = func.call @sv_node(%self, %hj) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = layout.load %nd, @sieve_node::@newer : !llvm.ptr -> i64
      %past = arith.cmpi eq, %n, %nil : i64
      %nh = arith.select %past, %tail, %n : i64
      scf.yield %nh : i64
    }
    return %victim : i64
  }

  // Evicts one key from the (non-empty) queue; returns the freed slot.
  func.func private @sv_evict(%self: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %nil = arith.constant -1 : i64
    %victim = func.call @sv_sweep(%self) : (!llvm.ptr) -> i64
    %vn = func.call @sv_node(%self, %victim) : (!llvm.ptr, i64) -> !llvm.ptr
    %key = layout.load %vn, @sieve_node::@key : !llvm.ptr -> i64
    %older = layout.load %vn, @sieve_node::@older : !llvm.ptr -> i64
    %newer = layout.load %vn, @sieve_node::@newer : !llvm.ptr -> i64
    layout.store %newer, %self, @sieve::@hand : i64, !llvm.ptr
    %nnil = arith.cmpi eq, %newer, %nil : i64
    scf.if %nnil {
      layout.store %older, %self, @sieve::@head : i64, !llvm.ptr
    } else {
      %nn = func.call @sv_node(%self, %newer) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %older, %nn, @sieve_node::@older : i64, !llvm.ptr
    }
    %onil = arith.cmpi eq, %older, %nil : i64
    scf.if %onil {
      layout.store %newer, %self, @sieve::@tail : i64, !llvm.ptr
    } else {
      %on = func.call @sv_node(%self, %older) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %newer, %on, @sieve_node::@newer : i64, !llvm.ptr
    }
    %cnt = layout.load %self, @sieve::@cnt : !llvm.ptr -> i64
    %cnt1 = arith.subi %cnt, %c1 : i64
    layout.store %cnt1, %self, @sieve::@cnt : i64, !llvm.ptr
    %index = layout.load %self, @sieve::@index : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @hm_del(%index, %key) : (!llvm.ptr, i64) -> i64
    func.call @sv_report(%self, %key) : (!llvm.ptr, i64) -> ()
    return %victim : i64
  }

  // ---- API ---------------------------------------------------------------

  func.func @sieve_create(%cap: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %nil = arith.constant -1 : i64
    %maxcap = arith.constant 1099511627776 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %low = arith.cmpi ult, %cap, %c1 : i64
    %high = arith.cmpi ugt, %cap, %maxcap : i64
    %bad = arith.ori %low, %high : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^alloc
  ^alloc:
    %nsz = layout.size @sieve_node
    %nbytes = arith.muli %cap, %nsz : i64
    %isz = layout.size @sieve
    %self = llvm.call @alloc_zeroed(%isz) : (i64) -> !llvm.ptr
    %nodes = llvm.call @alloc(%nbytes) : (i64) -> !llvm.ptr
    %index = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %self, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %nodes, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %index, %null : !llvm.ptr
    %o1 = arith.ori %n0, %n1 : i1
    %any = arith.ori %o1, %n2 : i1
    cf.cond_br %any, ^oom, ^fill
  ^oom:
    llvm.call @free(%self) : (!llvm.ptr) -> ()
    llvm.call @free(%nodes) : (!llvm.ptr) -> ()
    scf.if %n2 {
    } else {
      llvm.call @hm_destroy(%index) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%null : !llvm.ptr)
  ^fill:
    layout.store %cap, %self, @sieve::@cap : i64, !llvm.ptr
    layout.store %nodes, %self, @sieve::@nodes : !llvm.ptr, !llvm.ptr
    layout.store %nil, %self, @sieve::@head : i64, !llvm.ptr
    layout.store %nil, %self, @sieve::@tail : i64, !llvm.ptr
    layout.store %nil, %self, @sieve::@hand : i64, !llvm.ptr
    layout.store %index, %self, @sieve::@index : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%self : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @sieve_destroy(%self: !llvm.ptr) {
    %nodes = layout.load %self, @sieve::@nodes : !llvm.ptr -> !llvm.ptr
    %index = layout.load %self, @sieve::@index : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%nodes) : (!llvm.ptr) -> ()
    llvm.call @hm_destroy(%index) : (!llvm.ptr) -> ()
    llvm.call @free(%self) : (!llvm.ptr) -> ()
    return
  }

  func.func @sieve_set_evict(%self: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    layout.store %fn, %self, @sieve::@evfn : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %self, @sieve::@evctx : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @sieve_access(%self: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nil = arith.constant -1 : i64
    %index = layout.load %self, @sieve::@index : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %found = llvm.call @hm_get(%index, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi ne, %found, %c0 : i64
    %res = scf.if %hit -> (i64) {
      %slot = llvm.load %out : !llvm.ptr -> i64
      func.call @sv_vset(%self, %slot, %c1) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c1 : i64
    } else {
      %cap = layout.load %self, @sieve::@cap : !llvm.ptr -> i64
      %cnt = layout.load %self, @sieve::@cnt : !llvm.ptr -> i64
      %full = arith.cmpi uge, %cnt, %cap : i64
      %slot = scf.if %full -> (i64) {
        %v = func.call @sv_evict(%self) : (!llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %cnt : i64
      }
      %cnow = layout.load %self, @sieve::@cnt : !llvm.ptr -> i64
      %cn1 = arith.addi %cnow, %c1 : i64
      layout.store %cn1, %self, @sieve::@cnt : i64, !llvm.ptr
      %head = layout.load %self, @sieve::@head : !llvm.ptr -> i64
      %nd = func.call @sv_node(%self, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %key, %nd, @sieve_node::@key : i64, !llvm.ptr
      func.call @sv_vset(%self, %slot, %c0) : (!llvm.ptr, i64, i64) -> ()
      layout.store %head, %nd, @sieve_node::@older : i64, !llvm.ptr
      layout.store %nil, %nd, @sieve_node::@newer : i64, !llvm.ptr
      %empty = arith.cmpi eq, %head, %nil : i64
      scf.if %empty {
        layout.store %slot, %self, @sieve::@tail : i64, !llvm.ptr
      } else {
        %hn = func.call @sv_node(%self, %head) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %slot, %hn, @sieve_node::@newer : i64, !llvm.ptr
      }
      layout.store %slot, %self, @sieve::@head : i64, !llvm.ptr
      // Cannot fail: the index holds at most cap keys, the capacity it was
      // created with, so hm_put never allocates.
      %p = llvm.call @hm_put(%index, %key, %slot) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  // The key the next insertion would evict: 1 with *out = that key when
  // the instance is full (the hand is run to it, clearing visited bits on
  // the way, exactly as an eviction would, and left on it, so the next
  // insertion evicts it unless it is hit first), 0 when an insertion would
  // evict nothing.  W-TinyLFU (store/cache.mlir) compares this victim with
  // the admission candidate before inserting.
  func.func @sieve_victim(%self: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = layout.load %self, @sieve::@cap : !llvm.ptr -> i64
    %cnt = layout.load %self, @sieve::@cnt : !llvm.ptr -> i64
    %full = arith.cmpi uge, %cnt, %cap : i64
    %res = scf.if %full -> (i64) {
      %victim = func.call @sv_sweep(%self) : (!llvm.ptr) -> i64
      layout.store %victim, %self, @sieve::@hand : i64, !llvm.ptr
      %vn = func.call @sv_node(%self, %victim) : (!llvm.ptr, i64) -> !llvm.ptr
      %key = layout.load %vn, @sieve_node::@key : !llvm.ptr -> i64
      llvm.store %key, %out : i64, !llvm.ptr
      scf.yield %c1 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  // Address of key's visited word (null when the key is not resident).  A
  // caller may store 1 there atomically without the instance's lock (a hit
  // only sets the bit, SIEVE §3); the word stays valid until
  // sieve_destroy and belongs to whichever key holds the node then (an
  // eviction reuses it for the inserted key).
  func.func @sieve_flag(%self: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %index = layout.load %self, @sieve::@index : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %found = llvm.call @hm_get(%index, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi ne, %found, %c0 : i64
    %r = scf.if %hit -> (!llvm.ptr) {
      %slot = llvm.load %out : !llvm.ptr -> i64
      %nd = func.call @sv_node(%self, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %p = layout.addr %nd, @sieve_node::@visited : !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
}
