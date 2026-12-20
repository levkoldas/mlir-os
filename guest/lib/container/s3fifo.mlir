// S3-FIFO cache admission/eviction over i64 keys (Yang, Zhang, Qiu, Yue,
// Vinayak, "FIFO queues are all you need for cache eviction", SOSP 2023).
// Three FIFO queues: a small queue S (10% of the capacity) that every new
// key enters, a main queue M (the other 90%) and a ghost queue G of evicted
// keys without data, as long as M.  Each resident key has a 2-bit access
// frequency (saturating at 3) bumped on every hit.
//   miss, key in G   -> key leaves G and enters M (freq 0)
//   miss, otherwise  -> key enters S (freq 0)
//   S full           -> its oldest key moves to M (freq reset to 0) if it
//                       was hit at least twice (freq > 1, Algorithm 1 of
//                       the paper), else it is evicted into G
//   M full           -> its oldest key is reinserted at M's tail with
//                       freq - 1 while freq > 0, else evicted
//   G full           -> its oldest entry is forgotten
// One-hit wonders thus pass through S into G without disturbing M.  Unlike
// the paper (one shared capacity, S evicted while it holds >= 10%), S and M
// have fixed partitions here, so S + M never exceeds the capacity.
//
// Keys are located through an open-addressing index (linear probing on
// mix64(key), lib/hash/mix.mlir; backward-shift deletion, so no
// tombstones and no rebuild) mapping each key in S, M or G to its queue
// and ring slot: location = (queue + 1) << 56 | slot; location 0 marks an
// empty index slot.  A ghost hit marks its G ring entry dead instead of
// compacting the ring.
//
// Eviction reporting: every key that stops being cached (S head evicted
// into G, or cold M head evicted) is passed to the optional callback
// fn(ctx, key) after the instance has forgotten it as a resident key (an
// access to it inside the callback would miss).  The callback runs
// inside s3_access and must not call back into the same instance.
//
// Records (guest/layout/cachepol.mlir): @s3fifo with its three @s3_queue
// rings (@S3_SMALL, @S3_MAIN, @S3_GHOST) of @s3_ent {key, freq or alive},
// S of max(1, cap / 10) entries, M and G of cap - S; the index of
// 2^ceil(log2(2 (cap + |G|))) @s3_ent {key, location} slots.
//
// API (every operation takes the instance first):
//   s3_create(capacity) -> ptr     capacity in [2, 2^40]; null otherwise or
//                                  when out of memory
//   s3_destroy(self)
//   s3_access(self, key) -> i64    1 hit; 0 miss (the key is then inserted)
//   s3_set_evict(self, fn, ctx)    installs the eviction callback (null fn
//                                  disables it); keys cached = misses -
//                                  keys reported (<= capacity)
//
// Complexity: s3_access O(1) expected (an M eviction reinserts at most
// 3 * mcap keys in the worst case, amortised O(1) since every reinsertion
// consumes one earlier hit).  Space: 16 (cap + |G|) + 16 slots + 136 bytes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mix64(i64) -> i64

  // ---- index -------------------------------------------------------------

  // Index slot i.
  func.func private @s3_islot(%tab: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @s3_ent
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Slot number of the index entry holding key, or of the empty entry
  // where it would go.
  func.func private @s3_ifind(%self: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tab = layout.load %self, @s3fifo::@index : !llvm.ptr -> !llvm.ptr
    %mask = layout.load %self, @s3fifo::@mask : !llvm.ptr -> i64
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %s0 = arith.andi %h, %mask : i64
    %s = scf.while (%i = %s0) : (i64) -> i64 {
      %e = func.call @s3_islot(%tab, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %e, @s3_ent::@key : !llvm.ptr -> i64
      %l = layout.load %e, @s3_ent::@val : !llvm.ptr -> i64
      %used = arith.cmpi ne, %l, %c0 : i64
      %other = arith.cmpi ne, %k, %key : i64
      %go = arith.andi %used, %other : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      %jn = arith.andi %j1, %mask : i64
      scf.yield %jn : i64
    }
    return %s : i64
  }

  func.func private @s3_iget(%self: !llvm.ptr, %key: i64) -> i64 {
    %tab = layout.load %self, @s3fifo::@index : !llvm.ptr -> !llvm.ptr
    %s = func.call @s3_ifind(%self, %key) : (!llvm.ptr, i64) -> i64
    %e = func.call @s3_islot(%tab, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %l = layout.load %e, @s3_ent::@val : !llvm.ptr -> i64
    return %l : i64
  }

  func.func private @s3_iset(%self: !llvm.ptr, %key: i64, %loc: i64) {
    %tab = layout.load %self, @s3fifo::@index : !llvm.ptr -> !llvm.ptr
    %s = func.call @s3_ifind(%self, %key) : (!llvm.ptr, i64) -> i64
    %e = func.call @s3_islot(%tab, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %key, %e, @s3_ent::@key : i64, !llvm.ptr
    layout.store %loc, %e, @s3_ent::@val : i64, !llvm.ptr
    return
  }

  // Removes key (which must be present) with backward-shift deletion
  // (Knuth, TAOCP vol. 3, 6.4, Algorithm R): every later entry of the
  // cluster whose home does not lie cyclically in (hole, entry] moves into
  // the hole.
  func.func private @s3_idel(%self: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %tab = layout.load %self, @s3fifo::@index : !llvm.ptr -> !llvm.ptr
    %mask = layout.load %self, @s3fifo::@mask : !llvm.ptr -> i64
    %hole0 = func.call @s3_ifind(%self, %key) : (!llvm.ptr, i64) -> i64
    // State: (hole, probe, done).
    %fin:3 = scf.while (%hole = %hole0, %j = %hole0, %done = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %go = arith.xori %done, %true : i1
      scf.condition(%go) %hole, %j, %done : i64, i64, i1
    } do {
    ^bb0(%hj: i64, %jj: i64, %dj: i1):
      %j1 = arith.addi %jj, %c1 : i64
      %jn = arith.andi %j1, %mask : i64
      %jp = func.call @s3_islot(%tab, %jn) : (!llvm.ptr, i64) -> !llvm.ptr
      %jk = layout.load %jp, @s3_ent::@key : !llvm.ptr -> i64
      %jl = layout.load %jp, @s3_ent::@val : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %jl, %c0 : i64
      %out:2 = scf.if %empty -> (i64, i1) {
        scf.yield %hj, %true : i64, i1
      } else {
        %hh = llvm.call @mix64(%jk) : (i64) -> i64
        %home = arith.andi %hh, %mask : i64
        // Entry jn stays iff home lies cyclically in (hole, jn].
        %nowrap = arith.cmpi ule, %hj, %jn : i64
        %a1 = arith.cmpi ugt, %home, %hj : i64
        %a2 = arith.cmpi ule, %home, %jn : i64
        %inside = arith.andi %a1, %a2 : i1
        %either = arith.ori %a1, %a2 : i1
        %stay = arith.select %nowrap, %inside, %either : i1
        %nh = scf.if %stay -> (i64) {
          scf.yield %hj : i64
        } else {
          %hp = func.call @s3_islot(%tab, %hj) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %jk, %hp, @s3_ent::@key : i64, !llvm.ptr
          layout.store %jl, %hp, @s3_ent::@val : i64, !llvm.ptr
          scf.yield %jn : i64
        }
        scf.yield %nh, %false : i64, i1
      }
      scf.yield %out#0, %jn, %out#1 : i64, i64, i1
    }
    %hp2 = func.call @s3_islot(%tab, %fin#0) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %c0, %hp2, @s3_ent::@val : i64, !llvm.ptr
    return
  }

  // ---- queues ------------------------------------------------------------

  func.func private @s3_queue(%self: !llvm.ptr, %q: i64) -> !llvm.ptr {
    %p = layout.addr %self, @s3fifo::@q[%q] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Ring entry `slot` of queue record qp.
  func.func private @s3_ent(%qp: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %ring = layout.load %qp, @s3_queue::@ring : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @s3_ent
    %o = arith.muli %slot, %sz : i64
    %p = llvm.getelementptr %ring[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Whether queue q holds its capacity.
  func.func private @s3_qfull(%self: !llvm.ptr, %q: i64) -> i1 {
    %qp = func.call @s3_queue(%self, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %cnt = layout.load %qp, @s3_queue::@cnt : !llvm.ptr -> i64
    %cap = layout.load %qp, @s3_queue::@cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %cnt, %cap : i64
    return %full : i1
  }

  // Appends {key, val} at the tail of queue q (not full) and points the
  // index at it.
  func.func private @s3_qpush(%self: !llvm.ptr, %q: i64, %key: i64, %val: i64) {
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %qp = func.call @s3_queue(%self, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %cap = layout.load %qp, @s3_queue::@cap : !llvm.ptr -> i64
    %head = layout.load %qp, @s3_queue::@head : !llvm.ptr -> i64
    %cnt = layout.load %qp, @s3_queue::@cnt : !llvm.ptr -> i64
    %pos = arith.addi %head, %cnt : i64
    %slot = arith.remui %pos, %cap : i64
    %e = func.call @s3_ent(%qp, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %key, %e, @s3_ent::@key : i64, !llvm.ptr
    layout.store %val, %e, @s3_ent::@val : i64, !llvm.ptr
    %cnt1 = arith.addi %cnt, %c1 : i64
    layout.store %cnt1, %qp, @s3_queue::@cnt : i64, !llvm.ptr
    %q1 = arith.addi %q, %c1 : i64
    %qs = arith.shli %q1, %c56 : i64
    %loc = arith.ori %qs, %slot : i64
    func.call @s3_iset(%self, %key, %loc) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Removes the oldest entry of queue q (not empty); returns its {key,
  // value}, valid until the next push onto q.
  func.func private @s3_qpop(%self: !llvm.ptr, %q: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %qp = func.call @s3_queue(%self, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %cap = layout.load %qp, @s3_queue::@cap : !llvm.ptr -> i64
    %head = layout.load %qp, @s3_queue::@head : !llvm.ptr -> i64
    %cnt = layout.load %qp, @s3_queue::@cnt : !llvm.ptr -> i64
    %e = func.call @s3_ent(%qp, %head) : (!llvm.ptr, i64) -> !llvm.ptr
    %h1 = arith.addi %head, %c1 : i64
    %hn = arith.remui %h1, %cap : i64
    layout.store %hn, %qp, @s3_queue::@head : i64, !llvm.ptr
    %cnt1 = arith.subi %cnt, %c1 : i64
    layout.store %cnt1, %qp, @s3_queue::@cnt : i64, !llvm.ptr
    return %e : !llvm.ptr
  }

  // ---- policy ------------------------------------------------------------

  // Passes an evicted key to the eviction callback, if any.
  func.func private @s3_report(%self: !llvm.ptr, %key: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %fn = layout.load %self, @s3fifo::@evfn : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %self, @s3fifo::@evctx : !llvm.ptr -> !llvm.ptr
    %set = llvm.icmp "ne" %fn, %null : !llvm.ptr
    scf.if %set {
      llvm.call %fn(%ctx, %key) : !llvm.ptr, (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @s3_ghost_push(%self: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %qg = layout.constant @S3_GHOST
    %full = func.call @s3_qfull(%self, %qg) : (!llvm.ptr, i64) -> i1
    scf.if %full {
      %e = func.call @s3_qpop(%self, %qg) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = layout.load %e, @s3_ent::@key : !llvm.ptr -> i64
      %alive = layout.load %e, @s3_ent::@val : !llvm.ptr -> i64
      %live = arith.cmpi ne, %alive, %c0 : i64
      scf.if %live {
        func.call @s3_idel(%self, %ok) : (!llvm.ptr, i64) -> ()
      }
    }
    func.call @s3_qpush(%self, %qg, %key, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @s3_evict_main(%self: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %qm = layout.constant @S3_MAIN
    %done = scf.while (%d = %false) : (i1) -> i1 {
      %go = arith.xori %d, %true : i1
      scf.condition(%go) %d : i1
    } do {
    ^bb0(%dj: i1):
      %e = func.call @s3_qpop(%self, %qm) : (!llvm.ptr, i64) -> !llvm.ptr
      %key = layout.load %e, @s3_ent::@key : !llvm.ptr -> i64
      %freq = layout.load %e, @s3_ent::@val : !llvm.ptr -> i64
      %hot = arith.cmpi ugt, %freq, %c0 : i64
      scf.if %hot {
        %f1 = arith.subi %freq, %c1 : i64
        func.call @s3_qpush(%self, %qm, %key, %f1) : (!llvm.ptr, i64, i64, i64) -> ()
      } else {
        func.call @s3_idel(%self, %key) : (!llvm.ptr, i64) -> ()
        func.call @s3_report(%self, %key) : (!llvm.ptr, i64) -> ()
      }
      %cold = arith.cmpi eq, %freq, %c0 : i64
      scf.yield %cold : i1
    }
    return
  }

  func.func private @s3_insert_main(%self: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %qm = layout.constant @S3_MAIN
    %full = func.call @s3_qfull(%self, %qm) : (!llvm.ptr, i64) -> i1
    scf.if %full {
      func.call @s3_evict_main(%self) : (!llvm.ptr) -> ()
    }
    func.call @s3_qpush(%self, %qm, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @s3_insert_small(%self: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %qs = layout.constant @S3_SMALL
    %full = func.call @s3_qfull(%self, %qs) : (!llvm.ptr, i64) -> i1
    scf.if %full {
      %e = func.call @s3_qpop(%self, %qs) : (!llvm.ptr, i64) -> !llvm.ptr
      %old = layout.load %e, @s3_ent::@key : !llvm.ptr -> i64
      %freq = layout.load %e, @s3_ent::@val : !llvm.ptr -> i64
      %reused = arith.cmpi ugt, %freq, %c1 : i64
      scf.if %reused {
        func.call @s3_insert_main(%self, %old) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @s3_ghost_push(%self, %old) : (!llvm.ptr, i64) -> ()
        func.call @s3_report(%self, %old) : (!llvm.ptr, i64) -> ()
      }
    }
    func.call @s3_qpush(%self, %qs, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  // ---- API ---------------------------------------------------------------

  func.func @s3_create(%cap: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %maxcap = arith.constant 1099511627776 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @s3_ent
    %low = arith.cmpi ult, %cap, %c2 : i64
    %high = arith.cmpi ugt, %cap, %maxcap : i64
    %bad = arith.ori %low, %high : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^size
  ^size:
    %tenth = arith.divui %cap, %c10 : i64
    %scap = arith.maxui %tenth, %c1 : i64
    %mcap = arith.subi %cap, %scap : i64
    %entries = arith.addi %cap, %mcap : i64
    %want = arith.shli %entries, %c1 : i64
    %slots = scf.while (%s = %c1) : (i64) -> i64 {
      %small = arith.cmpi ult, %s, %want : i64
      scf.condition(%small) %s : i64
    } do {
    ^bb0(%sj: i64):
      %s2 = arith.shli %sj, %c1 : i64
      scf.yield %s2 : i64
    }
    %sbytes = arith.muli %scap, %esz : i64
    %mbytes = arith.muli %mcap, %esz : i64
    %ibytes = arith.muli %slots, %esz : i64
    %isz = layout.size @s3fifo
    %self = llvm.call @alloc_zeroed(%isz) : (i64) -> !llvm.ptr
    %sring = llvm.call @alloc(%sbytes) : (i64) -> !llvm.ptr
    %mring = llvm.call @alloc(%mbytes) : (i64) -> !llvm.ptr
    %gring = llvm.call @alloc(%mbytes) : (i64) -> !llvm.ptr
    %index = llvm.call @alloc_zeroed(%ibytes) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %self, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %sring, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %mring, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %gring, %null : !llvm.ptr
    %n4 = llvm.icmp "eq" %index, %null : !llvm.ptr
    %o1 = arith.ori %n0, %n1 : i1
    %o2 = arith.ori %o1, %n2 : i1
    %o3 = arith.ori %o2, %n3 : i1
    %any = arith.ori %o3, %n4 : i1
    cf.cond_br %any, ^oom, ^fill
  ^oom:
    // free(null) is a no-op.
    llvm.call @free(%self) : (!llvm.ptr) -> ()
    llvm.call @free(%sring) : (!llvm.ptr) -> ()
    llvm.call @free(%mring) : (!llvm.ptr) -> ()
    llvm.call @free(%gring) : (!llvm.ptr) -> ()
    llvm.call @free(%index) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^fill:
    %qs = layout.constant @S3_SMALL
    %qm = layout.constant @S3_MAIN
    %qg = layout.constant @S3_GHOST
    %sq = func.call @s3_queue(%self, %qs) : (!llvm.ptr, i64) -> !llvm.ptr
    %mq = func.call @s3_queue(%self, %qm) : (!llvm.ptr, i64) -> !llvm.ptr
    %gq = func.call @s3_queue(%self, %qg) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %sring, %sq, @s3_queue::@ring : !llvm.ptr, !llvm.ptr
    layout.store %scap, %sq, @s3_queue::@cap : i64, !llvm.ptr
    layout.store %mring, %mq, @s3_queue::@ring : !llvm.ptr, !llvm.ptr
    layout.store %mcap, %mq, @s3_queue::@cap : i64, !llvm.ptr
    layout.store %gring, %gq, @s3_queue::@ring : !llvm.ptr, !llvm.ptr
    layout.store %mcap, %gq, @s3_queue::@cap : i64, !llvm.ptr
    layout.store %cap, %self, @s3fifo::@cap : i64, !llvm.ptr
    layout.store %index, %self, @s3fifo::@index : !llvm.ptr, !llvm.ptr
    %mask = arith.subi %slots, %c1 : i64
    layout.store %mask, %self, @s3fifo::@mask : i64, !llvm.ptr
    cf.br ^ret(%self : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @s3_destroy(%self: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    scf.for %q = %c0 to %c3 step %c1 : i64 {
      %qp = func.call @s3_queue(%self, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %ring = layout.load %qp, @s3_queue::@ring : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%ring) : (!llvm.ptr) -> ()
    }
    %index = layout.load %self, @s3fifo::@index : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%index) : (!llvm.ptr) -> ()
    llvm.call @free(%self) : (!llvm.ptr) -> ()
    return
  }

  func.func @s3_set_evict(%self: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    layout.store %fn, %self, @s3fifo::@evfn : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %self, @s3fifo::@evctx : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @s3_access(%self: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %slotmask = arith.constant 72057594037927935 : i64
    %qg = layout.constant @S3_GHOST
    %loc = func.call @s3_iget(%self, %key) : (!llvm.ptr, i64) -> i64
    %q1 = arith.shrui %loc, %c56 : i64
    %slot = arith.andi %loc, %slotmask : i64
    // Resident: location queue 1 (S) or 2 (M); 0 absent, 3 ghost.
    %some = arith.cmpi ne, %q1, %c0 : i64
    %ghost = arith.cmpi eq, %q1, %c3 : i64
    %t = arith.constant true
    %nghost = arith.xori %ghost, %t : i1
    %cached = arith.andi %some, %nghost : i1
    %q = arith.subi %q1, %c1 : i64
    %res = scf.if %cached -> (i64) {
      %qp = func.call @s3_queue(%self, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = func.call @s3_ent(%qp, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = layout.load %e, @s3_ent::@val : !llvm.ptr -> i64
      %f1 = arith.addi %f, %c1 : i64
      %fs = arith.minui %f1, %c3 : i64
      layout.store %fs, %e, @s3_ent::@val : i64, !llvm.ptr
      scf.yield %c1 : i64
    } else {
      scf.if %ghost {
        %gq = func.call @s3_queue(%self, %qg) : (!llvm.ptr, i64) -> !llvm.ptr
        %ge = func.call @s3_ent(%gq, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %c0, %ge, @s3_ent::@val : i64, !llvm.ptr
        func.call @s3_idel(%self, %key) : (!llvm.ptr, i64) -> ()
        func.call @s3_insert_main(%self, %key) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @s3_insert_small(%self, %key) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %c0 : i64
    }
    return %res : i64
  }
}
