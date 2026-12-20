// Key-range partitioned collections with batched, published updates
// (spec 34.1-34.4).
//
// A partitioned collection c starts as one partition on shard c mod S and
// splits by key range as it is used.  Its persistent directory is the
// collection @PART_DIR_TAG | c on shard 0 (key = the partition's lower
// bound, value = its shard); partition i holds the keys [lo[i], lo[i+1])
// as ordinary collection entries (collection id c) on its shard, so every
// existing collection mechanism (versions, snapshots, transactions,
// recovery) applies per partition unchanged.
//
// RAM directory (@pdir, one per collection used since mount): the
// bounds, the shards, a service-demand counter (operations and scanned
// entries since the last split), an in-flight count of writers per
// partition, and per partition a pending list of edits (@ppend).
// Directories are only added while mounted (freed at unmount), so they
// sit on two lock-free prepend-only lists: every directory on
// @store::@parts (walked by the maintenance passes) and each on the chain
// of its bucket mix64(coll) mod @PDIR_BUCKETS of @store::@parts_idx
// (lookups): a new directory is linked by CAS on its bucket head after
// re-checking the chain (a losing creator frees its copy and takes the
// winner's), then on the list; readers follow acquire loads.  So the
// writer path takes no volume-wide lock: lookup O(1 + chain), and a
// writer enters its partition with an atomic in-flight increment
// followed by a re-check of @pdir::@splitting and @pdir::@version (both
// seq_cst against the splitter's seq_cst store of splitting and its
// seq_cst reads of the counts, Dekker's pattern): either the splitter
// sees the writer in flight and waits, or the writer sees the split (or
// that the bounds it routed by changed) and backs out to retry.  Bounds,
// shards and the partition count change only under the closer mutex with
// every writer held off (pd_split), and are read with atomic loads by the
// writers' routing.
//
// Updates are batched per partition (spec 34.2): pcoll_put and pcoll_del
// append an edit descriptor {key, oid, op, sequence} to the partition's
// pending list (a short per-partition spinlock, step 1) and return.  A
// batch closes (step 2) when a list reaches @PEND_BATCH edits (the writer
// that filled it closes it), when its oldest edit is @PEND_DEADLINE_NS
// old (the store's maintenance task, st_parts_tick) or when a caller
// asks for completion (pcoll_flush; also before a split and a bulk load).
// The closer (one per collection at a time, @pdir::@cmutex) copies the
// selected lists, groups each list's edits by key with a hash map so the
// last edit of a key wins (puts and deletes are unconditional
// assignments, so the earlier ones of a key are folded away, steps 3-4),
// and installs the survivors of every selected partition in ONE
// transaction (store/txn.mlir): one install under the participants' shard
// locks makes the whole batch visible at once, across partitions and
// shards, and its commit writes each changed B+tree node once (the union
// of the changed paths, step 6) and makes the batch durable (two-phase
// across shards, step 9).  Only then are the edits dropped from their
// lists, so a failed batch leaves them pending (the next close retries).
// Readers see published batches: an edit is invisible until its batch
// closes, and pcoll_flush is the read-your-writes point.
//
// Root vector (spec 34.3-34.4: "a publication operation installs a
// completed root or a vector of roots"): the collection's published
// descriptor @prv (bounds, shards and each partition's highest published
// edit sequence) is an immutable record behind one pointer, replaced
// after every batch and split with a release exchange and freed after a
// reader grace period (the store's reader epoch, st_rd_sync).  Readers
// (pcoll_get, pcoll_scan, pcoll_parts) load it once and route by binary
// search without any lock; the record names the coherent set of
// partition states a multi-partition batch published together (the
// multi-root descriptor of spec 41.8).  A split publishes a vector that
// marks the moving partition first and waits a grace period, so no reader
// still routes by the old bound when entries move; readers of that
// partition wait for the final vector.
//
// Split by measured demand (spec 34.3): when a partition's counter
// reaches @PART_SPLIT_OPS it is split at its median key.  Persistent
// overload of the delegated object a partition depends on repartitions it
// earlier (spec 6.5): once its shard's commit queue (a flat-combining
// object, core/delegate.mlir) has kept at least 2 requesters queued for
// 100 ms (fc_overloaded), a partition with at least @PART_SPLIT_MIN units
// of demand is split, moving half of it to the shard holding the fewest
// of the collection's partitions; a burst shorter than that moves
// nothing.  Ordered
// handoff: the splitter holds every writer of the collection off, waits
// for the writers in flight, flushes every pending list, reads the
// partition's entries and moves the upper half to the shard holding the
// fewest of the collection's partitions in one transaction that also
// writes the new directory entry (two-phase across shards, txn.mlir),
// then publishes the new bounds and releases the writers.
//
// Bulk load (spec 34.2: "Bulk loading of a new collection can build
// leaves directly from sorted input"): pcoll_load takes strictly
// ascending keys for an empty key range and loads the partitions' runs in
// parallel, each into its shard's collection tree (store/collection.mlir
// coll_load: leaves built from the sorted run in parallel outside the
// shard lock, bpt_bulk_prep, and linked under it).
//
// API (st = mounted store; coll < 2^61):
//   pcoll_put(st, coll, key, oid) -> 0 | err   (published at batch close)
//   pcoll_del(st, coll, key) -> 0 | err        (published at batch close)
//   pcoll_flush(st, coll) -> edits installed | err   every pending edit
//       of the collection published (and durable) on return
//   pcoll_get(st, coll, key) -> oid | -ENOENT | err
//   pcoll_scan(st, coll, lo, hi, keys, oids, max) -> n entries with
//       lo <= key <= hi in key order | err (a live view: partitions are
//       read at their own published state)
//   pcoll_parts(st, coll, los, shards, max) -> partitions (bounds, shards)
//   pcoll_split(st, coll, p) -> 0 | -EBUSY (a split runs, or the
//       directory is full, or one shard) | -ENODATA (< 2 entries) | err
//   pcoll_load(st, coll, keys, oids, n) -> n | -EINVAL (keys not strictly
//       ascending) | -EEXIST (an entry in the range) | err: the first
//       error in partition order (the other partitions' runs are loaded)
//   st_parts_tick(st)      maintenance: closes lists past their deadline
//   st_parts_flush(st) -> 0 | first err   every pending edit (store_sync)
//       Both close each collection with something to close as a task of a
//       fork/join group (the first in the caller; a collection with no
//       due list gets no task): closes of different collections are
//       independent transactions (each serialised on its own @pdir mutex),
//       so transactions on disjoint shard sets commit at once and
//       overlapping ones meet only in the shards' commit queues.
//   st_parts_pending(st) -> i1   some list is past its deadline (racy
//       read; one that passes it meanwhile closes at the next tick)
//   st_parts_stat(st, k) -> 0 batches closed by count, 1 by deadline, 2 on
//       request, 3 edits installed, 4 edits folded, 5 root vectors
//       published, 6 bulk-loaded entries | -EINVAL
//   st_parts_free(st)      unmount
// Complexity: routing O(log P); put/del O(1) amortised plus a share of a
// batch close, which costs O(k) expected for its k edits plus one
// transaction of O(m log n) for the m surviving edits; get O(log P + log
// n); scan O(P + k + log n) per partition visited; split O(m log n) for
// the m entries of the split partition, moved in one transaction; load
// O(n) leaf placement plus O(L log n) for the L leaves touched.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @mix64(i64) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sched_yield()
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @coll_load(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txn_coll_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @txn_abort(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_rd_sync(!llvm.ptr)
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @st_fc(!llvm.ptr) -> !llvm.ptr
  llvm.func @fc_overloaded(!llvm.ptr) -> i1

  func.func private @dir_coll(%coll: i64) -> i64 {
    %t = layout.constant @PART_DIR_TAG
    %r = arith.ori %t, %coll : i64
    return %r : i64
  }
  // Bucket head slot of coll in the directory index (allocated on first
  // use by CAS; null when out of memory).
  func.func private @pd_bucket(%s: !llvm.ptr, %coll: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nb = layout.constant @PDIR_BUCKETS
    %ia = layout.addr %s, @store::@parts_idx : !llvm.ptr
    %i0 = llvm.load %ia atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %i0, %null : !llvm.ptr
    %idx = scf.if %have -> (!llvm.ptr) {
      scf.yield %i0 : !llvm.ptr
    } else {
      %bytes = arith.muli %nb, %c8 : i64
      %fresh = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %fresh, %null : !llvm.ptr
      %w = scf.if %got -> (!llvm.ptr) {
        %r = llvm.cmpxchg %ia, %null, %fresh acq_rel acquire : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %r[1] : !llvm.struct<(ptr, i1)>
        %cur = llvm.extractvalue %r[0] : !llvm.struct<(ptr, i1)>
        %x = scf.if %won -> (!llvm.ptr) {
          scf.yield %fresh : !llvm.ptr
        } else {
          llvm.call @free(%fresh) : (!llvm.ptr) -> ()
          scf.yield %cur : !llvm.ptr
        }
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %w : !llvm.ptr
    }
    %ok = llvm.icmp "ne" %idx, %null : !llvm.ptr
    %slot = scf.if %ok -> (!llvm.ptr) {
      %h = llvm.call @mix64(%coll) : (i64) -> i64
      %nm = arith.constant 1 : i64
      %mask = arith.subi %nb, %nm : i64
      %b = arith.andi %h, %mask : i64
      %sp = llvm.getelementptr %idx[%b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      scf.yield %sp : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %slot : !llvm.ptr
  }
  // The directory of coll on the bucket chain starting at head, or null.
  func.func private @pd_chain(%head: !llvm.ptr, %coll: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.while (%d = %head) : (!llvm.ptr) -> !llvm.ptr {
      %nn = llvm.icmp "ne" %d, %null : !llvm.ptr
      %go = scf.if %nn -> (i1) {
        %c = layout.load %d, @pdir::@coll : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %c, %coll : i64
        scf.yield %ne : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %d : !llvm.ptr
    } do {
    ^bb0(%d2: !llvm.ptr):
      %nx = layout.load %d2, @pdir::@hnext atomic acquire : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Links the new directory d (coll) into the index and the list unless
  // one for coll is there already: the directory in use (d or the other).
  func.func private @pd_link(%s: !llvm.ptr, %slot: !llvm.ptr, %d: !llvm.ptr, %coll: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %h0 = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r:2 = scf.while (%h = %h0, %go = %t) : (!llvm.ptr, i1) -> (!llvm.ptr, !llvm.ptr) {
      %other = func.call @pd_chain(%h, %coll) : (!llvm.ptr, i64) -> !llvm.ptr
      %lost = llvm.icmp "ne" %other, %null : !llvm.ptr
      %res:2 = scf.if %lost -> (i1, !llvm.ptr) {
        %f = arith.constant false
        scf.yield %f, %other : i1, !llvm.ptr
      } else {
        layout.store %h, %d, @pdir::@hnext : !llvm.ptr, !llvm.ptr
        %x = llvm.cmpxchg %slot, %h, %d acq_rel acquire : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
        %cur = llvm.extractvalue %x[0] : !llvm.struct<(ptr, i1)>
        %again = arith.xori %won, %t : i1
        %w = arith.select %won, %d, %cur : !llvm.ptr
        scf.yield %again, %w : i1, !llvm.ptr
      }
      scf.condition(%res#0) %res#1, %res#1 : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%h2: !llvm.ptr, %x2: !llvm.ptr):
      scf.yield %h2, %t : !llvm.ptr, i1
    }
    // r#1: the winner (d, or the directory found on the chain).
    %mine = llvm.icmp "eq" %r#1, %d : !llvm.ptr
    scf.if %mine {
      %la = layout.addr %s, @store::@parts : !llvm.ptr
      %l0 = llvm.load %la atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %e = scf.while (%l = %l0) : (!llvm.ptr) -> !llvm.ptr {
        layout.store %l, %d, @pdir::@next : !llvm.ptr, !llvm.ptr
        %x = llvm.cmpxchg %la, %l, %d acq_rel acquire : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
        %cur = llvm.extractvalue %x[0] : !llvm.struct<(ptr, i1)>
        %again = arith.xori %won, %t : i1
        scf.condition(%again) %cur : !llvm.ptr
      } do {
      ^bb0(%c: !llvm.ptr):
        scf.yield %c : !llvm.ptr
      }
    }
    return %r#1 : !llvm.ptr
  }

  func.func private @pstat(%s: !llvm.ptr, %k: i64, %d: i64) {
    %p = layout.addr %s, @store::@pstats[%k] : !llvm.ptr
    %o = llvm.atomicrmw add %p, %d monotonic : !llvm.ptr, i64
    return
  }
  // The collection's closer / splitter mutex (held across a batch install
  // or a split, which may sleep: a yielding test-and-set).
  func.func private @cm_lock(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = layout.addr %d, @pdir::@cmutex : !llvm.ptr
    scf.while : () -> () {
      %r = llvm.cmpxchg %m, %c0, %c1 acquire monotonic : !llvm.ptr, i64
      %ok = llvm.extractvalue %r[1] : !llvm.struct<(i64, i1)>
      %t = arith.constant true
      %busy = arith.xori %ok, %t : i1
      scf.condition(%busy)
    } do {
      llvm.call @sched_yield() : () -> ()
      scf.yield
    }
    return
  }
  func.func private @cm_unlock(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %d, @pdir::@cmutex atomic release : i64, !llvm.ptr
    return
  }

  // ---- root vector ---------------------------------------------------------------
  // A new root vector from the directory (closer mutex held, so the
  // bounds are stable, or d not yet visible): null when out of memory.
  func.func private @rv_build(%d: !llvm.ptr, %moving: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @prv
    %v = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
    scf.if %ok {
      %n = layout.load %d, @pdir::@n : !llvm.ptr -> i64
      %ver = layout.load %d, @pdir::@version : !llvm.ptr -> i64
      layout.store %n, %v, @prv::@n : i64, !llvm.ptr
      layout.store %ver, %v, @prv::@version : i64, !llvm.ptr
      layout.store %moving, %v, @prv::@moving : i64, !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %l = layout.load %d, @pdir::@lo[%i] : !llvm.ptr -> i64
        %h = layout.load %d, @pdir::@shard[%i] : !llvm.ptr -> i64
        %pe = layout.addr %d, @pdir::@pend[%i] : !llvm.ptr
        %pb = layout.load %pe, @ppend::@pub atomic monotonic : !llvm.ptr -> i64
        layout.store %l, %v, @prv::@lo[%i] : i64, !llvm.ptr
        layout.store %h, %v, @prv::@shard[%i] : i64, !llvm.ptr
        layout.store %pb, %v, @prv::@pub[%i] : i64, !llvm.ptr
      }
    }
    return %v : !llvm.ptr
  }
  // Publishes a root vector built from the directory and frees the one it
  // replaced after a reader grace period.  must: retry until memory is
  // available (a moving mark must always be lifted).  Published?
  func.func private @rv_publish(%s: !llvm.ptr, %d: !llvm.ptr, %moving: i64, %must: i1) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %f = arith.constant false
    %v = scf.while (%again = %t) : (i1) -> !llvm.ptr {
      %x = func.call @rv_build(%d, %moving) : (!llvm.ptr, i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %x, %null : !llvm.ptr
      %retry = arith.andi %none, %must : i1
      scf.if %retry {
        llvm.call @sched_yield() : () -> ()
      }
      scf.condition(%retry) %x : !llvm.ptr
    } do {
    ^bb0(%x2: !llvm.ptr):
      scf.yield %t : i1
    }
    %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
    scf.if %ok {
      %slot = layout.addr %d, @pdir::@rv : !llvm.ptr
      %old = llvm.atomicrmw xchg %slot, %v acq_rel : !llvm.ptr, !llvm.ptr
      %k5 = arith.constant 5 : i64
      %c1 = arith.constant 1 : i64
      func.call @pstat(%s, %k5, %c1) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @st_rd_sync(%s) : (!llvm.ptr) -> ()
      %had = llvm.icmp "ne" %old, %null : !llvm.ptr
      scf.if %had {
        llvm.call @free(%old) : (!llvm.ptr) -> ()
      }
    }
    return %ok : i1
  }
  // Partition of key in a root vector: the last bound <= key.
  func.func private @rv_route(%v: !llvm.ptr, %key: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = layout.load %v, @prv::@n : !llvm.ptr -> i64
    %r:2 = scf.while (%lo = %c1, %hi = %n) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%go) %lo, %hi : i64, i64
    } do {
    ^bb0(%l: i64, %h: i64):
      %sum = arith.addi %l, %h : i64
      %mid = arith.shrui %sum, %c1 : i64
      %b = layout.load %v, @prv::@lo[%mid] : !llvm.ptr -> i64
      %le = arith.cmpi ule, %b, %key : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nl = arith.select %le, %m1, %l : i64
      %nh = arith.select %le, %h, %mid : i64
      scf.yield %nl, %nh : i64, i64
    }
    %p = arith.subi %r#0, %c1 : i64
    return %p : i64
  }
  // A reader's route of key: (shard, partition, its last key, reader
  // epoch token).  The caller reads inside the returned epoch and leaves
  // it (st_rd_exit); while key's partition is moving (a split) the reader
  // waits for the next vector outside the epoch.
  func.func private @rd_route(%s: !llvm.ptr, %d: !llvm.ptr, %key: i64) -> (i64, i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %t0 = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    %t = arith.constant true
    %r:5 = scf.while (%tok = %t0, %go = %t) : (i64, i1) -> (i64, i64, i64, i64, i1) {
      %v = layout.load %d, @pdir::@rv atomic acquire : !llvm.ptr -> !llvm.ptr
      %p = func.call @rv_route(%v, %key) : (!llvm.ptr, i64) -> i64
      %mv = layout.load %v, @prv::@moving : !llvm.ptr -> i64
      %sh = layout.load %v, @prv::@shard[%p] : !llvm.ptr -> i64
      %n = layout.load %v, @prv::@n : !llvm.ptr -> i64
      %p1 = arith.addi %p, %c1 : i64
      %last = arith.cmpi eq, %p1, %n : i64
      %p1c = arith.select %last, %p, %p1 : i64
      %nb = layout.load %v, @prv::@lo[%p1c] : !llvm.ptr -> i64
      %nbm1 = arith.subi %nb, %c1 : i64
      %hi = arith.select %last, %cmax, %nbm1 : i64
      %wait = arith.cmpi eq, %mv, %p : i64
      scf.condition(%wait) %sh, %p, %hi, %tok, %wait : i64, i64, i64, i64, i1
    } do {
    ^bb0(%sh2: i64, %p2: i64, %hi2: i64, %tok2: i64, %w2: i1):
      llvm.call @st_rd_exit(%s, %tok2) : (!llvm.ptr, i64) -> ()
      llvm.call @sched_yield() : () -> ()
      %tok3 = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      scf.yield %tok3, %t : i64, i1
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }
  // Counts demand on partition p (lock-free); true when it reached the
  // split threshold, or @PART_SPLIT_MIN while its shard's commit queue is
  // persistently overloaded (core/delegate.mlir fc_overloaded).
  func.func private @demand(%s: !llvm.ptr, %d: !llvm.ptr, %p: i64, %n: i64) -> i1 {
    %a = layout.addr %d, @pdir::@ops[%p] : !llvm.ptr
    %o = llvm.atomicrmw add %a, %n monotonic : !llvm.ptr, i64
    %o1 = arith.addi %o, %n : i64
    %lim = layout.constant @PART_SPLIT_OPS
    %demand = arith.cmpi uge, %o1, %lim : i64
    %min = layout.constant @PART_SPLIT_MIN
    %some = arith.cmpi uge, %o1, %min : i64
    %over = scf.if %some -> (i1) {
      %shi = layout.load %d, @pdir::@shard[%p] atomic monotonic : !llvm.ptr -> i64
      %shp = layout.load %s, @store::@shards[%shi] : !llvm.ptr -> !llvm.ptr
      %fc = llvm.call @st_fc(%shp) : (!llvm.ptr) -> !llvm.ptr
      %ov = llvm.call @fc_overloaded(%fc) : (!llvm.ptr) -> i1
      scf.yield %ov : i1
    } else {
      %quiet = arith.constant false
      scf.yield %quiet : i1
    }
    %hot = arith.ori %demand, %over : i1
    return %hot : i1
  }

  // ---- pending lists ------------------------------------------------------------
  // Appends an edit to partition p's list: its new length | -ENOMEM.
  func.func private @pend_push(%s: !llvm.ptr, %d: !llvm.ptr, %p: i64, %key: i64, %oid: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @pedit
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %pe = layout.addr %d, @pdir::@pend[%p] : !llvm.ptr
    %l = layout.addr %pe, @ppend::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %n = layout.load %pe, @ppend::@n : !llvm.ptr -> i64
    %cap = layout.load %pe, @ppend::@cap : !llvm.ptr -> i64
    %b0 = layout.load %pe, @ppend::@buf : !llvm.ptr -> !llvm.ptr
    %full = arith.cmpi eq, %n, %cap : i64
    %buf = scf.if %full -> (!llvm.ptr) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c16 : i64
      %bytes = arith.muli %ncap, %esz : i64
      %nb = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %nb, %null : !llvm.ptr
      scf.if %ok {
        %used = arith.muli %n, %esz : i64
        %m = llvm.call @memcpy(%nb, %b0, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %had = llvm.icmp "ne" %b0, %null : !llvm.ptr
        scf.if %had {
          llvm.call @free(%b0) : (!llvm.ptr) -> ()
        }
        layout.store %nb, %pe, @ppend::@buf : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %pe, @ppend::@cap : i64, !llvm.ptr
      }
      scf.yield %nb : !llvm.ptr
    } else {
      scf.yield %b0 : !llvm.ptr
    }
    %ok = llvm.icmp "ne" %buf, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %sa = layout.addr %d, @pdir::@seq : !llvm.ptr
      %q0 = llvm.atomicrmw add %sa, %c1 monotonic : !llvm.ptr, i64
      %q = arith.addi %q0, %c1 : i64
      %o = arith.muli %n, %esz : i64
      %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %key, %e, @pedit::@key : i64, !llvm.ptr
      layout.store %oid, %e, @pedit::@oid : i64, !llvm.ptr
      layout.store %op, %e, @pedit::@op : i64, !llvm.ptr
      layout.store %q, %e, @pedit::@seq : i64, !llvm.ptr
      %first = arith.cmpi eq, %n, %c0 : i64
      scf.if %first {
        layout.store %now, %pe, @ppend::@t0 : i64, !llvm.ptr
      }
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %pe, @ppend::@n atomic release : i64, !llvm.ptr
      scf.yield %n1 : i64
    } else {
      scf.yield %enomem : i64
    }
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // A copy of partition p's pending edits: (copy, count); (null, 0) when
  // empty, (null, -ENOMEM) when the copy cannot be allocated.
  func.func private @pend_snap(%d: !llvm.ptr, %p: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @pedit
    %pe = layout.addr %d, @pdir::@pend[%p] : !llvm.ptr
    %l = layout.addr %pe, @ppend::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %n = layout.load %pe, @ppend::@n : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %r:2 = scf.if %some -> (!llvm.ptr, i64) {
      %bytes = arith.muli %n, %esz : i64
      %cp = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %cp, %null : !llvm.ptr
      %x:2 = scf.if %ok -> (!llvm.ptr, i64) {
        %buf = layout.load %pe, @ppend::@buf : !llvm.ptr -> !llvm.ptr
        %m = llvm.call @memcpy(%cp, %buf, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %cp, %n : !llvm.ptr, i64
      } else {
        scf.yield %null, %enomem : !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    } else {
      scf.yield %null, %c0 : !llvm.ptr, i64
    }
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // Drops the first m edits of partition p's list (they are published,
  // up to sequence top); edits appended meanwhile stay.
  func.func private @pend_drop(%s: !llvm.ptr, %d: !llvm.ptr, %p: i64, %m: i64, %top: i64) {
    %c0 = arith.constant 0 : i64
    %esz = layout.size @pedit
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %pe = layout.addr %d, @pdir::@pend[%p] : !llvm.ptr
    %l = layout.addr %pe, @ppend::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %n = layout.load %pe, @ppend::@n : !llvm.ptr -> i64
    %buf = layout.load %pe, @ppend::@buf : !llvm.ptr -> !llvm.ptr
    %rest = arith.subi %n, %m : i64
    %some = arith.cmpi sgt, %rest, %c0 : i64
    scf.if %some {
      %off = arith.muli %m, %esz : i64
      %src = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bytes = arith.muli %rest, %esz : i64
      %mv = llvm.call @memmove(%buf, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %now, %pe, @ppend::@t0 : i64, !llvm.ptr
    }
    layout.store %rest, %pe, @ppend::@n atomic release : i64, !llvm.ptr
    layout.store %top, %pe, @ppend::@pub atomic release : i64, !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  // ---- batch close ----------------------------------------------------------------
  // Closes the pending lists of d selected by sel (-1 every list, -2 the
  // lists whose oldest edit is past the deadline, -3 the lists at
  // @PEND_BATCH or more) as one batch: one transaction installs the last
  // edit of every key, then the lists drop the published edits and a root
  // vector is published.  reason: the @store::@pstats counter (0 count,
  // 1 deadline, 2 request).  Edits installed | err (nothing dropped).
  func.func private @close(%s: !llvm.ptr, %d: !llvm.ptr, %sel: i64, %reason: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @pedit
    %kput = layout.constant @PEDIT_PUT
    %kbatch = layout.constant @PEND_BATCH
    %kdl = layout.constant @PEND_DEADLINE_NS
    %pmax = layout.constant @PART_MAX
    func.call @cm_lock(%d) : (!llvm.ptr) -> ()
    %coll = layout.load %d, @pdir::@coll : !llvm.ptr -> i64
    %np = layout.load %d, @pdir::@n : !llvm.ptr -> i64
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %bufs = llvm.alloca %pmax x !llvm.ptr : (i64) -> !llvm.ptr
    %cnts = llvm.alloca %pmax x i64 : (i64) -> !llvm.ptr
    // (edits copied, error)
    %sn:2 = scf.for %p = %c0 to %np step %c1 iter_args(%tot = %c0, %err = %c0) -> (i64, i64) : i64 {
      %pe = layout.addr %d, @pdir::@pend[%p] : !llvm.ptr
      %n = layout.load %pe, @ppend::@n atomic acquire : !llvm.ptr -> i64
      %t0 = layout.load %pe, @ppend::@t0 : !llvm.ptr -> i64
      %age = arith.subi %now, %t0 : i64
      %old = arith.cmpi sge, %age, %kdl : i64
      %big = arith.cmpi uge, %n, %kbatch : i64
      %all = arith.cmpi eq, %sel, %cm1 : i64
      %isdl = arith.cmpi eq, %sel, %cm2 : i64
      %isct = arith.cmpi eq, %sel, %cm3 : i64
      %s1 = arith.andi %isdl, %old : i1
      %s2 = arith.andi %isct, %big : i1
      %s12 = arith.ori %s1, %s2 : i1
      %pick0 = arith.ori %all, %s12 : i1
      %has = arith.cmpi sgt, %n, %c0 : i64
      %pick = arith.andi %pick0, %has : i1
      %bp = llvm.getelementptr %bufs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %cp = llvm.getelementptr %cnts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x:2 = scf.if %pick -> (i64, i64) {
        %snap:2 = func.call @pend_snap(%d, %p) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
        %bad = arith.cmpi slt, %snap#1, %c0 : i64
        %k = arith.select %bad, %c0, %snap#1 : i64
        llvm.store %snap#0, %bp : !llvm.ptr, !llvm.ptr
        llvm.store %k, %cp : i64, !llvm.ptr
        %t2 = arith.addi %tot, %k : i64
        %e2 = arith.select %bad, %snap#1, %err : i64
        scf.yield %t2, %e2 : i64, i64
      } else {
        llvm.store %null, %bp : !llvm.ptr, !llvm.ptr
        llvm.store %c0, %cp : i64, !llvm.ptr
        scf.yield %tot, %err : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    }
    %none = arith.cmpi eq, %sn#0, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %sn#1 : i64
    } else {
      %t = llvm.call @txn_begin(%s) : (!llvm.ptr) -> !llvm.ptr
      %not = llvm.icmp "eq" %t, %null : !llvm.ptr
      %y = scf.if %not -> (i64) {
        scf.yield %enomem : i64
      } else {
        // (installed, folded, error)
        %ap:3 = scf.for %p = %c0 to %np step %c1 iter_args(%ins = %c0, %fold = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
          %bp = llvm.getelementptr %bufs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %cp = llvm.getelementptr %cnts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          %k = llvm.load %cp : !llvm.ptr -> i64
          %sh = layout.load %d, @pdir::@shard[%p] : !llvm.ptr -> i64
          %some = arith.cmpi sgt, %k, %c0 : i64
          %z:3 = scf.if %some -> (i64, i64, i64) {
            // The last edit of each key: the map ends with each key's
            // highest index (without a map, every edit in order).
            %m = llvm.call @hm_create(%k) : (i64) -> !llvm.ptr
            %hasm = llvm.icmp "ne" %m, %null : !llvm.ptr
            scf.if %hasm {
              scf.for %i = %c0 to %k step %c1 : i64 {
                %o = arith.muli %i, %esz : i64
                %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %key = layout.load %e, @pedit::@key : !llvm.ptr -> i64
                %pp = llvm.call @hm_put(%m, %key, %i) : (!llvm.ptr, i64, i64) -> i64
              }
            }
            %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
            %w:3 = scf.for %i = %c0 to %k step %c1 iter_args(%a = %c0, %f = %c0, %e0 = %c0) -> (i64, i64, i64) : i64 {
              %o = arith.muli %i, %esz : i64
              %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %key = layout.load %e, @pedit::@key : !llvm.ptr -> i64
              llvm.store %i, %slot : i64, !llvm.ptr
              scf.if %hasm {
                %g = llvm.call @hm_get(%m, %key, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
              }
              %j = llvm.load %slot : !llvm.ptr -> i64
              %last = arith.cmpi eq, %j, %i : i64
              %v:3 = scf.if %last -> (i64, i64, i64) {
                %oid = layout.load %e, @pedit::@oid : !llvm.ptr -> i64
                %op = layout.load %e, @pedit::@op : !llvm.ptr -> i64
                %isput = arith.cmpi eq, %op, %kput : i64
                %rc = scf.if %isput -> (i64) {
                  %x = llvm.call @txn_coll_put(%t, %sh, %coll, %key, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
                  scf.yield %x : i64
                } else {
                  %x = llvm.call @txn_coll_del(%t, %sh, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
                  scf.yield %x : i64
                }
                %a1 = arith.addi %a, %c1 : i64
                %e1 = arith.minsi %e0, %rc : i64
                scf.yield %a1, %f, %e1 : i64, i64, i64
              } else {
                %f1 = arith.addi %f, %c1 : i64
                scf.yield %a, %f1, %e0 : i64, i64, i64
              }
              scf.yield %v#0, %v#1, %v#2 : i64, i64, i64
            }
            scf.if %hasm {
              llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
            }
            scf.yield %w#0, %w#1, %w#2 : i64, i64, i64
          } else {
            scf.yield %c0, %c0, %c0 : i64, i64, i64
          }
          %i2 = arith.addi %ins, %z#0 : i64
          %f2 = arith.addi %fold, %z#1 : i64
          %e2 = arith.minsi %err, %z#2 : i64
          scf.yield %i2, %f2, %e2 : i64, i64, i64
        }
        %built = arith.cmpi sge, %ap#2, %c0 : i64
        %cm = scf.if %built -> (i64) {
          %x = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          llvm.call @txn_abort(%t) : (!llvm.ptr) -> ()
          scf.yield %ap#2 : i64
        }
        %ok = arith.cmpi sge, %cm, %c0 : i64
        scf.if %ok {
          scf.for %p = %c0 to %np step %c1 : i64 {
            %bp = llvm.getelementptr %bufs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %cp = llvm.getelementptr %cnts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
            %k = llvm.load %cp : !llvm.ptr -> i64
            %some = arith.cmpi sgt, %k, %c0 : i64
            scf.if %some {
              %km1 = arith.subi %k, %c1 : i64
              %o = arith.muli %km1, %esz : i64
              %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %top = layout.load %e, @pedit::@seq : !llvm.ptr -> i64
              func.call @pend_drop(%s, %d, %p, %k, %top) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
            }
          }
          func.call @pstat(%s, %reason, %c1) : (!llvm.ptr, i64, i64) -> ()
          func.call @pstat(%s, %c3, %ap#0) : (!llvm.ptr, i64, i64) -> ()
          func.call @pstat(%s, %c4, %ap#1) : (!llvm.ptr, i64, i64) -> ()
          %f = arith.constant false
          %pub = func.call @rv_publish(%s, %d, %cm1, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
        }
        %res = arith.select %ok, %ap#0, %cm : i64
        scf.yield %res : i64
      }
      scf.for %p = %c0 to %np step %c1 : i64 {
        %bp = llvm.getelementptr %bufs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %buf, %null : !llvm.ptr
        scf.if %has {
          llvm.call @free(%buf) : (!llvm.ptr) -> ()
        }
      }
      scf.yield %y : i64
    }
    func.call @cm_unlock(%d) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // The RAM directory of coll, loaded (or created: one partition on shard
  // coll mod S) on first use: (directory, 0) | (null, err).
  func.func private @pd_find(%s: !llvm.ptr, %coll: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tag = layout.constant @PART_DIR_TAG
    %big = arith.cmpi uge, %coll, %tag : i64
    %slot = func.call @pd_bucket(%s, %coll) : (!llvm.ptr, i64) -> !llvm.ptr
    %noslot = llvm.icmp "eq" %slot, %null : !llvm.ptr
    %d0 = scf.if %noslot -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %h = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %x = func.call @pd_chain(%h, %coll) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %have = llvm.icmp "ne" %d0, %null : !llvm.ptr
    %r:2 = scf.if %have -> (!llvm.ptr, i64) {
      scf.yield %d0, %c0 : !llvm.ptr, i64
    } else {
      %bad = arith.ori %big, %noslot : i1
      %bcode = arith.select %big, %einval, %enomem : i64
      %x:2 = scf.if %bad -> (!llvm.ptr, i64) {
        scf.yield %null, %bcode : !llvm.ptr, i64
      } else {
        %dsz = layout.size @pdir
        %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
        %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
        %y:2 = scf.if %nod -> (!llvm.ptr, i64) {
          scf.yield %null, %enomem : !llvm.ptr, i64
        } else {
          %pmax = layout.constant @PART_MAX
          %los = layout.addr %d, @pdir::@lo : !llvm.ptr
          %shs = layout.addr %d, @pdir::@shard : !llvm.ptr
          %dc = func.call @dir_coll(%coll) : (i64) -> i64
          %n = llvm.call @coll_scan(%s, %c0, %dc, %c0, %cmax, %c0, %los, %shs, %pmax) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          %nbad = arith.cmpi slt, %n, %c0 : i64
          %none = arith.cmpi eq, %n, %c0 : i64
          // A new collection: one partition [0, 2^64) on shard coll mod S.
          %e = scf.if %none -> (i64) {
            %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
            %sh0 = arith.remui %coll, %ns : i64
            %p = llvm.call @coll_put(%s, %c0, %dc, %c0, %sh0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            layout.store %c0, %d, @pdir::@lo[%c0] : i64, !llvm.ptr
            layout.store %sh0, %d, @pdir::@shard[%c0] : i64, !llvm.ptr
            %pbad = arith.cmpi slt, %p, %c0 : i64
            %pe = arith.select %pbad, %p, %c1 : i64
            scf.yield %pe : i64
          } else {
            scf.yield %n : i64
          }
          %ebad = arith.cmpi slt, %e, %c0 : i64
          %z:2 = scf.if %ebad -> (!llvm.ptr, i64) {
            llvm.call @free(%d) : (!llvm.ptr) -> ()
            scf.yield %null, %e : !llvm.ptr, i64
          } else {
            %cm1 = arith.constant -1 : i64
            layout.store %coll, %d, @pdir::@coll : i64, !llvm.ptr
            layout.store %e, %d, @pdir::@n : i64, !llvm.ptr
            layout.store %cm1, %d, @pdir::@splitting : i64, !llvm.ptr
            // The first root vector, before anyone can see d.
            %rv0 = func.call @rv_build(%d, %cm1) : (!llvm.ptr, i64) -> !llvm.ptr
            layout.store %rv0, %d, @pdir::@rv : !llvm.ptr, !llvm.ptr
            %norv = llvm.icmp "eq" %rv0, %null : !llvm.ptr
            %pz:2 = scf.if %norv -> (!llvm.ptr, i64) {
              llvm.call @free(%d) : (!llvm.ptr) -> ()
              scf.yield %null, %enomem : !llvm.ptr, i64
            } else {
              // Publish unless a concurrent caller did first.
              %w = func.call @pd_link(%s, %slot, %d, %coll) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %lost = llvm.icmp "ne" %w, %d : !llvm.ptr
              scf.if %lost {
                llvm.call @free(%rv0) : (!llvm.ptr) -> ()
                llvm.call @free(%d) : (!llvm.ptr) -> ()
              }
              scf.yield %w, %c0 : !llvm.ptr, i64
            }
            scf.yield %pz#0, %pz#1 : !llvm.ptr, i64
          }
          %zz = arith.select %nbad, %n, %z#1 : i64
          %zp = arith.select %nbad, %null, %z#0 : !llvm.ptr
          scf.yield %zp, %zz : !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1 : !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // Partition of key: the last bound <= key (atomic loads: a split may
  // move the bounds meanwhile, which pd_enter detects).
  func.func private @pd_route(%d: !llvm.ptr, %key: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = layout.load %d, @pdir::@n atomic monotonic : !llvm.ptr -> i64
    // First index whose bound exceeds key, in [1, n].
    %r:2 = scf.while (%lo = %c1, %hi = %n) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%go) %lo, %hi : i64, i64
    } do {
    ^bb0(%l: i64, %h: i64):
      %s = arith.addi %l, %h : i64
      %mid = arith.shrui %s, %c1 : i64
      %b = layout.load %d, @pdir::@lo[%mid] atomic monotonic : !llvm.ptr -> i64
      %le = arith.cmpi ule, %b, %key : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nl = arith.select %le, %m1, %l : i64
      %nh = arith.select %le, %h, %mid : i64
      scf.yield %nl, %nh : i64, i64
    }
    %p = arith.subi %r#0, %c1 : i64
    return %p : i64
  }
  // Last key of partition p (atomic loads, as pd_route).
  func.func private @pd_hi(%d: !llvm.ptr, %p: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %n = layout.load %d, @pdir::@n atomic monotonic : !llvm.ptr -> i64
    %p1 = arith.addi %p, %c1 : i64
    %last = arith.cmpi eq, %p1, %n : i64
    %r = scf.if %last -> (i64) {
      scf.yield %cmax : i64
    } else {
      %b = layout.load %d, @pdir::@lo[%p1] atomic monotonic : !llvm.ptr -> i64
      %h = arith.subi %b, %c1 : i64
      scf.yield %h : i64
    }
    return %r : i64
  }
  // Enters the partition of key as a writer, waiting while the collection
  // is being split: (partition, shard, its last key).  Lock-free: route
  // by the bounds of version v, count in flight, then re-check that no
  // split started and the version is still v (else back out and retry);
  // see the header.
  func.func private @pd_enter(%s: !llvm.ptr, %d: !llvm.ptr, %key: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %r:3 = scf.while (%done = %false, %p = %c0, %sh = %c0, %hi = %c0) : (i1, i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.xori %done, %true : i1
      scf.condition(%go) %p, %sh, %hi : i64, i64, i64
    } do {
    ^bb0(%p0: i64, %s0: i64, %h0: i64):
      %v0 = layout.load %d, @pdir::@version atomic acquire : !llvm.ptr -> i64
      %sp0 = layout.load %d, @pdir::@splitting atomic acquire : !llvm.ptr -> i64
      %busy0 = arith.cmpi ne, %sp0, %cmax : i64
      %res:4 = scf.if %busy0 -> (i1, i64, i64, i64) {
        scf.yield %false, %c0, %c0, %c0 : i1, i64, i64, i64
      } else {
        %p = func.call @pd_route(%d, %key) : (!llvm.ptr, i64) -> i64
        %sh = layout.load %d, @pdir::@shard[%p] atomic monotonic : !llvm.ptr -> i64
        %hi = func.call @pd_hi(%d, %p) : (!llvm.ptr, i64) -> i64
        %fa = layout.addr %d, @pdir::@inflight[%p] : !llvm.ptr
        %o = llvm.atomicrmw add %fa, %c1 seq_cst : !llvm.ptr, i64
        %sp1 = layout.load %d, @pdir::@splitting atomic seq_cst : !llvm.ptr -> i64
        %v1 = layout.load %d, @pdir::@version atomic acquire : !llvm.ptr -> i64
        %idle = arith.cmpi eq, %sp1, %cmax : i64
        %same = arith.cmpi eq, %v1, %v0 : i64
        %ok = arith.andi %idle, %same : i1
        scf.if %ok {
        } else {
          %o2 = llvm.atomicrmw sub %fa, %c1 seq_cst : !llvm.ptr, i64
        }
        scf.yield %ok, %p, %sh, %hi : i1, i64, i64, i64
      }
      %retry = arith.xori %res#0, %true : i1
      scf.if %retry {
        llvm.call @sched_yield() : () -> ()
      }
      scf.yield %res#0, %res#1, %res#2, %res#3 : i1, i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }
  // Leaves partition p as a writer.
  func.func private @pd_exit(%s: !llvm.ptr, %d: !llvm.ptr, %p: i64) {
    %c1 = arith.constant 1 : i64
    %fa = layout.addr %d, @pdir::@inflight[%p] : !llvm.ptr
    %o = llvm.atomicrmw sub %fa, %c1 seq_cst : !llvm.ptr, i64
    return
  }
  // Shard holding the fewest partitions of d, other than src (the
  // splitter, which alone changes the shards).
  func.func private @pd_target(%s: !llvm.ptr, %d: !llvm.ptr, %src: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %n = layout.load %d, @pdir::@n : !llvm.ptr -> i64
    %best:2 = scf.for %c = %c0 to %ns step %c1 iter_args(%b = %c0, %bc = %cmax) -> (i64, i64) : i64 {
      %cnt = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %sh = layout.load %d, @pdir::@shard[%i] : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %sh, %c : i64
        %x = arith.extui %eq : i1 to i64
        %k2 = arith.addi %k, %x : i64
        scf.yield %k2 : i64
      }
      %other = arith.cmpi ne, %c, %src : i64
      %less = arith.cmpi ult, %cnt, %bc : i64
      %take = arith.andi %other, %less : i1
      %nb = arith.select %take, %c, %b : i64
      %nbc = arith.select %take, %cnt, %bc : i64
      scf.yield %nb, %nbc : i64, i64
    }
    return %best#0 : i64
  }
  // Splits partition p at its median key (see the header).
  func.func private @pd_split(%s: !llvm.ptr, %d: !llvm.ptr, %p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %cmax = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pmax = layout.constant @PART_MAX
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    // The partition count changes only under the splitting mark, which
    // one splitter at a time takes by CAS (seq_cst: the writers' Dekker
    // partner, pd_enter).
    %n = layout.load %d, @pdir::@n atomic monotonic : !llvm.ptr -> i64
    %inr = arith.cmpi ult, %p, %n : i64
    %room = arith.cmpi ult, %n, %pmax : i64
    %multi = arith.cmpi uge, %ns, %c2 : i64
    %a1 = arith.andi %inr, %room : i1
    %a2 = arith.andi %a1, %multi : i1
    %ok = scf.if %a2 -> (i1) {
      %spa = layout.addr %d, @pdir::@splitting : !llvm.ptr
      %x = llvm.cmpxchg %spa, %cmax, %p seq_cst seq_cst : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %oa = layout.addr %d, @pdir::@ops[%p] : !llvm.ptr
        llvm.store %c0, %oa atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      scf.yield %won : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %ok -> (i64) {
      // Ordered handoff: writers wait (splitting is set); wait for the
      // writers already in, then publish every pending edit.
      scf.while : () -> () {
        %n1 = layout.load %d, @pdir::@n atomic monotonic : !llvm.ptr -> i64
        %f = scf.for %i = %c0 to %n1 step %c1 iter_args(%fa = %c0) -> (i64) : i64 {
          %fx = layout.load %d, @pdir::@inflight[%i] atomic seq_cst : !llvm.ptr -> i64
          %fa2 = arith.addi %fa, %fx : i64
          scf.yield %fa2 : i64
        }
        %busy = arith.cmpi ne, %f, %c0 : i64
        scf.condition(%busy)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
      %c2r = arith.constant 2 : i64
      %fl = func.call @close(%s, %d, %cmax, %c2r) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %flok = arith.cmpi sge, %fl, %c0 : i64
      %x = scf.if %flok -> (i64) {
        func.call @cm_lock(%d) : (!llvm.ptr) -> ()
        // Readers of p wait from here on; the grace period inside the
        // publication lets those already routed by the old bound finish.
        %fls = arith.constant false
        %mv = func.call @rv_publish(%s, %d, %p, %fls) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
        %y = scf.if %mv -> (i64) {
          %m = func.call @split_move(%s, %d, %p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %tru = arith.constant true
          %fin = func.call @rv_publish(%s, %d, %cmax, %tru) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
          scf.yield %m : i64
        } else {
          scf.yield %enomem : i64
        }
        func.call @cm_unlock(%d) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      } else {
        scf.yield %fl : i64
      }
      layout.store %cmax, %d, @pdir::@splitting atomic seq_cst : i64, !llvm.ptr
      scf.yield %x : i64
    } else {
      scf.yield %ebusy : i64
    }
    return %r : i64
  }
  // Moves the upper half of partition p to another shard and publishes
  // the new bound in the directory (the caller holds the closer mutex and
  // has published every pending edit).  0 | err.
  func.func private @split_move(%s: !llvm.ptr, %d: !llvm.ptr, %p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %cmax = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %coll = layout.load %d, @pdir::@coll : !llvm.ptr -> i64
    %lo = layout.load %d, @pdir::@lo[%p] : !llvm.ptr -> i64
    %src = layout.load %d, @pdir::@shard[%p] : !llvm.ptr -> i64
    %hi = func.call @pd_hi(%d, %p) : (!llvm.ptr, i64) -> i64
    %dst = func.call @pd_target(%s, %d, %src) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // Read the partition's entries (doubling buffers).
    %c1024 = arith.constant 1024 : i64
    %b0 = arith.muli %c1024, %c8 : i64
    %k0 = llvm.call @alloc(%b0) : (i64) -> !llvm.ptr
    %o0 = llvm.call @alloc(%b0) : (i64) -> !llvm.ptr
    // (keys, oids, cap, count, next key, state 1 more / 0 done / < 0 err)
    %rd:6 = scf.while (%kb = %k0, %ob = %o0, %cap = %c1024, %cnt = %c0, %cur = %lo, %st = %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) {
      %go = arith.cmpi eq, %st, %c1 : i64
      scf.condition(%go) %kb, %ob, %cap, %cnt, %cur, %st : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
    } do {
    ^bb0(%kb2: !llvm.ptr, %ob2: !llvm.ptr, %cap2: i64, %cnt2: i64, %cur2: i64, %st2: i64):
      %nk = llvm.icmp "eq" %kb2, %null : !llvm.ptr
      %no = llvm.icmp "eq" %ob2, %null : !llvm.ptr
      %nomem = arith.ori %nk, %no : i1
      %step:6 = scf.if %nomem -> (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) {
        scf.yield %kb2, %ob2, %cap2, %cnt2, %cur2, %enomem : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
      } else {
        %full = arith.cmpi eq, %cnt2, %cap2 : i64
        %g:3 = scf.if %full -> (!llvm.ptr, !llvm.ptr, i64) {
          %ncap = arith.muli %cap2, %c2 : i64
          %nb = arith.muli %ncap, %c8 : i64
          %nkb = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
          %nob = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
          %ob8 = arith.muli %cnt2, %c8 : i64
          %hk = llvm.icmp "ne" %nkb, %null : !llvm.ptr
          scf.if %hk {
            %m = llvm.call @memcpy(%nkb, %kb2, %ob8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          %ho = llvm.icmp "ne" %nob, %null : !llvm.ptr
          scf.if %ho {
            %m = llvm.call @memcpy(%nob, %ob2, %ob8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          llvm.call @free(%kb2) : (!llvm.ptr) -> ()
          llvm.call @free(%ob2) : (!llvm.ptr) -> ()
          scf.yield %nkb, %nob, %ncap : !llvm.ptr, !llvm.ptr, i64
        } else {
          scf.yield %kb2, %ob2, %cap2 : !llvm.ptr, !llvm.ptr, i64
        }
        %gk = llvm.icmp "eq" %g#0, %null : !llvm.ptr
        %go2 = llvm.icmp "eq" %g#1, %null : !llvm.ptr
        %gbad = arith.ori %gk, %go2 : i1
        %h:6 = scf.if %gbad -> (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) {
          scf.yield %g#0, %g#1, %g#2, %cnt2, %cur2, %enomem : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
        } else {
          %want = arith.subi %g#2, %cnt2 : i64
          %kp = llvm.getelementptr %g#0[%cnt2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %op = llvm.getelementptr %g#1[%cnt2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %m = llvm.call @coll_scan(%s, %src, %coll, %cur2, %hi, %c0, %kp, %op, %want) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          %mbad = arith.cmpi slt, %m, %c0 : i64
          %i:6 = scf.if %mbad -> (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) {
            scf.yield %g#0, %g#1, %g#2, %cnt2, %cur2, %m : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
          } else {
            %cnt3 = arith.addi %cnt2, %m : i64
            %more0 = arith.cmpi eq, %m, %want : i64
            %lm = arith.subi %cnt3, %c1 : i64
            %lp = llvm.getelementptr %g#0[%lm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %lk = llvm.load %lp : !llvm.ptr -> i64
            %atend = arith.cmpi uge, %lk, %hi : i64
            %ne = arith.xori %atend, %more0 : i1
            %more = arith.andi %more0, %ne : i1
            %nx = arith.addi %lk, %c1 : i64
            %st3 = arith.extui %more : i1 to i64
            scf.yield %g#0, %g#1, %g#2, %cnt3, %nx, %st3 : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
          }
          scf.yield %i#0, %i#1, %i#2, %i#3, %i#4, %i#5 : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
        }
        scf.yield %h#0, %h#1, %h#2, %h#3, %h#4, %h#5 : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
      }
      scf.yield %step#0, %step#1, %step#2, %step#3, %step#4, %step#5 : !llvm.ptr, !llvm.ptr, i64, i64, i64, i64
    }
    %rerr = arith.cmpi slt, %rd#5, %c0 : i64
    %few = arith.cmpi ult, %rd#3, %c2 : i64
    %res = scf.if %rerr -> (i64) {
      scf.yield %rd#5 : i64
    } else {
      %x = scf.if %few -> (i64) {
        scf.yield %enodata : i64
      } else {
        %half = arith.shrui %rd#3, %c1 : i64
        %mp = llvm.getelementptr %rd#0[%half] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %mid = llvm.load %mp : !llvm.ptr -> i64
        %t = llvm.call @txn_begin(%s) : (!llvm.ptr) -> !llvm.ptr
        %nt = llvm.icmp "eq" %t, %null : !llvm.ptr
        %y = scf.if %nt -> (i64) {
          scf.yield %enomem : i64
        } else {
          %e1 = scf.for %j = %half to %rd#3 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
            %kp = llvm.getelementptr %rd#0[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %op = llvm.getelementptr %rd#1[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %k = llvm.load %kp : !llvm.ptr -> i64
            %o = llvm.load %op : !llvm.ptr -> i64
            %a = llvm.call @txn_coll_del(%t, %src, %coll, %k) : (!llvm.ptr, i64, i64, i64) -> i64
            %b = llvm.call @txn_coll_put(%t, %dst, %coll, %k, %o) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            %ab = arith.minsi %a, %b : i64
            %e2 = arith.minsi %e, %ab : i64
            scf.yield %e2 : i64
          }
          %dc = func.call @dir_coll(%coll) : (i64) -> i64
          %e3 = llvm.call @txn_coll_put(%t, %c0, %dc, %mid, %dst) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %cm = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
          %e4 = arith.minsi %e1, %e3 : i64
          %e5 = arith.minsi %e4, %cm : i64
          %okc = arith.cmpi sge, %e5, %c0 : i64
          scf.if %okc {
            // Publish the bound: shift partitions p+1.. up by one (atomic
            // stores: writers that read splitting just before it was set
            // may still be routing; their version re-check backs them out).
            %n2 = layout.load %d, @pdir::@n : !llvm.ptr -> i64
            %p1 = arith.addi %p, %c1 : i64
            %cnt = arith.subi %n2, %p1 : i64
            scf.for %q = %c0 to %cnt step %c1 : i64 {
              %from = arith.subi %n2, %q : i64
              %fm = arith.subi %from, %c1 : i64
              %l = layout.load %d, @pdir::@lo[%fm] : !llvm.ptr -> i64
              %h2 = layout.load %d, @pdir::@shard[%fm] : !llvm.ptr -> i64
              %o2 = layout.load %d, @pdir::@ops[%fm] : !llvm.ptr -> i64
              %f2 = layout.load %d, @pdir::@inflight[%fm] : !llvm.ptr -> i64
              layout.store %l, %d, @pdir::@lo[%from] atomic monotonic : i64, !llvm.ptr
              layout.store %h2, %d, @pdir::@shard[%from] atomic monotonic : i64, !llvm.ptr
              layout.store %o2, %d, @pdir::@ops[%from] : i64, !llvm.ptr
              layout.store %f2, %d, @pdir::@inflight[%from] : i64, !llvm.ptr
              %pf = layout.addr %d, @pdir::@pend[%fm] : !llvm.ptr
              %pt = layout.addr %d, @pdir::@pend[%from] : !llvm.ptr
              %pbytes = layout.size @ppend
              %pm = llvm.call @memcpy(%pt, %pf, %pbytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            }
            // The new partition's pending list starts empty (every list is
            // empty: the split published them and holds the writers off).
            %pn = layout.addr %d, @pdir::@pend[%p1] : !llvm.ptr
            %pbytes2 = layout.size @ppend
            %z8 = arith.constant 0 : i8
            "llvm.intr.memset"(%pn, %z8, %pbytes2) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
            layout.store %mid, %d, @pdir::@lo[%p1] atomic monotonic : i64, !llvm.ptr
            layout.store %dst, %d, @pdir::@shard[%p1] atomic monotonic : i64, !llvm.ptr
            layout.store %c0, %d, @pdir::@ops[%p1] : i64, !llvm.ptr
            layout.store %c0, %d, @pdir::@inflight[%p1] : i64, !llvm.ptr
            %n3 = arith.addi %n2, %c1 : i64
            layout.store %n3, %d, @pdir::@n atomic monotonic : i64, !llvm.ptr
            %v = layout.load %d, @pdir::@version : !llvm.ptr -> i64
            %v1 = arith.addi %v, %c1 : i64
            layout.store %v1, %d, @pdir::@version atomic release : i64, !llvm.ptr
          }
          %z = arith.select %okc, %c0, %e5 : i64
          scf.yield %z : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    %fk = llvm.icmp "ne" %rd#0, %null : !llvm.ptr
    scf.if %fk {
      llvm.call @free(%rd#0) : (!llvm.ptr) -> ()
    }
    %fo = llvm.icmp "ne" %rd#1, %null : !llvm.ptr
    scf.if %fo {
      llvm.call @free(%rd#1) : (!llvm.ptr) -> ()
    }
    return %res : i64
  }

  // A writer's edit of key: appended to its partition's list; closes the
  // lists that reached @PEND_BATCH and splits a partition whose demand
  // reached the threshold.
  func.func private @edit(%s: !llvm.ptr, %coll: i64, %key: i64, %oid: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm3 = arith.constant -3 : i64
    %kbatch = layout.constant @PEND_BATCH
    %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %p, %sh, %hi = func.call @pd_enter(%s, %d, %key) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
      %n = func.call @pend_push(%s, %d, %p, %key, %oid, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      func.call @pd_exit(%s, %d, %p) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %hot = func.call @demand(%s, %d, %p, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %full = arith.cmpi sge, %n, %kbatch : i64
      scf.if %full {
        %x = func.call @close(%s, %d, %cm3, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      }
      scf.if %hot {
        %x = func.call @pd_split(%s, %d, %p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      %nbad = arith.cmpi slt, %n, %c0 : i64
      %y = arith.select %nbad, %n, %c0 : i64
      scf.yield %y : i64
    }
    return %r : i64
  }
  func.func @pcoll_put(%s: !llvm.ptr, %coll: i64, %key: i64, %oid: i64) -> i64 {
    %kp = layout.constant @PEDIT_PUT
    %r = func.call @edit(%s, %coll, %key, %oid, %kp) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @pcoll_del(%s: !llvm.ptr, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %kd = layout.constant @PEDIT_DEL
    %r = func.call @edit(%s, %coll, %key, %c0, %kd) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @pcoll_flush(%s: !llvm.ptr, %coll: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %x = func.call @close(%s, %d, %cm1, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @pcoll_get(%s: !llvm.ptr, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %sh, %p, %hi, %tok = func.call @rd_route(%s, %d, %key) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64, i64)
      %x = llvm.call @coll_get(%s, %sh, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
      llvm.call @st_rd_exit(%s, %tok) : (!llvm.ptr, i64) -> ()
      %hot = func.call @demand(%s, %d, %p, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      scf.if %hot {
        %y = func.call @pd_split(%s, %d, %p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @pcoll_scan(%s: !llvm.ptr, %coll: i64, %lo: i64, %hi: i64, %keys: !llvm.ptr, %oids: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      // (next key, total, state 1 more / 0 done / < 0 err)
      %w:3 = scf.while (%cur = %lo, %tot = %c0, %st = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi eq, %st, %c1 : i64
        %room = arith.cmpi ult, %tot, %max : i64
        %inr = arith.cmpi ule, %cur, %hi : i64
        %a = arith.andi %more, %room : i1
        %go = arith.andi %a, %inr : i1
        scf.condition(%go) %cur, %tot, %st : i64, i64, i64
      } do {
      ^bb0(%cur2: i64, %tot2: i64, %st2: i64):
        %sh, %p, %phi, %tok = func.call @rd_route(%s, %d, %cur2) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64, i64)
        %top = arith.minui %phi, %hi : i64
        %kp = llvm.getelementptr %keys[%tot2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %op = llvm.getelementptr %oids[%tot2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %left = arith.subi %max, %tot2 : i64
        %n = llvm.call @coll_scan(%s, %sh, %coll, %cur2, %top, %c0, %kp, %op, %left) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        llvm.call @st_rd_exit(%s, %tok) : (!llvm.ptr, i64) -> ()
        %nb = arith.cmpi slt, %n, %c0 : i64
        %charge = arith.select %nb, %c1, %n : i64
        %hot = func.call @demand(%s, %d, %p, %charge) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
        scf.if %hot {
          %y = func.call @pd_split(%s, %d, %p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        }
        %out:3 = scf.if %nb -> (i64, i64, i64) {
          scf.yield %cur2, %tot2, %n : i64, i64, i64
        } else {
          %t3 = arith.addi %tot2, %n : i64
          %last = arith.cmpi eq, %phi, %cmax : i64
          %nx = arith.addi %phi, %c1 : i64
          %st3 = arith.select %last, %c0, %c1 : i64
          scf.yield %nx, %t3, %st3 : i64, i64, i64
        }
        scf.yield %out#0, %out#1, %out#2 : i64, i64, i64
      }
      %err = arith.cmpi slt, %w#2, %c0 : i64
      %x = arith.select %err, %w#2, %w#1 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @pcoll_parts(%s: !llvm.ptr, %coll: i64, %los: !llvm.ptr, %shards: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      // From the published root vector, inside a reader epoch.
      %tok = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      %v = layout.load %d, @pdir::@rv atomic acquire : !llvm.ptr -> !llvm.ptr
      %n = layout.load %v, @prv::@n : !llvm.ptr -> i64
      %m = arith.minui %n, %max : i64
      scf.for %i = %c0 to %m step %c1 : i64 {
        %l = layout.load %v, @prv::@lo[%i] : !llvm.ptr -> i64
        %h = layout.load %v, @prv::@shard[%i] : !llvm.ptr -> i64
        %lp = llvm.getelementptr %los[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %hp = llvm.getelementptr %shards[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
        llvm.store %h, %hp : i64, !llvm.ptr
      }
      llvm.call @st_rd_exit(%s, %tok) : (!llvm.ptr, i64) -> ()
      scf.yield %n : i64
    }
    return %r : i64
  }
  func.func @pcoll_split(%s: !llvm.ptr, %coll: i64, %p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %x = func.call @pd_split(%s, %d, %p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Bulk load (see the header): the order check is a parallel reduction;
  // each partition's run (found by binary search for its upper bound)
  // loads as its own parallel loop iteration: runs of different shards
  // take different shard locks and trees, runs of one shard meet on its
  // lock.  The first error in partition order is returned (the other runs
  // are loaded).
  func.func @pcoll_load(%s: !llvm.ptr, %coll: i64, %keys: !llvm.ptr, %oids: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %cmax = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %t = arith.constant true
    // Strictly ascending keys.
    %two = arith.cmpi ugt, %n, %c1 : i64
    %asc = scf.if %two -> (i1) {
      %v = work.parallel_reduce andi %c1 to %n {
      ^bb0(%i: i64):
        %k1 = arith.constant 1 : i64
        %im = arith.subi %i, %k1 : i64
        %pp = llvm.getelementptr %keys[%im] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pk = llvm.load %pp : !llvm.ptr -> i64
        %ck = llvm.load %cp : !llvm.ptr -> i64
        %up = arith.cmpi ult, %pk, %ck : i64
        %x = arith.extui %up : i1 to i64
        work.reduce_yield %x
      }
      %ok = arith.cmpi ne, %v, %c0 : i64
      scf.yield %ok : i1
    } else {
      scf.yield %t : i1
    }
    %r = scf.if %asc -> (i64) {
      %d, %e = func.call @pd_find(%s, %coll) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %bad = arith.cmpi slt, %e, %c0 : i64
      %x = scf.if %bad -> (i64) {
        scf.yield %e : i64
      } else {
        // Pending edits first, then each partition's run in one batch.
        %fl = func.call @close(%s, %d, %cmax, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %flbad = arith.cmpi slt, %fl, %c0 : i64
        %y = scf.if %flbad -> (i64) {
          scf.yield %fl : i64
        } else {
          func.call @cm_lock(%d) : (!llvm.ptr) -> ()
          %np = layout.load %d, @pdir::@n : !llvm.ptr -> i64
          %pmax = layout.constant @PART_MAX
          %pm1 = arith.addi %pmax, %c1 : i64
          %bnd = llvm.alloca %pm1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %sts = llvm.alloca %pmax x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          // Partition p takes keys [bnd[p], bnd[p + 1]).
          llvm.store %c0, %bnd : i64, !llvm.ptr
          scf.for %p = %c0 to %np step %c1 : i64 {
            %bp = llvm.getelementptr %bnd[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %from = llvm.load %bp : !llvm.ptr -> i64
            %hi = func.call @pd_hi(%d, %p) : (!llvm.ptr, i64) -> i64
            // First index in [from, n) whose key exceeds hi.
            %b:2 = scf.while (%lo = %from, %hb = %n) : (i64, i64) -> (i64, i64) {
              %go = arith.cmpi ult, %lo, %hb : i64
              scf.condition(%go) %lo, %hb : i64, i64
            } do {
            ^bb0(%l: i64, %h: i64):
              %sum = arith.addi %l, %h : i64
              %mid = arith.shrui %sum, %c1 : i64
              %kp = llvm.getelementptr %keys[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %kv = llvm.load %kp : !llvm.ptr -> i64
              %le = arith.cmpi ule, %kv, %hi : i64
              %m1 = arith.addi %mid, %c1 : i64
              %nl = arith.select %le, %m1, %l : i64
              %nh = arith.select %le, %h, %mid : i64
              scf.yield %nl, %nh : i64, i64
            }
            %p1 = arith.addi %p, %c1 : i64
            %bq = llvm.getelementptr %bnd[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %b#0, %bq : i64, !llvm.ptr
          }
          work.parallel_for %c0 to %np grain %c1 {
          ^bb0(%p: i64):
            %k0 = arith.constant 0 : i64
            %k1 = arith.constant 1 : i64
            %bp = llvm.getelementptr %bnd[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %i = llvm.load %bp : !llvm.ptr -> i64
            %p1 = arith.addi %p, %k1 : i64
            %bq = llvm.getelementptr %bnd[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %j = llvm.load %bq : !llvm.ptr -> i64
            %m = arith.subi %j, %i : i64
            %some = arith.cmpi sgt, %m, %k0 : i64
            %st = scf.if %some -> (i64) {
              %sh = layout.load %d, @pdir::@shard[%p] : !llvm.ptr -> i64
              %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %op = llvm.getelementptr %oids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %l = llvm.call @coll_load(%s, %sh, %coll, %kp, %op, %m) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
              %lbad = arith.cmpi slt, %l, %k0 : i64
              %e3 = arith.select %lbad, %l, %k0 : i64
              scf.yield %e3 : i64
            } else {
              scf.yield %k0 : i64
            }
            %sp = llvm.getelementptr %sts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %st, %sp : i64, !llvm.ptr
            work.parallel_yield
          }
          %first = scf.for %p = %c0 to %np step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %sp = llvm.getelementptr %sts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %st = llvm.load %sp : !llvm.ptr -> i64
            %none = arith.cmpi eq, %err, %c0 : i64
            %e2 = arith.select %none, %st, %err : i64
            scf.yield %e2 : i64
          }
          func.call @cm_unlock(%d) : (!llvm.ptr) -> ()
          %lok = arith.cmpi eq, %first, %c0 : i64
          scf.if %lok {
            func.call @pstat(%s, %c6, %n) : (!llvm.ptr, i64, i64) -> ()
          }
          %z = arith.select %lok, %n, %first : i64
          scf.yield %z : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // Directory d has a list to close: any pending edit (flush), or one
  // whose oldest edit is past the deadline (tick).  Read without the
  // locks: it only chooses, and close re-checks under them.
  func.func private @dir_due(%s: !llvm.ptr, %d: !llvm.ptr, %flush: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %kdl = layout.constant @PEND_DEADLINE_NS
    %np = layout.load %d, @pdir::@n atomic monotonic : !llvm.ptr -> i64
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %any = scf.for %p = %c0 to %np step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %pe = layout.addr %d, @pdir::@pend[%p] : !llvm.ptr
      %n = layout.load %pe, @ppend::@n atomic acquire : !llvm.ptr -> i64
      %t0 = layout.load %pe, @ppend::@t0 : !llvm.ptr -> i64
      %has = arith.cmpi sgt, %n, %c0 : i64
      %age = arith.subi %now, %t0 : i64
      %old = arith.cmpi sge, %age, %kdl : i64
      %ripe = arith.ori %flush, %old : i1
      %due = arith.andi %has, %ripe : i1
      %a2 = arith.ori %a, %due : i1
      scf.yield %a2 : i1
    }
    return %any : i1
  }
  func.func @st_parts_pending(%s: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %h = layout.load %s, @store::@parts atomic acquire : !llvm.ptr -> !llvm.ptr
    // Directories are only unlinked at unmount, so the list is stable.
    %r:2 = scf.while (%d = %h, %a = %f) : (!llvm.ptr, i1) -> (!llvm.ptr, i1) {
      %nn = llvm.icmp "ne" %d, %null : !llvm.ptr
      %true = arith.constant true
      %na = arith.xori %a, %true : i1
      %go = arith.andi %nn, %na : i1
      scf.condition(%go) %d, %a : !llvm.ptr, i1
    } do {
    ^bb0(%d2: !llvm.ptr, %a2: i1):
      %due = func.call @dir_due(%s, %d2, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i1
      %nx = layout.load %d2, @pdir::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %due : !llvm.ptr, i1
    }
    return %r#1 : i1
  }
  // Maintenance (tick: lists whose oldest edit is past the deadline) or
  // store_sync (flush: every pending list): runs tick_job or flush_job for
  // each collection directory with something to close, as one fork/join
  // group (the directories live until unmount, so the list is walked from
  // its head without the lock); returns the first error in list order.
  func.func private @parts_each(%s: !llvm.ptr, %flush: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.load %s, @store::@parts atomic acquire : !llvm.ptr -> !llvm.ptr
    // Directories are only unlinked at unmount, so the list is stable.
    %cnt:2 = scf.while (%d = %h, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %nn = llvm.icmp "ne" %d, %null : !llvm.ptr
      scf.condition(%nn) %d, %k : !llvm.ptr, i64
    } do {
    ^bb0(%d2: !llvm.ptr, %k2: i64):
      %nx = layout.load %d2, @pdir::@next : !llvm.ptr -> !llvm.ptr
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %nx, %k3 : !llvm.ptr, i64
    }
    %nd = arith.addi %cnt#1, %c0 : i64
    %jsz = layout.size @pdir_job
    %jb = arith.muli %nd, %jsz : i64
    %some = arith.cmpi ne, %nd, %c0 : i64
    %r = scf.if %some -> (i64) {
      %jobs = llvm.call @alloc(%jb) : (i64) -> !llvm.ptr
      %nomem = llvm.icmp "eq" %jobs, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        %enomem = arith.constant -12 : i64
        scf.yield %enomem : i64
      } else {
        // Jobs for the directories with something to close, packed.
        %sel:2 = scf.for %i = %c0 to %nd step %c1 iter_args(%d = %h, %m = %c0) -> (!llvm.ptr, i64) : i64 {
          %due = func.call @dir_due(%s, %d, %flush) : (!llvm.ptr, !llvm.ptr, i1) -> i1
          %m2 = scf.if %due -> (i64) {
            %jo = arith.muli %m, %jsz : i64
            %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %s, %j, @pdir_job::@store : !llvm.ptr, !llvm.ptr
            layout.store %d, %j, @pdir_job::@dir : !llvm.ptr, !llvm.ptr
            layout.store %c0, %j, @pdir_job::@rc : i64, !llvm.ptr
            %m1 = arith.addi %m, %c1 : i64
            scf.yield %m1 : i64
          } else {
            scf.yield %m : i64
          }
          %nx = layout.load %d, @pdir::@next : !llvm.ptr -> !llvm.ptr
          scf.yield %nx, %m2 : !llvm.ptr, i64
        }
        %n = arith.addi %sel#1, %c0 : i64
        %any = arith.cmpi ne, %n, %c0 : i64
        scf.if %any {
          %g = work.group_new
          scf.for %i = %c1 to %n step %c1 : i64 {
            %jo = arith.muli %i, %jsz : i64
            %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            scf.if %flush {
              work.group_spawn %g, @flush_job(%j) batch
            } else {
              work.group_spawn %g, @tick_job(%j) batch
            }
          }
          scf.if %flush {
            %y = func.call @flush_job(%jobs) : (!llvm.ptr) -> i64
          } else {
            %y = func.call @tick_job(%jobs) : (!llvm.ptr) -> i64
          }
          work.group_wait %g
        }
        %first = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
          %jo = arith.muli %i, %jsz : i64
          %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rc = layout.load %j, @pdir_job::@rc : !llvm.ptr -> i64
          %bad = arith.cmpi slt, %rc, %c0 : i64
          %none = arith.cmpi eq, %e, %c0 : i64
          %take = arith.andi %bad, %none : i1
          %e2 = arith.select %take, %rc, %e : i64
          scf.yield %e2 : i64
        }
        llvm.call @free(%jobs) : (!llvm.ptr) -> ()
        scf.yield %first : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Closes the lists of one directory whose oldest edit passed the
  // deadline (parts_each chose it as due).
  func.func private @tick_job(%j: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm2 = arith.constant -2 : i64
    %s = layout.load %j, @pdir_job::@store : !llvm.ptr -> !llvm.ptr
    %d2 = layout.load %j, @pdir_job::@dir : !llvm.ptr -> !llvm.ptr
    %x = func.call @close(%s, %d2, %cm2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    layout.store %x, %j, @pdir_job::@rc : i64, !llvm.ptr
    return %x : i64
  }
  // Closes every pending list of one directory.
  func.func private @flush_job(%j: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %s = layout.load %j, @pdir_job::@store : !llvm.ptr -> !llvm.ptr
    %d2 = layout.load %j, @pdir_job::@dir : !llvm.ptr -> !llvm.ptr
    %x = func.call @close(%s, %d2, %cm1, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    layout.store %x, %j, @pdir_job::@rc : i64, !llvm.ptr
    return %x : i64
  }
  func.func @st_parts_tick(%s: !llvm.ptr) {
    %f = arith.constant false
    %r = func.call @parts_each(%s, %f) : (!llvm.ptr, i1) -> i64
    return
  }
  func.func @st_parts_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %k, %c7 : i64
    %r = scf.if %ok -> (i64) {
      %p = layout.addr %s, @store::@pstats[%k] : !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // Unmount: frees the RAM directories, their pending lists (published by
  // the unmount's st_parts_flush) and root vectors.
  func.func @st_parts_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pmax = layout.constant @PART_MAX
    %h = layout.load %s, @store::@parts : !llvm.ptr -> !llvm.ptr
    %e = scf.while (%d = %h) : (!llvm.ptr) -> !llvm.ptr {
      %nn = llvm.icmp "ne" %d, %null : !llvm.ptr
      scf.condition(%nn) %d : !llvm.ptr
    } do {
    ^bb0(%d2: !llvm.ptr):
      %nx = layout.load %d2, @pdir::@next : !llvm.ptr -> !llvm.ptr
      scf.for %p = %c0 to %pmax step %c1 : i64 {
        %pe = layout.addr %d2, @pdir::@pend[%p] : !llvm.ptr
        %b = layout.load %pe, @ppend::@buf : !llvm.ptr -> !llvm.ptr
        %hb = llvm.icmp "ne" %b, %null : !llvm.ptr
        scf.if %hb {
          llvm.call @free(%b) : (!llvm.ptr) -> ()
        }
      }
      %v = layout.load %d2, @pdir::@rv : !llvm.ptr -> !llvm.ptr
      %hv = llvm.icmp "ne" %v, %null : !llvm.ptr
      scf.if %hv {
        llvm.call @free(%v) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%d2) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    layout.store %null, %s, @store::@parts : !llvm.ptr, !llvm.ptr
    %idx = layout.load %s, @store::@parts_idx : !llvm.ptr -> !llvm.ptr
    %hidx = llvm.icmp "ne" %idx, %null : !llvm.ptr
    scf.if %hidx {
      llvm.call @free(%idx) : (!llvm.ptr) -> ()
    }
    layout.store %null, %s, @store::@parts_idx : !llvm.ptr, !llvm.ptr
    return
  }
  // Unmount and sync: every collection's pending edits are published (and
  // durable) before the volume goes.  The first error | 0.
  func.func @st_parts_flush(%s: !llvm.ptr) -> i64 {
    %t = arith.constant true
    %r = func.call @parts_each(%s, %t) : (!llvm.ptr, i1) -> i64
    return %r : i64
  }

}
