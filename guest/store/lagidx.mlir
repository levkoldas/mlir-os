// Lagging maintenance of the time index (spec §41.7: "a background index
// may lag only if its query semantics permit that lag"; §34.7: maintain a
// derived result from the changes a transaction already produced).
//
// The time view's secondary index @VIEW_MTIME_IDX (store/view.mlir) maps
// (mtime, oid) for every live object.  Keeping it with each head update
// costs a delete and an insert in the index B+tree under the shard lock on
// every write, and a burst of writes to one object pays that for every
// intermediate mtime nobody looks at.  Instead each head update appends a
// small change record {oid, had, old, new} to its shard's lag queue
// (st_lag_note, O(1) amortised, shard lock held), and the queue is folded
// into the index later in one batch per shard: per object only the first
// change's old entry and the last change's new entry matter (the
// intermediate entries cancel), so k writes of one object cost two index
// operations instead of 2k, and none when the last mtime equals the first
// one's old mtime; changes are grouped with a hash map keyed by object id
// (lib/container/hashmap.mlir).  A delete is a change whose new entry is
// @LAG_NONE.  A change whose index update fails (no memory for a node, a
// node that cannot be read) stays queued with every change after it, in
// order, and the fold reports the error; the next fold retries them.
//
// The lag is never visible: the index is brought up to date before every
// read of it (view_by_time drains every shard first) and before every
// commit captures the shard (store/store_log.mlir st_commit_owned), so the
// committed index always matches the committed heads and recovery needs
// nothing extra; the maintenance task also drains the queues every period
// so they stay short.  This is deferred (lazy) view maintenance: the
// writer's critical path only records the delta (the DBSP-style change
// stream of Budiu et al., "DBSP: Automatic Incremental View Maintenance
// for Rich Query Languages", VLDB 2023, applied in batches).
//
//   st_lag_note(sh, oid, had, old, new)   (shard lock) one head change:
//       entry (old, oid) leaves when had, (new, oid) enters unless new is
//       @LAG_NONE
//   st_lag_apply(sh) -> queued changes folded | -errno (the first index
//       update that failed; it and the changes after it stay queued)
//       (shard lock)
//   st_lag_pending(st) -> i1             some shard has queued changes
//   st_lag_drain(st)                     every shard (takes the locks); the
//       shards fold in parallel (work.parallel_for, one shard per
//       iteration) once @LAG_PAR_MIN changes are queued in all, else in
//       one pass in the caller (each fold holds only its own shard's lock)
//   st_lag_free(sh)                      unmount
//   st_lag_stat(st, k) -> 0 changes queued, 1 index operations applied,
//       2 batches folded | -EINVAL
// Complexity: note O(1) amortised; apply O(k) expected for k queued
// changes plus O(m log n) for the m index operations left after folding;
// space 32 bytes per queued change.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sidx_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_del_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @store_shards(!llvm.ptr) -> i64

  func.func private @count(%sh: !llvm.ptr, %k: i64, %d: i64) {
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %p = layout.addr %s, @store::@lagst[%k] : !llvm.ptr
    %o = llvm.atomicrmw add %p, %d monotonic : !llvm.ptr, i64
    return
  }
  // Applies edit e: (old, oid) leaves the index when had, (new, oid) enters
  // unless new is @LAG_NONE; nothing when the entry stays (had, old =
  // new).  Index operations applied | -errno.  A removal that succeeded
  // before a failed insert is recorded in e (had 0), so a retry of e only
  // inserts; a failed removal changed nothing.
  func.func private @move(%sh: !llvm.ptr, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %none = layout.constant @LAG_NONE
    %kix = layout.constant @VIEW_MTIME_IDX
    %oid = layout.load %e, @lag_edit::@oid : !llvm.ptr -> i64
    %h = layout.load %e, @lag_edit::@had : !llvm.ptr -> i64
    %old = layout.load %e, @lag_edit::@old : !llvm.ptr -> i64
    %new = layout.load %e, @lag_edit::@new : !llvm.ptr -> i64
    %had = arith.cmpi ne, %h, %c0 : i64
    %eq = arith.cmpi eq, %old, %new : i64
    %stays = arith.andi %had, %eq : i1
    %r = scf.if %stays -> (i64) {
      scf.yield %c0 : i64
    } else {
      // (operations, error)
      %d:2 = scf.if %had -> (i64, i64) {
        %x = llvm.call @sidx_del_locked(%sh, %kix, %old, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
        %gone = arith.cmpi eq, %x, %c0 : i64
        %absent = arith.cmpi eq, %x, %enoent : i64
        %ok = arith.ori %gone, %absent : i1
        scf.if %ok {
          layout.store %c0, %e, @lag_edit::@had : i64, !llvm.ptr
        }
        %err = arith.select %ok, %c0, %x : i64
        %ops = arith.extui %gone : i1 to i64
        scf.yield %ops, %err : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      %dok = arith.cmpi eq, %d#1, %c0 : i64
      %ins = arith.cmpi ne, %new, %none : i64
      %doins = arith.andi %dok, %ins : i1
      %p = scf.if %doins -> (i64) {
        %x = llvm.call @sidx_put_locked(%sh, %kix, %new, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi slt, %x, %c0 : i64
        %y = arith.select %bad, %x, %c1 : i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %pbad = arith.cmpi slt, %p, %c0 : i64
      %n = arith.addi %d#0, %p : i64
      %r0 = arith.select %pbad, %p, %n : i64
      %r1 = arith.select %dok, %r0, %d#1 : i64
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Room for one more change in the queue (doubling, at least 64 slots).
  // False when the queue is full and cannot grow.
  func.func private @room(%q: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @lag_edit
    %n = layout.load %q, @pvec::@n : !llvm.ptr -> i64
    %cap = layout.load %q, @pvec::@cap : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %cap : i64
    %r = scf.if %full -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c64 : i64
      %bytes = arith.muli %ncap, %esz : i64
      %nb = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %nb, %null : !llvm.ptr
      scf.if %ok {
        %buf0 = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
        %used = arith.muli %n, %esz : i64
        %m = llvm.call @memcpy(%nb, %buf0, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %had0 = llvm.icmp "ne" %buf0, %null : !llvm.ptr
        scf.if %had0 {
          llvm.call @free(%buf0) : (!llvm.ptr) -> ()
        }
        layout.store %nb, %q, @pvec::@buf : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %q, @pvec::@cap : i64, !llvm.ptr
      }
      scf.yield %ok : i1
    } else {
      scf.yield %true : i1
    }
    return %r : i1
  }

  func.func @st_lag_note(%sh: !llvm.ptr, %oid: i64, %had: i1, %old: i64, %new: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %esz = layout.size @lag_edit
    %q = layout.addr %sh, @shard::@lag : !llvm.ptr
    %h = arith.extui %had : i1 to i64
    // No memory to grow the queue: the queued changes are folded first,
    // which empties it unless some of them failed again.
    %grew = func.call @room(%q) : (!llvm.ptr) -> i1
    %ok = scf.if %grew -> (i1) {
      scf.yield %grew : i1
    } else {
      %a = func.call @st_lag_apply(%sh) : (!llvm.ptr) -> i64
      %n2 = layout.load %q, @pvec::@n : !llvm.ptr -> i64
      %cap2 = layout.load %q, @pvec::@cap : !llvm.ptr -> i64
      %free = arith.cmpi ult, %n2, %cap2 : i64
      scf.yield %free : i1
    }
    scf.if %ok {
      %buf = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
      %n = layout.load %q, @pvec::@n : !llvm.ptr -> i64
      %o = arith.muli %n, %esz : i64
      %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %oid, %e, @lag_edit::@oid : i64, !llvm.ptr
      layout.store %h, %e, @lag_edit::@had : i64, !llvm.ptr
      layout.store %old, %e, @lag_edit::@old : i64, !llvm.ptr
      layout.store %new, %e, @lag_edit::@new : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %q, @pvec::@n atomic monotonic : i64, !llvm.ptr
      func.call @count(%sh, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    } else {
      // Still no room: this change is applied now (and only lost from the
      // time index when that fails too).
      %one = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %oid, %one, @lag_edit::@oid : i64, !llvm.ptr
      layout.store %h, %one, @lag_edit::@had : i64, !llvm.ptr
      layout.store %old, %one, @lag_edit::@old : i64, !llvm.ptr
      layout.store %new, %one, @lag_edit::@new : i64, !llvm.ptr
      %m = func.call @move(%sh, %one) : (!llvm.ptr, !llvm.ptr) -> i64
      %mbad = arith.cmpi slt, %m, %c0 : i64
      %mv = arith.select %mbad, %c0, %m : i64
      func.call @count(%sh, %c1, %mv) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Folds the queue, then applies the surviving changes in queue order.  A
  // change that fails stays queued, with every change after it, in order
  // (a later fold retries them).  Changes folded | -errno (the first
  // failure).
  func.func @st_lag_apply(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @lag_edit
    %q = layout.addr %sh, @shard::@lag : !llvm.ptr
    %buf = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %q, @pvec::@n : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %res = scf.if %some -> (i64) {
      // Fold in place: the first change of each object keeps its slot and
      // takes the later changes' new entry; the map names that slot (no
      // memory for the map: every change applies in order).
      %m = llvm.call @hm_create(%n) : (i64) -> !llvm.ptr
      %hasm = llvm.icmp "ne" %m, %null : !llvm.ptr
      scf.if %hasm {
        %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        scf.for %i = %c0 to %n step %c1 : i64 {
          %o = arith.muli %i, %esz : i64
          %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %oid = layout.load %e, @lag_edit::@oid : !llvm.ptr -> i64
          %g = llvm.call @hm_get(%m, %oid, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %seen = arith.cmpi ne, %g, %c0 : i64
          scf.if %seen {
            %j = llvm.load %slot : !llvm.ptr -> i64
            %jo = arith.muli %j, %esz : i64
            %f = llvm.getelementptr %buf[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %nw = layout.load %e, @lag_edit::@new : !llvm.ptr -> i64
            layout.store %nw, %f, @lag_edit::@new : i64, !llvm.ptr
            // This slot is folded into the first one (had -1).
            layout.store %cm1, %e, @lag_edit::@had : i64, !llvm.ptr
          } else {
            %p = llvm.call @hm_put(%m, %oid, %i) : (!llvm.ptr, i64, i64) -> i64
          }
        }
        llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
      }
      // (kept, operations, first error)
      %t:3 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %ops = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
        %o = arith.muli %i, %esz : i64
        %e = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %h = layout.load %e, @lag_edit::@had : !llvm.ptr -> i64
        %folded = arith.cmpi slt, %h, %c0 : i64
        %x:3 = scf.if %folded -> (i64, i64, i64) {
          scf.yield %k, %ops, %err : i64, i64, i64
        } else {
          %fine = arith.cmpi eq, %err, %c0 : i64
          %y = scf.if %fine -> (i64) {
            %v = func.call @move(%sh, %e) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %err : i64
          }
          %failed = arith.cmpi slt, %y, %c0 : i64
          %z:3 = scf.if %failed -> (i64, i64, i64) {
            // Kept: moved down to slot k (k <= i).
            %ko = arith.muli %k, %esz : i64
            %d = llvm.getelementptr %buf[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %mv = llvm.call @memmove(%d, %e, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %k1 = arith.addi %k, %c1 : i64
            scf.yield %k1, %ops, %y : i64, i64, i64
          } else {
            %ops1 = arith.addi %ops, %y : i64
            scf.yield %k, %ops1, %err : i64, i64, i64
          }
          scf.yield %z#0, %z#1, %z#2 : i64, i64, i64
        }
        scf.yield %x#0, %x#1, %x#2 : i64, i64, i64
      }
      layout.store %t#0, %q, @pvec::@n atomic monotonic : i64, !llvm.ptr
      func.call @count(%sh, %c1, %t#1) : (!llvm.ptr, i64, i64) -> ()
      %k2 = arith.constant 2 : i64
      func.call @count(%sh, %k2, %c1) : (!llvm.ptr, i64, i64) -> ()
      %bad = arith.cmpi slt, %t#2, %c0 : i64
      %r = arith.select %bad, %t#2, %n : i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  // Changes queued over all shards, read without the locks: the count
  // only chooses (a racing note is folded by the shard's own pass anyway).
  func.func private @queued(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %t = scf.for %i = %c0 to %ns step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %q = layout.addr %sh, @shard::@lag : !llvm.ptr
      %n = layout.load %q, @pvec::@n atomic monotonic : !llvm.ptr -> i64
      %a2 = arith.addi %a, %n : i64
      scf.yield %a2 : i64
    }
    return %t : i64
  }
  func.func @st_lag_pending(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %n = func.call @queued(%s) : (!llvm.ptr) -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    return %some : i1
  }
  func.func @st_lag_drain(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    // The queue length only chooses the grain.
    %queued = func.call @queued(%s) : (!llvm.ptr) -> i64
    %min = layout.constant @LAG_PAR_MIN
    %big = arith.cmpi uge, %queued, %min : i64
    %grain = arith.select %big, %c1, %ns : i64
    %some = arith.cmpi ne, %queued, %c0 : i64
    scf.if %some {
      work.parallel_for %c0 to %ns grain %grain {
      ^bb0(%i: i64):
        %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %a = func.call @st_lag_apply(%sh) : (!llvm.ptr) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        work.parallel_yield
      }
    }
    return
  }

  func.func @st_lag_free(%sh: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %q = layout.addr %sh, @shard::@lag : !llvm.ptr
    %buf = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %buf, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    layout.store %null, %q, @pvec::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %q, @pvec::@n atomic monotonic : i64, !llvm.ptr
    layout.store %c0, %q, @pvec::@cap : i64, !llvm.ptr
    return
  }

  func.func @st_lag_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %k, %c3 : i64
    %r = scf.if %ok -> (i64) {
      %p = layout.addr %s, @store::@lagst[%k] : !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
