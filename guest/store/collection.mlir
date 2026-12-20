// Collections and secondary indexes (spec §12.1, §12.3): per-shard CoW
// B+trees (store/bptree.mlir) beside the object tree, committed with it.
//
// Collection tree: key (collection id, key, death epoch) -> {object id,
// birth epoch}; the live entry has death 2^64 - 1.  A collection maps keys
// to objects; names are associations, not identities (an object may be in
// many collections, and deleting an object does not edit them: spec
// §12.5, relationships are values).  Entries are versioned for shard
// snapshots (store/snapshot.mlir): a put or delete that replaces a live
// entry a shard snapshot still sees keeps it as history.
// Secondary-index tree: key (index id, secondary key, object id) -> 0, so
// one secondary key may name many objects; a range scan returns them in
// (secondary key, object id) order.
//
// API (st = mounted store; mutations become durable with the shard's next
// commit; errors negative errno):
//   coll_put(st, shard, coll, key, oid) -> 0 inserted | 1 replaced | err
//   coll_get(st, shard, coll, key) -> oid | -ENOENT | err
//   sidx_scan(st, shard, idx, lo, lo_oid, hi, skeys, oids, max) -> n | err
//       entries with (lo, lo_oid) <= (skey, oid) and skey <= hi in (skey,
//       oid) order, at most max, into the u64 arrays skeys and oids (a
//       full batch continues from the last entry's (skey, oid + 1))
//   snap_coll_get(st, snap, coll, key) -> oid as of a shard or volume
//       snapshot (the collection on the snapshot's shard) | -ENOENT |
//       -EINVAL (an object snapshot) | err
//   coll_scan(st, shard, coll, lo, hi, snap, keys, oids, max) -> n | err
//       the entries of collection coll with lo <= key <= hi in key order,
//       at most max, into the u64 arrays keys and oids; snap 0 reads the
//       live entries, else the entries a shard snapshot of `shard` or a
//       volume snapshot sees (-EINVAL for another snapshot).  A full batch continues from the
//       last key + 1.  One ordered walk of the versioned keys (key, death):
//       an entry is visible at epoch e when birth <= e < death (live: death
//       2^64 - 1), so history versions of the range are stepped over.
// err includes a tree node that could not be read (store/bptree.mlir).
//   coll_load(st, shard, coll, keys, oids, n) -> n | -EEXIST (the
//       collection has an entry, live or history, with a key in [keys[0],
//       keys[n-1]]) | -EINVAL | err: bulk load of strictly ascending keys
//       (the caller checked the order), births at the shard's current
//       epoch: the leaves are built from the sorted records in parallel
//       before the shard lock (bpt_bulk_prep) and linked into the
//       collection tree under it (bpt_bulk_put); a batch below the bulk
//       cutoff is one sorted batch edit (one walk per leaf)
// Collection deletes and every index update go through transactions
// (store/txn.mlir: txn_coll_del, txn_sidx_put, txn_sidx_del), which call
// the shard-lock-held variants:
//   coll_put_locked(sh, coll, key, oid) -> 0 | 1 | err
//   coll_del_locked(sh, coll, key) -> 0 | -ENOENT | err
// Both run the ownership-policy hooks of store/gc.mlir (spec §12.5): a
// put first lets the tracing collection's insertion barrier shade oid and
// enters oid into the managed set when the collection is TRACED (undone if
// the put fails); a removed or replaced entry counts toward the next
// automatic collection.
//   sidx_put_locked(sh, idx, skey, oid) -> 0 | 1 (already present) | err
//   sidx_del_locked(sh, idx, skey, oid) -> 0 | -ENOENT | err
// Index entries are not versioned: shard snapshots do not cover them.
// Complexity: O(log n) per point operation, O(log n + k) per index scan,
// O(log n + k + h) per collection scan for h history versions in the range.
module {
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @bpt_bulk_put(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_bulk_prep(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_bulk_free(!llvm.ptr)
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @sv_get(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @sv_keep(!llvm.ptr, i64, i64) -> i1
  llvm.func @sv_epoch(!llvm.ptr) -> i64
  llvm.func @snap_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @snap_epoch_for(!llvm.ptr, i64, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_gc_note_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_gc_unnote(!llvm.ptr, i64)
  llvm.func @st_gc_note_del(!llvm.ptr)

  func.func private @shard(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %i, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %p = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Scope of shard snapshots: shard << 56.
  func.func private @shard_scope(%sh: !llvm.ptr) -> i64 {
    %c56 = arith.constant 56 : i64
    %i = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %r = arith.shli %i, %c56 : i64
    return %r : i64
  }
  // Keeps the live entry (value in v) as history when a shard snapshot
  // sees it; 0 or -ENOMEM (nothing changed).
  func.func private @retire(%sh: !llvm.ptr, %t: !llvm.ptr, %coll: i64, %key: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %b = layout.load %v, @coll_val::@birth : !llvm.ptr -> i64
    %scope = func.call @shard_scope(%sh) : (!llvm.ptr) -> i64
    %keep = llvm.call @sv_keep(%sh, %scope, %b) : (!llvm.ptr, i64, i64) -> i1
    %r = scf.if %keep -> (i64) {
      %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
      %p = llvm.call @bpt_put(%t, %coll, %key, %ep, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %neg = arith.cmpi slt, %p, %c0 : i64
      %x = arith.select %neg, %p, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func private @put_entry(%sh: !llvm.ptr, %coll: i64, %key: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %ti = layout.constant @TREE_COLL
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %old = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @bpt_get(%t, %coll, %key, %live, %old) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %had = arith.cmpi sgt, %g, %c0 : i64
    %k = scf.if %had -> (i64) {
      %x = func.call @retire(%sh, %t, %coll, %key, %old) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %x = arith.select %gbad, %g, %c0 : i64
      scf.yield %x : i64
    }
    %kok = arith.cmpi eq, %k, %c0 : i64
    %r = scf.if %kok -> (i64) {
      %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
      %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      layout.store %oid, %v, @coll_val::@oid : i64, !llvm.ptr
      layout.store %ep, %v, @coll_val::@birth : i64, !llvm.ptr
      %p = llvm.call @bpt_put(%t, %coll, %key, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
      scf.yield %p : i64
    } else {
      scf.yield %k : i64
    }
    return %r : i64
  }
  func.func private @del_entry(%sh: !llvm.ptr, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %ti = layout.constant @TREE_COLL
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %old = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @bpt_get(%t, %coll, %key, %live, %old) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %had = arith.cmpi sgt, %g, %c0 : i64
    %r = scf.if %had -> (i64) {
      %k = func.call @retire(%sh, %t, %coll, %key, %old) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %kok = arith.cmpi eq, %k, %c0 : i64
      %k2 = scf.if %kok -> (i64) {
        %d = llvm.call @bpt_del(%t, %coll, %key, %live) : (!llvm.ptr, i64, i64, i64) -> i64
        layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
        %dbad = arith.cmpi slt, %d, %c0 : i64
        %x = arith.select %dbad, %d, %c0 : i64
        scf.yield %x : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k2 : i64
    } else {
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %x = arith.select %gbad, %g, %enoent : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // The ownership policies' hooks (store/gc.mlir) around every entry
  // update: the collector's insertion barrier and managed set before a put
  // (undone when the put fails), a removed edge after a delete or replace.
  func.func @coll_put_locked(%sh: !llvm.ptr, %coll: i64, %key: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nt = llvm.call @st_gc_note_put(%sh, %coll, %oid) : (!llvm.ptr, i64, i64) -> i64
    %ntbad = arith.cmpi slt, %nt, %c0 : i64
    %r = scf.if %ntbad -> (i64) {
      scf.yield %nt : i64
    } else {
      %p = func.call @put_entry(%sh, %coll, %key, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
      %pbad = arith.cmpi slt, %p, %c0 : i64
      %added = arith.cmpi eq, %nt, %c1 : i64
      %undo = arith.andi %pbad, %added : i1
      scf.if %undo {
        llvm.call @st_gc_unnote(%sh, %oid) : (!llvm.ptr, i64) -> ()
      }
      %repl = arith.cmpi eq, %p, %c1 : i64
      scf.if %repl {
        llvm.call @st_gc_note_del(%sh) : (!llvm.ptr) -> ()
      }
      scf.yield %p : i64
    }
    return %r : i64
  }
  func.func @coll_del_locked(%sh: !llvm.ptr, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %d = func.call @del_entry(%sh, %coll, %key) : (!llvm.ptr, i64, i64) -> i64
    %gone = arith.cmpi eq, %d, %c0 : i64
    scf.if %gone {
      llvm.call @st_gc_note_del(%sh) : (!llvm.ptr) -> ()
    }
    return %d : i64
  }
  func.func @sidx_put_locked(%sh: !llvm.ptr, %idx: i64, %skey: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ti = layout.constant @TREE_SIDX
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %v : i64, !llvm.ptr
    %y = llvm.call @bpt_put(%t, %idx, %skey, %oid, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return %y : i64
  }
  func.func @sidx_del_locked(%sh: !llvm.ptr, %idx: i64, %skey: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %ti = layout.constant @TREE_SIDX
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %d = llvm.call @bpt_del(%t, %idx, %skey, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
    %gone = arith.cmpi eq, %d, %c1 : i64
    scf.if %gone {
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    }
    %neg = arith.cmpi slt, %d, %c0 : i64
    %e = arith.select %neg, %d, %enoent : i64
    %y = arith.select %gone, %c0, %e : i64
    return %y : i64
  }
  // Records for coll_load: (coll, keys[j], live death) -> {oids[j], ep}
  // into recs, as parallel loop iterations.
  func.func private @load_recs(%recs: !llvm.ptr, %coll: i64, %keys: !llvm.ptr, %oids: !llvm.ptr, %n: i64, %ep: i64) {
    %c0 = arith.constant 0 : i64
    work.parallel_for %c0 to %n {
    ^bb0(%j: i64):
      %c40 = arith.constant 40 : i64
      %live = arith.constant -1 : i64
      %o = arith.muli %j, %c40 : i64
      %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kp = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %op = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %oid = llvm.load %op : !llvm.ptr -> i64
      %w1 = llvm.getelementptr %rp[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %w2 = llvm.getelementptr %rp[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %w3 = llvm.getelementptr %rp[24] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %coll, %rp : i64, !llvm.ptr
      llvm.store %k, %w1 : i64, !llvm.ptr
      llvm.store %live, %w2 : i64, !llvm.ptr
      layout.store %oid, %w3, @coll_val::@oid : i64, !llvm.ptr
      layout.store %ep, %w3, @coll_val::@birth : i64, !llvm.ptr
      work.parallel_yield
    }
    return
  }
  // Bulk load: the records and their leaves (bpt_bulk_prep) are built
  // before the shard lock, with the births at the epoch read then; under
  // the lock the range is checked and the leaves linked.  A snapshot
  // taken in between moved the epoch: the records are rebuilt under the
  // lock at the new one.
  func.func @coll_load(%s: !llvm.ptr, %i: i64, %coll: i64, %keys: !llvm.ptr, %oids: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %sh, %null : !llvm.ptr
    %empty = arith.cmpi eq, %n, %c0 : i64
    %bad = arith.ori %none, %empty : i1
    %r = scf.if %bad -> (i64) {
      %e = arith.select %none, %einval, %c0 : i64
      scf.yield %e : i64
    } else {
      // Records: the 24-byte key (coll, key, live death) then the value
      // {oid, birth}.
      %bytes = arith.muli %n, %c40 : i64
      %recs = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %norec = llvm.icmp "eq" %recs, %null : !llvm.ptr
      %x = scf.if %norec -> (i64) {
        scf.yield %enomem : i64
      } else {
        %ti = layout.constant @TREE_COLL
        %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
        %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
        %ep0 = layout.load %ws, @shard_state::@snap_epoch atomic monotonic : !llvm.ptr -> i64
        func.call @load_recs(%recs, %coll, %keys, %oids, %n, %ep0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %pre0 = llvm.call @bpt_bulk_prep(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %k0 = llvm.load %keys : !llvm.ptr -> i64
        %nm1 = arith.subi %n, %c1 : i64
        %klp = llvm.getelementptr %keys[%nm1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %kl = llvm.load %klp : !llvm.ptr -> i64
        %ko = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %g = llvm.call @bpt_first_ge(%t, %coll, %k0, %c0, %ko, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %fc = llvm.load %ko : !llvm.ptr -> i64
        %fkp = llvm.getelementptr %ko[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %fk = llvm.load %fkp : !llvm.ptr -> i64
        %found = arith.cmpi sgt, %g, %c0 : i64
        %same = arith.cmpi eq, %fc, %coll : i64
        %inr = arith.cmpi ule, %fk, %kl : i64
        %f1 = arith.andi %found, %same : i1
        %clash = arith.andi %f1, %inr : i1
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %refuse = arith.ori %gbad, %clash : i1
        %y = scf.if %refuse -> (i64) {
          llvm.call @bpt_bulk_free(%pre0) : (!llvm.ptr) -> ()
          %e = arith.select %gbad, %g, %eexist : i64
          scf.yield %e : i64
        } else {
          %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
          %moved = arith.cmpi ne, %ep, %ep0 : i64
          %pre = scf.if %moved -> (!llvm.ptr) {
            llvm.call @bpt_bulk_free(%pre0) : (!llvm.ptr) -> ()
            func.call @load_recs(%recs, %coll, %keys, %oids, %n, %ep) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
            %p2 = llvm.call @bpt_bulk_prep(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            scf.yield %p2 : !llvm.ptr
          } else {
            scf.yield %pre0 : !llvm.ptr
          }
          %p = llvm.call @bpt_bulk_put(%t, %recs, %n, %pre) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
          %pbad = arith.cmpi slt, %p, %c0 : i64
          %pr = arith.select %pbad, %p, %n : i64
          scf.yield %pr : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        llvm.call @free(%recs) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @coll_put(%s: !llvm.ptr, %i: i64, %coll: i64, %key: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %z : !llvm.ptr
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %r2 = scf.if %isf -> (i64) {
        scf.yield %failed : i64
      } else {
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %y = func.call @coll_put_locked(%sh, %coll, %key, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  func.func @coll_get(%s: !llvm.ptr, %i: i64, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %ti = layout.constant @TREE_COLL
      %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
      %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %live = arith.constant -1 : i64
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %g = llvm.call @bpt_get(%t, %coll, %key, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %f = arith.cmpi sgt, %g, %c0 : i64
      %oid = layout.load %v, @coll_val::@oid : !llvm.ptr -> i64
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %miss = arith.select %gbad, %g, %enoent : i64
      %x = arith.select %f, %oid, %miss : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Scan context: @sidx_scan_cx (guest/layout/collection.mlir).
  func.func private @cb_take(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %cx, @sidx_scan_cx::@n : !llvm.ptr -> i64
    %max = layout.load %cx, @sidx_scan_cx::@max : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %max : i64
    %r = scf.if %room -> (i64) {
      %oa = layout.load %cx, @sidx_scan_cx::@skeys : !llvm.ptr -> !llvm.ptr
      %ob = layout.load %cx, @sidx_scan_cx::@oids : !llvm.ptr -> !llvm.ptr
      %k1 = layout.load %k, @coll_key::@key : !llvm.ptr -> i64
      %k2 = layout.load %k, @coll_key::@sub : !llvm.ptr -> i64
      %pa = llvm.getelementptr %oa[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k1, %pa {alignment = 8 : i64} : i64, !llvm.ptr
      %pb = llvm.getelementptr %ob[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k2, %pb {alignment = 8 : i64} : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %cx, @sidx_scan_cx::@n : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }
  func.func @sidx_scan(%s: !llvm.ptr, %i: i64, %idx: i64, %lo: i64, %looid: i64, %hi: i64, %skeys: !llvm.ptr, %oids: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %cx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      layout.store %skeys, %cx, @sidx_scan_cx::@skeys : !llvm.ptr, !llvm.ptr
      layout.store %oids, %cx, @sidx_scan_cx::@oids : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cx, @sidx_scan_cx::@n : i64, !llvm.ptr
      layout.store %max, %cx, @sidx_scan_cx::@max : i64, !llvm.ptr
      %ti = layout.constant @TREE_SIDX
      %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
      %fp = work.fn_addr @cb_take
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %x = llvm.call @bpt_scan(%t, %idx, %lo, %looid, %idx, %hi, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %n = layout.load %cx, @sidx_scan_cx::@n : !llvm.ptr -> i64
      %xbad = arith.cmpi slt, %x, %c0 : i64
      %rn = arith.select %xbad, %x, %n : i64
      scf.yield %rn : i64
    }
    return %r : i64
  }
  func.func @snap_coll_get(%s: !llvm.ptr, %snap: i64, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %enoent = arith.constant -2 : i64
    // The collection lives on the snapshot's shard (a volume snapshot: its
    // record's shard, 0).
    %i = arith.shrui %snap, %c56 : i64
    %ep = llvm.call @snap_epoch_for(%s, %snap, %i) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi sgt, %ep, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ti = layout.constant @TREE_COLL
      %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
      %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %f = llvm.call @sv_get(%t, %coll, %key, %ep, %c8, %v) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %found = arith.cmpi sgt, %f, %c0 : i64
      %oid = layout.load %v, @coll_val::@oid : !llvm.ptr -> i64
      %fbad = arith.cmpi slt, %f, %c0 : i64
      %miss = arith.select %fbad, %f, %enoent : i64
      %x = arith.select %found, %oid, %miss : i64
      scf.yield %x : i64
    } else {
      scf.yield %ep : i64
    }
    return %r : i64
  }
  // coll_scan callback: entries visible at the context's epoch.
  func.func private @cb_coll(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %at = layout.load %cx, @coll_scan_cx::@at : !llvm.ptr -> i64
    %death = layout.load %k, @coll_key::@sub : !llvm.ptr -> i64
    %birth = layout.load %v, @coll_val::@birth : !llvm.ptr -> i64
    %islive = arith.cmpi eq, %at, %live : i64
    %iscur = arith.cmpi eq, %death, %live : i64
    %dies = arith.cmpi ugt, %death, %at : i64
    %born = arith.cmpi ule, %birth, %at : i64
    %seen = arith.andi %dies, %born : i1
    %visible = arith.select %islive, %iscur, %seen : i1
    %r = scf.if %visible -> (i64) {
      %n = layout.load %cx, @coll_scan_cx::@n : !llvm.ptr -> i64
      %max = layout.load %cx, @coll_scan_cx::@max : !llvm.ptr -> i64
      %room = arith.cmpi ult, %n, %max : i64
      %x = scf.if %room -> (i64) {
        %ka = layout.load %cx, @coll_scan_cx::@keys : !llvm.ptr -> !llvm.ptr
        %oa = layout.load %cx, @coll_scan_cx::@oids : !llvm.ptr -> !llvm.ptr
        %key = layout.load %k, @coll_key::@key : !llvm.ptr -> i64
        %oid = layout.load %v, @coll_val::@oid : !llvm.ptr -> i64
        %pk = llvm.getelementptr %ka[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %key, %pk {alignment = 8 : i64} : i64, !llvm.ptr
        %po = llvm.getelementptr %oa[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %oid, %po {alignment = 8 : i64} : i64, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %cx, @coll_scan_cx::@n : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func @coll_scan(%s: !llvm.ptr, %i: i64, %coll: i64, %lo: i64, %hi: i64, %snap: i64, %keys: !llvm.ptr, %oids: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %z : !llvm.ptr
    // The epoch: live, or the snapshot's view of this shard.
    %issnap = arith.cmpi ne, %snap, %c0 : i64
    %at = scf.if %issnap -> (i64) {
      %x = llvm.call @snap_epoch_for(%s, %snap, %i) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %live : i64
    }
    %neg = arith.cmpi slt, %at, %c0 : i64
    %notlive = arith.cmpi ne, %at, %live : i64
    %aterr = arith.andi %neg, %notlive : i1
    %bad0 = arith.ori %none, %aterr : i1
    %e0 = arith.select %aterr, %at, %einval : i64
    %r = scf.if %bad0 -> (i64) {
      scf.yield %e0 : i64
    } else {
      %cxsz = layout.size @coll_scan_cx
      %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %keys, %cx, @coll_scan_cx::@keys : !llvm.ptr, !llvm.ptr
      layout.store %oids, %cx, @coll_scan_cx::@oids : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cx, @coll_scan_cx::@n : i64, !llvm.ptr
      layout.store %max, %cx, @coll_scan_cx::@max : i64, !llvm.ptr
      layout.store %at, %cx, @coll_scan_cx::@at : i64, !llvm.ptr
      %ti = layout.constant @TREE_COLL
      %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
      %fp = work.fn_addr @cb_coll
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %x = llvm.call @bpt_scan(%t, %coll, %lo, %c0, %coll, %hi, %live, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %n = layout.load %cx, @coll_scan_cx::@n : !llvm.ptr -> i64
      %xbad = arith.cmpi slt, %x, %c0 : i64
      %rn = arith.select %xbad, %x, %n : i64
      scf.yield %rn : i64
    }
    return %r : i64
  }
}
