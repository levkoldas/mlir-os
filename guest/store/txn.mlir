// Store transactions (spec §12.4, §13.4): a batch of object, collection,
// secondary-index and folder-name updates that becomes visible in RAM
// atomically and durable atomically, on one shard or across shards.
//
// txn_commit holds the commit queues (core/delegate.mlir fc_lock) of every
// participating shard in ascending shard order, prepares every object
// write outside the shard locks (store/object.mlir objw_prepare; the
// writes as parallel loop iterations from two on), then
// takes the participants' shard locks in ascending order, validates every
// prepared write (re-preparing all of them on a conflict), installs every
// update and releases the locks: readers see all updates or none.
// Durability: one participant commits normally.  Several participants use
// two-phase commit: each writes a PREPARED commit record naming the
// transaction (coordinator = lowest shard, id = coordinator << 56 | its
// prepared record's sequence number), all of them as one group commit
// (parallel preparation, ranges, FLUSH, records, FLUSH), then the
// coordinator writes the DECISION record; only then is the commit acknowledged and are freed
// blocks returned.  Recovery applies prepared records only when the
// decision is in the coordinator's chain (store/store_log.mlir), so a crash at
// any point leaves all participants committed or none.  The held commit
// queues keep other commits of the participants out until the decision.
//
// Isolation: strictly serializable.  A transaction reads nothing; its
// operations are writes (object byte ranges, creations, deletions,
// collection, index and name entries) with preconditions (the object
// exists, a name is absent or names a given object, a prepared chunk is
// still the chunk it was prepared from).  Every precondition is checked
// and every write installed in one hold of all participants' shard locks,
// taken in ascending shard order, which is the transaction's
// linearization point: another transaction or single-object operation on
// any participant runs wholly before or after it, every lookup (under its
// shard's lock) sees the state before or after it, and a precondition
// that fails applies nothing (an install step that fails after every
// precondition held, on an unreadable node or memory, fails the volume,
// so no part of the transaction becomes durable).  Reads are not transactional: a sequence of
// lookups on different shards may straddle a transaction (a volume
// snapshot, store/snapshot.mlir store_snapshot_all, is a consistent cut to
// read from instead).  A chunk changed between
// preparation and install is not lost: the whole transaction re-prepares
// (optimistic concurrency per chunk, -EAGAIN inside install).
//
// API (errors negative errno; txn_commit and txn_abort free the txn):
//   txn_begin(st) -> txn | null
//   txn_write(txn, oid, off, data, len) -> 0 | err     (data copied)
//   txn_create(txn, shard, data, len) -> new object id | err
//   txn_delete(txn, oid) -> 0 | err
//   txn_coll_put(txn, shard, coll, key, oid) -> 0 | err
//   txn_coll_del(txn, shard, coll, key) -> 0 | err   (absent: no-op)
//   txn_sidx_put(txn, shard, idx, skey, oid) -> 0 | err
//   txn_sidx_del(txn, shard, idx, skey, oid) -> 0 | err   (absent: no-op)
//   txn_name_put(txn, dir, name, n, oid) -> 0 | err   folder entry (store/
//       view.mlir) on dir's shard; the commit fails with -EEXIST when the
//       name exists   (name copied)
//   txn_name_del(txn, dir, name, n, oid) -> 0 | err   the commit fails with
//       -ENOENT when the name is absent, -ESTALE when it names another
//       object   (name copied)
//   txn_snap_cut(txn, gslot) -> 0 | err   every shard's part of a volume
//       snapshot (store/snapshot.mlir store_snapshot_all)
//   txn_commit(txn) -> 0 | err   (-ENOENT: a written or deleted object does
//                                 not exist, -EINVAL / -EROFS: it names a
//                                 snapshot, a name check failed; nothing
//                                 is applied)
//   txn_abort(txn)
// Complexity: O(total bytes + ops log n) work; the prepares' span is the
// largest write's; durability costs one group commit of the participants
// (two FLUSHes whatever their number) and one decision record.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @fc_lock(!llvm.ptr)
  llvm.func @fc_unlock(!llvm.ptr)
  llvm.func @st_fc(!llvm.ptr) -> !llvm.ptr
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @st_commit_group(!llvm.ptr, i64, i64, i64, i64, i1) -> i64
  llvm.func @st_commit_owned(!llvm.ptr) -> i64
  llvm.func @st_commit_decision(!llvm.ptr, i64) -> i64
  llvm.func @st_decided(!llvm.ptr)
  llvm.func @st_reserve_ok(!llvm.ptr, i64)
  llvm.func @cleaner_pass(!llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @obj_new_id(!llvm.ptr, i64) -> i64
  llvm.func @objw_prepare(!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, !llvm.ptr) -> i64
  llvm.func @objw_check(!llvm.ptr) -> i64
  llvm.func @objw_readahead(!llvm.ptr)
  llvm.func @objw_unappend(!llvm.ptr)
  llvm.func @objw_apply(!llvm.ptr) -> i64
  llvm.func @st_set_failed(!llvm.ptr, i64)
  llvm.func @objw_free(!llvm.ptr)
  llvm.func @obj_delete_locked(!llvm.ptr, i64) -> i64
  llvm.func @obj_exists_locked(!llvm.ptr, i64) -> i64
  llvm.func @coll_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_del_locked(!llvm.ptr, i64, i64) -> i64
  llvm.func @sidx_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_del_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @snap_cut_locked(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_name_check_locked(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @st_name_apply_locked(!llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64

  // Txn: @txn, op entries: @txn_op (guest/layout/txn.mlir).
  func.func @txn_begin(%s: !llvm.ptr) -> !llvm.ptr {
    %tsz = layout.size @txn
    %t = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
    %zn1 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %zn1 : !llvm.ptr
    scf.if %none {
    } else {
      layout.store %s, %t, @txn::@store : !llvm.ptr, !llvm.ptr
    }
    return %t : !llvm.ptr
  }
  func.func private @add_op(%t: !llvm.ptr, %kind: i64, %shard: i64, %a: i64, %b: i64, %c: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %opsz = layout.size @txn_op
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %s = layout.load %t, @txn::@store : !llvm.ptr -> !llvm.ptr
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %okshard = arith.cmpi ult, %shard, %ns : i64
    %r = scf.if %okshard -> (i64) {
      %n = layout.load %t, @txn::@count : !llvm.ptr -> i64
      %cap = layout.load %t, @txn::@cap : !llvm.ptr -> i64
      %full = arith.cmpi eq, %n, %cap : i64
      %ok = scf.if %full -> (i1) {
        %dbl = arith.muli %cap, %c2 : i64
        %ncap = arith.maxui %dbl, %c16 : i64
        %bytes = arith.muli %ncap, %opsz : i64
        %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %zn2 = llvm.mlir.zero : !llvm.ptr
        %bad = llvm.icmp "eq" %np, %zn2 : !llvm.ptr
        %tt = arith.constant true
        %good = arith.xori %bad, %tt : i1
        scf.if %good {
          %old = layout.load %t, @txn::@ops : !llvm.ptr -> !llvm.ptr
          %zn3 = llvm.mlir.zero : !llvm.ptr
          %none = llvm.icmp "eq" %old, %zn3 : !llvm.ptr
          scf.if %none {
          } else {
            %ob = arith.muli %n, %opsz : i64
            %m = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.call @free(%old) : (!llvm.ptr) -> ()
          }
          layout.store %np, %t, @txn::@ops : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %t, @txn::@cap : i64, !llvm.ptr
        }
        scf.yield %good : i1
      } else {
        %t2 = arith.constant true
        scf.yield %t2 : i1
      }
      %r2 = scf.if %ok -> (i64) {
        %ops = layout.load %t, @txn::@ops : !llvm.ptr -> !llvm.ptr
        %op = llvm.getelementptr %ops[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
        layout.store %kind, %op, @txn_op::@kind : i64, !llvm.ptr
        layout.store %shard, %op, @txn_op::@shard : i64, !llvm.ptr
        layout.store %a, %op, @txn_op::@a : i64, !llvm.ptr
        layout.store %b, %op, @txn_op::@b : i64, !llvm.ptr
        layout.store %c, %op, @txn_op::@c : i64, !llvm.ptr
        layout.store %len, %op, @txn_op::@len : i64, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %t, @txn::@count : i64, !llvm.ptr
        %mask = layout.load %t, @txn::@mask : !llvm.ptr -> i64
        %bit = arith.shli %c1, %shard : i64
        %m2 = arith.ori %mask, %bit : i64
        layout.store %m2, %t, @txn::@mask : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func private @copy_data(%buf: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = arith.maxui %len, %c1 : i64
    %p = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %zn4 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %p, %zn4 : !llvm.ptr
    scf.if %none {
    } else {
      %m = llvm.call @memcpy(%p, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %i = llvm.ptrtoint %p : !llvm.ptr to i64
    return %i : i64
  }
  func.func @txn_write(%t: !llvm.ptr, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %d = func.call @copy_data(%buf, %len) : (!llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %d, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %shard = arith.shrui %oid, %c56 : i64
      %a = func.call @add_op(%t, %c1, %shard, %oid, %off, %d, %len) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %bad = arith.cmpi ne, %a, %c0 : i64
      scf.if %bad {
        %p = llvm.inttoptr %d : i64 to !llvm.ptr
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
      scf.yield %a : i64
    }
    return %r : i64
  }
  func.func @txn_create(%t: !llvm.ptr, %shard: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %s = layout.load %t, @txn::@store : !llvm.ptr -> !llvm.ptr
    %id = llvm.call @obj_new_id(%s, %shard) : (!llvm.ptr, i64) -> i64
    %okid = arith.cmpi sge, %id, %c0 : i64
    %r = scf.if %okid -> (i64) {
      %d = func.call @copy_data(%buf, %len) : (!llvm.ptr, i64) -> i64
      %none = arith.cmpi eq, %d, %c0 : i64
      %r2 = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        %a = func.call @add_op(%t, %c2, %shard, %id, %c0, %d, %len) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %a, %c0 : i64
        scf.if %bad {
          %p = llvm.inttoptr %d : i64 to !llvm.ptr
          llvm.call @free(%p) : (!llvm.ptr) -> ()
        }
        %x = arith.select %bad, %a, %id : i64
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %id : i64
    }
    return %r : i64
  }
  func.func @txn_delete(%t: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %a = func.call @add_op(%t, %c3, %shard, %oid, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %a : i64
  }
  func.func @txn_coll_put(%t: !llvm.ptr, %shard: i64, %coll: i64, %key: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %a = func.call @add_op(%t, %c4, %shard, %coll, %key, %oid, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %a : i64
  }
  func.func @txn_coll_del(%t: !llvm.ptr, %shard: i64, %coll: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %a = func.call @add_op(%t, %c5, %shard, %coll, %key, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %a : i64
  }
  func.func @txn_sidx_put(%t: !llvm.ptr, %shard: i64, %idx: i64, %skey: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %a = func.call @add_op(%t, %c6, %shard, %idx, %skey, %oid, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %a : i64
  }
  func.func @txn_sidx_del(%t: !llvm.ptr, %shard: i64, %idx: i64, %skey: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %a = func.call @add_op(%t, %c7, %shard, %idx, %skey, %oid, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %a : i64
  }
  // Folder entries: kind 9 put, 10 delete; a = directory, b = object,
  // c = the copied name, len its length.
  func.func private @name_op(%t: !llvm.ptr, %kind: i64, %dir: i64, %name: !llvm.ptr, %n: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %d = func.call @copy_data(%name, %n) : (!llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %d, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %shard = arith.shrui %dir, %c56 : i64
      %a = func.call @add_op(%t, %kind, %shard, %dir, %oid, %d, %n) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %bad = arith.cmpi ne, %a, %c0 : i64
      scf.if %bad {
        %p = llvm.inttoptr %d : i64 to !llvm.ptr
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
      scf.yield %a : i64
    }
    return %r : i64
  }
  func.func @txn_name_put(%t: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %oid: i64) -> i64 {
    %c9 = arith.constant 9 : i64
    %r = func.call @name_op(%t, %c9, %dir, %name, %n, %oid) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  func.func @txn_name_del(%t: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %oid: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %r = func.call @name_op(%t, %c10, %dir, %name, %n, %oid) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  // Every shard's part of a volume snapshot cut (store/snapshot.mlir
  // store_snapshot_all), installed in shard order under every shard's lock;
  // the volume snapshot id lands in *gslot.
  func.func @txn_snap_cut(%t: !llvm.ptr, %gslot: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %s = layout.load %t, @txn::@store : !llvm.ptr -> !llvm.ptr
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %gi = llvm.ptrtoint %gslot : !llvm.ptr to i64
    %r = scf.for %i = %c0 to %ns step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %e = scf.if %ok -> (i64) {
        %a = func.call @add_op(%t, %c8, %i, %c0, %c0, %gi, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        scf.yield %a : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }
  func.func @txn_abort(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ops = layout.load %t, @txn::@ops : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @txn::@count : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %op = llvm.getelementptr %ops[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
      %kind = layout.load %op, @txn_op::@kind : !llvm.ptr -> i64
      %isw = arith.cmpi ule, %kind, %c2 : i64
      %c9 = arith.constant 9 : i64
      %isname = arith.cmpi uge, %kind, %c9 : i64
      %hasdata = arith.ori %isw, %isname : i1
      scf.if %hasdata {
        %di = layout.load %op, @txn_op::@c : !llvm.ptr -> i64
        %d = llvm.inttoptr %di : i64 to !llvm.ptr
        llvm.call @free(%d) : (!llvm.ptr) -> ()
      }
    }
    %zn5 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %ops, %zn5 : !llvm.ptr
    scf.if %none {
    } else {
      llvm.call @free(%ops) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  // Prepares write op i (kinds 0-2) into plans[i]: 0 | -errno; other
  // kinds 0.
  func.func private @prepare_op(%s: !llvm.ptr, %ops: !llvm.ptr, %plans: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %op = llvm.getelementptr %ops[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
    %kind = layout.load %op, @txn_op::@kind : !llvm.ptr -> i64
    %isw = arith.cmpi ule, %kind, %c2 : i64
    %r = scf.if %isw -> (i64) {
      %oid = layout.load %op, @txn_op::@a : !llvm.ptr -> i64
      %off = layout.load %op, @txn_op::@b : !llvm.ptr -> i64
      %di = layout.load %op, @txn_op::@c : !llvm.ptr -> i64
      %d = llvm.inttoptr %di : i64 to !llvm.ptr
      %len = layout.load %op, @txn_op::@len : !llvm.ptr -> i64
      %create = arith.cmpi eq, %kind, %c2 : i64
      %f = arith.constant false
      %po = llvm.getelementptr %plans[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %x = llvm.call @objw_prepare(%s, %oid, %off, %d, %len, %create, %f, %po) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Prepares every write op of ops[0, n): with two or more ops, as parallel
  // loop iterations into a status array, scanned in op order afterwards
  // (one op: in the caller).  The first error in op order | 0 | -ENOMEM.
  // O(ops) work beside the prepares, span one prepare plus O(ops).
  func.func private @prepare_ops(%s: !llvm.ptr, %ops: !llvm.ptr, %n: i64, %plans: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %few = arith.cmpi ult, %n, %c2 : i64
    %r = scf.if %few -> (i64) {
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %x = func.call @prepare_op(%s, %ops, %plans, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %had = arith.cmpi ne, %err, %c0 : i64
        %v = arith.select %had, %err, %x : i64
        scf.yield %v : i64
      }
      scf.yield %e : i64
    } else {
      %sb = arith.muli %n, %c8 : i64
      %st = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %nost = llvm.icmp "eq" %st, %z : !llvm.ptr
      %e = scf.if %nost -> (i64) {
        scf.yield %enomem : i64
      } else {
        work.parallel_for %c0 to %n grain %c1 {
        ^bb0(%i: i64):
          %x = func.call @prepare_op(%s, %ops, %plans, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x, %sp : i64, !llvm.ptr
          work.parallel_yield
        }
        %first = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.load %sp : !llvm.ptr -> i64
          %had = arith.cmpi ne, %err, %c0 : i64
          %v = arith.select %had, %err, %x : i64
          scf.yield %v : i64
        }
        llvm.call @free(%st) : (!llvm.ptr) -> ()
        scf.yield %first : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }

  // One attempt to install every update (participants' commit queues held).
  // Returns 0, -EAGAIN (a prepared write conflicted: retry) or an error.
  func.func private @install(%t: !llvm.ptr, %plans: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %t, @txn::@store : !llvm.ptr -> !llvm.ptr
    %ops = layout.load %t, @txn::@ops : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @txn::@count : !llvm.ptr -> i64
    %mask = layout.load %t, @txn::@mask : !llvm.ptr -> i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    // Prepare outside the shard locks, every write op as one parallel
    // loop iteration (each objw_prepare compresses and seals its own
    // chunks, itself in parallel; prepares of one object are independent:
    // all read the committed state, objw_check orders them under the
    // locks).  The first error in op order wins, as in a serial pass;
    // plans of the ops after it are freed below with the rest.
    %pe = func.call @prepare_ops(%s, %ops, %n, %plans) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %pe, %c0 : i64
    %r = scf.if %pok -> (i64) {
      // The nodes each write's check and apply touch are read ahead with
      // the shard locks dropped (store/object.mlir objw_readahead), so the
      // locked section below does not hold every participant's lock over
      // a device read.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %op = llvm.getelementptr %ops[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
        %kind = layout.load %op, @txn_op::@kind : !llvm.ptr -> i64
        %isw = arith.cmpi ule, %kind, %c2 : i64
        scf.if %isw {
          %po = llvm.getelementptr %plans[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %plan = llvm.load %po {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          llvm.call @objw_readahead(%plan) : (!llvm.ptr) -> ()
        }
      }
      scf.for %i = %c0 to %ns step %c1 : i64 {
        %bit = arith.shli %c1, %i : i64
        %b = arith.andi %mask, %bit : i64
        %in = arith.cmpi ne, %b, %c0 : i64
        scf.if %in {
          %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
          llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        }
      }
      // Validate: prepared writes (with their log appends) and deleted
      // objects' existence.
      %ce:2 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0, %done = %c0) -> (i64, i64) : i64 {
        %ok = arith.cmpi eq, %err, %c0 : i64
        %res:2 = scf.if %ok -> (i64, i64) {
          %op = llvm.getelementptr %ops[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
          %kind = layout.load %op, @txn_op::@kind : !llvm.ptr -> i64
          %isw = arith.cmpi ule, %kind, %c2 : i64
          %isdel = arith.cmpi eq, %kind, %c3 : i64
          %c9 = arith.constant 9 : i64
          %isname = arith.cmpi uge, %kind, %c9 : i64
          %x = scf.if %isw -> (i64) {
            %po = llvm.getelementptr %plans[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %plan = llvm.load %po {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            %y = llvm.call @objw_check(%plan) : (!llvm.ptr) -> i64
            scf.yield %y : i64
          } else {
            %y = scf.if %isdel -> (i64) {
              %shard = layout.load %op, @txn_op::@shard : !llvm.ptr -> i64
              %oid = layout.load %op, @txn_op::@a : !llvm.ptr -> i64
              %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
              %v = llvm.call @obj_exists_locked(%sh, %oid) : (!llvm.ptr, i64) -> i64
              scf.yield %v : i64
            } else {
              // A put needs the name absent, a delete the name naming b.
              %v = scf.if %isname -> (i64) {
                %dir = layout.load %op, @txn_op::@a : !llvm.ptr -> i64
                %oid = layout.load %op, @txn_op::@b : !llvm.ptr -> i64
                %ni = layout.load %op, @txn_op::@c : !llvm.ptr -> i64
                %np = llvm.inttoptr %ni : i64 to !llvm.ptr
                %nl = layout.load %op, @txn_op::@len : !llvm.ptr -> i64
                %isput = arith.cmpi eq, %kind, %c9 : i64
                %cm1 = arith.constant -1 : i64
                %want = arith.select %isput, %cm1, %oid : i64
                %w = llvm.call @st_name_check_locked(%s, %dir, %np, %nl, %want) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
                scf.yield %w : i64
              } else {
                scf.yield %c0 : i64
              }
              scf.yield %v : i64
            }
            scf.yield %y : i64
          }
          %xok = arith.cmpi eq, %x, %c0 : i64
          %i1 = arith.addi %i, %c1 : i64
          %d2 = arith.select %xok, %i1, %done : i64
          scf.yield %x, %d2 : i64, i64
        } else {
          scf.yield %err, %done : i64, i64
        }
        scf.yield %res#0, %res#1 : i64, i64
      }
      %cok = arith.cmpi eq, %ce#0, %c0 : i64
      %r2 = scf.if %cok -> (i64) {
        %ae = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %op = llvm.getelementptr %ops[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
          %kind = layout.load %op, @txn_op::@kind : !llvm.ptr -> i64
          %shard = layout.load %op, @txn_op::@shard : !llvm.ptr -> i64
          %a = layout.load %op, @txn_op::@a : !llvm.ptr -> i64
          %b = layout.load %op, @txn_op::@b : !llvm.ptr -> i64
          %c = layout.load %op, @txn_op::@c : !llvm.ptr -> i64
          %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
          %ki = arith.index_cast %kind : i64 to index
          %x = scf.index_switch %ki -> i64
          case 3 {
            %y = llvm.call @obj_delete_locked(%sh, %a) : (!llvm.ptr, i64) -> i64
            scf.yield %y : i64
          }
          case 4 {
            %y = llvm.call @coll_put_locked(%sh, %a, %b, %c) : (!llvm.ptr, i64, i64, i64) -> i64
            %neg = arith.cmpi slt, %y, %c0 : i64
            %y2 = arith.select %neg, %y, %c0 : i64
            scf.yield %y2 : i64
          }
          case 5 {
            %y = llvm.call @coll_del_locked(%sh, %a, %b) : (!llvm.ptr, i64, i64) -> i64
            %missing = arith.cmpi eq, %y, %enoent : i64
            %y2 = arith.select %missing, %c0, %y : i64
            scf.yield %y2 : i64
          }
          case 6 {
            %y = llvm.call @sidx_put_locked(%sh, %a, %b, %c) : (!llvm.ptr, i64, i64, i64) -> i64
            %neg = arith.cmpi slt, %y, %c0 : i64
            %y2 = arith.select %neg, %y, %c0 : i64
            scf.yield %y2 : i64
          }
          case 7 {
            %y = llvm.call @sidx_del_locked(%sh, %a, %b, %c) : (!llvm.ptr, i64, i64, i64) -> i64
            %missing = arith.cmpi eq, %y, %enoent : i64
            %y2 = arith.select %missing, %c0, %y : i64
            scf.yield %y2 : i64
          }
          case 8 {
            %gp = llvm.inttoptr %c : i64 to !llvm.ptr
            %y = llvm.call @snap_cut_locked(%s, %sh, %gp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %y : i64
          }
          case 9 {
            %np = llvm.inttoptr %c : i64 to !llvm.ptr
            %nl = layout.load %op, @txn_op::@len : !llvm.ptr -> i64
            %tr = arith.constant true
            %y = llvm.call @st_name_apply_locked(%s, %a, %np, %nl, %b, %tr) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64
            scf.yield %y : i64
          }
          case 10 {
            %np = llvm.inttoptr %c : i64 to !llvm.ptr
            %nl = layout.load %op, @txn_op::@len : !llvm.ptr -> i64
            %fa = arith.constant false
            %y = llvm.call @st_name_apply_locked(%s, %a, %np, %nl, %b, %fa) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64
            scf.yield %y : i64
          }
          default {
            %po = llvm.getelementptr %plans[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %plan = llvm.load %po {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            %y = llvm.call @objw_apply(%plan) : (!llvm.ptr) -> i64
            scf.yield %y : i64
          }
          %e2 = arith.minsi %err, %x : i64
          scf.yield %e2 : i64
        }
        // Every precondition held, so an install step fails only on an
        // unreadable node or memory: the ops before it stay installed (each
        // write op undoes itself, store/object.mlir objw_apply), so the
        // volume fails rather than commit part of the transaction.
        %aebad = arith.cmpi slt, %ae, %c0 : i64
        scf.if %aebad {
          llvm.call @st_set_failed(%s, %ae) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %ae : i64
      } else {
        // Undo the appends of the writes validated before the failure.
        scf.for %i = %c0 to %ce#1 step %c1 : i64 {
          %op = llvm.getelementptr %ops[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<48 x i8>
          %kind = layout.load %op, @txn_op::@kind : !llvm.ptr -> i64
          %isw = arith.cmpi ule, %kind, %c2 : i64
          scf.if %isw {
            %po = llvm.getelementptr %plans[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %plan = llvm.load %po {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            llvm.call @objw_unappend(%plan) : (!llvm.ptr) -> ()
          }
        }
        scf.yield %ce#0 : i64
      }
      %nm1 = arith.subi %ns, %c1 : i64
      scf.for %k = %c0 to %ns step %c1 : i64 {
        %i = arith.subi %nm1, %k : i64
        %bit = arith.shli %c1, %i : i64
        %b = arith.andi %mask, %bit : i64
        %in = arith.cmpi ne, %b, %c0 : i64
        scf.if %in {
          %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
          llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        }
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %pe : i64
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %po = llvm.getelementptr %plans[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %plan = llvm.load %po {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %zn6 = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %plan, %zn6 : !llvm.ptr
      scf.if %none {
      } else {
        llvm.call @objw_free(%plan) : (!llvm.ptr) -> ()
        llvm.store %z, %po {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      }
    }
    return %r : i64
  }
  // Durable commit of the participants (commit queues held).  One
  // participant: a normal commit.  Several: the PREPARED group, then the
  // coordinator's DECISION, the participants allowed to open segments of
  // the relocation reserve meanwhile (st_reserve_ok: the transaction is
  // visible in RAM already and these records make it durable); once the
  // decision is durable each participant's durable frontier passes its
  // PREPARED record and its freed blocks return (st_decided).  An error
  // there has failed the volume (store/store_log.mlir header), so no
  // later commit chains after an undecided PREPARED record.
  func.func private @make_durable(%s: !llvm.ptr, %mask: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %c56 = arith.constant 56 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %cnt = math.ctpop %mask : i64
    %coord = math.cttz %mask : i64
    %single = arith.cmpi eq, %cnt, %c1 : i64
    %r = scf.if %single -> (i64) {
      %sh = layout.load %s, @store::@shards[%coord] : !llvm.ptr -> !llvm.ptr
      %x = llvm.call @st_commit_owned(%sh) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      func.call @reserve_all(%s, %mask, %c1) : (!llvm.ptr, i64, i64) -> ()
      %csh = layout.load %s, @store::@shards[%coord] : !llvm.ptr -> !llvm.ptr
      %cws = layout.addr %csh, @shard::@ws : !llvm.ptr
      %q = layout.load %cws, @shard_state::@rec_seq : !llvm.ptr -> i64
      %hi = arith.shli %coord, %c56 : i64
      %txn = arith.ori %hi, %q : i64
      // Every participant's PREPARED record in one group commit (store/
      // store_log.mlir st_commit_group: parallel commit preparation, two
      // FLUSHes for all of them instead of two each); the commit queues
      // are held already.
      %f = arith.constant false
      %pe = llvm.call @st_commit_group(%s, %mask, %c2, %txn, %coord, %f) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
      %pok = arith.cmpi eq, %pe, %c0 : i64
      %r2 = scf.if %pok -> (i64) {
        %d = llvm.call @st_commit_decision(%csh, %txn) : (!llvm.ptr, i64) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        scf.if %dok {
          scf.for %i = %c0 to %ns step %c1 : i64 {
            %bit = arith.shli %c1, %i : i64
            %b = arith.andi %mask, %bit : i64
            %in = arith.cmpi ne, %b, %c0 : i64
            scf.if %in {
              %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
              llvm.call @st_decided(%sh) : (!llvm.ptr) -> ()
            }
          }
        }
        scf.yield %d : i64
      } else {
        scf.yield %pe : i64
      }
      func.call @reserve_all(%s, %mask, %cm1) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // st_reserve_ok(sh, d) for every participant in mask.
  func.func private @reserve_all(%s: !llvm.ptr, %mask: i64, %d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %bit = arith.shli %c1, %i : i64
      %b = arith.andi %mask, %bit : i64
      %in = arith.cmpi ne, %b, %c0 : i64
      scf.if %in {
        %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
        llvm.call @st_reserve_ok(%sh, %d) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }
  // The commit queues of the participants in mask, taken in ascending
  // shard order / released in descending order.
  func.func private @fc_lock_all(%s: !llvm.ptr, %mask: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %bit = arith.shli %c1, %i : i64
      %b = arith.andi %mask, %bit : i64
      %in = arith.cmpi ne, %b, %c0 : i64
      scf.if %in {
        %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
        %fc = llvm.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @fc_lock(%fc) : (!llvm.ptr) -> ()
      }
    }
    return
  }
  func.func private @fc_unlock_all(%s: !llvm.ptr, %mask: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %nm1 = arith.subi %ns, %c1 : i64
    scf.for %k = %c0 to %ns step %c1 : i64 {
      %i = arith.subi %nm1, %k : i64
      %bit = arith.shli %c1, %i : i64
      %b = arith.andi %mask, %bit : i64
      %in = arith.cmpi ne, %b, %c0 : i64
      scf.if %in {
        %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
        %fc = llvm.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @fc_unlock(%fc) : (!llvm.ptr) -> ()
      }
    }
    return
  }
  // Out of segments (spec §14.5: progress is guaranteed): an install that
  // failed -ENOSPC applied nothing, so it is retried after a foreground
  // cleaning pass (store/cleaner.mlir cleaner_pass, with the commit queues
  // released: the pass commits the shards it relocates) for as long as
  // cleaning makes progress.  A single participant whose commit ran out of
  // segments has its updates installed in RAM; it is committed again
  // through store_commit, which cleans in the foreground the same way (any
  // other error of that commit leaves them installed, to be made durable
  // by the shard's next commit).  Several participants that cannot write
  // or decide their PREPARED records have failed the volume (make_durable).
  func.func @txn_commit(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %s = layout.load %t, @txn::@store : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @txn::@count : !llvm.ptr -> i64
    %mask = layout.load %t, @txn::@mask : !llvm.ptr -> i64
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %isf -> (i64) {
      scf.yield %failed : i64
    } else {
      %r1 = scf.if %empty -> (i64) {
        scf.yield %c0 : i64
      } else {
        %pb = arith.shli %n, %c3 : i64
        %plans = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
        %zn7 = llvm.mlir.zero : !llvm.ptr
        %np = llvm.icmp "eq" %plans, %zn7 : !llvm.ptr
        %r2 = scf.if %np -> (i64) {
          scf.yield %enomem : i64
        } else {
          %r3 = scf.while (%u = %c0) : (i64) -> i64 {
            func.call @fc_lock_all(%s, %mask) : (!llvm.ptr, i64) -> ()
            %ir = scf.while (%v = %c0) : (i64) -> i64 {
              %x = func.call @install(%t, %plans) : (!llvm.ptr, !llvm.ptr) -> i64
              %again = arith.cmpi eq, %x, %eagain : i64
              scf.condition(%again) %x : i64
            } do {
            ^bb0(%y: i64):
              scf.yield %y : i64
            }
            %iok = arith.cmpi eq, %ir, %c0 : i64
            %d = scf.if %iok -> (i64) {
              %dd = func.call @make_durable(%s, %mask) : (!llvm.ptr, i64) -> i64
              scf.yield %dd : i64
            } else {
              scf.yield %ir : i64
            }
            func.call @fc_unlock_all(%s, %mask) : (!llvm.ptr, i64) -> ()
            %full = arith.cmpi eq, %d, %enospc : i64
            %ifull = arith.cmpi eq, %ir, %enospc : i64
            %cnt = math.ctpop %mask : i64
            %single = arith.cmpi eq, %cnt, %c1 : i64
            %dfull = arith.andi %full, %iok : i1
            %recommit = arith.andi %dfull, %single : i1
            %res:2 = scf.if %ifull -> (i64, i1) {
              %p = llvm.call @cleaner_pass(%s) : (!llvm.ptr) -> i64
              %progress = arith.cmpi sgt, %p, %c0 : i64
              scf.yield %d, %progress : i64, i1
            } else {
              %rc = scf.if %recommit -> (i64) {
                %coord = math.cttz %mask : i64
                %y = llvm.call @store_commit(%s, %coord) : (!llvm.ptr, i64) -> i64
                scf.yield %y : i64
              } else {
                scf.yield %d : i64
              }
              %f = arith.constant false
              scf.yield %rc, %f : i64, i1
            }
            scf.condition(%res#1) %res#0 : i64
          } do {
          ^bb0(%y: i64):
            scf.yield %y : i64
          }
          llvm.call @free(%plans) : (!llvm.ptr) -> ()
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    func.call @txn_abort(%t) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
