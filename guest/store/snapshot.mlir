// Snapshots of objects and shards (spec §13.5): one mechanism for both.
//
// Every entry of a shard's object and collection trees is a version with a
// lifespan [birth, death) in shard epochs, after the multiversion B-tree
// (B. Becker, S. Gschwind, T. Ohler, B. Seeger, P. Widmayer, "An
// asymptotically optimal multiversion B-tree", VLDB Journal 5(4), 1996):
// the key's last word is the death epoch (2^64 - 1 for the live version),
// the value carries the birth epoch.  The shard's current epoch E is
// persisted in its state (@shard_state::@snap_epoch).  A snapshot takes the epoch s = E and
// advances E, so every version it sees has birth <= s < death, and the
// writes after it are born at E > s.
//
// Scope: an object snapshot covers one object, a shard snapshot every
// object and collection entry of the shard.  Both are records in the
// object tree, with ids from the shard's object sequence (never reused):
//   (snap, 0, live)            record {source oid | 0, ctime, kind, s}
//                              kind 1 object snapshot, 2 shard snapshot,
//                              3 volume snapshot (on shard 0); a shard
//                              snapshot that is a volume snapshot's member
//                              names the volume snapshot as its source
//   (scope, 2^63, s)           list entry {snap, 0, 0, 0}; scope = the
//                              source oid, or shard << 56 (sequence 0,
//                              never an object) for shard snapshots
// Copy-on-write (in store/object.mlir and store/collection.mlir): a write,
// overwrite or delete that replaces a live version born at b keeps it, as
// a history entry with death E, only when a snapshot covering it has
// s >= b (sv_keep: one ordered lookup per scope list, the rule ZFS applies
// to block birth times against the previous snapshot).  Otherwise the old
// version is dropped at once.  Kept chunk versions keep their extent
// references: the extent refcounts of store/store_log.mlir count every live
// and history chunk version, clone and deduplicated chunk naming the
// extent, so the cleaner relocates shared extents by id and frees nothing
// a version still names.
// Reading at s: the version of key (k0, k1) visible at s is the first
// entry at or after (k0, k1, s + 1) when its birth is <= s (sv_get).
// Deleting a snapshot removes its record and list entry and queues a sweep
// of its scope; the sweep (store_reclaim, run by the maintenance task)
// drops every history version no remaining snapshot sees (no covering
// s' with birth <= s' < death), releases its extent references and
// commits.  Sweeps run in batches of at most 1024 examined entries per
// shard-lock hold.  Mount queues a sweep of every shard, so a crash
// between a snapshot deletion and its sweep leaks nothing.  Everything
// here is ordinary tree state, committed with the shard: snapshots,
// history and extent refcounts survive reboots and crashes consistently.
//
// Volume snapshots (spec §13.4, §41.8: a coordinated cross-shard root
// cut): store_snapshot_all runs one transaction (store/txn.mlir) whose
// install holds every shard's commit queue and shard lock in ascending
// order and takes every shard's epoch inside that hold (snap_cut_locked),
// so a cross-shard transaction is either before the cut on every shard or
// after it on every shard.  Its durability is the transaction's two-phase
// commit, so after a crash the cut exists everywhere or nowhere.  Shard
// 0 holds the volume record G (kind 3, its own member for shard 0) and the
// member entries (G, 2^63 + 1 + k, live) -> {member id, epoch}; reads at G
// resolve the member of the object's shard (snap_epoch_for).  Ordinary
// reads and writes never consult the cut: its cost is paid by the
// snapshot request.
//
// API (st = mounted store; snapshots become durable with the shard's next
// commit like every other update; errors negative errno):
//   obj_snapshot(st, oid) -> snap id | -ENOENT | -EINVAL (not an object)
//   store_snapshot(st, shard) -> snap id | -EINVAL
//   store_snapshot_all(st) -> volume snapshot id | err
//   obj_snapshot_delete(st, snap) -> 0 | -ENOENT | -EINVAL   (every kind;
//       -EINVAL for a volume snapshot's member)
//   snap_epoch_for(st, snap, shard) -> the epoch snap sees shard at |
//       -EINVAL (object snapshot, other shard) | -ENOENT | err
//   snap_cut_locked(st, sh, gslot) -> 0 | err   (txn install, locked)
//   store_reclaim(st) -> 0 | err   run the queued sweeps now
//   st_reclaim_pending(st) -> i1   some shard has queued sweeps (racy
//       read; a sweep queued meanwhile runs at the next tick)
// Reads (store/object.mlir): obj_snapshot_read, obj_snapshot_size,
// snap_read; collections: snap_coll_get; clones of object snapshots:
// obj_clone.
// Store-internal (shard lock held where noted):
//   sv_get(t, k0, k1, at, boff, val) -> 1 | 0 | -errno  version of
//       (k0, k1) visible at epoch `at` (-1: the live version); birth at
//       value offset boff
//   sv_keep(sh, scope, birth) -> i1    (locked) must a replaced live
//       version born at `birth` be kept?  (yes when a snapshot list node
//       cannot be read)
//   sv_epoch(sh) -> E                  (locked)
//   snap_info(st, snap, out) -> 0 | -ENOENT | -EINVAL
//       out {kind, epoch, source oid}
//   snap_sweep_all(sh)                 queue a sweep of the whole shard
//   snap_sweep_free(sh)                drop the queue (unmount)
// Complexity: creation and deletion O(log n); a covered write adds one
// O(log n) insert per replaced version; sv_get/sv_keep O(log n); a sweep
// O(entries of its scope) plus O(log n) per history entry.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @st_ext_ref(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_commit(!llvm.ptr, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_snap_cut(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @txn_abort(!llvm.ptr)

  // ---- helpers ----------------------------------------------------------------
  func.func private @free_opt(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %z : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // The shard of an id, or null when it does not exist.
  func.func private @shard_of(%s: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %c56 = arith.constant 56 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %shard = arith.shrui %id, %c56 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %p = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Scope of shard snapshots: shard << 56 (sequence 0).
  func.func private @shard_scope(%sh: !llvm.ptr) -> i64 {
    %c56 = arith.constant 56 : i64
    %i = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %r = arith.shli %i, %c56 : i64
    return %r : i64
  }

  // ---- versions ---------------------------------------------------------------
  func.func @sv_epoch(%sh: !llvm.ptr) -> i64 {
    %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
    %e = layout.load %ws, @shard_state::@snap_epoch : !llvm.ptr -> i64
    return %e : i64
  }
  func.func @sv_get(%t: !llvm.ptr, %k0: i64, %k1: i64, %ep: i64, %boff: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %live = arith.constant -1 : i64
    %islive = arith.cmpi eq, %ep, %live : i64
    %r = scf.if %islive -> (i64) {
      %g = llvm.call @bpt_get(%t, %k0, %k1, %live, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      %key = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
      %after = arith.addi %ep, %c1 : i64
      %g = llvm.call @bpt_first_ge(%t, %k0, %k1, %after, %key, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %found = arith.cmpi sgt, %g, %c0 : i64
      %ok = scf.if %found -> (i1) {
        %a0 = layout.load %key, @okey::@k0 : !llvm.ptr -> i64
        %a1 = layout.load %key, @okey::@k1 : !llvm.ptr -> i64
        // Values are arrays of 8-byte words; boff is a byte offset.
        %bw = arith.shrui %boff, %c3 : i64
        %bp = llvm.getelementptr %out[%bw] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = llvm.load %bp : !llvm.ptr -> i64
        %m0 = arith.cmpi eq, %a0, %k0 : i64
        %m1 = arith.cmpi eq, %a1, %k1 : i64
        %born = arith.cmpi ule, %b, %ep : i64
        %m = arith.andi %m0, %m1 : i1
        %v = arith.andi %m, %born : i1
        scf.yield %v : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %x0 = arith.extui %ok : i1 to i64
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %x = arith.select %gbad, %g, %x0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Is there a snapshot in the scope's list with b <= s < d?  A list node
  // that cannot be read answers yes: keeping a version no snapshot needs
  // costs space until a later sweep, dropping one a snapshot needs loses
  // it.
  func.func private @list_hit(%t: !llvm.ptr, %scope: i64, %b: i64, %d: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lk = arith.constant -9223372036854775808 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @bpt_first_ge(%t, %scope, %lk, %b, %key, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %found = arith.cmpi sgt, %g, %c0 : i64
    %unread = arith.cmpi slt, %g, %c0 : i64
    %r = scf.if %found -> (i1) {
      %a0 = layout.load %key, @okey::@k0 : !llvm.ptr -> i64
      %a1 = layout.load %key, @okey::@k1 : !llvm.ptr -> i64
      %s = layout.load %key, @okey::@death : !llvm.ptr -> i64
      %m0 = arith.cmpi eq, %a0, %scope : i64
      %m1 = arith.cmpi eq, %a1, %lk : i64
      %m2 = arith.cmpi ult, %s, %d : i64
      %m01 = arith.andi %m0, %m1 : i1
      %m = arith.andi %m01, %m2 : i1
      scf.yield %m : i1
    } else {
      scf.yield %unread : i1
    }
    return %r : i1
  }
  // Does a snapshot covering `scope` (an object, or the shard scope for
  // collection entries) see the version [b, d)?
  func.func private @needed(%sh: !llvm.ptr, %scope: i64, %b: i64, %d: i64) -> i1 {
    %ko = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    %s0 = func.call @shard_scope(%sh) : (!llvm.ptr) -> i64
    %hs = func.call @list_hit(%t, %s0, %b, %d) : (!llvm.ptr, i64, i64, i64) -> i1
    %own = arith.cmpi ne, %scope, %s0 : i64
    %r = scf.if %hs -> (i1) {
      %tt = arith.constant true
      scf.yield %tt : i1
    } else {
      %r2 = scf.if %own -> (i1) {
        %h = func.call @list_hit(%t, %scope, %b, %d) : (!llvm.ptr, i64, i64, i64) -> i1
        scf.yield %h : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %r2 : i1
    }
    return %r : i1
  }
  func.func @sv_keep(%sh: !llvm.ptr, %scope: i64, %b: i64) -> i1 {
    %live = arith.constant -1 : i64
    %r = func.call @needed(%sh, %scope, %b, %live) : (!llvm.ptr, i64, i64, i64) -> i1
    return %r : i1
  }

  // ---- records ------------------------------------------------------------------
  func.func @snap_info(%s: !llvm.ptr, %snap: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %snap) : (!llvm.ptr, i64) -> !llvm.ptr
    %zp = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %zp : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %ko = layout.constant @TREE_OBJ
      %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
      %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %g = llvm.call @bpt_get(%t, %snap, %c0, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %found = arith.cmpi sgt, %g, %c0 : i64
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %miss = arith.select %gbad, %g, %enoent : i64
      %r2 = scf.if %found -> (i64) {
        %kind0 = layout.load %v, @ohead::@kind : !llvm.ptr -> i64
        // Record type: the low byte of the kind word.
        %ktm = arith.constant 255 : i64
        %kind = arith.andi %kind0, %ktm : i64
        %isobj = arith.cmpi eq, %kind, %c0 : i64
        %r3 = scf.if %isobj -> (i64) {
          scf.yield %einval : i64
        } else {
          %ep = layout.load %v, @snap_rec::@epoch : !llvm.ptr -> i64
          %src = layout.load %v, @snap_rec::@src : !llvm.ptr -> i64
          layout.store %kind, %out, @snap_info_out::@kind : i64, !llvm.ptr
          layout.store %ep, %out, @snap_info_out::@epoch : i64, !llvm.ptr
          layout.store %src, %out, @snap_info_out::@oid : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %miss : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Creates a snapshot record of `kind` and its list entry (shard lock
  // held); returns the id or -ENOMEM (nothing changed).
  func.func private @snap_new(%s: !llvm.ptr, %sh: !llvm.ptr, %kind: i64, %src: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %lk = arith.constant -9223372036854775808 : i64
    %ko = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    %s0 = func.call @shard_scope(%sh) : (!llvm.ptr) -> i64
    %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
    %seq = layout.load %ws, @shard_state::@next_seq : !llvm.ptr -> i64
    %ep = layout.load %ws, @shard_state::@snap_epoch : !llvm.ptr -> i64
    %id = arith.ori %s0, %seq : i64
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %rec = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    layout.store %src, %rec, @snap_rec::@src : i64, !llvm.ptr
    layout.store %now, %rec, @snap_rec::@ctime : i64, !llvm.ptr
    layout.store %kind, %rec, @snap_rec::@kind : i64, !llvm.ptr
    layout.store %ep, %rec, @snap_rec::@epoch : i64, !llvm.ptr
    %ent = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %c2 = arith.constant 2 : i64
    layout.store %id, %ent, @snap_ent::@snap : i64, !llvm.ptr
    layout.store %c0, %ent, @snap_ent::@pad[%c0] : i64, !llvm.ptr
    layout.store %c0, %ent, @snap_ent::@pad[%c1] : i64, !llvm.ptr
    layout.store %c0, %ent, @snap_ent::@pad[%c2] : i64, !llvm.ptr
    %isobj = arith.cmpi eq, %kind, %c1 : i64
    %scope = arith.select %isobj, %src, %s0 : i64
    %p1 = llvm.call @bpt_put(%t, %id, %c0, %live, %rec) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok1 = arith.cmpi sge, %p1, %c0 : i64
    %r = scf.if %ok1 -> (i64) {
      %p2 = llvm.call @bpt_put(%t, %scope, %lk, %ep, %ent) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok2 = arith.cmpi sge, %p2, %c0 : i64
      %r2 = scf.if %ok2 -> (i64) {
        %seq1 = arith.addi %seq, %c1 : i64
        %ep1 = arith.addi %ep, %c1 : i64
        layout.store %seq1, %ws, @shard_state::@next_seq : i64, !llvm.ptr
        layout.store %ep1, %ws, @shard_state::@snap_epoch : i64, !llvm.ptr
        layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
        scf.yield %id : i64
      } else {
        %d = llvm.call @bpt_del(%t, %id, %c0, %live) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %p2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %p1 : i64
    }
    return %r : i64
  }
  func.func @obj_snapshot(%s: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %zp = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %zp : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
      %isf = arith.cmpi ne, %failed, %c0 : i64
      %r2 = scf.if %isf -> (i64) {
        scf.yield %failed : i64
      } else {
        %ko = layout.constant @TREE_OBJ
        %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
        %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %g = llvm.call @bpt_get(%t, %oid, %c0, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %found = arith.cmpi sgt, %g, %c0 : i64
        %r3 = scf.if %found -> (i64) {
          %kind0 = layout.load %v, @ohead::@kind : !llvm.ptr -> i64
          %ktm = arith.constant 255 : i64
          %kind = arith.andi %kind0, %ktm : i64
          %isobj = arith.cmpi eq, %kind, %c0 : i64
          %r4 = scf.if %isobj -> (i64) {
            %x = func.call @snap_new(%s, %sh, %c1, %oid) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %einval : i64
          }
          scf.yield %r4 : i64
        } else {
          %gbad = arith.cmpi slt, %g, %c0 : i64
          %miss = arith.select %gbad, %g, %enoent : i64
          scf.yield %miss : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  func.func @store_snapshot(%s: !llvm.ptr, %shard: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (i64) {
      %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
      %isf = arith.cmpi ne, %failed, %c0 : i64
      %r2 = scf.if %isf -> (i64) {
        scf.yield %failed : i64
      } else {
        %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %x = func.call @snap_new(%s, %sh, %c2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // ---- sweep queue: @pair {kind, scope} in the shard's @sweeps vector -------------
  func.func private @sweep_push(%sh: !llvm.ptr, %kind: i64, %scope: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %q = layout.addr %sh, @shard::@sweeps : !llvm.ptr
    %esz = layout.size @pair
    %n = layout.load %q, @pvec::@n : !llvm.ptr -> i64
    %cap = layout.load %q, @pvec::@cap : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %cap : i64
    %ok = scf.if %full -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c8 : i64
      %bytes = arith.muli %ncap, %esz : i64
      %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %zp = llvm.mlir.zero : !llvm.ptr
      %bad = llvm.icmp "eq" %np, %zp : !llvm.ptr
      %t = arith.constant true
      %good = arith.xori %bad, %t : i1
      scf.if %good {
        %old = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
        %none = llvm.icmp "eq" %old, %zp : !llvm.ptr
        scf.if %none {
        } else {
          %ob = arith.muli %n, %esz : i64
          %m = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %np, %q, @pvec::@buf : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %q, @pvec::@cap : i64, !llvm.ptr
      }
      scf.yield %good : i1
    } else {
      %t2 = arith.constant true
      scf.yield %t2 : i1
    }
    %r = scf.if %ok -> (i64) {
      %p = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
      %e = llvm.getelementptr %p[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
      layout.store %kind, %e, @pair::@a : i64, !llvm.ptr
      layout.store %scope, %e, @pair::@b : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %q, @pvec::@n : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }
  func.func @snap_sweep_all(%sh: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %s0 = func.call @shard_scope(%sh) : (!llvm.ptr) -> i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %r = func.call @sweep_push(%sh, %c2, %s0) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return
  }
  func.func @snap_sweep_free(%sh: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %q = layout.addr %sh, @shard::@sweeps : !llvm.ptr
    %p = layout.load %q, @pvec::@buf : !llvm.ptr -> !llvm.ptr
    func.call @free_opt(%p) : (!llvm.ptr) -> ()
    layout.store %z, %q, @pvec::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %q, @pvec::@n : i64, !llvm.ptr
    layout.store %c0, %q, @pvec::@cap : i64, !llvm.ptr
    return
  }
  // Deletes one snapshot record (any kind); a member of a volume snapshot
  // only when `member` is set (volume_delete).
  func.func private @snap_delete(%s: !llvm.ptr, %snap: i64, %member: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %lk = arith.constant -9223372036854775808 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %snap) : (!llvm.ptr, i64) -> !llvm.ptr
    %zp = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %zp : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
      %isf = arith.cmpi ne, %failed, %c0 : i64
      %r2 = scf.if %isf -> (i64) {
        scf.yield %failed : i64
      } else {
        %ko = layout.constant @TREE_OBJ
        %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
        %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %g = llvm.call @bpt_get(%t, %snap, %c0, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %found = arith.cmpi sgt, %g, %c0 : i64
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %miss = arith.select %gbad, %g, %enoent : i64
        %kind0 = layout.load %v, @ohead::@kind : !llvm.ptr -> i64
        %ktm = arith.constant 255 : i64
        %kind = arith.andi %kind0, %ktm : i64
        %issnap0 = arith.cmpi ne, %kind, %c0 : i64
        // A volume snapshot's member goes only with the volume snapshot.
        %c2k = arith.constant 2 : i64
        %isshard = arith.cmpi eq, %kind, %c2k : i64
        %msrc = layout.load %v, @snap_rec::@src : !llvm.ptr -> i64
        %ismem0 = arith.cmpi ne, %msrc, %c0 : i64
        %ismem = arith.andi %isshard, %ismem0 : i1
        %tr = arith.constant true
        %notmember = arith.xori %member, %tr : i1
        %guard = arith.andi %ismem, %notmember : i1
        %free = arith.xori %guard, %tr : i1
        %issnap = arith.andi %issnap0, %free : i1
        %r3 = scf.if %found -> (i64) {
          %r4 = scf.if %issnap -> (i64) {
            // The sweep entry is queued first: it is the only step that
            // can fail (-ENOMEM), and then nothing has changed.
            %src = layout.load %v, @snap_rec::@src : !llvm.ptr -> i64
            %ep = layout.load %v, @snap_rec::@epoch : !llvm.ptr -> i64
            %s0 = func.call @shard_scope(%sh) : (!llvm.ptr) -> i64
            %isobj = arith.cmpi eq, %kind, %c1 : i64
            %scope = arith.select %isobj, %src, %s0 : i64
            // A volume snapshot (kind 3) covers its shard like kind 2.
            %c2s = arith.constant 2 : i64
            %skind = arith.select %isobj, %c1, %c2s : i64
            %q = func.call @sweep_push(%sh, %skind, %scope) : (!llvm.ptr, i64, i64) -> i64
            %qok = arith.cmpi eq, %q, %c0 : i64
            // The list entry goes first: once it is gone no keep decision
            // sees the snapshot, and a record left behind by a failed
            // second delete is only an unlisted, unused record.
            %q2 = scf.if %qok -> (i64) {
              %d2 = llvm.call @bpt_del(%t, %scope, %lk, %ep) : (!llvm.ptr, i64, i64, i64) -> i64
              %d2ok = arith.cmpi sge, %d2, %c0 : i64
              %q3 = scf.if %d2ok -> (i64) {
                %d1 = llvm.call @bpt_del(%t, %snap, %c0, %live) : (!llvm.ptr, i64, i64, i64) -> i64
                layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
                %d1bad = arith.cmpi slt, %d1, %c0 : i64
                %x = arith.select %d1bad, %d1, %c0 : i64
                scf.yield %x : i64
              } else {
                scf.yield %d2 : i64
              }
              scf.yield %q3 : i64
            } else {
              scf.yield %q : i64
            }
            scf.yield %q2 : i64
          } else {
            scf.yield %einval : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %miss : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }


  // ---- volume snapshots (coordinated cross-shard cut) ----------------------------
  // Key word 1 of member entry k of volume snapshot G in shard 0's object
  // tree: (G, 2^63 + 1 + k, live) -> {member snapshot id, its epoch, 0, 0}.
  func.func private @member_k1(%k: i64) -> i64 {
    %base = arith.constant -9223372036854775807 : i64
    %r = arith.addi %base, %k : i64
    return %r : i64
  }
  // One shard's part of the cut (txn install: every shard locked).  Shard 0
  // creates the volume record G (kind 3, its own member 0) and stores G in
  // *gslot; shard k > 0 creates a shard snapshot record whose source is G
  // and enters it as member k.  0 | -errno.
  func.func @snap_cut_locked(%s: !llvm.ptr, %sh: !llvm.ptr, %gslot: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %live = arith.constant -1 : i64
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %first = arith.cmpi eq, %idx, %c0 : i64
    %ep = func.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
    %g0 = llvm.load %gslot : !llvm.ptr -> i64
    %kind = arith.select %first, %c3, %c2 : i64
    %src = arith.select %first, %c0, %g0 : i64
    %id = func.call @snap_new(%s, %sh, %kind, %src) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi sgt, %id, %c0 : i64
    %r = scf.if %ok -> (i64) {
      scf.if %first {
        llvm.store %id, %gslot : i64, !llvm.ptr
      }
      %g = llvm.load %gslot : !llvm.ptr -> i64
      %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %ko = layout.constant @TREE_OBJ
      %t0 = layout.addr %sh0, @shard::@trees[%ko] : !llvm.ptr
      %ent = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      layout.store %id, %ent, @snap_rec::@src : i64, !llvm.ptr
      layout.store %ep, %ent, @snap_rec::@ctime : i64, !llvm.ptr
      layout.store %c0, %ent, @snap_rec::@kind : i64, !llvm.ptr
      layout.store %c0, %ent, @snap_rec::@epoch : i64, !llvm.ptr
      %k1 = func.call @member_k1(%idx) : (i64) -> i64
      %p = llvm.call @bpt_put(%t0, %g, %k1, %live, %ent) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      layout.store %c1, %sh0, @shard::@dirty : i64, !llvm.ptr
      %pbad = arith.cmpi slt, %p, %c0 : i64
      %x = arith.select %pbad, %p, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %id : i64
    }
    return %r : i64
  }
  // A snapshot of every shard at one instant: one transaction whose
  // install holds every shard's commit queue and lock (txn.mlir), so no
  // update lands between the shards' epochs, and whose durability is the
  // two-phase commit across all shards: after a crash the cut exists on
  // every shard or on none.  Volume snapshot id (on shard 0) | err.
  func.func @store_snapshot_all(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %gslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %gslot : i64, !llvm.ptr
    %t = llvm.call @txn_begin(%s) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nt = llvm.icmp "eq" %t, %null : !llvm.ptr
    %r = scf.if %nt -> (i64) {
      scf.yield %enomem : i64
    } else {
      %a = llvm.call @txn_snap_cut(%t, %gslot) : (!llvm.ptr, !llvm.ptr) -> i64
      %aok = arith.cmpi eq, %a, %c0 : i64
      %x = scf.if %aok -> (i64) {
        %c = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
        %cok = arith.cmpi eq, %c, %c0 : i64
        %g = llvm.load %gslot : !llvm.ptr -> i64
        %y = arith.select %cok, %g, %c : i64
        scf.yield %y : i64
      } else {
        llvm.call @txn_abort(%t) : (!llvm.ptr) -> ()
        scf.yield %a : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // The epoch at which `snap` sees `shard`: a shard snapshot of that shard,
  // or a volume snapshot (its member for the shard).  -EINVAL for an object
  // snapshot or another shard's snapshot, -ENOENT | err.
  func.func @snap_epoch_for(%s: !llvm.ptr, %snap: i64, %shard: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %info = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %g = func.call @snap_info(%s, %snap, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %g, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %kind = layout.load %info, @snap_info_out::@kind : !llvm.ptr -> i64
      %ep = layout.load %info, @snap_info_out::@epoch : !llvm.ptr -> i64
      %ss = arith.shrui %snap, %c56 : i64
      %same = arith.cmpi eq, %ss, %shard : i64
      %isshard = arith.cmpi eq, %kind, %c2 : i64
      %isvol = arith.cmpi eq, %kind, %c3 : i64
      %r2 = scf.if %isvol -> (i64) {
        %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
        %inr = arith.cmpi ult, %shard, %n : i64
        %r3 = scf.if %inr -> (i64) {
          %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
          %ko = layout.constant @TREE_OBJ
          %t0 = layout.addr %sh0, @shard::@trees[%ko] : !llvm.ptr
          %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
          %k1 = func.call @member_k1(%shard) : (i64) -> i64
          llvm.call @st_lock(%sh0) : (!llvm.ptr) -> ()
          %f = llvm.call @bpt_get(%t0, %snap, %k1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          llvm.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
          %found = arith.cmpi sgt, %f, %c0 : i64
          %mep = layout.load %v, @snap_rec::@ctime : !llvm.ptr -> i64
          %fbad = arith.cmpi slt, %f, %c0 : i64
          %miss = arith.select %fbad, %f, %enoent : i64
          %y = arith.select %found, %mep, %miss : i64
          scf.yield %y : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %r3 : i64
      } else {
        %good = arith.andi %isshard, %same : i1
        %y = arith.select %good, %ep, %einval : i64
        scf.yield %y : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %g : i64
    }
    return %r : i64
  }
  // Deletes a snapshot of any kind.  A volume snapshot first deletes its
  // members on the other shards (each an ordinary shard snapshot deletion
  // queueing its sweep), then their entries, then its own record.  The
  // deletion is not atomic across shards; a crash part way leaves the
  // volume record with fewer members, and deleting it again finishes.
  func.func @obj_snapshot_delete(%s: !llvm.ptr, %snap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %f = arith.constant false
    %t = arith.constant true
    %info = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %g = func.call @snap_info(%s, %snap, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %kind = layout.load %info, @snap_info_out::@kind : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %g, %c0 : i64
    %isvol0 = arith.cmpi eq, %kind, %c3 : i64
    %isvol = arith.andi %ok, %isvol0 : i1
    %pre = scf.if %isvol -> (i64) {
      %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
      %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %ko = layout.constant @TREE_OBJ
      %t0 = layout.addr %sh0, @shard::@trees[%ko] : !llvm.ptr
      %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %e = scf.for %k = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %k1 = func.call @member_k1(%k) : (i64) -> i64
        llvm.call @st_lock(%sh0) : (!llvm.ptr) -> ()
        %fm = llvm.call @bpt_get(%t0, %snap, %k1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        llvm.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
        %found = arith.cmpi sgt, %fm, %c0 : i64
        %m = layout.load %v, @snap_rec::@src : !llvm.ptr -> i64
        %notself = arith.cmpi ne, %m, %snap : i64
        %other = arith.andi %found, %notself : i1
        %d = scf.if %other -> (i64) {
          %x = func.call @snap_delete(%s, %m, %t) : (!llvm.ptr, i64, i1) -> i64
          %gone = arith.cmpi eq, %x, %enoent : i64
          %y = arith.select %gone, %c0, %x : i64
          scf.yield %y : i64
        } else {
          %fbad = arith.cmpi slt, %fm, %c0 : i64
          %y = arith.select %fbad, %fm, %c0 : i64
          scf.yield %y : i64
        }
        %dok = arith.cmpi eq, %d, %c0 : i64
        %drop = arith.andi %dok, %found : i1
        %d2 = scf.if %drop -> (i64) {
          llvm.call @st_lock(%sh0) : (!llvm.ptr) -> ()
          %x = llvm.call @bpt_del(%t0, %snap, %k1, %live) : (!llvm.ptr, i64, i64, i64) -> i64
          layout.store %c1, %sh0, @shard::@dirty : i64, !llvm.ptr
          llvm.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
          %xbad = arith.cmpi slt, %x, %c0 : i64
          %y = arith.select %xbad, %x, %c0 : i64
          scf.yield %y : i64
        } else {
          scf.yield %d : i64
        }
        %e2 = arith.minsi %err, %d2 : i64
        scf.yield %e2 : i64
      }
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %pok = arith.cmpi eq, %pre, %c0 : i64
    %r = scf.if %pok -> (i64) {
      %x = func.call @snap_delete(%s, %snap, %f) : (!llvm.ptr, i64, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %pre : i64
    }
    return %r : i64
  }

  // ---- sweeps -------------------------------------------------------------------
  // Batch context: @sweep_cx; entries @hist_ent.
  // Collects history entries (death < live; in the object tree only those
  // below the list keys) until 128 are held or 1024 were examined.
  func.func private @cb_batch(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %c1024 = arith.constant 1024 : i64
    %live = arith.constant -1 : i64
    %lk = arith.constant -9223372036854775808 : i64
    %k0 = layout.load %k, @okey::@k0 : !llvm.ptr -> i64
    %k1 = layout.load %k, @okey::@k1 : !llvm.ptr -> i64
    %k2 = layout.load %k, @okey::@death : !llvm.ptr -> i64
    %last = layout.addr %cx, @sweep_cx::@last : !llvm.ptr
    layout.store %k0, %last, @okey::@k0 : i64, !llvm.ptr
    layout.store %k1, %last, @okey::@k1 : i64, !llvm.ptr
    layout.store %k2, %last, @okey::@death : i64, !llvm.ptr
    %ex = layout.load %cx, @sweep_cx::@examined : !llvm.ptr -> i64
    %ex1 = arith.addi %ex, %c1 : i64
    layout.store %ex1, %cx, @sweep_cx::@examined : i64, !llvm.ptr
    %objt = layout.load %cx, @sweep_cx::@objt : !llvm.ptr -> i64
    %isobjt = arith.cmpi ne, %objt, %c0 : i64
    %hist = arith.cmpi ne, %k2, %live : i64
    %below = arith.cmpi ult, %k1, %lk : i64
    %t = arith.constant true
    %inrange = arith.select %isobjt, %below, %t : i1
    %take = arith.andi %hist, %inrange : i1
    %n = layout.load %cx, @sweep_cx::@n : !llvm.ptr -> i64
    %n2 = scf.if %take -> (i64) {
      %arr = layout.load %cx, @sweep_cx::@buf : !llvm.ptr -> !llvm.ptr
      %e = llvm.getelementptr %arr[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
      %ek = layout.addr %e, @hist_ent::@key : !llvm.ptr
      %m1 = llvm.call @memcpy(%ek, %k, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ev = layout.addr %e, @hist_ent::@val : !llvm.ptr
      %m2 = llvm.call @memcpy(%ev, %v, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %cx, @sweep_cx::@n : i64, !llvm.ptr
      scf.yield %n1 : i64
    } else {
      scf.yield %n : i64
    }
    %fullb = arith.cmpi uge, %n2, %c128 : i64
    %fulle = arith.cmpi uge, %ex1, %c1024 : i64
    %stop = arith.ori %fullb, %fulle : i1
    %r = arith.extui %stop : i1 to i64
    return %r : i64
  }
  // Sweeps tree k (0 objects, 2 collections) over keys (lo0, 0, 0) ..
  // (hi0, max, max): drops every history version no snapshot sees.
  // Returns the number dropped or an error.
  func.func private @sweep_tree(%sh: !llvm.ptr, %k: i64, %lo0: i64, %hi0: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %t = layout.addr %sh, @shard::@trees[%k] : !llvm.ptr
    %isobjt = arith.cmpi eq, %k, %c0 : i64
    %objt = arith.extui %isobjt : i1 to i64
    // Birth word: object values {.., birth at word 3}, collection {oid, birth}.
    %bw = arith.select %isobjt, %c3, %c1 : i64
    %s0 = func.call @shard_scope(%sh) : (!llvm.ptr) -> i64
    %cx = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    layout.store %buf, %cx, @sweep_cx::@buf : !llvm.ptr, !llvm.ptr
    layout.store %objt, %cx, @sweep_cx::@objt : i64, !llvm.ptr
    %fp = work.fn_addr @cb_batch
    %res:5 = scf.while (%a0 = %lo0, %a1 = %c0, %a2 = %c0, %tot = %c0, %go = %c1) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi eq, %go, %c1 : i64
      scf.condition(%more) %a0, %a1, %a2, %tot, %go : i64, i64, i64, i64, i64
    } do {
    ^bb0(%b0: i64, %b1: i64, %b2: i64, %tot2: i64, %go2: i64):
      layout.store %c0, %cx, @sweep_cx::@n : i64, !llvm.ptr
      layout.store %c0, %cx, @sweep_cx::@examined : i64, !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %sc = llvm.call @bpt_scan(%t, %b0, %b1, %b2, %hi0, %cm1, %cm1, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %n = layout.load %cx, @sweep_cx::@n : !llvm.ptr -> i64
      %dropped = scf.for %i = %c0 to %n step %c1 iter_args(%dn = %c0) -> (i64) : i64 {
        %e = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
        %ek = layout.addr %e, @hist_ent::@key : !llvm.ptr
        %e0 = layout.load %ek, @okey::@k0 : !llvm.ptr -> i64
        %e1 = layout.load %ek, @okey::@k1 : !llvm.ptr -> i64
        %e2 = layout.load %ek, @okey::@death : !llvm.ptr -> i64
        %b = layout.load %e, @hist_ent::@val[%bw] : !llvm.ptr -> i64
        %scope = arith.select %isobjt, %e0, %s0 : i64
        %need0 = func.call @needed(%sh, %scope, %b, %e2) : (!llvm.ptr, i64, i64, i64) -> i1
        // A failed delete stops the batch (dn < 0).
        %failed = arith.cmpi slt, %dn, %c0 : i64
        %need = arith.ori %need0, %failed : i1
        %dn2 = scf.if %need -> (i64) {
          scf.yield %dn : i64
        } else {
          // The version leaves the tree first; then a chunk version
          // releases its extents (heads and collection entries name none).
          %d = llvm.call @bpt_del(%t, %e0, %e1, %e2) : (!llvm.ptr, i64, i64, i64) -> i64
          %gone = arith.cmpi eq, %d, %c1 : i64
          %chunk = arith.cmpi ne, %e1, %c0 : i64
          %refs0 = arith.andi %isobjt, %chunk : i1
          %refs = arith.andi %refs0, %gone : i1
          scf.if %refs {
            %ev = layout.addr %e, @hist_ent::@val : !llvm.ptr
            %base = layout.load %ev, @chunk_val::@base : !llvm.ptr -> i64
            %delta = layout.load %ev, @chunk_val::@delta : !llvm.ptr -> i64
            %hb = arith.cmpi ne, %base, %c0 : i64
            scf.if %hb {
              %x = llvm.call @st_ext_ref(%sh, %base, %cm1) : (!llvm.ptr, i64, i64) -> i64
            }
            %hd = arith.cmpi ne, %delta, %c0 : i64
            scf.if %hd {
              %x = llvm.call @st_ext_ref(%sh, %delta, %cm1) : (!llvm.ptr, i64, i64) -> i64
            }
          }
          %dbad = arith.cmpi slt, %d, %c0 : i64
          %one = arith.extui %gone : i1 to i64
          %dn4 = arith.addi %dn, %one : i64
          %dn3 = arith.select %dbad, %d, %dn4 : i64
          scf.yield %dn3 : i64
        }
        scf.yield %dn2 : i64
      }
      %any = arith.cmpi ne, %dropped, %c0 : i64
      scf.if %any {
        layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
      }
      // An unreadable node (scan or delete) ends the sweep with its error.
      %scbad = arith.cmpi slt, %sc, %c0 : i64
      %dbad2 = arith.cmpi slt, %dropped, %c0 : i64
      %ebad = arith.ori %scbad, %dbad2 : i1
      %err = arith.select %scbad, %sc, %dropped : i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      // Resume after the last key examined (keys are unique, so a deleted
      // entry is never revisited); a completed scan ends the sweep.
      %last = layout.addr %cx, @sweep_cx::@last : !llvm.ptr
      %l0 = layout.load %last, @okey::@k0 : !llvm.ptr -> i64
      %l1 = layout.load %last, @okey::@k1 : !llvm.ptr -> i64
      %l2 = layout.load %last, @okey::@death : !llvm.ptr -> i64
      %stopped = arith.cmpi ne, %sc, %c0 : i64
      %n2 = arith.addi %l2, %c1 : i64
      %w2 = arith.cmpi eq, %n2, %c0 : i64
      %m1 = arith.addi %l1, %c1 : i64
      %n1 = arith.select %w2, %m1, %l1 : i64
      %w1a = arith.cmpi eq, %m1, %c0 : i64
      %w1 = arith.andi %w2, %w1a : i1
      %m0 = arith.addi %l0, %c1 : i64
      %n0 = arith.select %w1, %m0, %l0 : i64
      %wrap0 = arith.cmpi eq, %m0, %c0 : i64
      %end0 = arith.andi %w1, %wrap0 : i1
      %t2 = arith.constant true
      %noend = arith.xori %end0, %t2 : i1
      %cont0 = arith.andi %stopped, %noend : i1
      %fine = arith.xori %ebad, %t2 : i1
      %cont = arith.andi %cont0, %fine : i1
      %go3 = arith.extui %cont : i1 to i64
      %tot4 = arith.addi %tot2, %dropped : i64
      %tot3 = arith.select %ebad, %err, %tot4 : i64
      scf.yield %n0, %n1, %n2, %tot3, %go3 : i64, i64, i64, i64, i64
    }
    return %res#3 : i64
  }
  // a + b for counts; the first error (negative) of the two otherwise.
  func.func private @add_err(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %abad = arith.cmpi slt, %a, %c0 : i64
    %bbad = arith.cmpi slt, %b, %c0 : i64
    %sum = arith.addi %a, %b : i64
    %r1 = arith.select %bbad, %b, %sum : i64
    %r = arith.select %abad, %a, %r1 : i64
    return %r : i64
  }
  func.func private @sweep_shard(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8192 = arith.constant 8192 : i64
    %lowseq = arith.constant 72057594037927935 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %sw = layout.addr %sh, @shard::@sweeps : !llvm.ptr
    %q = layout.load %sw, @pvec::@buf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %sw, @pvec::@n : !llvm.ptr -> i64
    layout.store %z, %sw, @pvec::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %sw, @pvec::@n : i64, !llvm.ptr
    layout.store %c0, %sw, @pvec::@cap : i64, !llvm.ptr
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %some = arith.cmpi ne, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %buf = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
      %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
      %r2 = scf.if %nb -> (i64) {
        // Requeue nothing is lost: put the entries back.
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        scf.for %i = %c0 to %n step %c1 : i64 {
          %qe = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
          %kind = layout.load %qe, @pair::@a : !llvm.ptr -> i64
          %scope = layout.load %qe, @pair::@b : !llvm.ptr -> i64
          %p = func.call @sweep_push(%sh, %kind, %scope) : (!llvm.ptr, i64, i64) -> i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        %tot = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %qe = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
          %kind = layout.load %qe, @pair::@a : !llvm.ptr -> i64
          %scope = layout.load %qe, @pair::@b : !llvm.ptr -> i64
          %whole = arith.cmpi eq, %kind, %c2 : i64
          %x = scf.if %whole -> (i64) {
            %hi = arith.ori %scope, %lowseq : i64
            %a = func.call @sweep_tree(%sh, %c0, %scope, %hi, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            %cm1 = arith.constant -1 : i64
            %b = func.call @sweep_tree(%sh, %c2, %c0, %cm1, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            %ab = func.call @add_err(%a, %b) : (i64, i64) -> i64
            scf.yield %ab : i64
          } else {
            %a = func.call @sweep_tree(%sh, %c0, %scope, %scope, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            scf.yield %a : i64
          }
          %acc2 = func.call @add_err(%acc, %x) : (i64, i64) -> i64
          scf.yield %acc2 : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %tot : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @free_opt(%q) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Queued sweeps of shard sh (read without the lock: it only chooses).
  func.func private @sweeps_queued(%sh: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %sw = layout.addr %sh, @shard::@sweeps : !llvm.ptr
    %n = layout.load %sw, @pvec::@n atomic monotonic : !llvm.ptr -> i64
    %q = arith.cmpi ne, %n, %c0 : i64
    return %q : i1
  }
  func.func @st_reclaim_pending(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %any = scf.for %i = %c0 to %n step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %q = func.call @sweeps_queued(%sh) : (!llvm.ptr) -> i1
      %a2 = arith.ori %a, %q : i1
      scf.yield %a2 : i1
    }
    return %any : i1
  }
  // Runs every queued sweep and commits the shards it changed; statistic
  // @store::@versions_swept counts the dropped versions.
  // Sweeps and commits every shard with queued sweeps: one task per such
  // shard (a fork/join group; the first runs in the caller), since each
  // shard's sweep and commit are independent; shards with nothing queued
  // get no task.  Result: the most negative status (a sweep count or
  // commit error).  O(work / shards) time with idle CPUs; the commits'
  // device writes overlap.
  func.func @store_reclaim(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %jsz = layout.size @shard_job
    %max = layout.constant @STORE_MAX_SHARDS
    %jb = arith.muli %max, %jsz : i64
    %jobs = llvm.alloca %jb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Jobs for the shards with queued sweeps, packed.
    %k = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %q = func.call @sweeps_queued(%sh) : (!llvm.ptr) -> i1
      %m2 = scf.if %q -> (i64) {
        %jo = arith.muli %m, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %sh, %j, @shard_job::@sh : !llvm.ptr, !llvm.ptr
        layout.store %c0, %j, @shard_job::@rc : i64, !llvm.ptr
        %m1 = arith.addi %m, %c1 : i64
        scf.yield %m1 : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m2 : i64
    }
    %some = arith.cmpi ne, %k, %c0 : i64
    scf.if %some {
      %g = work.group_new
      scf.for %i = %c1 to %k step %c1 : i64 {
        %jo = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        work.group_spawn %g, @reclaim_one(%j) batch
      }
      %r0 = func.call @reclaim_one(%jobs) : (!llvm.ptr) -> i64
      work.group_wait %g
    }
    %r = scf.for %i = %c0 to %k step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %jo = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = layout.load %j, @shard_job::@rc : !llvm.ptr -> i64
      %e3 = arith.minsi %err, %e : i64
      scf.yield %e3 : i64
    }
    return %r : i64
  }

  func.func private @reclaim_one(%j: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %sh = layout.load %j, @shard_job::@sh : !llvm.ptr -> !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %i = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %d = func.call @sweep_shard(%sh) : (!llvm.ptr) -> i64
    %any = arith.cmpi sgt, %d, %c0 : i64
    %e2 = scf.if %any -> (i64) {
      %sa = layout.addr %s, @store::@versions_swept : !llvm.ptr
      %so = llvm.atomicrmw add %sa, %d seq_cst : !llvm.ptr, i64
      %c = llvm.call @st_commit(%s, %i) : (!llvm.ptr, i64) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %d : i64
    }
    layout.store %e2, %j, @shard_job::@rc : i64, !llvm.ptr
    return %e2 : i64
  }

}
