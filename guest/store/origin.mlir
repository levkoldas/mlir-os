// Imported and remote objects (spec §12.2: "a volume identifier
// distinguishes imported or remote objects").  A local object is named by
// its 64-bit id alone (shard << 56 | sequence) and belongs to this volume,
// whose identifier is the superblock uuid (@store::@uuid).  An object
// imported from elsewhere (another store volume, a virtio-fs or 9P host
// export) additionally carries its origin: the identifier of the volume it
// came from and its identity there (rid).  Origins are what makes a second
// import of the same remote object find the first one instead of creating
// a copy, and what lets an application tell local from imported data.
//
// Representation, in the shard that holds the object, both written under
// the shard lock and committed with it:
//   forward  secondary-index entry (@ORIGIN_IDX, oid, vol) -> rid in the
//            shard's index tree (store/collection.mlir); the 8-byte value
//            of index entries, 0 elsewhere, carries rid
//   reverse  name-tree entry key @ORIGIN_KEY_TAG || vol (8 bytes, big
//            endian) || rid (8 bytes, big endian) -> oid (store/bptree.mlir
//            byte keys); directory keys of store/view.mlir begin with a
//            directory id whose first byte is a shard number < 8, so the
//            tag byte 'O' never collides with them
// The shard of an import is a function of (vol, rid) (mix64 of both, mod
// the shard count), so the reverse lookup is one exact descent in one
// shard, O(log n), without any cross-shard search or transaction.  An
// origin is immutable for the object's lifetime; obj_delete_locked removes
// both entries in the deleting lock hold (st_origin_drop_locked).  Index
// and name entries are not versioned, so shard snapshots do not cover
// origins (as for the other secondary indexes).
//
// API (st = mounted store; vol != 0 and != the volume's own uuid):
//   obj_import(st, vol, rid, class) -> oid | err   the object of origin
//       (vol, rid) truncated to 0 bytes (its asset class, fixed at its
//       creation, stays), or a new empty object of asset class `class`
//       (store/asset.mlir) with that origin; the
//       caller writes the content and commits its shard (store_commit(st,
//       oid >> 56)).  -EINVAL for vol 0 or the local volume.
//   obj_origin(st, oid, out) -> 1 imported (out[0] = vol, out[1] = rid) |
//       0 local | -EINVAL (no such shard) | err
//   obj_by_origin(st, vol, rid) -> oid | -ENOENT | err
// Store-internal:
//   st_origin_drop_locked(sh, oid) -> 0 | err   (shard lock held)
// Crash behaviour: the empty object and its two entries become durable in
// the same shard commit (one lock hold installs the entries, the object
// head precedes them in the same shard); a crash before that commit loses
// all three together.
// Complexity: every call O(log n) tree steps in one shard, plus the
// truncation of a re-imported object (store/object.mlir obj_truncate).
module {
  llvm.func @mix64(i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_truncate(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_vget(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vput(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vdel(!llvm.ptr, !llvm.ptr, i64) -> i64

  func.func private @tree(%sh: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %t = layout.addr %sh, @shard::@trees[%i] : !llvm.ptr
    return %t : !llvm.ptr
  }
  // The reverse key 'O' || vol || rid (17 bytes) into buf.
  func.func private @rkey(%buf: !llvm.ptr, %vol: i64, %rid: i64) {
    %tag = layout.constant @ORIGIN_KEY_TAG
    %t8 = arith.trunci %tag : i64 to i8
    llvm.store %t8, %buf : i8, !llvm.ptr
    %bv = llvm.intr.bswap(%vol) : (i64) -> i64
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bv, %p1 {alignment = 1 : i64} : i64, !llvm.ptr
    %br = llvm.intr.bswap(%rid) : (i64) -> i64
    %p9 = llvm.getelementptr %buf[9] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %br, %p9 {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }
  // The shard an import of (vol, rid) lives on.
  func.func private @oshard(%s: !llvm.ptr, %vol: i64, %rid: i64) -> i64 {
    %h0 = llvm.call @mix64(%rid) : (i64) -> i64
    %x = arith.xori %h0, %vol : i64
    %h = llvm.call @mix64(%x) : (i64) -> i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %r = arith.remui %h, %n : i64
    return %r : i64
  }
  // Object of origin (vol, rid) in shard sh (lock held): oid | -ENOENT |
  // err.
  func.func private @rget(%sh: !llvm.ptr, %vol: i64, %rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %enoent = arith.constant -2 : i64
    %kb = llvm.alloca %c17 x i8 : (i64) -> !llvm.ptr
    func.call @rkey(%kb, %vol, %rid) : (!llvm.ptr, i64, i64) -> ()
    %ob = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %ob : i64, !llvm.ptr
    %ti = layout.constant @TREE_NAME
    %t = func.call @tree(%sh, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = llvm.call @bpt_vget(%t, %kb, %c17, %ob) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %oid = llvm.load %ob : !llvm.ptr -> i64
    %found = arith.cmpi eq, %g, %c1 : i64
    %none = arith.cmpi eq, %g, %c0 : i64
    %miss = arith.select %none, %enoent, %g : i64
    %r = arith.select %found, %oid, %miss : i64
    return %r : i64
  }
  // Forward entry of oid (lock held): 1 with out[0] = vol, out[1] = rid |
  // 0 | err.
  func.func private @fget(%sh: !llvm.ptr, %oid: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ti = layout.constant @TREE_SIDX
    %t = func.call @tree(%sh, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
    %ix = layout.constant @ORIGIN_IDX
    %kb = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = llvm.call @bpt_first_ge(%t, %ix, %oid, %c0, %kb, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %got = arith.cmpi eq, %g, %c1 : i64
    %k0 = llvm.load %kb : !llvm.ptr -> i64
    %k1p = llvm.getelementptr %kb[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k1 = llvm.load %k1p : !llvm.ptr -> i64
    %k2p = llvm.getelementptr %kb[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %k2 = llvm.load %k2p : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %k0, %ix : i64
    %e1 = arith.cmpi eq, %k1, %oid : i64
    %e01 = arith.andi %e0, %e1 : i1
    %hit = arith.andi %got, %e01 : i1
    scf.if %hit {
      llvm.store %k2, %out : i64, !llvm.ptr
      %rid = llvm.load %vb : !llvm.ptr -> i64
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %rid, %o1 : i64, !llvm.ptr
    }
    %neg = arith.cmpi slt, %g, %c0 : i64
    %r0 = arith.select %neg, %g, %c0 : i64
    %r = arith.select %hit, %c1, %r0 : i64
    return %r : i64
  }

  func.func @st_origin_drop_locked(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %o = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %f = func.call @fget(%sh, %oid, %o) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %has = arith.cmpi eq, %f, %c1 : i64
    %r = scf.if %has -> (i64) {
      %vol = llvm.load %o : !llvm.ptr -> i64
      %o1 = llvm.getelementptr %o[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %rid = llvm.load %o1 : !llvm.ptr -> i64
      %ix = layout.constant @ORIGIN_IDX
      %si = layout.constant @TREE_SIDX
      %ts = func.call @tree(%sh, %si) : (!llvm.ptr, i64) -> !llvm.ptr
      %d1 = llvm.call @bpt_del(%ts, %ix, %oid, %vol) : (!llvm.ptr, i64, i64, i64) -> i64
      %kb = llvm.alloca %c17 x i8 : (i64) -> !llvm.ptr
      func.call @rkey(%kb, %vol, %rid) : (!llvm.ptr, i64, i64) -> ()
      %ni = layout.constant @TREE_NAME
      %tn = func.call @tree(%sh, %ni) : (!llvm.ptr, i64) -> !llvm.ptr
      %d2 = llvm.call @bpt_vdel(%tn, %kb, %c17) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
      %e = arith.minsi %d1, %d2 : i64
      %bad = arith.cmpi slt, %e, %c0 : i64
      %x = arith.select %bad, %e, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %f : i64
    }
    return %r : i64
  }

  func.func @obj_origin(%s: !llvm.ptr, %oid: i64, %out: !llvm.ptr) -> i64 {
    %c56 = arith.constant 56 : i64
    %einval = arith.constant -22 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (i64) {
      %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %f = func.call @fget(%sh, %oid, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield %f : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @obj_by_origin(%s: !llvm.ptr, %vol: i64, %rid: i64) -> i64 {
    %i = func.call @oshard(%s, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %o = func.call @rget(%sh, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %o : i64
  }

  // Installs both entries of a new import (lock held): 0 | err, and then
  // nothing was installed.
  func.func private @link(%sh: !llvm.ptr, %oid: i64, %vol: i64, %rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %ix = layout.constant @ORIGIN_IDX
    %si = layout.constant @TREE_SIDX
    %ts = func.call @tree(%sh, %si) : (!llvm.ptr, i64) -> !llvm.ptr
    %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %rid, %vb : i64, !llvm.ptr
    %p1 = llvm.call @bpt_put(%ts, %ix, %oid, %vol, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok1 = arith.cmpi sge, %p1, %c0 : i64
    %r = scf.if %ok1 -> (i64) {
      %kb = llvm.alloca %c17 x i8 : (i64) -> !llvm.ptr
      func.call @rkey(%kb, %vol, %rid) : (!llvm.ptr, i64, i64) -> ()
      %ni = layout.constant @TREE_NAME
      %tn = func.call @tree(%sh, %ni) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %oid, %vb : i64, !llvm.ptr
      %p2 = llvm.call @bpt_vput(%tn, %kb, %c17, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok2 = arith.cmpi sge, %p2, %c0 : i64
      scf.if %ok2 {
      } else {
        %u = llvm.call @bpt_del(%ts, %ix, %oid, %vol) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      %x = arith.select %ok2, %c0, %p2 : i64
      scf.yield %x : i64
    } else {
      scf.yield %p1 : i64
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return %r : i64
  }

  func.func @obj_import(%s: !llvm.ptr, %vol: i64, %rid: i64, %class: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c56 = arith.constant 56 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %own = layout.load %s, @store::@uuid : !llvm.ptr -> i64
    %zero = arith.cmpi eq, %vol, %c0 : i64
    %local = arith.cmpi eq, %vol, %own : i64
    %badv = arith.ori %zero, %local : i1
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %e0 = arith.select %isf, %failed, %c0 : i64
    %e = arith.select %badv, %einval, %e0 : i64
    %go = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %go -> (i64) {
      %i = func.call @oshard(%s, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
      %old = func.call @obj_by_origin(%s, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
      %have = arith.cmpi sge, %old, %c0 : i64
      %absent = arith.cmpi eq, %old, %enoent : i64
      %r2 = scf.if %have -> (i64) {
        %t = llvm.call @obj_truncate(%s, %old, %c0) : (!llvm.ptr, i64, i64) -> i64
        %tok = arith.cmpi eq, %t, %c0 : i64
        %x = arith.select %tok, %old, %t : i64
        scf.yield %x : i64
      } else {
        %r3 = scf.if %absent -> (i64) {
          %z = llvm.mlir.zero : !llvm.ptr
          %nid = llvm.call @obj_create_kind(%s, %i, %class, %z, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %made = arith.cmpi sge, %nid, %c0 : i64
          %r4 = scf.if %made -> (i64) {
            %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
            llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
            // A concurrent import of the same origin may have won.
            %race = func.call @rget(%sh, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
            %lost = arith.cmpi sge, %race, %c0 : i64
            %free = arith.cmpi eq, %race, %enoent : i64
            %l = scf.if %free -> (i64) {
              %k = func.call @link(%sh, %nid, %vol, %rid) : (!llvm.ptr, i64, i64, i64) -> i64
              scf.yield %k : i64
            } else {
              scf.yield %race : i64
            }
            llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
            %linked = arith.cmpi eq, %l, %c0 : i64
            %r5 = scf.if %linked -> (i64) {
              scf.yield %nid : i64
            } else {
              %d = llvm.call @obj_delete(%s, %nid) : (!llvm.ptr, i64) -> i64
              %r6 = scf.if %lost -> (i64) {
                %t = llvm.call @obj_truncate(%s, %race, %c0) : (!llvm.ptr, i64, i64) -> i64
                %tok = arith.cmpi eq, %t, %c0 : i64
                %x = arith.select %tok, %race, %t : i64
                scf.yield %x : i64
              } else {
                scf.yield %l : i64
              }
              %dbad = arith.cmpi slt, %d, %c0 : i64
              %r7 = arith.select %dbad, %d, %r6 : i64
              scf.yield %r7 : i64
            }
            scf.yield %r5 : i64
          } else {
            scf.yield %nid : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %old : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }
}
