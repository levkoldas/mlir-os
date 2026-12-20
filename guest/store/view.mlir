// Views over the object store (spec §12.1): a hierarchical folder view,
// and views by type and by modification time.  Names are associations, not
// identities: a view never changes an object's id or bytes.
//
// Folders.  Every directory entry is one record of a name tree
// (@TREE_NAME, store/bptree.mlir byte keys): key = directory id (8 bytes
// big-endian) || name, value = the named object's id.  The entries of
// directory d live in the name tree of d's shard (d >> 56): the namespace
// is sharded by directory, so lookups and updates in directories of
// different shards take different shard locks and commit in different
// commit streams, in parallel.  The root is directory 0 (shard 0, sequence
// 0: never an object); every other directory is an empty object whose
// attribute "type" is "dir", created on the shard a per-volume rotor picks
// round robin (@resid::@rotor), so directories, and the entries in them,
// spread evenly over the shards (the idea of ext3's Orlov allocator,
// which spreads directories over block groups, without its heuristics).
// A directory id whose shard does not exist names no directory (-ENOENT).
// A directory's entries are one contiguous key range in name order (byte
// order), and the B+tree's per-node prefix truncation stores the shared
// directory id, and the shared beginnings of names, once per node.  In the
// tree a lookup is one exact-key descent: no hashing, no probing, no
// per-object name attribute; an object may be linked under any number of
// names.
//
// Updates.  link and unlink change one shard: its lock, its commit.  A
// rename within one shard inserts the new name, then deletes the old one,
// under the lock and in one commit, so descendants keep their keys (spec
// §12.1's path rename); when the delete fails (no memory, a node that
// cannot be read) the new name is deleted again and the error returned;
// should that fail too, both names stay (never neither).  A rename between
// directories of two shards, and mkdir (the new directory object on its
// shard, its name in the parent's), are one transaction (store/txn.mlir
// txn_name_put / txn_name_del; two-phase commit when two shards take
// part): after a crash both shards have the change or neither has.  The
// transaction validates the names under the participants' locks (the new
// name absent, the old one still naming the object the rename read; when
// a concurrent update changed it, the rename starts over) and inserts
// before it deletes, so a failing delete leaves both names.  mkdir then
// sets the directory's "type" attribute (store/attr.mlir, a transaction of
// its own); when that fails, the name and the directory object are removed
// again (one more transaction) and the error returned.  Name entries are
// not versioned: shard snapshots do not cover them.  Listing is a range
// scan of the directory's keys that copies up to @VIEW_BATCH entries per
// pass under the lock and calls the callback outside it.
//
// Resident names: the directories that were looked up or listed are
// mirrored in RAM, completely, in their shard's mirror (store/names.mlir:
// a sorted small vector, promoted to an Adaptive Radix Tree past @NDIR_VEC
// entries), so lookups, negative lookups and (prefix) listings of them do
// not read the tree.  A mount preloads every shard's mirror in parallel;
// otherwise the first lookup or listing of a directory loads it with one
// range scan.
// Every update below changes the tree first and then, under the same lock
// hold, the mirror (a rename whose delete failed drops both directories
// from it instead).  A directory that cannot be mirrored (another task is
// loading it, larger than the volume's cap, no memory) is read from the
// tree as before.
//
// Type view: objects with attribute "type" equal to a value, through the
// attribute string index (attr_find).
//
// Time view: the secondary index @VIEW_MTIME_IDX of every shard maps (head
// mtime, object id) for every live object; store/object.mlir records each
// head change (write, truncate, clone, range clone, delete) in the shard's
// lag queue and store/lagidx.mlir folds the queue into the index, which
// view_by_time drains first: the index lags writes, its readers never see
// the lag.
// view_by_time merges the shards' index ranges into one mtime order.
//
// API (st = mounted store; names 1..@VIEW_NAME_MAX (247) bytes without
// '/'; a directory of a shard that does not exist: -ENOENT):
//   view_lookup(st, dir, name, nlen) -> oid | -ENOENT | err
//   view_link(st, dir, name, nlen, oid) -> 0 | -EEXIST | -EINVAL | err
//   view_mkdir(st, dir, name, nlen) -> new directory id | err
//   view_unlink(st, dir, name, nlen) -> the unlinked oid | -ENOENT | err
//   view_rename(st, odir, oname, onlen, ndir, nname, nnlen) -> 0 | -ENOENT
//       | -EEXIST | err
//   view_resolve(st, path, plen) -> id ("" and "/" are the root 0) | err
//   view_list(st, dir, cb, cx) -> entries | err: cb(cx, oid, name, nlen) in
//       name order
//   view_list_prefix(st, dir, prefix, plen, cb, cx) -> entries | -EINVAL
//       (plen over @VIEW_NAME_MAX) | err: as view_list, the names that
//       start with prefix[0, plen)
//   view_by_type(st, type, tlen, cb, cx) -> objects | err: cb(cx, oid, val)
//   view_by_time(st, lo, hi, oids, times, max) -> n | err: objects with
//       lo <= mtime <= hi, oldest first (at most max; equal times in
//       shard, then oid order)
// Store-internal (store/txn.mlir; the lock of dir's shard held):
//   st_name_check_locked(st, dir, name, n, want) -> 0 | -EEXIST (want < 0:
//       the name must be absent) | -ENOENT | -ESTALE (want >= 0: it must
//       name want) | err
//   st_name_apply_locked(st, dir, name, n, oid, put) -> 0 | err: inserts
//       (put) or deletes the entry, in the tree, then in the mirror
// Complexity (n names in the shard's tree, k bytes per name): lookup of a
// resident directory O(log 16) comparisons or O(k) ART steps, else (first
// use) a directory load O(log n + d) for its d entries; link, unlink and
// rename O(log n) node visits with O(log f) key comparisons each, plus the
// mirror update and the commit (a two-phase commit for mkdir and a rename
// across shards); resolve O(depth) lookups; list and
// list_prefix O(k + m) per batch of m <= @VIEW_BATCH from the mirror,
// O(log n + m) from the tree; by_time O(S (log n + max)) for S shards (the
// scans in parallel) plus the S-way merge of their sorted results, O(S max).
module {
  llvm.func @st_lag_drain(!llvm.ptr)
  llvm.mlir.global internal constant @k_type("type")
  llvm.mlir.global internal constant @v_dir("dir")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_paged(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @bpt_vget(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vput(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vdel(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @bpt_vscan(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sidx_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @attr_set(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @attr_find(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_names_get(!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
  llvm.func @st_names_put(!llvm.ptr, i64, !llvm.ptr, i64, i64)
  llvm.func @st_names_del(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @st_names_drop(!llvm.ptr, i64)
  llvm.func @st_names_load(!llvm.ptr, i64) -> i64
  llvm.func @st_names_batch(!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_delete(!llvm.ptr, i64) -> i64
  llvm.func @txn_name_put(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @txn_name_del(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @txn_abort(!llvm.ptr)

  func.func private @dir_shard(%dir: i64) -> i64 {
    %c56 = arith.constant 56 : i64
    %r = arith.shrui %dir, %c56 : i64
    return %r : i64
  }
  // 0 when dir's shard exists, else -ENOENT.
  func.func private @dir_ok(%s: !llvm.ptr, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %i = func.call @dir_shard(%dir) : (i64) -> i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %i, %ns : i64
    %r = arith.select %ok, %c0, %enoent : i64
    return %r : i64
  }
  // The shard holding dir's entries (dir_ok).
  func.func private @nshard(%s: !llvm.ptr, %dir: i64) -> !llvm.ptr {
    %i = func.call @dir_shard(%dir) : (i64) -> i64
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    return %sh : !llvm.ptr
  }
  func.func private @ntree(%sh: !llvm.ptr) -> !llvm.ptr {
    %ti = layout.constant @TREE_NAME
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    return %t : !llvm.ptr
  }
  // The name-tree key dir (big-endian) || name into buf; its length.
  func.func private @nkey(%buf: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %be = llvm.intr.bswap(%dir) : (i64) -> i64
    llvm.store %be, %buf {alignment = 1 : i64} : i64, !llvm.ptr
    %p = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%p, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %l = arith.addi %n, %c8 : i64
    return %l : i64
  }
  // 0 for a valid name, else -EINVAL.
  func.func private @name_ok(%name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %slash = arith.constant 47 : i8
    %max = layout.constant @VIEW_NAME_MAX
    %lo = arith.cmpi uge, %n, %c1 : i64
    %hi = arith.cmpi ule, %n, %max : i64
    %len = arith.andi %lo, %hi : i1
    %r = scf.if %len -> (i64) {
      %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %name[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %p : !llvm.ptr -> i8
        %s = arith.cmpi eq, %ch, %slash : i8
        %x = arith.extui %s : i1 to i64
        %b2 = arith.ori %b, %x : i64
        scf.yield %b2 : i64
      }
      %clean = arith.cmpi eq, %bad, %c0 : i64
      %y = arith.select %clean, %c0, %einval : i64
      scf.yield %y : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // The object named by key (kb, kl) in the name tree t (lock held): oid |
  // -ENOENT | err.
  func.func private @nget(%t: !llvm.ptr, %kb: !llvm.ptr, %kl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %ob = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %ob : i64, !llvm.ptr
    %g = llvm.call @bpt_vget(%t, %kb, %kl, %ob) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %oid = llvm.load %ob : !llvm.ptr -> i64
    %found = arith.cmpi eq, %g, %c1 : i64
    %none = arith.cmpi eq, %g, %c0 : i64
    %miss = arith.select %none, %enoent, %g : i64
    %r = arith.select %found, %oid, %miss : i64
    return %r : i64
  }
  // ---- read-only sections through st_paged (store/store_log.mlir) -------
  // Run under the shard lock with device node reads deferred: the node is
  // read with the lock dropped and the section run again.  Contexts are
  // word arrays on the caller's stack.
  func.func private @cx_ptr(%cx: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %a = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p = llvm.load %a : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @cx_word(%cx: !llvm.ptr, %k: i64) -> i64 {
    %a = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @cx_setp(%cx: !llvm.ptr, %k: i64, %p: !llvm.ptr) {
    %a = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %p, %a : !llvm.ptr, !llvm.ptr
    return
  }
  func.func private @cx_set(%cx: !llvm.ptr, %k: i64, %v: i64) {
    %a = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }
  // {s, dir, name, n, loaded, tree, key, key length}: the mirror's answer
  // when the directory loaded, else (or when it is not mirrored after
  // all) the name tree's.
  func.func private @pg_lookup(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %eagain = arith.constant -11 : i64
    %no = arith.constant false
    %s = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %dir = func.call @cx_word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %name = func.call @cx_ptr(%cx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = func.call @cx_word(%cx, %c3) : (!llvm.ptr, i64) -> i64
    %lw = func.call @cx_word(%cx, %c4) : (!llvm.ptr, i64) -> i64
    %t = func.call @cx_ptr(%cx, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %kb = func.call @cx_ptr(%cx, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %kl = func.call @cx_word(%cx, %c7) : (!llvm.ptr, i64) -> i64
    %lok = arith.cmpi ne, %lw, %c0 : i64
    %o2 = scf.if %lok -> (i64) {
      %x = llvm.call @st_names_get(%s, %dir, %name, %n, %no) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %eagain : i64
    }
    %tree = arith.cmpi eq, %o2, %eagain : i64
    %o3 = scf.if %tree -> (i64) {
      %x = func.call @nget(%t, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %o2 : i64
    }
    return %o3 : i64
  }
  // {s, dir, cursor, cursor length, step over (0/1), prefix length,
  // entries, batch, lo key, tree, hi key, hi length, cb_batch, list cx}:
  // one batch of list_batches from the mirror, else from the name tree:
  // entries | -errno.
  func.func private @pg_batch(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %dir = func.call @cx_word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %cur = func.call @cx_ptr(%cx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = func.call @cx_word(%cx, %c3) : (!llvm.ptr, i64) -> i64
    %skw = func.call @cx_word(%cx, %c4) : (!llvm.ptr, i64) -> i64
    %plen = func.call @cx_word(%cx, %c5) : (!llvm.ptr, i64) -> i64
    %ents = func.call @cx_ptr(%cx, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %batch = func.call @cx_word(%cx, %c7) : (!llvm.ptr, i64) -> i64
    %lo = func.call @cx_ptr(%cx, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @cx_ptr(%cx, %c9) : (!llvm.ptr, i64) -> !llvm.ptr
    %hi = func.call @cx_ptr(%cx, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
    %hil = func.call @cx_word(%cx, %c11) : (!llvm.ptr, i64) -> i64
    %fp = func.call @cx_ptr(%cx, %c12) : (!llvm.ptr, i64) -> !llvm.ptr
    %lcx = func.call @cx_ptr(%cx, %c13) : (!llvm.ptr, i64) -> !llvm.ptr
    %sk = arith.cmpi ne, %skw, %c0 : i64
    %nm = llvm.call @st_names_batch(%s, %dir, %cur, %cl, %sk, %plen, %ents, %batch) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, i64, !llvm.ptr, i64) -> i64
    %fromtree = arith.cmpi eq, %nm, %eagain : i64
    %n = scf.if %fromtree -> (i64) {
      %kl = func.call @nkey(%lo, %dir, %cur, %cl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      layout.store %c0, %lcx, @view_list_cx::@n : i64, !llvm.ptr
      %skp = arith.select %sk, %lo, %null : !llvm.ptr
      layout.store %skp, %lcx, @view_list_cx::@skip : !llvm.ptr, !llvm.ptr
      layout.store %kl, %lcx, @view_list_cx::@slen : i64, !llvm.ptr
      %x = llvm.call @bpt_vscan(%t, %lo, %kl, %hi, %hil, %fp, %lcx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %got = layout.load %lcx, @view_list_cx::@n : !llvm.ptr -> i64
      %bad = arith.cmpi slt, %x, %c0 : i64
      %y = arith.select %bad, %x, %got : i64
      scf.yield %y : i64
    } else {
      scf.yield %nm : i64
    }
    return %n : i64
  }
  func.func @view_lookup(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %v0 = func.call @name_ok(%name, %n) : (!llvm.ptr, i64) -> i64
    %d = func.call @dir_ok(%s, %dir) : (!llvm.ptr, i64) -> i64
    %v = arith.minsi %v0, %d : i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %kl = func.call @nkey(%kb, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %sh = func.call @nshard(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = func.call @ntree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %eagain = arith.constant -11 : i64
      %yes = arith.constant true
      %no = arith.constant false
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %o1 = llvm.call @st_names_get(%s, %dir, %name, %n, %yes) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %miss = arith.cmpi eq, %o1, %eagain : i64
      %o = scf.if %miss -> (i64) {
        // Mirror the directory (one range scan), then answer from it; the
        // tree answers when it could not be mirrored.
        %l = llvm.call @st_names_load(%s, %dir) : (!llvm.ptr, i64) -> i64
        %lok = arith.cmpi eq, %l, %c0 : i64
        %c8l = arith.constant 8 : i64
        %lcx = llvm.alloca %c8l x i64 : (i64) -> !llvm.ptr
        %lw = arith.extui %lok : i1 to i64
        %k0 = arith.constant 0 : i64
        %k1 = arith.constant 1 : i64
        %k2 = arith.constant 2 : i64
        %k3 = arith.constant 3 : i64
        %k4 = arith.constant 4 : i64
        %k5 = arith.constant 5 : i64
        %k6 = arith.constant 6 : i64
        %k7 = arith.constant 7 : i64
        func.call @cx_setp(%lcx, %k0, %s) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @cx_set(%lcx, %k1, %dir) : (!llvm.ptr, i64, i64) -> ()
        func.call @cx_setp(%lcx, %k2, %name) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @cx_set(%lcx, %k3, %n) : (!llvm.ptr, i64, i64) -> ()
        func.call @cx_set(%lcx, %k4, %lw) : (!llvm.ptr, i64, i64) -> ()
        func.call @cx_setp(%lcx, %k5, %t) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @cx_setp(%lcx, %k6, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @cx_set(%lcx, %k7, %kl) : (!llvm.ptr, i64, i64) -> ()
        %lfp = work.fn_addr @pg_lookup
        %o3 = llvm.call @st_paged(%sh, %lfp, %lcx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %o3 : i64
      } else {
        scf.yield %o1 : i64
      }
      scf.yield %o : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Commits dir's shard after a successful update (res >= 0): res, or the
  // commit's error.
  func.func private @ncommit(%s: !llvm.ptr, %dir: i64, %res: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi sge, %res, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %i = func.call @dir_shard(%dir) : (i64) -> i64
      %c = llvm.call @store_commit(%s, %i) : (!llvm.ptr, i64) -> i64
      %cbad = arith.cmpi slt, %c, %c0 : i64
      %x = arith.select %cbad, %c, %res : i64
      scf.yield %x : i64
    } else {
      scf.yield %res : i64
    }
    return %r : i64
  }
  // 0 when names (a, an) and (b, bn) are valid, directories da and db
  // exist and the store has not failed, else the error.
  func.func private @upd_ok(%s: !llvm.ptr, %da: i64, %a: !llvm.ptr, %an: i64, %db: i64, %b: !llvm.ptr, %bn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v1 = func.call @name_ok(%a, %an) : (!llvm.ptr, i64) -> i64
    %v2 = func.call @name_ok(%b, %bn) : (!llvm.ptr, i64) -> i64
    %d1 = func.call @dir_ok(%s, %da) : (!llvm.ptr, i64) -> i64
    %d2 = func.call @dir_ok(%s, %db) : (!llvm.ptr, i64) -> i64
    %v3 = arith.minsi %v1, %v2 : i64
    %d3 = arith.minsi %d1, %d2 : i64
    %v = arith.minsi %v3, %d3 : i64
    %f = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %vok = arith.cmpi eq, %v, %c0 : i64
    %r = arith.select %vok, %f, %v : i64
    return %r : i64
  }
  // The object (name, n) names in dir, from the mirror when resident, else
  // from the tree (key kb, kl): oid | -ENOENT | err.  Lock held.
  func.func private @nfind(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %kb: !llvm.ptr, %kl: i64) -> i64 {
    %eagain = arith.constant -11 : i64
    %no = arith.constant false
    %o1 = llvm.call @st_names_get(%s, %dir, %name, %n, %no) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    %tree = arith.cmpi eq, %o1, %eagain : i64
    %r = scf.if %tree -> (i64) {
      %sh = func.call @nshard(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = func.call @ntree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %x = func.call @nget(%t, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %o1 : i64
    }
    return %r : i64
  }
  func.func @st_name_check_locked(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %enoent = arith.constant -2 : i64
    %eexist = arith.constant -17 : i64
    %estale = arith.constant -116 : i64
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %kl = func.call @nkey(%kb, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %o = func.call @nfind(%s, %dir, %name, %n, %kb, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %o, %c0 : i64
    %absent = arith.cmpi eq, %o, %enoent : i64
    %wantabsent = arith.cmpi slt, %want, %c0 : i64
    // want < 0: absent 0, present -EEXIST; else want 0, another -ESTALE.
    %a0 = arith.select %found, %eexist, %o : i64
    %a = arith.select %absent, %c0, %a0 : i64
    %same = arith.cmpi eq, %o, %want : i64
    %b0 = arith.select %found, %estale, %o : i64
    %b = arith.select %same, %c0, %b0 : i64
    %r = arith.select %wantabsent, %a, %b : i64
    return %r : i64
  }
  func.func @st_name_apply_locked(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %oid: i64, %put: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kl = func.call @nkey(%kb, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sh = func.call @nshard(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @ntree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %x = scf.if %put -> (i64) {
      llvm.store %oid, %vb : i64, !llvm.ptr
      %p = llvm.call @bpt_vput(%t, %kb, %kl, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      %d = llvm.call @bpt_vdel(%t, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %d : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %x : i64
    } else {
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
      scf.if %put {
        llvm.call @st_names_put(%s, %dir, %name, %n, %oid) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
      } else {
        llvm.call @st_names_del(%s, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func @view_link(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %v = func.call @upd_ok(%s, %dir, %name, %n, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %sh = func.call @nshard(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %ck = func.call @st_name_check_locked(%s, %dir, %name, %n, %cm1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %free = arith.cmpi eq, %ck, %c0 : i64
      %x = scf.if %free -> (i64) {
        %t = arith.constant true
        %p = func.call @st_name_apply_locked(%s, %dir, %name, %n, %oid, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64
        scf.yield %p : i64
      } else {
        scf.yield %ck : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %c = func.call @ncommit(%s, %dir, %x) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }
  // The "type" attribute value of a string (ptr, len) into v.
  func.func private @strval(%v: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %ks = layout.constant @ATTR_STR
    %c0 = arith.constant 0 : i64
    layout.store %c0, %v, @attr_val::@key : i64, !llvm.ptr
    layout.store %ks, %v, @attr_val::@kind : i64, !llvm.ptr
    layout.store %c0, %v, @attr_val::@num : i64, !llvm.ptr
    layout.store %c0, %v, @attr_val::@scale : i64, !llvm.ptr
    layout.store %n, %v, @attr_val::@len : i64, !llvm.ptr
    layout.store %p, %v, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
    return
  }
  // The new directory object (on the rotor's shard) and its name (in dir's
  // shard) in one transaction, then its "type" attribute (see the header).
  func.func @view_mkdir(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %v = func.call @upd_ok(%s, %dir, %name, %n, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
      %res = layout.load %s, @store::@resid : !llvm.ptr -> !llvm.ptr
      %rp = layout.addr %res, @resid::@rotor : !llvm.ptr
      %k = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
      %home = arith.remui %k, %ns : i64
      %t = llvm.call @txn_begin(%s) : (!llvm.ptr) -> !llvm.ptr
      %not = llvm.icmp "eq" %t, %z : !llvm.ptr
      %x = scf.if %not -> (i64) {
        scf.yield %enomem : i64
      } else {
        %dummy = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %id = llvm.call @txn_create(%t, %home, %dummy, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %idok = arith.cmpi sge, %id, %c0 : i64
        %e = scf.if %idok -> (i64) {
          %p = llvm.call @txn_name_put(%t, %dir, %name, %n, %id) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %p : i64
        } else {
          scf.yield %id : i64
        }
        %eok = arith.cmpi eq, %e, %c0 : i64
        %c = scf.if %eok -> (i64) {
          %y = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
          scf.yield %y : i64
        } else {
          llvm.call @txn_abort(%t) : (!llvm.ptr) -> ()
          scf.yield %e : i64
        }
        %cok = arith.cmpi eq, %c, %c0 : i64
        %y = scf.if %cok -> (i64) {
          %vsz = layout.size @attr_val
          %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %vd = llvm.mlir.addressof @v_dir : !llvm.ptr
          func.call @strval(%val, %vd, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %kt = llvm.mlir.addressof @k_type : !llvm.ptr
          %a = llvm.call @attr_set(%s, %id, %kt, %c4, %val) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %aok = arith.cmpi eq, %a, %c0 : i64
          scf.if %aok {
          } else {
            // Undo: the name and the object go in one transaction; should
            // that fail too, the directory stays without its attribute.
            %t2 = llvm.call @txn_begin(%s) : (!llvm.ptr) -> !llvm.ptr
            %has = llvm.icmp "ne" %t2, %z : !llvm.ptr
            scf.if %has {
              %d1 = llvm.call @txn_name_del(%t2, %dir, %name, %n, %id) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
              %d2 = llvm.call @txn_delete(%t2, %id) : (!llvm.ptr, i64) -> i64
              %d12 = arith.minsi %d1, %d2 : i64
              %dok = arith.cmpi eq, %d12, %c0 : i64
              scf.if %dok {
                %u = llvm.call @txn_commit(%t2) : (!llvm.ptr) -> i64
              } else {
                llvm.call @txn_abort(%t2) : (!llvm.ptr) -> ()
              }
            }
          }
          %w = arith.select %aok, %id, %a : i64
          scf.yield %w : i64
        } else {
          scf.yield %c : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }
  func.func @view_unlink(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %v = func.call @upd_ok(%s, %dir, %name, %n, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %kl = func.call @nkey(%kb, %dir, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %sh = func.call @nshard(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %o = func.call @nfind(%s, %dir, %name, %n, %kb, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %found = arith.cmpi sge, %o, %c0 : i64
      %x = scf.if %found -> (i64) {
        %f = arith.constant false
        %d = func.call @st_name_apply_locked(%s, %dir, %name, %n, %o, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64
        %dbad = arith.cmpi slt, %d, %c0 : i64
        %y = arith.select %dbad, %d, %o : i64
        scf.yield %y : i64
      } else {
        scf.yield %o : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %c = func.call @ncommit(%s, %dir, %x) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }
  func.func @view_rename(%s: !llvm.ptr, %od: i64, %on: !llvm.ptr, %onl: i64, %nd: i64, %nn: !llvm.ptr, %nnl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = func.call @upd_ok(%s, %od, %on, %onl, %nd, %nn, %nnl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %so = func.call @dir_shard(%od) : (i64) -> i64
      %sn = func.call @dir_shard(%nd) : (i64) -> i64
      %one = arith.cmpi eq, %so, %sn : i64
      %x = scf.if %one -> (i64) {
        %y = func.call @rename_local(%s, %od, %on, %onl, %nd, %nn, %nnl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = func.call @rename_txn(%s, %od, %on, %onl, %nd, %nn, %nnl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Both directories on one shard: inserts the new name, then deletes the
  // old one, under its lock (see the header).
  func.func private @rename_local(%s: !llvm.ptr, %od: i64, %on: !llvm.ptr, %onl: i64, %nd: i64, %nn: !llvm.ptr, %nnl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %enoent = arith.constant -2 : i64
    %eexist = arith.constant -17 : i64
    %ob = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %nb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %okl = func.call @nkey(%ob, %od, %on, %onl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nkl = func.call @nkey(%nb, %nd, %nn, %nnl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sh = func.call @nshard(%s, %od) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @ntree(%sh) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %o = func.call @nget(%t, %ob, %okl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %o, %c0 : i64
    %x = scf.if %found -> (i64) {
      %o2 = func.call @nget(%t, %nb, %nkl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %free = arith.cmpi eq, %o2, %enoent : i64
      %taken = arith.cmpi sge, %o2, %c0 : i64
      %y = scf.if %free -> (i64) {
        llvm.store %o, %vb : i64, !llvm.ptr
        %p = llvm.call @bpt_vput(%t, %nb, %nkl, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %pbad = arith.cmpi slt, %p, %c0 : i64
        %z = scf.if %pbad -> (i64) {
          scf.yield %p : i64
        } else {
          layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
          %d = llvm.call @bpt_vdel(%t, %ob, %okl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %dbad = arith.cmpi slt, %d, %c0 : i64
          scf.if %dbad {
            %u = llvm.call @bpt_vdel(%t, %nb, %nkl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            // Which names remain is not known here: both directories
            // are mirrored again from the tree on next use.
            llvm.call @st_names_drop(%s, %od) : (!llvm.ptr, i64) -> ()
            llvm.call @st_names_drop(%s, %nd) : (!llvm.ptr, i64) -> ()
          } else {
            llvm.call @st_names_put(%s, %nd, %nn, %nnl, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            llvm.call @st_names_del(%s, %od, %on, %onl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          }
          %w = arith.select %dbad, %d, %c0 : i64
          scf.yield %w : i64
        }
        scf.yield %z : i64
      } else {
        %e = arith.select %taken, %eexist, %o2 : i64
        scf.yield %e : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %o : i64
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %c = func.call @ncommit(%s, %od, %x) : (!llvm.ptr, i64, i64) -> i64
    return %c : i64
  }
  // Directories on two shards: reads the object, then inserts the new name
  // and deletes the old one in one transaction; starts over when the old
  // name no longer names that object at commit (-ESTALE).
  func.func private @rename_txn(%s: !llvm.ptr, %od: i64, %on: !llvm.ptr, %onl: i64, %nd: i64, %nn: !llvm.ptr, %nnl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %estale = arith.constant -116 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = scf.while (%u = %c0) : (i64) -> i64 {
      %o = func.call @view_lookup(%s, %od, %on, %onl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %found = arith.cmpi sge, %o, %c0 : i64
      %x = scf.if %found -> (i64) {
        %t = llvm.call @txn_begin(%s) : (!llvm.ptr) -> !llvm.ptr
        %not = llvm.icmp "eq" %t, %z : !llvm.ptr
        %y = scf.if %not -> (i64) {
          scf.yield %enomem : i64
        } else {
          %p = llvm.call @txn_name_put(%t, %nd, %nn, %nnl, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %d = llvm.call @txn_name_del(%t, %od, %on, %onl, %o) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %e = arith.minsi %p, %d : i64
          %eok = arith.cmpi eq, %e, %c0 : i64
          %w = scf.if %eok -> (i64) {
            %c = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
            scf.yield %c : i64
          } else {
            llvm.call @txn_abort(%t) : (!llvm.ptr) -> ()
            scf.yield %e : i64
          }
          scf.yield %w : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %o : i64
      }
      %again = arith.cmpi eq, %x, %estale : i64
      scf.condition(%again) %x : i64
    } do {
    ^bb0(%y: i64):
      scf.yield %y : i64
    }
    return %r : i64
  }
  func.func @view_resolve(%s: !llvm.ptr, %path: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %slash = arith.constant 47 : i8
    // (directory id or error, position)
    %res:2 = scf.while (%cur = %c0, %pos = %c0) : (i64, i64) -> (i64, i64) {
      %ok = arith.cmpi sge, %cur, %c0 : i64
      %more = arith.cmpi ult, %pos, %plen : i64
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %cur, %pos : i64, i64
    } do {
    ^bb0(%c: i64, %p: i64):
      // Skip slashes, then take a component.
      %start = scf.while (%i = %p) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %plen : i64
        %isl = scf.if %in -> (i1) {
          %q = llvm.getelementptr %path[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %q : !llvm.ptr -> i8
          %e = arith.cmpi eq, %ch, %slash : i8
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%isl) %i : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1 : i64
      }
      %end = scf.while (%i = %start) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %plen : i64
        %notsl = scf.if %in -> (i1) {
          %q = llvm.getelementptr %path[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %q : !llvm.ptr -> i8
          %e = arith.cmpi ne, %ch, %slash : i8
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%notsl) %i : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1 : i64
      }
      %n = arith.subi %end, %start : i64
      %some = arith.cmpi ne, %n, %c0 : i64
      %next = scf.if %some -> (i64) {
        %np = llvm.getelementptr %path[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %o = func.call @view_lookup(%s, %c, %np, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %o : i64
      } else {
        scf.yield %c : i64
      }
      scf.yield %next, %end : i64, i64
    }
    return %res#0 : i64
  }
  // bpt_vscan callback of view_list (@view_list_cx): copies the entry
  // (object id, name) into the batch, stepping over the skip key; stops
  // (1) when the batch is full.
  func.func private @cb_batch(%cx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %skip = layout.load %cx, @view_list_cx::@skip : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %skip, %null : !llvm.ptr
    %same = scf.if %hs -> (i1) {
      %sl = layout.load %cx, @view_list_cx::@slen : !llvm.ptr -> i64
      %eql = arith.cmpi eq, %kl, %sl : i64
      %e = scf.if %eql -> (i1) {
        %c = llvm.call @memcmp(%kp, %skip, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %c, %z32 : i32
        scf.yield %eq : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %e : i1
    } else {
      scf.yield %false : i1
    }
    %r = scf.if %same -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = layout.load %cx, @view_list_cx::@n : !llvm.ptr -> i64
      %max = layout.load %cx, @view_list_cx::@max : !llvm.ptr -> i64
      %full = arith.cmpi uge, %n, %max : i64
      %x = scf.if %full -> (i64) {
        scf.yield %c1 : i64
      } else {
        %ents = layout.load %cx, @view_list_cx::@ents : !llvm.ptr -> !llvm.ptr
        %esz = layout.size @view_ent
        %o = arith.muli %n, %esz : i64
        %e = llvm.getelementptr %ents[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %oid = llvm.load %vp : !llvm.ptr -> i64
        layout.store %oid, %e, @view_ent::@oid : i64, !llvm.ptr
        %nl = arith.subi %kl, %c8 : i64
        layout.store %nl, %e, @view_ent::@nlen : i64, !llvm.ptr
        %np = layout.addr %e, @view_ent::@name[%c0] : !llvm.ptr
        %src = llvm.getelementptr %kp[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%np, %src, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %cx, @view_list_cx::@n : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @view_list(%s: !llvm.ptr, %dir: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %empty = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %r = func.call @view_list_prefix(%s, %dir, %empty, %c0, %cb, %cx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // Mirrors the directory (store/names.mlir), then lists in batches: each
  // pass copies up to @VIEW_BATCH entries under the lock, from the mirror
  // or, when the directory is not resident, from the tree range [dir ||
  // cursor, dir || prefix || 0xFF...] (the names that start with the
  // prefix, the longest is @VIEW_NAME_MAX bytes); the callbacks run after
  // it, and the next pass starts at the batch's last name (stepped over).
  func.func @view_list_prefix(%s: !llvm.ptr, %dir: i64, %pfx: !llvm.ptr, %plen: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %eagain = arith.constant -11 : i64
    %einval = arith.constant -22 : i64
    %nmax = layout.constant @VIEW_NAME_MAX
    %plok = arith.cmpi ule, %plen, %nmax : i64
    %dok = func.call @dir_ok(%s, %dir) : (!llvm.ptr, i64) -> i64
    %dirok = arith.cmpi eq, %dok, %c0 : i64
    %go = arith.andi %plok, %dirok : i1
    %bad = arith.select %plok, %dok, %einval : i64
    %r = scf.if %go -> (i64) {
      %l = llvm.call @st_names_load(%s, %dir) : (!llvm.ptr, i64) -> i64
      // Not mirrored (busy, too large, no memory): the tree answers.
      %lbusy = arith.cmpi eq, %l, %eagain : i64
      %lmem = arith.cmpi eq, %l, %enomem : i64
      %lok0 = arith.cmpi sge, %l, %c0 : i64
      %lok1 = arith.ori %lok0, %lbusy : i1
      %lok = arith.ori %lok1, %lmem : i1
      %y = scf.if %lok -> (i64) {
        %x = func.call @list_batches(%s, %dir, %pfx, %plen, %cb, %cx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %l : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %bad : i64
    }
    return %r : i64
  }
  func.func private @list_batches(%s: !llvm.ptr, %dir: i64, %pfx: !llvm.ptr, %plen: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %eagain = arith.constant -11 : i64
    %ff = arith.constant -1 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %cur = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %lo = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %hi = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %lsz = layout.size @view_list_cx
    %lcx = llvm.alloca %lsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nmax = layout.constant @VIEW_NAME_MAX
    %batch = layout.constant @VIEW_BATCH
    %esz = layout.size @view_ent
    %bsz = arith.muli %batch, %esz : i64
    %ents = llvm.call @alloc(%bsz) : (i64) -> !llvm.ptr
    %noents = llvm.icmp "eq" %ents, %null : !llvm.ptr
    %r = scf.if %noents -> (i64) {
      scf.yield %enomem : i64
    } else {
      %m0 = llvm.call @memcpy(%cur, %pfx, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %hil0 = func.call @nkey(%hi, %dir, %pfx, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %hil = arith.addi %nmax, %c8 : i64
      scf.for %i = %hil0 to %hil step %c1 : i64 {
        %p = llvm.getelementptr %hi[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ff, %p : i8, !llvm.ptr
      }
      layout.store %ents, %lcx, @view_list_cx::@ents : !llvm.ptr, !llvm.ptr
      layout.store %batch, %lcx, @view_list_cx::@max : i64, !llvm.ptr
      %sh = func.call @nshard(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = func.call @ntree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %fp = work.fn_addr @cb_batch
      // The batch section's context; the cursor fields change per batch.
      %c14 = arith.constant 14 : i64
      %bx = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
      %b0 = arith.constant 0 : i64
      %b1 = arith.constant 1 : i64
      %b2 = arith.constant 2 : i64
      %b3 = arith.constant 3 : i64
      %b4 = arith.constant 4 : i64
      %b5 = arith.constant 5 : i64
      %b6 = arith.constant 6 : i64
      %b7 = arith.constant 7 : i64
      %b8 = arith.constant 8 : i64
      %b9 = arith.constant 9 : i64
      %b10 = arith.constant 10 : i64
      %b11 = arith.constant 11 : i64
      %b12 = arith.constant 12 : i64
      %b13 = arith.constant 13 : i64
      func.call @cx_setp(%bx, %b0, %s) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_set(%bx, %b1, %dir) : (!llvm.ptr, i64, i64) -> ()
      func.call @cx_setp(%bx, %b2, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_set(%bx, %b5, %plen) : (!llvm.ptr, i64, i64) -> ()
      func.call @cx_setp(%bx, %b6, %ents) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_set(%bx, %b7, %batch) : (!llvm.ptr, i64, i64) -> ()
      func.call @cx_setp(%bx, %b8, %lo) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_setp(%bx, %b9, %t) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_setp(%bx, %b10, %hi) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_set(%bx, %b11, %hil) : (!llvm.ptr, i64, i64) -> ()
      func.call @cx_setp(%bx, %b12, %fp) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @cx_setp(%bx, %b13, %lcx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %bfp = work.fn_addr @pg_batch
      %f0 = arith.constant false
      // (cursor length, step over the cursor, entries, status 1 more / 0
      // done / < 0 error)
      %res:4 = scf.while (%cl = %plen, %sk = %f0, %tot = %c0, %st = %c1) : (i64, i1, i64, i64) -> (i64, i1, i64, i64) {
        %go = arith.cmpi eq, %st, %c1 : i64
        scf.condition(%go) %cl, %sk, %tot, %st : i64, i1, i64, i64
      } do {
      ^bb0(%cl2: i64, %sk2: i1, %t2: i64, %s2: i64):
        func.call @cx_set(%bx, %b3, %cl2) : (!llvm.ptr, i64, i64) -> ()
        %skw = arith.extui %sk2 : i1 to i64
        func.call @cx_set(%bx, %b4, %skw) : (!llvm.ptr, i64, i64) -> ()
        %n = llvm.call @st_paged(%sh, %bfp, %bx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %nbad = arith.cmpi slt, %n, %c0 : i64
        %out:4 = scf.if %nbad -> (i64, i1, i64, i64) {
          scf.yield %cl2, %sk2, %t2, %n : i64, i1, i64, i64
        } else {
          scf.for %j = %c0 to %n step %c1 : i64 {
            %o = arith.muli %j, %esz : i64
            %e = llvm.getelementptr %ents[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %oid = layout.load %e, @view_ent::@oid : !llvm.ptr -> i64
            %nl = layout.load %e, @view_ent::@nlen : !llvm.ptr -> i64
            %np = layout.addr %e, @view_ent::@name[%c0] : !llvm.ptr
            %y = llvm.call %cb(%cx, %oid, %np, %nl) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          }
          %more = arith.cmpi eq, %n, %batch : i64
          %ncl = scf.if %more -> (i64) {
            %n1 = arith.subi %n, %c1 : i64
            %o = arith.muli %n1, %esz : i64
            %e = llvm.getelementptr %ents[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %ln = layout.load %e, @view_ent::@nlen : !llvm.ptr -> i64
            %lp = layout.addr %e, @view_ent::@name[%c0] : !llvm.ptr
            %mc = llvm.call @memcpy(%cur, %lp, %ln) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            scf.yield %ln : i64
          } else {
            scf.yield %cl2 : i64
          }
          %t3 = arith.addi %t2, %n : i64
          %g = arith.extui %more : i1 to i64
          %tr = arith.constant true
          scf.yield %ncl, %tr, %t3, %g : i64, i1, i64, i64
        }
        scf.yield %out#0, %out#1, %out#2, %out#3 : i64, i1, i64, i64
      }
      llvm.call @free(%ents) : (!llvm.ptr) -> ()
      %err = arith.cmpi slt, %res#3, %c0 : i64
      %v = arith.select %err, %res#3, %res#2 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  func.func @view_by_type(%s: !llvm.ptr, %type: !llvm.ptr, %tlen: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vsz = layout.size @attr_val
    %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @strval(%val, %type, %tlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %kt = llvm.mlir.addressof @k_type : !llvm.ptr
    %r = llvm.call @attr_find(%s, %kt, %c4, %val, %null, %cb, %cx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // Every shard's (mtime, oid) entries in [lo, hi] (up to max each),
  // merged oldest first into the first max slots.  The shards' index
  // range scans run as parallel loop iterations, each into its own region
  // (shard i at i * max) of the collection arrays; each region is sorted
  // by (mtime, oid) already, so a stable S-way merge (the earliest head,
  // the lower shard on equal times) emits the first max entries in
  // (mtime, shard, oid) order without sorting the S * max collected ones.
  func.func @view_by_time(%s: !llvm.ptr, %lo: i64, %hi: i64, %oids: !llvm.ptr, %times: !llvm.ptr, %max: i64) -> i64 {
    // The lagging index catches up before it is read (store/lagidx.mlir).
    llvm.call @st_lag_drain(%s) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kix = layout.constant @VIEW_MTIME_IDX
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    // No shard holds 2^32 live objects: the regions stay addressable.
    %c2p32 = arith.constant 4294967296 : i64
    %maxc = arith.minui %max, %c2p32 : i64
    %tot = arith.muli %ns, %maxc : i64
    %b = arith.muli %tot, %c8 : i64
    %b1 = arith.addi %b, %c8 : i64
    %ts = llvm.call @alloc(%b1) : (i64) -> !llvm.ptr
    %os = llvm.call @alloc(%b1) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %ts, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %os, %null : !llvm.ptr
    %nomem = arith.ori %n1, %n2 : i1
    %r = scf.if %nomem -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Per shard: entries found, then the merge's next position.
      %cnb = arith.muli %ns, %c8 : i64
      %cnt = llvm.alloca %cnb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %pos = llvm.alloca %cnb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      work.parallel_for %c0 to %ns grain %c1 {
      ^bb0(%i: i64):
        %base = arith.muli %i, %maxc : i64
        %tp = llvm.getelementptr %ts[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %op = llvm.getelementptr %os[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %z = arith.constant 0 : i64
        %n = llvm.call @sidx_scan(%s, %i, %kix, %lo, %z, %hi, %tp, %op, %maxc) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %cp = llvm.getelementptr %cnt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %n, %cp : i64, !llvm.ptr
        %pp = llvm.getelementptr %pos[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %base, %pp : i64, !llvm.ptr
        work.parallel_yield
      }
      // The first error, else the region ends (base + count).
      %err = scf.for %i = %c0 to %ns step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %cp = llvm.getelementptr %cnt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %n = llvm.load %cp : !llvm.ptr -> i64
        %bad = arith.cmpi slt, %n, %c0 : i64
        %none = arith.cmpi eq, %e, %c0 : i64
        %first = arith.andi %bad, %none : i1
        %e2 = arith.select %first, %n, %e : i64
        %base = arith.muli %i, %maxc : i64
        %nn = arith.select %bad, %c0, %n : i64
        %end = arith.addi %base, %nn : i64
        llvm.store %end, %cp : i64, !llvm.ptr
        scf.yield %e2 : i64
      }
      %ok = arith.cmpi eq, %err, %c0 : i64
      %m = scf.if %ok -> (i64) {
        // (emitted, done)
        %w:2 = scf.while (%j = %c0, %go = %ok) : (i64, i1) -> (i64, i1) {
          %room = arith.cmpi ult, %j, %max : i64
          %more = arith.andi %room, %go : i1
          scf.condition(%more) %j, %go : i64, i1
        } do {
        ^bb0(%j1: i64, %g1: i1):
          // The shard whose next entry is the earliest (-1: all drained);
          // strict < keeps the lower shard on equal times.
          %pick:2 = scf.for %i = %c0 to %ns step %c1 iter_args(%bi = %cm1, %bt = %c0) -> (i64, i64) : i64 {
            %pp = llvm.getelementptr %pos[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %p = llvm.load %pp : !llvm.ptr -> i64
            %ep = llvm.getelementptr %cnt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %e = llvm.load %ep : !llvm.ptr -> i64
            %has = arith.cmpi ult, %p, %e : i64
            %y:2 = scf.if %has -> (i64, i64) {
              %tp = llvm.getelementptr %ts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %t = llvm.load %tp : !llvm.ptr -> i64
              %unset = arith.cmpi slt, %bi, %c0 : i64
              %earlier = arith.cmpi ult, %t, %bt : i64
              %take = arith.ori %unset, %earlier : i1
              %ni = arith.select %take, %i, %bi : i64
              %nt = arith.select %take, %t, %bt : i64
              scf.yield %ni, %nt : i64, i64
            } else {
              scf.yield %bi, %bt : i64, i64
            }
            scf.yield %y#0, %y#1 : i64, i64
          }
          %found = arith.cmpi sge, %pick#0, %c0 : i64
          %j2 = scf.if %found -> (i64) {
            %pp = llvm.getelementptr %pos[%pick#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %p = llvm.load %pp : !llvm.ptr -> i64
            %op = llvm.getelementptr %os[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %ov = llvm.load %op : !llvm.ptr -> i64
            %dt = llvm.getelementptr %times[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %do = llvm.getelementptr %oids[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %pick#1, %dt : i64, !llvm.ptr
            llvm.store %ov, %do : i64, !llvm.ptr
            %p1 = arith.addi %p, %c1 : i64
            llvm.store %p1, %pp : i64, !llvm.ptr
            %jn = arith.addi %j1, %c1 : i64
            scf.yield %jn : i64
          } else {
            scf.yield %j1 : i64
          }
          scf.yield %j2, %found : i64, i1
        }
        scf.yield %w#0 : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %m : i64
    }
    %ht = llvm.icmp "ne" %ts, %null : !llvm.ptr
    scf.if %ht {
      llvm.call @free(%ts) : (!llvm.ptr) -> ()
    }
    %ho = llvm.icmp "ne" %os, %null : !llvm.ptr
    scf.if %ho {
      llvm.call @free(%os) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }
}
