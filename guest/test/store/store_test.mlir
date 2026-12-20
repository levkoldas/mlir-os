// Object store tests against the scratch disk with serial "r0store"
// (tools/verify.sh cases store and store-pmem attach a fresh 64 MiB image;
// every test formats it).  Without that disk the tests skip untouched.
// Remounts check what reached the disk; store_unmount(st, false) followed
// by a mount is a simulated power loss (nothing more is written).
//
//   objects      sizes 0 B .. 409 KiB in every content kind, partial reads,
//                small overwrites (deltas), sparse extension, delete, and
//                everything again after a remount
//   dedup        identical chunks share one extent; clones share extents;
//                writes to one copy leave the others intact; deltas fold
//                after 2 KiB
//   collections  collection put/get, deletes and secondary-index puts and
//                deletes through transactions, index scan with duplicate
//                keys, persistence
//   snapshot     a shard snapshot keeps the old content and collection
//                entry across overwrite, delete and remount (the live
//                entry is the new one); deleting it
//                and sweeping (store_reclaim) frees the retained space;
//                extent refcounts audited (stt_refcheck)
//   obj_snapshot object snapshots: point-in-time reads across full,
//                partial and delta overwrites, read-only (-EROFS/-EINVAL),
//                not listed by obj_next, clones of a snapshot, survival of
//                remount and of the object's deletion, sweeps after
//                deletion until no extent is left; refcounts audited at
//                every step
//   clean        overwrites leave dead segments; the cleaner relocates live
//                data (cold extents recompressed with Zstandard) and frees
//                segments; content survives a remount; segments came in
//                batched refills, the writers' reserve is one segment (one
//                shard), the victim bins report reclaimable bytes, every
//                relocation read used the memory reserve and returned it
//   clean_summary after a remount (segment summaries rebuilt by the mount
//                walk) one cleaner pass examines only the victim's summary,
//                shadows the tree node still living there and frees the
//                segment; content and a collection entry survive two
//                remounts
//   parallel     one task per CPU creating, writing and committing on all
//                shards concurrently
//   obj_next     ids of objects on shards 0, 1 and 3 (one deleted) come
//                out of obj_next in ascending order, from any start point
//   pmem         with a virtio-pmem device of at least 2 MiB: metadata in
//                its second MiB (superblocks there), CRUD, a remount without
//                sync that loses only the uncommitted object (crashes with
//                pmem metadata: tools/cases/store-crash.sh)
//   lag_retry    a time-index fold whose index tree cannot be read (the
//                tree's read callback fails) returns the error and keeps
//                the change queued; once reads work again the next fold
//                applies it and view_by_time finds the object (the fold
//                used to drop it)
//   heads_policy the head table's misses per 10000 accesses for Zipf
//                (exponent 1) accesses over 3 x @HEADS_MAX objects, alone
//                and mixed with sequential passes (the replacement policy's
//                benchmark, deterministic)
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_nopmem("store test: no pmem device\0A\00")
  llvm.mlir.global internal constant @m_fail("store test: failed check \00")
  llvm.mlir.global internal constant @m_hzipf("store heads: misses per 10000, zipf: \00")
  llvm.mlir.global internal constant @m_hscan("store heads: misses per 10000, zipf with scans: \00")
  llvm.mlir.global internal constant @m_clean("store cleaner: segments cleaned \00")
  llvm.mlir.global internal constant @m_recomp("store cleaner: extents recompressed \00")
  llvm.mlir.global internal constant @m_summary("store cleaner: summary entries examined \00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @pmem_size() -> i64
  llvm.func @pmem_get(i64, i64) -> !llvm.ptr
  llvm.func @pmem_put()
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_objects(!llvm.ptr) -> i64
  llvm.func @store_seg_live(!llvm.ptr, i64) -> i64
  llvm.func @store_set_cold_age(!llvm.ptr, i64)
  llvm.func @store_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_size(!llvm.ptr, i64) -> i64
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_reclaim(!llvm.ptr) -> i64
  llvm.func @store_clean(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @st_heads_stat(!llvm.ptr, i64) -> i64
  llvm.func @obj_truncate(!llvm.ptr, i64, i64) -> i64
  llvm.func @view_by_time(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @st_lag_apply(!llvm.ptr) -> i64
  llvm.func @bpt_clear(!llvm.ptr)
  llvm.func @bpt_load(!llvm.ptr, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @mix64(i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_next(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_clone(!llvm.ptr, i64) -> i64
  llvm.func @snap_read(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_coll_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txn_sidx_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txn_sidx_del(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @sidx_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @snap_coll_get(!llvm.ptr, i64, i64, i64) -> i64

  func.func private @disk() -> !llvm.ptr {
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %d = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    return %d : !llvm.ptr
  }
  func.func private @report(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %code, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%m, %code) : (!llvm.ptr, i64) -> ()
    }
    return %code : i64
  }
  // Creates an object of `size` bytes of content (seed, kind).
  func.func private @mk(%st: !llvm.ptr, %shard: i64, %size: i64, %seed: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.maxui %size, %c1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %shard, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // 0 when the object has exactly the bytes of `exp` (size bytes).
  func.func private @same(%st: !llvm.ptr, %id: i64, %exp: !llvm.ptr, %size: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sz = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
    %oksz = arith.cmpi eq, %sz, %size : i64
    %n = arith.maxui %size, %c1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %okrd = arith.cmpi eq, %rd, %size : i64
    %mc = llvm.call @memcmp(%buf, %exp, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %okmc = arith.cmpi eq, %mc, %z32 : i32
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.andi %oksz, %okrd : i1
    %r = arith.andi %a, %okmc : i1
    return %r : i1
  }
  // Object holds exactly content (seed, kind) of `size` bytes.
  func.func private @holds(%st: !llvm.ptr, %id: i64, %size: i64, %seed: i64, %kind: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.maxui %size, %c1 : i64
    %exp = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%exp, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %r = func.call @same(%st, %id, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    llvm.call @free(%exp) : (!llvm.ptr) -> ()
    return %r : i1
  }

  // ---- objects ----------------------------------------------------------------
  llvm.mlir.global internal constant @sizes(dense<[0, 1, 100, 4096, 65535, 65536, 65537, 200000, 409617]> : tensor<9xi64>) : !llvm.array<9 x i64>
  func.func private @objects_body(%st: !llvm.ptr, %ids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c56 = arith.constant 56 : i64
    %c1000 = arith.constant 1000 : i64
    %sz = llvm.mlir.addressof @sizes : !llvm.ptr
    %e1 = scf.for %i = %c0 to %c9 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ae1 = llvm.getelementptr %sz[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %size = llvm.load %ae1 {alignment = 1 : i64} : !llvm.ptr -> i64
      %shard = arith.remui %i, %c4 : i64
      %kind = arith.remui %i, %c3 : i64
      %seed = arith.addi %c1000, %i : i64
      %id = func.call @mk(%st, %shard, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %ae25 = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ae25 {alignment = 1 : i64} : i64, !llvm.ptr
      %ids_shard = arith.shrui %id, %c56 : i64
      %okid0 = arith.cmpi sge, %id, %c0 : i64
      %okid1 = arith.cmpi eq, %ids_shard, %shard : i64
      %okid = arith.andi %okid0, %okid1 : i1
      %e2 = llvm.call @t_expect(%err, %okid, %c2) : (i64, i1, i64) -> i64
      %h = func.call @holds(%st, %id, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %e3 = llvm.call @t_expect(%e2, %h, %c3) : (i64, i1, i64) -> i64
      scf.yield %e3 : i64
    }
    // Partial read across chunk boundaries of object 7 (200000 bytes).
    %ae2 = llvm.getelementptr %ids[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %id7 = llvm.load %ae2 {alignment = 1 : i64} : !llvm.ptr -> i64
    %c100000 = arith.constant 100000 : i64
    %c70000 = arith.constant 70000 : i64
    %buf = llvm.call @alloc(%c100000) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id7, %c70000, %buf, %c100000) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %seed7 = arith.constant 1007 : i64
    %kind7 = arith.constant 1 : i64
    %ck = llvm.call @stt_check(%buf, %c70000, %c100000, %seed7, %kind7) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %okrd = arith.cmpi eq, %rd, %c100000 : i64
    %okck = arith.cmpi eq, %ck, %c0 : i64
    %okp = arith.andi %okrd, %okck : i1
    %c5 = arith.constant 5 : i64
    %e4 = llvm.call @t_expect(%e1, %okp, %c5) : (i64, i1, i64) -> i64
    // Small overwrite crossing the chunk boundary at 65536: two deltas.
    %c200000 = arith.constant 200000 : i64
    %exp7 = llvm.call @alloc(%c200000) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%exp7, %c0, %c200000, %seed7, %kind7) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %c65530 = arith.constant 65530 : i64
    %c20 = arith.constant 20 : i64
    %patch = llvm.call @alloc(%c20) : (i64) -> !llvm.ptr
    %pseed = arith.constant 77 : i64
    llvm.call @stt_fill(%patch, %c0, %c20, %pseed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %d0 = llvm.call @store_stat(%st, %c5) : (!llvm.ptr, i64) -> i64
    %w = llvm.call @obj_write(%st, %id7, %c65530, %patch, %c20) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %d1 = llvm.call @store_stat(%st, %c5) : (!llvm.ptr, i64) -> i64
    %dst = llvm.getelementptr %exp7[%c65530] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%dst, %patch, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %s7 = func.call @same(%st, %id7, %exp7, %c200000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %okw = arith.cmpi eq, %w, %c20 : i64
    %d2 = arith.subi %d1, %d0 : i64
    %okd = arith.cmpi eq, %d2, %c2 : i64
    %ok6 = arith.andi %okw, %s7 : i1
    %c6 = arith.constant 6 : i64
    %e5 = llvm.call @t_expect(%e4, %ok6, %c6) : (i64, i1, i64) -> i64
    %e6 = llvm.call @t_expect(%e5, %okd, %c7) : (i64, i1, i64) -> i64
    // Sparse extension of object 2 (100 bytes): a hole reads as zeros.
    %ae3 = llvm.getelementptr %ids[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %id2 = llvm.load %ae3 {alignment = 1 : i64} : !llvm.ptr -> i64
    %c301000 = arith.constant 301000 : i64
    %c300000 = arith.constant 300000 : i64
    %c100 = arith.constant 100 : i64
    %exp2 = llvm.call @alloc_zeroed(%c301000) : (i64) -> !llvm.ptr
    %seed2 = arith.constant 1002 : i64
    %kind2 = arith.constant 2 : i64
    llvm.call @stt_fill(%exp2, %c0, %c100, %seed2, %kind2) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %tail = llvm.getelementptr %exp2[%c300000] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tseed = arith.constant 88 : i64
    llvm.call @stt_fill(%tail, %c0, %c1000, %tseed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w2 = llvm.call @obj_write(%st, %id2, %c300000, %tail, %c1000) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %s2 = func.call @same(%st, %id2, %exp2, %c301000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e7 = llvm.call @t_expect(%e6, %s2, %c8) : (i64, i1, i64) -> i64
    // Delete object 3.
    %ae4 = llvm.getelementptr %ids[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %id3 = llvm.load %ae4 {alignment = 1 : i64} : !llvm.ptr -> i64
    %dl = llvm.call @obj_delete(%st, %id3) : (!llvm.ptr, i64) -> i64
    %r3 = llvm.call @obj_read(%st, %id3, %c0, %buf, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %enoent = arith.constant -2 : i64
    %okdl0 = arith.cmpi eq, %dl, %c0 : i64
    %okdl1 = arith.cmpi eq, %r3, %enoent : i64
    %okdl = arith.andi %okdl0, %okdl1 : i1
    %e8 = llvm.call @t_expect(%e7, %okdl, %c9) : (i64, i1, i64) -> i64
    %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %oksy = arith.cmpi eq, %sy, %c0 : i64
    %c10 = arith.constant 10 : i64
    %e9 = llvm.call @t_expect(%e8, %oksy, %c10) : (i64, i1, i64) -> i64
    // Keep the expected images for the remount check.
    %e7i = llvm.ptrtoint %exp7 : !llvm.ptr to i64
    %e2i = llvm.ptrtoint %exp2 : !llvm.ptr to i64
    %ae26 = llvm.getelementptr %ids[9] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %e7i, %ae26 {alignment = 1 : i64} : i64, !llvm.ptr
    %ae27 = llvm.getelementptr %ids[10] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %e2i, %ae27 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%patch) : (!llvm.ptr) -> ()
    return %e9 : i64
  }
  // After the remount: every surviving object as left by objects_body.
  func.func private @objects_verify(%st: !llvm.ptr, %ids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c1000 = arith.constant 1000 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %sz = llvm.mlir.addressof @sizes : !llvm.ptr
    %e1 = scf.for %i = %c0 to %c9 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %is2 = arith.cmpi eq, %i, %c2 : i64
      %is3 = arith.cmpi eq, %i, %c3 : i64
      %is7 = arith.cmpi eq, %i, %c7 : i64
      %s23 = arith.ori %is2, %is3 : i1
      %special = arith.ori %s23, %is7 : i1
      %e2 = scf.if %special -> (i64) {
        scf.yield %err : i64
      } else {
        %ae5 = llvm.getelementptr %sz[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %size = llvm.load %ae5 {alignment = 1 : i64} : !llvm.ptr -> i64
        %ae6 = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ae6 {alignment = 1 : i64} : !llvm.ptr -> i64
        %kind = arith.remui %i, %c3 : i64
        %seed = arith.addi %c1000, %i : i64
        %h = func.call @holds(%st, %id, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %e3 = llvm.call @t_expect(%err, %h, %c11) : (i64, i1, i64) -> i64
        scf.yield %e3 : i64
      }
      scf.yield %e2 : i64
    }
    %ae7 = llvm.getelementptr %ids[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %id7 = llvm.load %ae7 {alignment = 1 : i64} : !llvm.ptr -> i64
    %ae8 = llvm.getelementptr %ids[9] : (!llvm.ptr) -> !llvm.ptr, i64
    %e7i = llvm.load %ae8 {alignment = 1 : i64} : !llvm.ptr -> i64
    %exp7 = llvm.inttoptr %e7i : i64 to !llvm.ptr
    %c200000 = arith.constant 200000 : i64
    %s7 = func.call @same(%st, %id7, %exp7, %c200000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e2 = llvm.call @t_expect(%e1, %s7, %c12) : (i64, i1, i64) -> i64
    %ae9 = llvm.getelementptr %ids[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %id2 = llvm.load %ae9 {alignment = 1 : i64} : !llvm.ptr -> i64
    %ae10 = llvm.getelementptr %ids[10] : (!llvm.ptr) -> !llvm.ptr, i64
    %e2i = llvm.load %ae10 {alignment = 1 : i64} : !llvm.ptr -> i64
    %exp2 = llvm.inttoptr %e2i : i64 to !llvm.ptr
    %c301000 = arith.constant 301000 : i64
    %s2 = func.call @same(%st, %id2, %exp2, %c301000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e3 = llvm.call @t_expect(%e2, %s2, %c13) : (i64, i1, i64) -> i64
    %n = llvm.call @store_objects(%st) : (!llvm.ptr) -> i64
    %c8 = arith.constant 8 : i64
    %okn = arith.cmpi eq, %n, %c8 : i64
    %c14 = arith.constant 14 : i64
    %e4 = llvm.call @t_expect(%e3, %okn, %c14) : (i64, i1, i64) -> i64
    return %e4 : i64
  }
  func.func @test_store_objects() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c96 = arith.constant 96 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %ids = llvm.call @alloc_zeroed(%c96) : (i64) -> !llvm.ptr
        %e = func.call @objects_body(%st, %ids) : (!llvm.ptr, !llvm.ptr) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %v = func.call @objects_verify(%st2, %ids) : (!llvm.ptr, !llvm.ptr) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          %okv = arith.cmpi eq, %u, %c0 : i64
          %c15 = arith.constant 15 : i64
          %v2 = llvm.call @t_expect(%v, %okv, %c15) : (i64, i1, i64) -> i64
          %ee = llvm.call @t_expect(%e, %t, %c0) : (i64, i1, i64) -> i64
          %both = arith.cmpi ne, %ee, %c0 : i64
          %x = arith.select %both, %ee, %v2 : i64
          scf.yield %x : i64
        } else {
          %c16 = arith.constant 16 : i64
          scf.yield %c16 : i64
        }
        %ae11 = llvm.getelementptr %ids[9] : (!llvm.ptr) -> !llvm.ptr, i64
        %p7 = llvm.load %ae11 {alignment = 1 : i64} : !llvm.ptr -> i64
        %ae12 = llvm.getelementptr %ids[10] : (!llvm.ptr) -> !llvm.ptr, i64
        %p2 = llvm.load %ae12 {alignment = 1 : i64} : !llvm.ptr -> i64
        %q7 = llvm.inttoptr %p7 : i64 to !llvm.ptr
        %q2 = llvm.inttoptr %p2 : i64 to !llvm.ptr
        llvm.call @free(%q7) : (!llvm.ptr) -> ()
        llvm.call @free(%q2) : (!llvm.ptr) -> ()
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- dedup, clones, deltas -----------------------------------------------------
  func.func @test_store_dedup() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c64k = arith.constant 65536 : i64
    %c131k = arith.constant 131072 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %seed = arith.constant 4242 : i64
        // Two identical 128 KiB objects: both chunks of B share A's extents.
        %d0 = llvm.call @store_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
        %a = func.call @mk(%st, %c0, %c131k, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %b = func.call @mk(%st, %c0, %c131k, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %d1 = llvm.call @store_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
        %dd = arith.subi %d1, %d0 : i64
        %okd = arith.cmpi eq, %dd, %c2 : i64
        %e1 = llvm.call @t_expect(%c0, %okd, %c2) : (i64, i1, i64) -> i64
        %cl = llvm.call @obj_clone(%st, %a) : (!llvm.ptr, i64) -> i64
        // A small write to A becomes a delta; B and the clone keep the
        // original bytes.
        %exp = llvm.call @alloc(%c131k) : (i64) -> !llvm.ptr
        llvm.call @stt_fill(%exp, %c0, %c131k, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %orig = llvm.call @alloc(%c131k) : (i64) -> !llvm.ptr
        %m0 = llvm.call @memcpy(%orig, %exp, %c131k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %p = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
        %c300 = arith.constant 300 : i64
        %c9 = arith.constant 9 : i64
        // 12 writes of 300 bytes into chunk 1: the delta chain passes 2 KiB
        // and the chunk is rewritten whole.
        %c12 = arith.constant 12 : i64
        scf.for %i = %c0 to %c12 step %c1 : i64 {
          %ps = arith.addi %seed, %i : i64
          llvm.call @stt_fill(%p, %c0, %c300, %ps, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %k = arith.muli %i, %c4 : i64
          %k2 = arith.muli %k, %c300 : i64
          %off = arith.addi %c64k, %k2 : i64
          %w = llvm.call @obj_write(%st, %a, %off, %p, %c300) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %dst = llvm.getelementptr %exp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @memcpy(%dst, %p, %c300) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %deltas = llvm.call @store_stat(%st, %c5) : (!llvm.ptr, i64) -> i64
        %okdl0 = arith.cmpi uge, %deltas, %c4 : i64
        %okdl1 = arith.cmpi ult, %deltas, %c12 : i64
        %okdl = arith.andi %okdl0, %okdl1 : i1
        %e2 = llvm.call @t_expect(%e1, %okdl, %c4) : (i64, i1, i64) -> i64
        %sa = func.call @same(%st, %a, %exp, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %sb = func.call @same(%st, %b, %orig, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %sc = func.call @same(%st, %cl, %orig, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %e3 = llvm.call @t_expect(%e2, %sa, %c5) : (i64, i1, i64) -> i64
        %c6 = arith.constant 6 : i64
        %e4 = llvm.call @t_expect(%e3, %sb, %c6) : (i64, i1, i64) -> i64
        %c7 = arith.constant 7 : i64
        %e5 = llvm.call @t_expect(%e4, %sc, %c7) : (i64, i1, i64) -> i64
        // Everything survives a sync and a simulated power loss.
        %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %ta = func.call @same(%st2, %a, %exp, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %tb = func.call @same(%st2, %b, %orig, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %tc = func.call @same(%st2, %cl, %orig, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %t1 = arith.andi %ta, %tb : i1
          %t2 = arith.andi %t1, %tc : i1
          %c8 = arith.constant 8 : i64
          %e6 = llvm.call @t_expect(%e5, %t2, %c8) : (i64, i1, i64) -> i64
          // Deleting A and the clone leaves B readable (shared extents).
          %x1 = llvm.call @obj_delete(%st2, %a) : (!llvm.ptr, i64) -> i64
          %x2 = llvm.call @obj_delete(%st2, %cl) : (!llvm.ptr, i64) -> i64
          %sy2 = llvm.call @store_sync(%st2) : (!llvm.ptr) -> i64
          %tb2 = func.call @same(%st2, %b, %orig, %c131k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %e7 = llvm.call @t_expect(%e6, %tb2, %c9) : (i64, i1, i64) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          %oku = arith.cmpi eq, %u, %c0 : i64
          %e8 = llvm.call @t_expect(%e7, %oku, %c10) : (i64, i1, i64) -> i64
          scf.yield %e8 : i64
        } else {
          %c11 = arith.constant 11 : i64
          scf.yield %c11 : i64
        }
        llvm.call @free(%exp) : (!llvm.ptr) -> ()
        llvm.call @free(%orig) : (!llvm.ptr) -> ()
        llvm.call @free(%p) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- collections ---------------------------------------------------------------
  func.func private @coll_body(%st: !llvm.ptr, %phase: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %coll = arith.constant 77 : i64
    %idx = arith.constant 9 : i64
    %first = arith.cmpi eq, %phase, %c0 : i64
    %e0 = scf.if %first -> (i64) {
      // Index entries in one transaction (100 puts, then removing object
      // 1097 again: its key-2 entry goes), the deletes of every key
      // divisible by 7 * 3 in another.
      %tx = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
      scf.for %i = %c0 to %c100 step %c1 : i64 {
        %k = arith.muli %i, %c3 : i64
        %oid = arith.addi %c1000, %i : i64
        %p = llvm.call @coll_put(%st, %c1, %coll, %k, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %sk = arith.remui %i, %c5 : i64
        %q = llvm.call @txn_sidx_put(%tx, %c1, %idx, %sk, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      %c1097 = arith.constant 1097 : i64
      %q2 = llvm.call @txn_sidx_del(%tx, %c1, %idx, %c2, %c1097) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %ca = llvm.call @txn_commit(%tx) : (!llvm.ptr) -> i64
      %tx2 = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
      scf.for %i = %c0 to %c100 step %c7 : i64 {
        %k = arith.muli %i, %c3 : i64
        %d = llvm.call @txn_coll_del(%tx2, %c1, %coll, %k) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      %cb = llvm.call @txn_commit(%tx2) : (!llvm.ptr) -> i64
      %oka = arith.cmpi eq, %ca, %c0 : i64
      %okb = arith.cmpi eq, %cb, %c0 : i64
      %ok = arith.andi %oka, %okb : i1
      %c6 = arith.constant 6 : i64
      %x = arith.select %ok, %c0, %c6 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %e1 = scf.for %i = %c0 to %c100 step %c1 iter_args(%err = %e0) -> (i64) : i64 {
      %k = arith.muli %i, %c3 : i64
      %g = llvm.call @coll_get(%st, %c1, %coll, %k) : (!llvm.ptr, i64, i64, i64) -> i64
      %m7 = arith.remui %i, %c7 : i64
      %gone = arith.cmpi eq, %m7, %c0 : i64
      %oid = arith.addi %c1000, %i : i64
      %enoent = arith.constant -2 : i64
      %want = arith.select %gone, %enoent, %oid : i64
      %ok = arith.cmpi eq, %g, %want : i64
      %e2 = llvm.call @t_expect(%err, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %keys = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %oids = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    // Secondary key 2: objects 1002, 1007, ..., 1092 (19, 1097 was
    // removed), by object id.
    %m = llvm.call @sidx_scan(%st, %c1, %idx, %c2, %c0, %c2, %keys, %oids, %c64) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %c19 = arith.constant 19 : i64
    %okm = arith.cmpi eq, %m, %c19 : i64
    %sord = scf.for %j = %c0 to %m step %c1 iter_args(%ok = %okm) -> (i1) : i64 {
      %jo = arith.shli %j, %c3 : i64
      %ae16 = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sk = llvm.load %ae16 {alignment = 1 : i64} : !llvm.ptr -> i64
      %ae17 = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %ae17 {alignment = 1 : i64} : !llvm.ptr -> i64
      %j5 = arith.muli %j, %c5 : i64
      %b2 = arith.addi %j5, %c2 : i64
      %wo = arith.addi %c1000, %b2 : i64
      %ok1 = arith.cmpi eq, %sk, %c2 : i64
      %ok2 = arith.cmpi eq, %o, %wo : i64
      %x = arith.andi %ok1, %ok2 : i1
      %y = arith.andi %ok, %x : i1
      scf.yield %y : i1
    }
    %e5 = llvm.call @t_expect(%e1, %sord, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    llvm.call @free(%oids) : (!llvm.ptr) -> ()
    return %e5 : i64
  }
  func.func @test_store_collections() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %e = func.call @coll_body(%st, %c0) : (!llvm.ptr, i64) -> i64
        %sy = data.cow_commit %st, %c1
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %e2 = func.call @coll_body(%st2, %c1) : (!llvm.ptr, i64) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          %c10 = arith.constant 10 : i64
          %e3 = arith.addi %e2, %c10 : i64
          %bad2 = arith.cmpi ne, %e2, %c0 : i64
          %e4 = arith.select %bad2, %e3, %c0 : i64
          %bad = arith.cmpi ne, %e, %c0 : i64
          %x = arith.select %bad, %e, %e4 : i64
          scf.yield %x : i64
        } else {
          %c20 = arith.constant 20 : i64
          scf.yield %c20 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- snapshots ------------------------------------------------------------------
  func.func private @total_live(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = llvm.call @store_stat(%st, %c3) : (!llvm.ptr, i64) -> i64
    %t = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %l = llvm.call @store_seg_live(%st, %i) : (!llvm.ptr, i64) -> i64
      %a2 = arith.addi %a, %l : i64
      scf.yield %a2 : i64
    }
    return %t : i64
  }
  func.func @test_store_snapshot() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %size = arith.constant 300000 : i64
    %seedx = arith.constant 501 : i64
    %seedn = arith.constant 502 : i64
    %coll = arith.constant 3 : i64
    %key = arith.constant 11 : i64
    %enoent = arith.constant -2 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %x = func.call @mk(%st, %c0, %size, %seedx, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %p = llvm.call @coll_put(%st, %c0, %coll, %key, %x) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %snap = llvm.call @store_snapshot(%st, %c0) : (!llvm.ptr, i64) -> i64
        %oks = arith.cmpi sgt, %snap, %c0 : i64
        %e1 = llvm.call @t_expect(%c0, %oks, %c2) : (i64, i1, i64) -> i64
        // Overwrite X completely, then delete it; point the collection
        // entry elsewhere.
        %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        llvm.call @stt_fill(%buf, %c0, %size, %seedn, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %w = llvm.call @obj_write(%st, %x, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %hn = func.call @holds(%st, %x, %size, %seedn, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %e2 = llvm.call @t_expect(%e1, %hn, %c3) : (i64, i1, i64) -> i64
        %y = func.call @mk(%st, %c0, %c4, %seedn, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %p2 = llvm.call @coll_put(%st, %c0, %coll, %key, %y) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %sy0 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        // The snapshot still reads the old bytes and the old entry.
        %rd = llvm.call @snap_read(%st, %snap, %x, %c0, %buf, %size) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %ck = llvm.call @stt_check(%buf, %c0, %size, %seedx, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %okr0 = arith.cmpi eq, %rd, %size : i64
        %okr1 = arith.cmpi eq, %ck, %c0 : i64
        %okr = arith.andi %okr0, %okr1 : i1
        %e3 = llvm.call @t_expect(%e2, %okr, %c4) : (i64, i1, i64) -> i64
        %sg = llvm.call @snap_coll_get(%st, %snap, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
        %oksg0 = arith.cmpi eq, %sg, %x : i64
        // The live entry is the new one (the history entry is only the
        // snapshot's).
        %live = llvm.call @coll_get(%st, %c0, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
        %oksc = arith.cmpi eq, %live, %y : i64
        %oksg = arith.andi %oksg0, %oksc : i1
        %e4 = llvm.call @t_expect(%e3, %oksg, %c5) : (i64, i1, i64) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          // After the remount: the snapshot survived; delete X now.
          %rd2 = llvm.call @snap_read(%st2, %snap, %x, %c0, %buf, %size) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          %ck2 = llvm.call @stt_check(%buf, %c0, %size, %seedx, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %ok20 = arith.cmpi eq, %rd2, %size : i64
          %ok21 = arith.cmpi eq, %ck2, %c0 : i64
          %ok2 = arith.andi %ok20, %ok21 : i1
          %e5 = llvm.call @t_expect(%e4, %ok2, %c6) : (i64, i1, i64) -> i64
          %hn2 = func.call @holds(%st2, %x, %size, %seedn, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          %c7 = arith.constant 7 : i64
          %e6 = llvm.call @t_expect(%e5, %hn2, %c7) : (i64, i1, i64) -> i64
          %d = llvm.call @obj_delete(%st2, %x) : (!llvm.ptr, i64) -> i64
          %sy1 = llvm.call @store_sync(%st2) : (!llvm.ptr) -> i64
          %rd3 = llvm.call @snap_read(%st2, %snap, %x, %c0, %buf, %size) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          %ok3 = arith.cmpi eq, %rd3, %size : i64
          %c8 = arith.constant 8 : i64
          %e7 = llvm.call @t_expect(%e6, %ok3, %c8) : (i64, i1, i64) -> i64
          // Release: the old extents of X lose their last pin.
          %before = func.call @total_live(%st2) : (!llvm.ptr) -> i64
          %rel = llvm.call @obj_snapshot_delete(%st2, %snap) : (!llvm.ptr, i64) -> i64
          %rc = llvm.call @store_reclaim(%st2) : (!llvm.ptr) -> i64
          %sy2 = llvm.call @store_sync(%st2) : (!llvm.ptr) -> i64
          %after = func.call @total_live(%st2) : (!llvm.ptr) -> i64
          %okrel0 = arith.cmpi eq, %rel, %c0 : i64
          %okrel1 = arith.cmpi eq, %rc, %c0 : i64
          %gain = arith.addi %after, %size : i64
          %okrel2 = arith.cmpi ule, %gain, %before : i64
          %okrel01 = arith.andi %okrel0, %okrel1 : i1
          %okrel3 = arith.andi %okrel01, %okrel2 : i1
          %nx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %rcn = llvm.call @stt_refcheck(%st2, %nx) : (!llvm.ptr, !llvm.ptr) -> i64
          %okrc = arith.cmpi eq, %rcn, %c0 : i64
          %okrel = arith.andi %okrel3, %okrc : i1
          %c9 = arith.constant 9 : i64
          %e8 = llvm.call @t_expect(%e7, %okrel, %c9) : (i64, i1, i64) -> i64
          %rd4 = llvm.call @snap_read(%st2, %snap, %x, %c0, %buf, %size) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          %ok4 = arith.cmpi eq, %rd4, %enoent : i64
          %c10 = arith.constant 10 : i64
          %e9 = llvm.call @t_expect(%e8, %ok4, %c10) : (i64, i1, i64) -> i64
          %hy = func.call @holds(%st2, %y, %c4, %seedn, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          %c11 = arith.constant 11 : i64
          %e10 = llvm.call @t_expect(%e9, %hy, %c11) : (i64, i1, i64) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          scf.yield %e10 : i64
        } else {
          %c12 = arith.constant 12 : i64
          scf.yield %c12 : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- object snapshots ---------------------------------------------------------------
  // The object snapshot reads exactly `exp` (size bytes).
  func.func private @snap_same(%st: !llvm.ptr, %snap: i64, %exp: !llvm.ptr, %size: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sz = llvm.call @obj_snapshot_size(%st, %snap) : (!llvm.ptr, i64) -> i64
    %oksz = arith.cmpi eq, %sz, %size : i64
    %n = arith.maxui %size, %c1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_snapshot_read(%st, %snap, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %okrd = arith.cmpi eq, %rd, %size : i64
    %mc = llvm.call @memcmp(%buf, %exp, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %okmc = arith.cmpi eq, %mc, %z32 : i32
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.andi %oksz, %okrd : i1
    %r = arith.andi %a, %okmc : i1
    return %r : i1
  }
  // No refcount mismatch (and, when want >= 0, exactly want extents).
  func.func private @refs_ok(%st: !llvm.ptr, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %m = llvm.call @stt_refcheck(%st, %nx) : (!llvm.ptr, !llvm.ptr) -> i64
    %n = llvm.load %nx : !llvm.ptr -> i64
    %ok0 = arith.cmpi eq, %m, %c0 : i64
    %any = arith.cmpi slt, %want, %c0 : i64
    %exact = arith.cmpi eq, %n, %want : i64
    %ok1 = arith.ori %any, %exact : i1
    %r = arith.andi %ok0, %ok1 : i1
    return %r : i1
  }
  // Phase after the remount: snapshots, the object, the clone; then the
  // deletions and sweeps.  Codes from 20.
  func.func private @osnap_late(%st: !llvm.ptr, %x: i64, %y: i64, %s1: i64, %s2: i64, %exp: !llvm.ptr, %exp2: !llvm.ptr, %size: i64, %seedc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c50 = arith.constant 50 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %a1 = func.call @snap_same(%st, %s1, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a2 = func.call @snap_same(%st, %s2, %exp2, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a3 = func.call @holds(%st, %x, %size, %seedc, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %rest = arith.subi %size, %c50 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ry = llvm.call @obj_read(%st, %y, %c50, %buf, %rest) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %exp50 = llvm.getelementptr %exp[50] : (!llvm.ptr) -> !llvm.ptr, i8
    %my = llvm.call @memcmp(%buf, %exp50, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %a4a = arith.cmpi eq, %ry, %rest : i64
    %a4b = arith.cmpi eq, %my, %z32 : i32
    %a4 = arith.andi %a4a, %a4b : i1
    %a5 = func.call @refs_ok(%st, %cm1) : (!llvm.ptr, i64) -> i1
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %e1 = llvm.call @t_expect(%c0, %a1, %c20) : (i64, i1, i64) -> i64
    %e2 = llvm.call @t_expect(%e1, %a2, %c21) : (i64, i1, i64) -> i64
    %e3 = llvm.call @t_expect(%e2, %a3, %c22) : (i64, i1, i64) -> i64
    %e4 = llvm.call @t_expect(%e3, %a4, %c23) : (i64, i1, i64) -> i64
    %e5 = llvm.call @t_expect(%e4, %a5, %c24) : (i64, i1, i64) -> i64
    // Deleting the object leaves its snapshots readable.
    %d = llvm.call @obj_delete(%st, %x) : (!llvm.ptr, i64) -> i64
    %xs = llvm.call @obj_size(%st, %x) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @snap_same(%st, %s1, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %b2 = func.call @snap_same(%st, %s2, %exp2, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %b3a = arith.cmpi eq, %d, %c0 : i64
    %b3b = arith.cmpi eq, %xs, %enoent : i64
    %b3 = arith.andi %b3a, %b3b : i1
    %b4 = func.call @refs_ok(%st, %cm1) : (!llvm.ptr, i64) -> i1
    %b12 = arith.andi %b1, %b2 : i1
    %b123 = arith.andi %b12, %b3 : i1
    %b = arith.andi %b123, %b4 : i1
    %c25 = arith.constant 25 : i64
    %e6 = llvm.call @t_expect(%e5, %b, %c25) : (i64, i1, i64) -> i64
    // Deleting S1 and sweeping: S1 gone, S2 and the clone intact.
    %del1 = llvm.call @obj_snapshot_delete(%st, %s1) : (!llvm.ptr, i64) -> i64
    %rc1 = llvm.call @store_reclaim(%st) : (!llvm.ptr) -> i64
    %g1 = llvm.call @obj_snapshot_read(%st, %s1, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %h1 = arith.cmpi eq, %del1, %c0 : i64
    %h2 = arith.cmpi eq, %rc1, %c0 : i64
    %h3 = arith.cmpi eq, %g1, %enoent : i64
    %h4 = func.call @snap_same(%st, %s2, %exp2, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ry2 = llvm.call @obj_read(%st, %y, %c50, %buf, %rest) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %my2 = llvm.call @memcmp(%buf, %exp50, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %h5a = arith.cmpi eq, %ry2, %rest : i64
    %h5b = arith.cmpi eq, %my2, %z32 : i32
    %h5 = arith.andi %h5a, %h5b : i1
    %h6 = func.call @refs_ok(%st, %cm1) : (!llvm.ptr, i64) -> i1
    %h12 = arith.andi %h1, %h2 : i1
    %h123 = arith.andi %h12, %h3 : i1
    %h1234 = arith.andi %h123, %h4 : i1
    %h12345 = arith.andi %h1234, %h5 : i1
    %h = arith.andi %h12345, %h6 : i1
    %c26 = arith.constant 26 : i64
    %e7 = llvm.call @t_expect(%e6, %h, %c26) : (i64, i1, i64) -> i64
    // The rest: no extent is left, a second deletion is -ENOENT.
    %del2 = llvm.call @obj_snapshot_delete(%st, %s2) : (!llvm.ptr, i64) -> i64
    %rc2 = llvm.call @store_reclaim(%st) : (!llvm.ptr) -> i64
    %dy = llvm.call @obj_delete(%st, %y) : (!llvm.ptr, i64) -> i64
    %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %del3 = llvm.call @obj_snapshot_delete(%st, %s2) : (!llvm.ptr, i64) -> i64
    %k1 = arith.cmpi eq, %del2, %c0 : i64
    %k2 = arith.cmpi eq, %rc2, %c0 : i64
    %k3 = arith.cmpi eq, %dy, %c0 : i64
    %k4 = arith.cmpi eq, %sy, %c0 : i64
    %k5 = arith.cmpi eq, %del3, %enoent : i64
    %k6 = func.call @refs_ok(%st, %c0) : (!llvm.ptr, i64) -> i1
    %k12 = arith.andi %k1, %k2 : i1
    %k123 = arith.andi %k12, %k3 : i1
    %k1234 = arith.andi %k123, %k4 : i1
    %k12345 = arith.andi %k1234, %k5 : i1
    %k = arith.andi %k12345, %k6 : i1
    %c27 = arith.constant 27 : i64
    %e8 = llvm.call @t_expect(%e7, %k, %c27) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e8 : i64
  }
  func.func @test_store_obj_snapshot() -> i64 attributes {test.cases = "store,store-pmem"} {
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
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c70000 = arith.constant 70000 : i64
    %size = arith.constant 200000 : i64
    %seeda = arith.constant 601 : i64
    %seedb = arith.constant 602 : i64
    %seedc = arith.constant 603 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %erofs = arith.constant -30 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %exp = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        %exp2 = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        %wbuf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        llvm.call @stt_fill(%exp, %c0, %size, %seeda, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %x = func.call @mk(%st, %c0, %size, %seeda, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %s1 = llvm.call @obj_snapshot(%st, %x) : (!llvm.ptr, i64) -> i64
        %a1 = arith.cmpi sgt, %s1, %c0 : i64
        %a2 = func.call @snap_same(%st, %s1, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %a = arith.andi %a1, %a2 : i1
        %e1 = llvm.call @t_expect(%c0, %a, %c1) : (i64, i1, i64) -> i64
        // A partial overwrite (chunk 1) and a small delta write (chunk 0).
        llvm.call @stt_fill(%wbuf, %c0, %c1000, %seedb, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %w1 = llvm.call @obj_write(%st, %x, %c70000, %wbuf, %c1000) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %m1 = llvm.call @memcpy(%exp2, %exp, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %d70 = llvm.getelementptr %exp2[70000] : (!llvm.ptr) -> !llvm.ptr, i8
        %m2 = llvm.call @memcpy(%d70, %wbuf, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.call @stt_fill(%wbuf, %c0, %c100, %seedc, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %w2 = llvm.call @obj_write(%st, %x, %c10, %wbuf, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %d10 = llvm.getelementptr %exp2[10] : (!llvm.ptr) -> !llvm.ptr, i8
        %m3 = llvm.call @memcpy(%d10, %wbuf, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %b1 = func.call @same(%st, %x, %exp2, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %b2 = func.call @snap_same(%st, %s1, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %b3a = arith.cmpi eq, %w1, %c1000 : i64
        %b3b = arith.cmpi eq, %w2, %c100 : i64
        %b3 = arith.andi %b3a, %b3b : i1
        %b4 = func.call @refs_ok(%st, %cm1) : (!llvm.ptr, i64) -> i1
        %b12 = arith.andi %b1, %b2 : i1
        %b123 = arith.andi %b12, %b3 : i1
        %b = arith.andi %b123, %b4 : i1
        %e2 = llvm.call @t_expect(%e1, %b, %c2) : (i64, i1, i64) -> i64
        // A second snapshot, then a full overwrite.
        %s2 = llvm.call @obj_snapshot(%st, %x) : (!llvm.ptr, i64) -> i64
        llvm.call @stt_fill(%wbuf, %c0, %size, %seedc, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %w3 = llvm.call @obj_write(%st, %x, %c0, %wbuf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %g1 = func.call @holds(%st, %x, %size, %seedc, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %g2 = func.call @snap_same(%st, %s1, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %g3 = func.call @snap_same(%st, %s2, %exp2, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %g4 = arith.cmpi sgt, %s2, %s1 : i64
        %g12 = arith.andi %g1, %g2 : i1
        %g123 = arith.andi %g12, %g3 : i1
        %g = arith.andi %g123, %g4 : i1
        %e3 = llvm.call @t_expect(%e2, %g, %c3) : (i64, i1, i64) -> i64
        // A writable clone of S1; writing it leaves S1 alone.
        %y = llvm.call @obj_clone(%st, %s1) : (!llvm.ptr, i64) -> i64
        %h1 = func.call @same(%st, %y, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        llvm.call @stt_fill(%wbuf, %c0, %c50, %seedb, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %w4 = llvm.call @obj_write(%st, %y, %c0, %wbuf, %c50) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %h2 = func.call @snap_same(%st, %s1, %exp, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %h3 = arith.cmpi sgt, %y, %s2 : i64
        %h12 = arith.andi %h1, %h2 : i1
        %h = arith.andi %h12, %h3 : i1
        %e4 = llvm.call @t_expect(%e3, %h, %c4) : (i64, i1, i64) -> i64
        // Snapshots are read-only and not objects.
        %n1 = llvm.call @obj_write(%st, %s1, %c0, %wbuf, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %n2 = llvm.call @obj_delete(%st, %s1) : (!llvm.ptr, i64) -> i64
        %n3 = llvm.call @obj_read(%st, %s1, %c0, %wbuf, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %n4 = llvm.call @obj_size(%st, %s2) : (!llvm.ptr, i64) -> i64
        %n5 = llvm.call @obj_snapshot(%st, %s1) : (!llvm.ptr, i64) -> i64
        %n6 = llvm.call @obj_snapshot_read(%st, %x, %c0, %wbuf, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %i1 = arith.cmpi eq, %n1, %erofs : i64
        %i2 = arith.cmpi eq, %n2, %einval : i64
        %i3 = arith.cmpi eq, %n3, %einval : i64
        %i4 = arith.cmpi eq, %n4, %einval : i64
        %i5 = arith.cmpi eq, %n5, %einval : i64
        %i6 = arith.cmpi eq, %n6, %einval : i64
        %i12 = arith.andi %i1, %i2 : i1
        %i123 = arith.andi %i12, %i3 : i1
        %i1234 = arith.andi %i123, %i4 : i1
        %i12345 = arith.andi %i1234, %i5 : i1
        %i = arith.andi %i12345, %i6 : i1
        %e5 = llvm.call @t_expect(%e4, %i, %c5) : (i64, i1, i64) -> i64
        // obj_next walks X then Y, skipping the snapshot records.
        %x1 = arith.addi %x, %c1 : i64
        %y1 = arith.addi %y, %c1 : i64
        %j1 = func.call @next_is(%st, %c0, %x) : (!llvm.ptr, i64, i64) -> i1
        %j2 = func.call @next_is(%st, %x1, %y) : (!llvm.ptr, i64, i64) -> i1
        %nx:2 = func.call @next_id(%st, %y1) : (!llvm.ptr, i64) -> (i64, i64)
        %j3 = arith.cmpi eq, %nx#0, %enoent : i64
        %j4 = func.call @refs_ok(%st, %cm1) : (!llvm.ptr, i64) -> i1
        %j12 = arith.andi %j1, %j2 : i1
        %j123 = arith.andi %j12, %j3 : i1
        %j = arith.andi %j123, %j4 : i1
        %e6 = llvm.call @t_expect(%e5, %j, %c6) : (i64, i1, i64) -> i64
        // Durable, then a simulated power loss: everything is back.
        %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %oksy = arith.cmpi eq, %sy, %c0 : i64
        %e7 = llvm.call @t_expect(%e6, %oksy, %c7) : (i64, i1, i64) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %l = func.call @osnap_late(%st2, %x, %y, %s1, %s2, %exp, %exp2, %size, %seedc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          %bad = arith.cmpi ne, %e7, %c0 : i64
          %x2 = arith.select %bad, %e7, %l : i64
          scf.yield %x2 : i64
        } else {
          scf.yield %c8 : i64
        }
        llvm.call @free(%exp) : (!llvm.ptr) -> ()
        llvm.call @free(%exp2) : (!llvm.ptr) -> ()
        llvm.call @free(%wbuf) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c9 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- cleaner -------------------------------------------------------------------------
  func.func @test_store_clean() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %size = arith.constant 262144 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %c256 = arith.constant 256 : i64
        %ids = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
        %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        // 24 objects of 256 KiB (random and LZ4-compressible), then three
        // rounds of rewriting the random ones: most early segments end up
        // nearly dead.
        scf.for %i = %c0 to %c24 step %c1 : i64 {
          %kind = arith.remui %i, %c2 : i64
          %id = func.call @mk(%st, %c0, %size, %i, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %io = arith.shli %i, %c3 : i64
          %ae29 = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %id, %ae29 {alignment = 1 : i64} : i64, !llvm.ptr
        }
        %sy0 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        scf.for %round = %c1 to %c4 step %c1 : i64 {
          scf.for %i = %c0 to %c24 step %c2 : i64 {
            %io = arith.shli %i, %c3 : i64
            %ae22 = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %id = llvm.load %ae22 {alignment = 1 : i64} : !llvm.ptr -> i64
            %c100 = arith.constant 100 : i64
            %rs = arith.muli %round, %c100 : i64
            %seed = arith.addi %rs, %i : i64
            llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            %w = llvm.call @obj_write(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          }
          %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        }
        %free0 = llvm.call @store_stat(%st, %c2) : (!llvm.ptr, i64) -> i64
        // Segment allocation and the free-space summary: the shard took
        // its segments through batched refills, writers leave a reserve of
        // one segment (one shard), the victim bins hold reclaimable bytes.
        %k50 = arith.constant 50 : i64
        %k49 = arith.constant 49 : i64
        %k52 = arith.constant 52 : i64
        %refills = llvm.call @store_stat(%st, %k50) : (!llvm.ptr, i64) -> i64
        %reserve = llvm.call @store_stat(%st, %k49) : (!llvm.ptr, i64) -> i64
        %reclaim = llvm.call @store_stat(%st, %k52) : (!llvm.ptr, i64) -> i64
        %sa1 = arith.cmpi sgt, %refills, %c0 : i64
        %sa2 = arith.cmpi eq, %reserve, %c1 : i64
        %sa3 = arith.cmpi sgt, %reclaim, %c0 : i64
        %sa12 = arith.andi %sa1, %sa2 : i1
        %sa = arith.andi %sa12, %sa3 : i1
        llvm.call @store_set_cold_age(%st, %c0) : (!llvm.ptr, i64) -> ()
        %n = llvm.call @store_clean(%st, %c10) : (!llvm.ptr, i64) -> i64
        %sy1 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %free1 = llvm.call @store_stat(%st, %c2) : (!llvm.ptr, i64) -> i64
        %rec = llvm.call @store_stat(%st, %c12) : (!llvm.ptr, i64) -> i64
        %mcl = llvm.mlir.addressof @m_clean : !llvm.ptr
        llvm.call @stt_say(%mcl, %n) : (!llvm.ptr, i64) -> ()
        %mrc = llvm.mlir.addressof @m_recomp : !llvm.ptr
        llvm.call @stt_say(%mrc, %rec) : (!llvm.ptr, i64) -> ()
        %okn = arith.cmpi sgt, %n, %c1 : i64
        %e1 = llvm.call @t_expect(%c0, %okn, %c2) : (i64, i1, i64) -> i64
        %okf = arith.cmpi ugt, %free1, %free0 : i64
        %e2 = llvm.call @t_expect(%e1, %okf, %c3) : (i64, i1, i64) -> i64
        %okr = arith.cmpi sgt, %rec, %c0 : i64
        %e3a = llvm.call @t_expect(%e2, %okr, %c4) : (i64, i1, i64) -> i64
        %c7 = arith.constant 7 : i64
        %e3b = llvm.call @t_expect(%e3a, %sa, %c7) : (i64, i1, i64) -> i64
        // Every relocation read came from the memory reserve (one buffer
        // per parallel relocation of the one shard's waves: the compress
        // width, every CPU by default, at most @MRES_MAX), and every buffer
        // went back.
        %k53 = arith.constant 53 : i64
        %k54 = arith.constant 54 : i64
        %k56 = arith.constant 56 : i64
        %mheld = llvm.call @store_stat(%st, %k53) : (!llvm.ptr, i64) -> i64
        %muses = llvm.call @store_stat(%st, %k54) : (!llvm.ptr, i64) -> i64
        %mfree = llvm.call @store_stat(%st, %k56) : (!llvm.ptr, i64) -> i64
        %cgm = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %ncm = llvm.load %cgm : !llvm.ptr -> i64
        %mmax = layout.constant @MRES_MAX
        %wantm = arith.minui %ncm, %mmax : i64
        %mr1 = arith.cmpi eq, %mheld, %wantm : i64
        %mr2 = arith.cmpi sgt, %muses, %c0 : i64
        %mr3 = arith.cmpi eq, %mfree, %mheld : i64
        %mr12 = arith.andi %mr1, %mr2 : i1
        %mr = arith.andi %mr12, %mr3 : i1
        %c8 = arith.constant 8 : i64
        %e3 = llvm.call @t_expect(%e3b, %mr, %c8) : (i64, i1, i64) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %e4 = scf.for %i = %c0 to %c24 step %c1 iter_args(%err = %e3) -> (i64) : i64 {
            %io = arith.shli %i, %c3 : i64
            %ae23 = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %id = llvm.load %ae23 {alignment = 1 : i64} : !llvm.ptr -> i64
            %kind = arith.remui %i, %c2 : i64
            %odd = arith.cmpi ne, %kind, %c0 : i64
            %c300 = arith.constant 300 : i64
            %last = arith.addi %c300, %i : i64
            %seed = arith.select %odd, %i, %last : i64
            %h = func.call @holds(%st2, %id, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i1
            %c5 = arith.constant 5 : i64
            %x = llvm.call @t_expect(%err, %h, %c5) : (i64, i1, i64) -> i64
            scf.yield %x : i64
          }
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          scf.yield %e4 : i64
        } else {
          %c6 = arith.constant 6 : i64
          scf.yield %c6 : i64
        }
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // Summary-driven cleaning after a remount (the summaries come from the
  // mount walk, so they list what still lives in each segment): 12
  // objects and a collection entry committed first put the first tree
  // nodes behind their extents; 28 more objects follow; rewriting the
  // first 12 leaves their segments mostly dead.  One cleaner pass examines
  // only its victims' summaries (far fewer entries than the extents in the
  // store), shadows the tree node still living there and empties the
  // segment; every object and the collection entry read back, before and
  // after another remount.
  func.func @test_store_clean_summary() -> i64 {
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
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %coll = arith.constant 5 : i64
    %ckey = arith.constant 7 : i64
    %size = arith.constant 262144 : i64
    %true = arith.constant true
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %nb = arith.muli %c40, %c8 : i64
        %ids = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
        %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        scf.for %i = %c0 to %c12 step %c1 : i64 {
          %id = func.call @mk(%st, %c0, %size, %i, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %id, %ip : i64, !llvm.ptr
        }
        %id0 = llvm.load %ids : !llvm.ptr -> i64
        %cp = llvm.call @coll_put(%st, %c0, %coll, %ckey, %id0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %sy0 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        scf.for %i = %c12 to %c40 step %c1 : i64 {
          %id = func.call @mk(%st, %c0, %size, %i, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %id, %ip : i64, !llvm.ptr
        }
        %sy1 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %wr = scf.for %i = %c0 to %c12 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %id = llvm.load %ip : !llvm.ptr -> i64
          %seed = arith.addi %c100, %i : i64
          llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %w = llvm.call @obj_write(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %bad = arith.cmpi ne, %w, %size : i64
          %b = arith.extui %bad : i1 to i64
          %acc2 = arith.addi %acc, %b : i64
          scf.yield %acc2 : i64
        }
        %sy2 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %s01 = arith.ori %sy0, %sy1 : i64
        %s012 = arith.ori %s01, %sy2 : i64
        %w0 = arith.ori %s012, %wr : i64
        %w1 = arith.ori %w0, %cp : i64
        %okw = arith.cmpi eq, %w1, %c0 : i64
        %e1 = llvm.call @t_expect(%c0, %okw, %c2) : (i64, i1, i64) -> i64
        %m = llvm.call @stt_remount(%st, %true, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %seen0 = llvm.call @store_stat(%st2, %c16) : (!llvm.ptr, i64) -> i64
          %moved0 = llvm.call @store_stat(%st2, %c17) : (!llvm.ptr, i64) -> i64
          // Live bytes per segment before the pass.
          %nseg = llvm.call @store_stat(%st2, %c3) : (!llvm.ptr, i64) -> i64
          %lb = arith.muli %nseg, %c8 : i64
          %before = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
          scf.for %q = %c0 to %nseg step %c1 : i64 {
            %lq = llvm.call @store_seg_live(%st2, %q) : (!llvm.ptr, i64) -> i64
            %bq = llvm.getelementptr %before[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %lq, %bq : i64, !llvm.ptr
          }
          %n = llvm.call @store_clean(%st2, %c1) : (!llvm.ptr, i64) -> i64
          %sy3 = llvm.call @store_sync(%st2) : (!llvm.ptr) -> i64
          %seen1 = llvm.call @store_stat(%st2, %c16) : (!llvm.ptr, i64) -> i64
          %moved1 = llvm.call @store_stat(%st2, %c17) : (!llvm.ptr, i64) -> i64
          // Segments that held live bytes and hold none now.
          %emptied = scf.for %q = %c0 to %nseg step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
            %bq = llvm.getelementptr %before[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %lb0 = llvm.load %bq : !llvm.ptr -> i64
            %la = llvm.call @store_seg_live(%st2, %q) : (!llvm.ptr, i64) -> i64
            %had = arith.cmpi sgt, %lb0, %c0 : i64
            %gone = arith.cmpi eq, %la, %c0 : i64
            %hg = arith.andi %had, %gone : i1
            %one = arith.extui %hg : i1 to i64
            %acc2 = arith.addi %acc, %one : i64
            scf.yield %acc2 : i64
          }
          llvm.call @free(%before) : (!llvm.ptr) -> ()
          %mcl = llvm.mlir.addressof @m_clean : !llvm.ptr
          llvm.call @stt_say(%mcl, %n) : (!llvm.ptr, i64) -> ()
          %msum = llvm.mlir.addressof @m_summary : !llvm.ptr
          %examined = arith.subi %seen1, %seen0 : i64
          llvm.call @stt_say(%msum, %examined) : (!llvm.ptr, i64) -> ()
          // One pass: its victims (up to @CLEAN_VICTIMS segments).
          %okn0 = arith.cmpi sge, %n, %c1 : i64
          %oksy = arith.cmpi eq, %sy3, %c0 : i64
          %okn = arith.andi %okn0, %oksy : i1
          %e2 = llvm.call @t_expect(%e1, %okn, %c3) : (i64, i1, i64) -> i64
          %okx0 = arith.cmpi sgt, %examined, %c0 : i64
          %okx1 = arith.cmpi slt, %examined, %c120 : i64
          %okx = arith.andi %okx0, %okx1 : i1
          %e3 = llvm.call @t_expect(%e2, %okx, %c4) : (i64, i1, i64) -> i64
          %okm = arith.cmpi sgt, %moved1, %moved0 : i64
          %e4 = llvm.call @t_expect(%e3, %okm, %c5) : (i64, i1, i64) -> i64
          %okf = arith.cmpi sge, %emptied, %c1 : i64
          %e5 = llvm.call @t_expect(%e4, %okf, %c6) : (i64, i1, i64) -> i64
          %e6 = func.call @clean_summary_check(%st2, %ids, %e5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %m2 = llvm.call @stt_remount(%st2, %true, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
          %m2ok = arith.cmpi eq, %m2, %c0 : i64
          %r4 = scf.if %m2ok -> (i64) {
            %st3 = llvm.load %out : !llvm.ptr -> !llvm.ptr
            %e7 = func.call @clean_summary_check(%st3, %ids, %e6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %u = llvm.call @store_unmount(%st3, %true) : (!llvm.ptr, i1) -> i64
            scf.yield %e7 : i64
          } else {
            scf.yield %c9 : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %c7 : i64
        }
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }
  // Objects of test_store_clean_summary (seed 100 + i for the rewritten
  // first 12, i for the rest) and its collection entry.
  func.func private @clean_summary_check(%st: !llvm.ptr, %ids: !llvm.ptr, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %coll = arith.constant 5 : i64
    %ckey = arith.constant 7 : i64
    %size = arith.constant 262144 : i64
    %e = scf.for %i = %c0 to %c40 step %c1 iter_args(%err = %acc) -> (i64) : i64 {
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %early = arith.cmpi ult, %i, %c12 : i64
      %s100 = arith.addi %c100, %i : i64
      %seed = arith.select %early, %s100, %i : i64
      %h = func.call @holds(%st, %id, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %x = llvm.call @t_expect(%err, %h, %c8) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    %id0 = llvm.load %ids : !llvm.ptr -> i64
    %g = llvm.call @coll_get(%st, %c0, %coll, %ckey) : (!llvm.ptr, i64, i64, i64) -> i64
    %okg = arith.cmpi eq, %g, %id0 : i64
    %c10 = arith.constant 10 : i64
    %r = llvm.call @t_expect(%e, %okg, %c10) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // ---- concurrency ----------------------------------------------------------------------
  // Worker context: @stt_worker (guest/layout/store_test.mlir).
  func.func private @worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c4000 = arith.constant 4000 : i64
    %c9000 = arith.constant 9000 : i64
    %st = layout.load %cx, @stt_worker::@store : !llvm.ptr -> !llvm.ptr
    %w = layout.load %cx, @stt_worker::@index : !llvm.ptr -> i64
    %idp = layout.load %cx, @stt_worker::@ids : !llvm.ptr -> i64
    %ids = llvm.inttoptr %idp : i64 to !llvm.ptr
    %e = scf.for %i = %c0 to %c32 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %wi = arith.addi %w, %i : i64
      %shard = arith.remui %wi, %c4 : i64
      %w1000 = arith.muli %w, %c4000 : i64
      %seed = arith.addi %w1000, %i : i64
      %k = arith.remui %i, %c3 : i64
      %i9 = arith.muli %i, %c9000 : i64
      %size = arith.addi %i9, %c5 : i64
      %id = func.call @mk(%st, %shard, %size, %seed, %k) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %w32 = arith.muli %w, %c32 : i64
      %slot = arith.addi %w32, %i : i64
      %ae30 = llvm.getelementptr %ids[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ae30 {alignment = 1 : i64} : i64, !llvm.ptr
      %h = func.call @holds(%st, %id, %size, %seed, %k) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %m8 = arith.remui %i, %c8 : i64
      %commit = arith.cmpi eq, %m8, %c0 : i64
      %cr = scf.if %commit -> (i64) {
        %x = data.cow_commit %st, %shard
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %okc = arith.cmpi eq, %cr, %c0 : i64
      %ok = arith.andi %h, %okc : i1
      %c2 = arith.constant 2 : i64
      %x2 = llvm.call @t_expect(%err, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %x2 : i64
    }
    layout.store %e, %cx, @stt_worker::@result : i64, !llvm.ptr
    return %e : i64
  }
  func.func @test_store_parallel() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c4000 = arith.constant 4000 : i64
    %c9000 = arith.constant 9000 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %cpus = llvm.load %cg : !llvm.ptr -> i64
        %nw = arith.maxui %cpus, %c4 : i64
        %idbytes = arith.muli %nw, %c32 : i64
        %idb8 = arith.shli %idbytes, %c3 : i64
        %ids = llvm.call @alloc_zeroed(%idb8) : (i64) -> !llvm.ptr
        %idi = llvm.ptrtoint %ids : !llvm.ptr to i64
        %cxsz = layout.size @stt_worker
        %cxb = arith.muli %nw, %cxsz : i64
        %cxs = llvm.call @alloc_zeroed(%cxb) : (i64) -> !llvm.ptr
        %tasks = llvm.call @alloc_zeroed(%cxb) : (i64) -> !llvm.ptr
        scf.for %w = %c0 to %nw step %c1 : i64 {
          %cx = llvm.getelementptr %cxs[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
          layout.store %st, %cx, @stt_worker::@store : !llvm.ptr, !llvm.ptr
          layout.store %w, %cx, @stt_worker::@index : i64, !llvm.ptr
          layout.store %idi, %cx, @stt_worker::@ids : i64, !llvm.ptr
          %t = work.spawn @worker(%cx) io
          %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
        }
        %e1 = scf.for %w = %c0 to %nw step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
          %x = work.join %t
          %ok = arith.cmpi eq, %x, %c0 : i64
          %c2 = arith.constant 2 : i64
          %e = llvm.call @t_expect(%err, %ok, %c2) : (i64, i1, i64) -> i64
          scf.yield %e : i64
        }
        %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %total = arith.muli %nw, %c32 : i64
          %n = llvm.call @store_objects(%st2) : (!llvm.ptr) -> i64
          %okn = arith.cmpi eq, %n, %total : i64
          %e2 = llvm.call @t_expect(%e1, %okn, %c3) : (i64, i1, i64) -> i64
          %e3 = scf.for %w = %c0 to %nw step %c1 iter_args(%err = %e2) -> (i64) : i64 {
            %e4 = scf.for %i = %c0 to %c32 step %c1 iter_args(%err2 = %err) -> (i64) : i64 {
              %w1000 = arith.muli %w, %c4000 : i64
              %seed = arith.addi %w1000, %i : i64
              %k = arith.remui %i, %c3 : i64
              %i9 = arith.muli %i, %c9000 : i64
              %size = arith.addi %i9, %c5 : i64
              %w32 = arith.muli %w, %c32 : i64
              %slot = arith.addi %w32, %i : i64
              %ae24 = llvm.getelementptr %ids[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %id = llvm.load %ae24 {alignment = 1 : i64} : !llvm.ptr -> i64
              %h = func.call @holds(%st2, %id, %size, %seed, %k) : (!llvm.ptr, i64, i64, i64, i64) -> i1
              %c4b = arith.constant 4 : i64
              %x = llvm.call @t_expect(%err2, %h, %c4b) : (i64, i1, i64) -> i64
              scf.yield %x : i64
            }
            scf.yield %e4 : i64
          }
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          scf.yield %e3 : i64
        } else {
          scf.yield %c5 : i64
        }
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
        llvm.call @free(%cxs) : (!llvm.ptr) -> ()
        llvm.call @free(%tasks) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- metadata on virtio-pmem ----------------------------------------------------------
  // The u64 at pmem window offset off, read under a pmem reference (0
  // without a device).
  func.func private @pm_word(%off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @pmem_get(%off, %c8) : (i64, i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %p, %null : !llvm.ptr
    %v = scf.if %got -> (i64) {
      %x = llvm.load %p : !llvm.ptr -> i64
      llvm.call @pmem_put() : () -> ()
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v : i64
  }
  func.func @test_store_pmem() -> i64 attributes {test.cases = "store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %mib = arith.constant 1048576 : i64
    %c2mib = arith.constant 2097152 : i64
    %c4096 = arith.constant 4096 : i64
    %c100000 = arith.constant 100000 : i64
    %magic = arith.constant 3550334381922136146 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %pms = llvm.call @pmem_size() : () -> i64
    %small = arith.cmpi ult, %pms, %c2mib : i64
    %skip = arith.ori %none, %small : i1
    %r = scf.if %skip -> (i64) {
      %wnone = llvm.mlir.addressof @m_none : !llvm.ptr
      %wpmem = llvm.mlir.addressof @m_nopmem : !llvm.ptr
      %why = llvm.select %none, %wnone, %wpmem : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      // The window [1 MiB, size) leaves the pmem test's pages (the first
      // 8 KiB) alone.
      %len = arith.subi %pms, %mib : i64
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %mib, %len, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %a = func.call @mk(%st, %c0, %c100000, %c5, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %b = func.call @mk(%st, %c1, %c4096, %c6, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        // The live superblocks are in the pmem window.
        %m0 = func.call @pm_word(%mib) : (i64) -> i64
        %w1 = arith.addi %mib, %c4096 : i64
        %m1 = func.call @pm_word(%w1) : (i64) -> i64
        %h0 = arith.cmpi eq, %m0, %magic : i64
        %h1 = arith.cmpi eq, %m1, %magic : i64
        %hm = arith.ori %h0, %h1 : i1
        %oksy = arith.cmpi eq, %sy, %c0 : i64
        %ok1 = arith.andi %hm, %oksy : i1
        %e1 = llvm.call @t_expect(%c0, %ok1, %c2) : (i64, i1, i64) -> i64
        // An uncommitted object, then a remount without sync (power loss
        // before the commit): the committed objects stay, it is gone.
        %cid = func.call @mk(%st, %c1, %c4096, %c4, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %fl = arith.constant false
        %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %mok = arith.cmpi eq, %m, %c0 : i64
        %r3 = scf.if %mok -> (i64) {
          %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %ha = func.call @holds(%st2, %a, %c100000, %c5, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          %hb = func.call @holds(%st2, %b, %c4096, %c6, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          %hab = arith.andi %ha, %hb : i1
          %e2 = llvm.call @t_expect(%e1, %hab, %c3) : (i64, i1, i64) -> i64
          %sz = llvm.call @obj_size(%st2, %cid) : (!llvm.ptr, i64) -> i64
          %enoent = arith.constant -2 : i64
          %absent = arith.cmpi eq, %sz, %enoent : i64
          %created = arith.cmpi sgt, %cid, %c0 : i64
          %okc = arith.andi %absent, %created : i1
          %e3 = llvm.call @t_expect(%e2, %okc, %c4) : (i64, i1, i64) -> i64
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
          %oku = arith.cmpi eq, %u, %c0 : i64
          %e4 = llvm.call @t_expect(%e3, %oku, %c5) : (i64, i1, i64) -> i64
          scf.yield %e4 : i64
        } else {
          scf.yield %c6 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- id iteration --------------------------------------------------------------
  // (result, id) of obj_next from `from`.
  func.func private @next_id(%st: !llvm.ptr, %from: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %p = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %cm1, %p : i64, !llvm.ptr
    %r = llvm.call @obj_next(%st, %from, %p) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %r, %v : i64, i64
  }
  func.func private @next_is(%st: !llvm.ptr, %from: i64, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %r:2 = func.call @next_id(%st, %from) : (!llvm.ptr, i64) -> (i64, i64)
    %ok = arith.cmpi eq, %r#0, %c0 : i64
    %same = arith.cmpi eq, %r#1, %want : i64
    %b = arith.andi %ok, %same : i1
    return %b : i1
  }
  func.func @test_store_obj_next() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c56 = arith.constant 56 : i64
    %enoent = arith.constant -2 : i64
    %dev = func.call @disk() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %c10 = arith.constant 10 : i64
        %c100 = arith.constant 100 : i64
        %c70000 = arith.constant 70000 : i64
        %c5 = arith.constant 5 : i64
        %a = func.call @mk(%st, %c0, %c10, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %b = func.call @mk(%st, %c1, %c100, %c2, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %c = func.call @mk(%st, %c1, %c70000, %c3, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %d = func.call @mk(%st, %c3, %c5, %c4, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %e = func.call @mk(%st, %c1, %c3, %c5, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %del = llvm.call @obj_delete(%st, %b) : (!llvm.ptr, i64) -> i64
        %okdel = arith.cmpi eq, %del, %c0 : i64
        %e1 = llvm.call @t_expect(%c0, %okdel, %c2) : (i64, i1, i64) -> i64
        // Walk from 0: a, c, e (shard 1 by sequence, b deleted), d.
        %x1 = func.call @next_is(%st, %c0, %a) : (!llvm.ptr, i64, i64) -> i1
        %e2 = llvm.call @t_expect(%e1, %x1, %c3) : (i64, i1, i64) -> i64
        %a1 = arith.addi %a, %c1 : i64
        %x2 = func.call @next_is(%st, %a1, %c) : (!llvm.ptr, i64, i64) -> i1
        %e3 = llvm.call @t_expect(%e2, %x2, %c4) : (i64, i1, i64) -> i64
        %cc1 = arith.addi %c, %c1 : i64
        %x3 = func.call @next_is(%st, %cc1, %e) : (!llvm.ptr, i64, i64) -> i1
        %c6 = arith.constant 6 : i64
        %e4 = llvm.call @t_expect(%e3, %x3, %c6) : (i64, i1, i64) -> i64
        %ee1 = arith.addi %e, %c1 : i64
        %x4 = func.call @next_is(%st, %ee1, %d) : (!llvm.ptr, i64, i64) -> i1
        %c7 = arith.constant 7 : i64
        %e5 = llvm.call @t_expect(%e4, %x4, %c7) : (i64, i1, i64) -> i64
        %d1 = arith.addi %d, %c1 : i64
        %rend:2 = func.call @next_id(%st, %d1) : (!llvm.ptr, i64) -> (i64, i64)
        %x5 = arith.cmpi eq, %rend#0, %enoent : i64
        %c8 = arith.constant 8 : i64
        %e6 = llvm.call @t_expect(%e5, %x5, %c8) : (i64, i1, i64) -> i64
        // A live id is its own successor; an empty shard is skipped; the
        // deleted id leads to the next one.
        %x6 = func.call @next_is(%st, %c, %c) : (!llvm.ptr, i64, i64) -> i1
        %c9 = arith.constant 9 : i64
        %e7 = llvm.call @t_expect(%e6, %x6, %c9) : (i64, i1, i64) -> i64
        %s2 = arith.shli %c2, %c56 : i64
        %x7 = func.call @next_is(%st, %s2, %d) : (!llvm.ptr, i64, i64) -> i1
        %c10b = arith.constant 10 : i64
        %e8 = llvm.call @t_expect(%e7, %x7, %c10b) : (i64, i1, i64) -> i64
        %x8 = func.call @next_is(%st, %b, %c) : (!llvm.ptr, i64, i64) -> i1
        %c11 = arith.constant 11 : i64
        %e9 = llvm.call @t_expect(%e8, %x8, %c11) : (i64, i1, i64) -> i64
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        %oku = arith.cmpi eq, %u, %c0 : i64
        %c12 = arith.constant 12 : i64
        %e10 = llvm.call @t_expect(%e9, %oku, %c12) : (i64, i1, i64) -> i64
        scf.yield %e10 : i64
      } else {
        scf.yield %c1 : i64
      }
      %rep = func.call @report(%r2) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }
  // Head-table accesses of a workload over 3 x @HEADS_MAX objects (rank
  // r = floor(N^u) - 1 for uniform u: the Zipf distribution of exponent 1,
  // ranks spread over the objects by a multiplicative permutation), and
  // the same with a sequential pass over 64 objects after every 256
  // accesses: misses per 10000 accesses (st_heads_stat), deterministic for
  // a replacement policy.
  func.func private @heads_run(%st: !llvm.ptr, %ids: !llvm.ptr, %n: i64, %scan: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %c7919 = arith.constant 7919 : i64
    %c10000 = arith.constant 10000 : i64
    %acc = arith.constant 200000 : i64
    %two53 = arith.constant 1.1102230246251565e-16 : f64
    %fn = arith.uitofp %n : i64 to f64
    %lnn = math.log %fn : f64
    %h0 = llvm.call @st_heads_stat(%st, %c1) : (!llvm.ptr, i64) -> i64
    %m0 = llvm.call @st_heads_stat(%st, %c2) : (!llvm.ptr, i64) -> i64
    %sc = scf.for %j = %c0 to %acc step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
      %x = llvm.call @mix64(%j) : (i64) -> i64
      %x53 = arith.shrui %x, %c11 : i64
      %fx = arith.uitofp %x53 : i64 to f64
      %u = arith.mulf %fx, %two53 : f64
      %e = arith.mulf %u, %lnn : f64
      %p = math.exp %e : f64
      %ri = arith.fptoui %p : f64 to i64
      %r1 = arith.subi %ri, %c1 : i64
      %r = arith.minui %r1, %n : i64
      %rm = arith.remui %r, %n : i64
      %perm = arith.muli %rm, %c7919 : i64
      %idx = arith.remui %perm, %n : i64
      %ip = llvm.getelementptr %ids[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %oid = llvm.load %ip : !llvm.ptr -> i64
      %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
      %low = arith.andi %j, %c255 : i64
      %edge = arith.cmpi eq, %low, %c255 : i64
      %doscan = arith.andi %edge, %scan : i1
      %pos2 = scf.if %doscan -> (i64) {
        %q = scf.for %k = %c0 to %c64 step %c1 iter_args(%a = %pos) -> (i64) : i64 {
          %sp = llvm.getelementptr %ids[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %so = llvm.load %sp : !llvm.ptr -> i64
          %ss = llvm.call @obj_size(%st, %so) : (!llvm.ptr, i64) -> i64
          %a1 = arith.addi %a, %c1 : i64
          %a2 = arith.remui %a1, %n : i64
          scf.yield %a2 : i64
        }
        scf.yield %q : i64
      } else {
        scf.yield %pos : i64
      }
      scf.yield %pos2 : i64
    }
    %h1 = llvm.call @st_heads_stat(%st, %c1) : (!llvm.ptr, i64) -> i64
    %m1 = llvm.call @st_heads_stat(%st, %c2) : (!llvm.ptr, i64) -> i64
    %dh = arith.subi %h1, %h0 : i64
    %dm = arith.subi %m1, %m0 : i64
    %all = arith.addi %dh, %dm : i64
    %some = arith.cmpi ugt, %all, %c0 : i64
    %all1 = arith.maxui %all, %c1 : i64
    %mk = arith.muli %dm, %c10000 : i64
    %per = arith.divui %mk, %all1 : i64
    %cm1 = arith.constant -1 : i64
    %r = arith.select %some, %per, %cm1 : i64
    return %r : i64
  }
  func.func @test_store_heads_policy() -> i64 attributes {test.cases = "store", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %hm = layout.constant @HEADS_MAX
        %n = arith.muli %hm, %c3 : i64
        %nb = arith.muli %n, %c8 : i64
        %ids = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
        %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
          %o = llvm.call @obj_create(%st, %c0, %z, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %o, %ip : i64, !llvm.ptr
          %neg = arith.cmpi slt, %o, %c0 : i64
          %one = arith.extui %neg : i1 to i64
          %b2 = arith.addi %b, %one : i64
          scf.yield %b2 : i64
        }
        %f0 = arith.constant false
        %t0 = arith.constant true
        %mz = func.call @heads_run(%st, %ids, %n, %f0) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
        %ms = func.call @heads_run(%st, %ids, %n, %t0) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
        %mzm = llvm.mlir.addressof @m_hzipf : !llvm.ptr
        llvm.call @stt_say(%mzm, %mz) : (!llvm.ptr, i64) -> ()
        %msm = llvm.mlir.addressof @m_hscan : !llvm.ptr
        llvm.call @stt_say(%msm, %ms) : (!llvm.ptr, i64) -> ()
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
        %u = llvm.call @store_unmount(%st, %t0) : (!llvm.ptr, i1) -> i64
        %e1 = llvm.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
        %okz = arith.cmpi sge, %mz, %c0 : i64
        %oks = arith.cmpi sge, %ms, %c0 : i64
        %ok = arith.andi %okz, %oks : i1
        %e2 = llvm.call @t_expect(%e1, %ok, %c2) : (i64, i1, i64) -> i64
        scf.yield %e2 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Node read callback that always fails (test_store_lag_retry).
  func.func private @lr_fail_read(%ctx: !llvm.ptr, %a: i64, %buf: !llvm.ptr) -> i64 {
    %eio = arith.constant -5 : i64
    return %eio : i64
  }
  func.func @test_store_lag_retry() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %cmax = arith.constant -1 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %o = llvm.call @obj_create(%st0, %c0, %z, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %sy = llvm.call @store_sync(%st0) : (!llvm.ptr) -> i64
        %t = arith.constant true
        %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
        %ti = layout.constant @TREE_SIDX
        %tr = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
        %osz = layout.size @bpt_ops
        %fake = llvm.call @alloc(%osz) : (i64) -> !llvm.ptr
        // The index tree reloaded from its root (no node resident) and
        // read through the failing callback.
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %root = layout.load %tr, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
        %ra = layout.load %root, @bpt_node::@addr : !llvm.ptr -> i64
        llvm.call @bpt_clear(%tr) : (!llvm.ptr) -> ()
        %ld = llvm.call @bpt_load(%tr, %ra) : (!llvm.ptr, i64) -> i64
        %ops0 = layout.load %tr, @bpt_tree::@ops : !llvm.ptr -> !llvm.ptr
        %cp = llvm.call @memcpy(%fake, %ops0, %osz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %fr = work.fn_addr @lr_fail_read
        layout.store %fr, %fake, @bpt_ops::@read : !llvm.ptr, !llvm.ptr
        layout.store %fake, %tr, @bpt_tree::@ops : !llvm.ptr, !llvm.ptr
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        // A head change (no extent: growing an empty object).
        %tg = llvm.call @obj_truncate(%st, %o, %c100) : (!llvm.ptr, i64, i64) -> i64
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %a1 = llvm.call @st_lag_apply(%sh) : (!llvm.ptr) -> i64
        %q = layout.addr %sh, @shard::@lag : !llvm.ptr
        %n1 = layout.load %q, @pvec::@n atomic monotonic : !llvm.ptr -> i64
        layout.store %ops0, %tr, @bpt_tree::@ops : !llvm.ptr, !llvm.ptr
        %a2 = llvm.call @st_lag_apply(%sh) : (!llvm.ptr) -> i64
        %n2 = layout.load %q, @pvec::@n atomic monotonic : !llvm.ptr -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        llvm.call @free(%fake) : (!llvm.ptr) -> ()
        %oids = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
        %times = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
        %nv = llvm.call @view_by_time(%st, %c0, %cmax, %oids, %times, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %o0 = llvm.load %oids : !llvm.ptr -> i64
        %f0 = arith.constant false
        %u = llvm.call @store_unmount(%st, %f0) : (!llvm.ptr, i1) -> i64
        %pre = arith.ori %sy, %rm : i64
        %pre2 = arith.ori %pre, %ld : i64
        %pre3 = arith.ori %pre2, %tg : i64
        %e1 = llvm.call @t_expect_eq(%c0, %pre3, %c0, %c1) : (i64, i64, i64, i64) -> i64
        %ok1 = arith.cmpi slt, %a1, %c0 : i64
        %e2 = llvm.call @t_expect(%e1, %ok1, %c2) : (i64, i1, i64) -> i64
        %ok3 = arith.cmpi sge, %n1, %c1 : i64
        %e3 = llvm.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
        %ok4 = arith.cmpi sge, %a2, %c1 : i64
        %e4 = llvm.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
        %e5 = llvm.call @t_expect_eq(%e4, %n2, %c0, %c5) : (i64, i64, i64, i64) -> i64
        %e6 = llvm.call @t_expect_eq(%e5, %nv, %c1, %c6) : (i64, i64, i64, i64) -> i64
        %e7 = llvm.call @t_expect_eq(%e6, %o0, %o, %c7) : (i64, i64, i64, i64) -> i64
        scf.yield %e7 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
