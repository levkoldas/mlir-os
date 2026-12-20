// Commit log and recovery invariants (store/store_log.mlir,
// store/store_sb.mlir, store/txn.mlir, store/crypt.mlir) on the scratch
// disk "r0store" (store case); without the disk the tests skip.
//
//   prepared_reuse  a PREPARED group on shards 0 and 1 (txn id T, no
//           decision) does not advance shard 1's durable frontier; after a
//           power loss shard 1's update is gone, and a later transaction
//           of the same coordinator on shards 0 and 2, which gets the same
//           id T, commits; after a second power loss shard 1 still holds
//           its old state (mount cleared the undecided PREPARED record, so
//           the later decision cannot apply it) while shards 0 and 2 hold
//           the transaction's bytes
//   rec_slot  after a commit the block reserved for the shard's next
//           commit record reads as zeros on the disk (the range write that
//           covers it carried no stale heap bytes: the freed 4 MiB blocks
//           the segment images reuse were filled with 0xA5 first)
//   crypt_inline  store_crypt_enable on a volume holding an inline object,
//           then a power loss: the inline extent was sealed durably, so
//           the locked volume refuses to read it (-EACCES) and the right
//           passphrase reads its bytes
//   apply_undo  an overwrite whose install fails part-way (a 100-byte
//           delta into chunk 0 installed, then chunk 1's new extent cannot
//           enter the fingerprint index: its tree's nodes read -EIO through
//           an injected read callback) undoes itself: objw_apply fails,
//           the object reads its old bytes, the reference counts audit
//           clean, the volume commits and the bytes survive a remount
//   scrub_device  a committed object's first block is overwritten on the
//           device while its segment's RAM image still holds the good
//           bytes, and an uncommitted object is appended: store_scrub
//           finds the damaged copy (store_stat 23 and 25 grow: it reads
//           the device, not the image) and skips the uncommitted extent
//           (store_stat 85 grows)
//   sync_bench  max(CPUs, 4) tasks at once: (a) 500 reader grace periods
//           each (st_rd_sync, no readers), (b) 100 commits each of a 512 B
//           overwrite of its own object (shard = task mod 4, store_commit);
//           prints ns per grace-period call and commits per second; then
//           (c) a cleaner pass right after store_sync (every commit
//           checkpointed): prints its FLUSH requests and time; then (d)
//           write amplification under a skewed overwrite load: 32 objects
//           of 128 KiB, 1000 overwrites of 64 KiB (9 in 10 to 4 hot
//           objects), a store_sync every 50: prints stored and relocated KiB
//           and (stored + relocated) / stored x 100 (docs/SPEC.md §13.7)
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("log test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("log test: failed check \00")
  llvm.mlir.global internal constant @pw("correct horse battery\00")
  llvm.mlir.global internal constant @m_gp("store rd_sync: tasks \00")
  llvm.mlir.global internal constant @m_gpns(" ns_per_call \00")
  llvm.mlir.global internal constant @m_cm(" commits_per_s \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_cl(" clean_pass flushes \00")
  llvm.mlir.global internal constant @m_clus(" us \00")
  llvm.func @cleaner_pass(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_wa("store wa: stored_kib \00")
  llvm.mlir.global internal constant @m_rel(" relocated_kib \00")
  llvm.mlir.global internal constant @m_wax(" wa_x100 \00")
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @st_rd_sync(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_ticket(!llvm.ptr, i64) -> i64
  llvm.func @store_frontier(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_crypt_enable(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_crypt_unlock(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @st_commit_group(!llvm.ptr, i64, i64, i64, i64, i1) -> i64
  llvm.func @st_raw_read(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @objw_prepare(!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, !llvm.ptr) -> i64
  llvm.func @objw_check(!llvm.ptr) -> i64
  llvm.func @objw_apply(!llvm.ptr) -> i64
  llvm.func @objw_free(!llvm.ptr)
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @bpt_clear(!llvm.ptr)
  llvm.func @bpt_load(!llvm.ptr, i64) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_dev_io(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @store_scrub(!llvm.ptr) -> i64
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func private @mk(%st: !llvm.ptr, %shard: i64, %size: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %shard, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // The 8-byte word at offset 0 of id, or -1.
  func.func private @word(%st: !llvm.ptr, %id: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %b = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @obj_read(%st, %id, %c0, %b, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v = llvm.load %b : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %n, %c8 : i64
    %r = arith.select %ok, %v, %cm1 : i64
    return %r : i64
  }
  // Shard i's durable frontier.
  func.func private @frontier(%st: !llvm.ptr, %i: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %fr = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @store_frontier(%st, %fr, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %fr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @report(%e: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%m, %e) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // ---- prepared_reuse ----------------------------------------------------------
  func.func private @prepared_body(%st: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %c8192 = arith.constant 8192 : i64
    %f = arith.constant false
    %t = arith.constant true
    %s1 = arith.constant 11 : i64
    %s2 = arith.constant 12 : i64
    %s3 = arith.constant 13 : i64
    %ida = func.call @mk(%st, %c1, %c4096, %s1) : (!llvm.ptr, i64, i64, i64) -> i64
    %idb = func.call @mk(%st, %c0, %c4096, %s2) : (!llvm.ptr, i64, i64, i64) -> i64
    %idc = func.call @mk(%st, %c2, %c4096, %s3) : (!llvm.ptr, i64, i64, i64) -> i64
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %e0 = llvm.call @t_expect_eq(%c0, %y, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Updates on shards 1 and 0, captured by a PREPARED group of txn T
    // (coordinator 0) whose decision is never written.
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %c4096, %s1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %wa = llvm.call @obj_write(%st, %ida, %c4096, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %wb = llvm.call @obj_write(%st, %idb, %c4096, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %e1 = llvm.call @t_expect_eq(%e0, %wa, %c4096, %c2) : (i64, i64, i64, i64) -> i64
    %f1a = func.call @frontier(%st, %c1) : (!llvm.ptr, i64) -> i64
    %txn = llvm.call @store_ticket(%st, %c0) : (!llvm.ptr, i64) -> i64
    %g = llvm.call @st_commit_group(%st, %c3, %c2, %txn, %c0, %t) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %g, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // Not durable before its decision.
    %f1b = func.call @frontier(%st, %c1) : (!llvm.ptr, i64) -> i64
    %c4 = arith.constant 4 : i64
    %e3 = llvm.call @t_expect_eq(%e2, %f1b, %f1a, %c4) : (i64, i64, i64, i64) -> i64
    // Power loss: the undecided group is dropped.
    %rm = llvm.call @stt_remount(%st, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %e4 = llvm.call @t_expect_eq(%e3, %rm, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %za = llvm.call @obj_size(%st2, %ida) : (!llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %e5 = llvm.call @t_expect_eq(%e4, %za, %c4096, %c6) : (i64, i64, i64, i64) -> i64
    // The coordinator's next transaction reuses id T (its chain ends where
    // it did before the group), on shards 0 and 2 only.
    %txn2 = llvm.call @store_ticket(%st2, %c0) : (!llvm.ptr, i64) -> i64
    %c7 = arith.constant 7 : i64
    %e6 = llvm.call @t_expect_eq(%e5, %txn2, %txn, %c7) : (i64, i64, i64, i64) -> i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %magic = arith.constant 81985529216486895 : i64
    llvm.store %magic, %v : i64, !llvm.ptr
    %tx = llvm.call @txn_begin(%st2) : (!llvm.ptr) -> !llvm.ptr
    %t1 = llvm.call @txn_write(%tx, %idb, %c0, %v, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %t2 = llvm.call @txn_write(%tx, %idc, %c0, %v, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %tc = llvm.call @txn_commit(%tx) : (!llvm.ptr) -> i64
    %t12 = arith.minsi %t1, %t2 : i64
    %tw = arith.minsi %t12, %tc : i64
    %e7 = llvm.call @t_expect_eq(%e6, %tw, %c0, %c8) : (i64, i64, i64, i64) -> i64
    // Power loss again: the transaction is durable, shard 1 unchanged.
    %rm2 = llvm.call @stt_remount(%st2, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %e8 = llvm.call @t_expect_eq(%e7, %rm2, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %st3 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %za2 = llvm.call @obj_size(%st3, %ida) : (!llvm.ptr, i64) -> i64
    %c10 = arith.constant 10 : i64
    %e9 = llvm.call @t_expect_eq(%e8, %za2, %c4096, %c10) : (i64, i64, i64, i64) -> i64
    %wb2 = func.call @word(%st3, %idb) : (!llvm.ptr, i64) -> i64
    %wc2 = func.call @word(%st3, %idc) : (!llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %e10 = llvm.call @t_expect_eq(%e9, %wb2, %magic, %c11) : (i64, i64, i64, i64) -> i64
    %c12 = arith.constant 12 : i64
    %e11 = llvm.call @t_expect_eq(%e10, %wc2, %magic, %c12) : (i64, i64, i64, i64) -> i64
    %zb = llvm.call @obj_size(%st3, %idb) : (!llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e12 = llvm.call @t_expect_eq(%e11, %zb, %c4096, %c13) : (i64, i64, i64, i64) -> i64
    %u = llvm.call @store_unmount(%st3, %t) : (!llvm.ptr, i1) -> i64
    return %e12 : i64
  }
  func.func @test_store_prepared_reuse() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c3, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %f, %c0 : i64
      %e = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %x = func.call @prepared_body(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %c100 = arith.constant 100 : i64
        scf.yield %c100 : i64
      }
      func.call @report(%e) : (i64) -> ()
      scf.yield %e : i64
    }
    return %r : i64
  }

  // ---- rec_slot ------------------------------------------------------------------
  func.func @test_store_rec_slot() -> i64 attributes {test.cases = "store", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %seg = arith.constant 4194304 : i64
    %pat = arith.constant -91 : i8
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %e0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // Segment-image-sized blocks full of 0xA5, freed for the images of
      // the segments the next commit opens.
      %blocks = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %b = llvm.call @alloc(%seg) : (i64) -> !llvm.ptr
        %bp = llvm.getelementptr %blocks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %b, %bp : !llvm.ptr, !llvm.ptr
        %has = llvm.icmp "ne" %b, %z : !llvm.ptr
        scf.if %has {
          %m = llvm.call @memset(%b, %pat, %seg) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        }
      }
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %bp = llvm.getelementptr %blocks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %b, %z : !llvm.ptr
        scf.if %has {
          llvm.call @free(%b) : (!llvm.ptr) -> ()
        }
      }
      %s5 = arith.constant 5 : i64
      %id = func.call @mk(%st, %c0, %c4096, %s5) : (!llvm.ptr, i64, i64, i64) -> i64
      %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
      %e1 = llvm.call @t_expect_eq(%e0, %cm, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
      %slot = layout.load %ws, @shard_state::@rec_addr : !llvm.ptr -> i64
      %blk = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %rd = llvm.call @st_raw_read(%dev, %slot, %blk, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @t_expect_eq(%e1, %rd, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %c512 = arith.constant 512 : i64
      %nz = scf.for %i = %c0 to %c512 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %blk[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %w = llvm.load %p : !llvm.ptr -> i64
        %o = arith.ori %acc, %w : i64
        scf.yield %o : i64
      }
      llvm.call @free(%blk) : (!llvm.ptr) -> ()
      %c4 = arith.constant 4 : i64
      %e3 = llvm.call @t_expect_eq(%e2, %nz, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      func.call @report(%e3) : (i64) -> ()
      scf.yield %e3 : i64
    }
    return %r : i64
  }

  // ---- crypt_inline --------------------------------------------------------------
  func.func @test_store_crypt_inline() -> i64 attributes {test.cases = "store", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %eacces = arith.constant -13 : i64
    %f = arith.constant false
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %e0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // 20 bytes: an inline extent (@INLINE_MAX 32).
      %s7 = arith.constant 7 : i64
      %id = func.call @mk(%st, %c0, %c20, %s7) : (!llvm.ptr, i64, i64, i64) -> i64
      %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %e1 = llvm.call @t_expect_eq(%e0, %y, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %pw = llvm.mlir.addressof @pw : !llvm.ptr
      %en = llvm.call @store_crypt_enable(%st, %pw, %c21) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @t_expect_eq(%e1, %en, %c0, %c3) : (i64, i64, i64, i64) -> i64
      // Power loss right after the enable.
      %rm = llvm.call @stt_remount(%st, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %e3 = llvm.call @t_expect_eq(%e2, %rm, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %buf = llvm.call @alloc(%c20) : (i64) -> !llvm.ptr
      %rl = llvm.call @obj_read(%st2, %id, %c0, %buf, %c20) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e4 = llvm.call @t_expect_eq(%e3, %rl, %eacces, %c5) : (i64, i64, i64, i64) -> i64
      %un = llvm.call @store_crypt_unlock(%st2, %pw, %c21) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ru = llvm.call @obj_read(%st2, %id, %c0, %buf, %c20) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @stt_check(%buf, %c0, %c20, %s7, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %okr = arith.cmpi eq, %ru, %c20 : i64
      %okc = arith.cmpi eq, %ck, %c0 : i64
      %oku = arith.cmpi eq, %un, %c0 : i64
      %q0 = arith.andi %okr, %okc : i1
      %q = arith.andi %q0, %oku : i1
      %e5 = llvm.call @t_expect(%e4, %q, %c6) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      func.call @report(%e5) : (i64) -> ()
      scf.yield %e5 : i64
    }
    return %r : i64
  }

  // ---- apply_undo ----------------------------------------------------------------
  // Node read callback that always fails.
  func.func private @undo_fail_read(%ctx: !llvm.ptr, %a: i64, %buf: !llvm.ptr) -> i64 {
    %eio = arith.constant -5 : i64
    return %eio : i64
  }
  // 0 when id's n bytes are content (seed, kind 0) from offset 0.
  func.func private @holds_all(%st: !llvm.ptr, %id: i64, %n: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %r = llvm.call @obj_read(%st, %id, %c0, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %r, %n : i64
    %x = scf.if %full -> (i64) {
      %k = llvm.call @stt_check(%buf, %c0, %n, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %x : i64
  }
  func.func private @undo_body(%st0: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %f = arith.constant false
    %size = arith.constant 131072 : i64
    %off = arith.constant 65436 : i64
    %len = arith.constant 65636 : i64
    %s1 = arith.constant 41 : i64
    %s2 = arith.constant 42 : i64
    %id = func.call @mk(%st0, %c0, %size, %s1) : (!llvm.ptr, i64, i64, i64) -> i64
    %y = llvm.call @store_sync(%st0) : (!llvm.ptr) -> i64
    // Remounted: every tree cold.
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %pre0 = arith.ori %y, %rm : i64
    %e0 = llvm.call @t_expect_eq(%c0, %pre0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %len, %s2, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %pr = llvm.call @objw_prepare(%st, %id, %off, %buf, %len, %f, %f, %pp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, !llvm.ptr) -> i64
    %plan = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    // The plan: chunk 0 a delta record (no fingerprint), chunk 1 a new
    // extent (indexed by fingerprint).
    %pcs = layout.load %plan, @objw_plan::@chunks : !llvm.ptr -> !llvm.ptr
    %k0 = layout.load %pcs, @pc::@kind : !llvm.ptr -> i64
    %pcsz = layout.size @pc
    %pc1 = llvm.getelementptr %pcs[%pcsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k1 = layout.load %pc1, @pc::@kind : !llvm.ptr -> i64
    %q0 = arith.cmpi eq, %pr, %c0 : i64
    %q1 = arith.cmpi eq, %k0, %c2 : i64
    %q2 = arith.cmpi eq, %k1, %c1 : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q = arith.andi %q01, %q2 : i1
    %e1 = llvm.call @t_expect(%e0, %q, %c2) : (i64, i1, i64) -> i64
    %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %ck = llvm.call @objw_check(%plan) : (!llvm.ptr) -> i64
    // The index tree reloaded from its root, read through a failing
    // callback.
    %ti = layout.constant @TREE_SIDX
    %tr = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %root = layout.load %tr, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %ra = layout.load %root, @bpt_node::@addr : !llvm.ptr -> i64
    llvm.call @bpt_clear(%tr) : (!llvm.ptr) -> ()
    %ld = llvm.call @bpt_load(%tr, %ra) : (!llvm.ptr, i64) -> i64
    %osz = layout.size @bpt_ops
    %fake = llvm.call @alloc(%osz) : (i64) -> !llvm.ptr
    %ops0 = layout.load %tr, @bpt_tree::@ops : !llvm.ptr -> !llvm.ptr
    %cp = llvm.call @memcpy(%fake, %ops0, %osz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %fr = work.fn_addr @undo_fail_read
    layout.store %fr, %fake, @bpt_ops::@read : !llvm.ptr, !llvm.ptr
    layout.store %fake, %tr, @bpt_tree::@ops : !llvm.ptr, !llvm.ptr
    %ap = llvm.call @objw_apply(%plan) : (!llvm.ptr) -> i64
    layout.store %ops0, %tr, @bpt_tree::@ops : !llvm.ptr, !llvm.ptr
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    llvm.call @free(%fake) : (!llvm.ptr) -> ()
    llvm.call @objw_free(%plan) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %pre1 = arith.ori %ck, %ld : i64
    %e2 = llvm.call @t_expect_eq(%e1, %pre1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %apbad = arith.cmpi slt, %ap, %c0 : i64
    %e3 = llvm.call @t_expect(%e2, %apbad, %c4) : (i64, i1, i64) -> i64
    // Nothing of the write is visible, every reference is consistent.
    %h1 = func.call @holds_all(%st, %id, %size, %s1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e4 = llvm.call @t_expect_eq(%e3, %h1, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rc = llvm.call @stt_refcheck(%st, %np) : (!llvm.ptr, !llvm.ptr) -> i64
    %e5 = llvm.call @t_expect_eq(%e4, %rc, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %y2 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %fl = llvm.call @st_failed(%st) : (!llvm.ptr) -> i64
    %yf = arith.ori %y2, %fl : i64
    %e6 = llvm.call @t_expect_eq(%e5, %yf, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %f2 = arith.constant false
    %rm2 = llvm.call @stt_remount(%st, %f2, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %h2 = func.call @holds_all(%st2, %id, %size, %s1) : (!llvm.ptr, i64, i64, i64) -> i64
    %hr = arith.ori %h2, %rm2 : i64
    %e7 = llvm.call @t_expect_eq(%e6, %hr, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
    return %e7 : i64
  }
  func.func @test_store_apply_undo() -> i64 attributes {test.cases = "store", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %f, %c0 : i64
      %e = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %x = func.call @undo_body(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %c100 = arith.constant 100 : i64
        scf.yield %c100 : i64
      }
      func.call @report(%e) : (i64) -> ()
      scf.yield %e : i64
    }
    return %r : i64
  }

  // ---- scrub_device --------------------------------------------------------------
  func.func private @scrub_body(%st: !llvm.ptr, %dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c23 = arith.constant 23 : i64
    %c25 = arith.constant 25 : i64
    %c85 = arith.constant 85 : i64
    %c4096 = arith.constant 4096 : i64
    %cm4096 = arith.constant -4096 : i64
    %live = arith.constant -1 : i64
    %size = arith.constant 65536 : i64
    %s1 = arith.constant 51 : i64
    %s2 = arith.constant 52 : i64
    %ida = func.call @mk(%st, %c0, %size, %s1) : (!llvm.ptr, i64, i64, i64) -> i64
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %e0 = llvm.call @t_expect_eq(%c0, %y, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // A's chunk 0 extent.
    %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
    %to = layout.constant @TREE_OBJ
    %tt = layout.addr %sh, @shard::@trees[%to] : !llvm.ptr
    %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %esz = layout.size @extent
    %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = llvm.call @bpt_get(%tt, %ida, %c1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %eid = layout.load %v, @chunk_val::@base : !llvm.ptr -> i64
    %ge = llvm.call @st_ext_get(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %gok0 = arith.cmpi eq, %g, %c1 : i64
    %gok1 = arith.cmpi eq, %ge, %c1 : i64
    %gok = arith.andi %gok0, %gok1 : i1
    %e1 = llvm.call @t_expect(%e0, %gok, %c2) : (i64, i1, i64) -> i64
    // Its first block damaged on the device only.
    %blk = arith.andi %lba, %cm4096 : i64
    %junk = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %pat = arith.constant -18 : i8
    %m = llvm.call @memset(%junk, %pat, %c4096) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %w = llvm.call @st_dev_io(%st, %c1, %blk, %junk, %c4096, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%junk) : (!llvm.ptr) -> ()
    %e2 = llvm.call @t_expect_eq(%e1, %w, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // B: appended, not committed.
    %idb = func.call @mk(%st, %c0, %size, %s2) : (!llvm.ptr, i64, i64, i64) -> i64
    %bad0 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
    %lost0 = llvm.call @store_stat(%st, %c25) : (!llvm.ptr, i64) -> i64
    %sk0 = llvm.call @store_stat(%st, %c85) : (!llvm.ptr, i64) -> i64
    %sc = llvm.call @store_scrub(%st) : (!llvm.ptr) -> i64
    %bad1 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
    %lost1 = llvm.call @store_stat(%st, %c25) : (!llvm.ptr, i64) -> i64
    %sk1 = llvm.call @store_stat(%st, %c85) : (!llvm.ptr, i64) -> i64
    %e3 = llvm.call @t_expect_eq(%e2, %sc, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %found0 = arith.cmpi sgt, %bad1, %bad0 : i64
    %found1 = arith.cmpi sgt, %lost1, %lost0 : i64
    %found = arith.andi %found0, %found1 : i1
    %e4 = llvm.call @t_expect(%e3, %found, %c5) : (i64, i1, i64) -> i64
    %sk0ok = arith.cmpi sge, %sk0, %c0 : i64
    %skg = arith.cmpi sgt, %sk1, %sk0 : i64
    %skip = arith.andi %sk0ok, %skg : i1
    %e5 = llvm.call @t_expect(%e4, %skip, %c6) : (i64, i1, i64) -> i64
    return %e5 : i64
  }
  func.func @test_store_scrub_device() -> i64 attributes {test.cases = "store", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %fr, %c0 : i64
      %e = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %x = func.call @scrub_body(%st, %dev) : (!llvm.ptr, !llvm.ptr) -> i64
        // The damaged object stays damaged: no sync at unmount.
        %u = llvm.call @store_unmount(%st, %f) : (!llvm.ptr, i1) -> i64
        scf.yield %x : i64
      } else {
        %c100 = arith.constant 100 : i64
        scf.yield %c100 : i64
      }
      func.call @report(%e) : (i64) -> ()
      scf.yield %e : i64
    }
    return %r : i64
  }

  // ---- sync_bench ----------------------------------------------------------------
  // Worker context (4 words): store, object id, shard, unused.
  func.func private @gp_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c500 = arith.constant 500 : i64
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %c500 step %c1 : i64 {
      llvm.call @st_rd_sync(%st) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }
  func.func private @commit_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %c512 = arith.constant 512 : i64
    %z8 = arith.constant 7 : i8
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %ip = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %id = llvm.load %ip : !llvm.ptr -> i64
    %sp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %shard = llvm.load %sp : !llvm.ptr -> i64
    %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %m = llvm.call @memset(%buf, %z8, %c512) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %e = scf.for %i = %c0 to %c100 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %w = llvm.call @obj_write(%st, %id, %c0, %buf, %c512) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %c = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
      %wbad = arith.cmpi slt, %w, %c0 : i64
      %we = arith.select %wbad, %w, %c0 : i64
      %e1 = arith.minsi %we, %c : i64
      %e2 = arith.minsi %err, %e1 : i64
      scf.yield %e2 : i64
    }
    return %e : i64
  }
  // Runs n workers (kind 0 gp_worker, 1 commit_worker) over the contexts:
  // (first error, elapsed ns).
  func.func private @run_workers(%cxs: !llvm.ptr, %n: i64, %kind: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c4 = arith.constant 4 : i64
    %tb = arith.muli %n, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %isgp = arith.cmpi eq, %kind, %c0 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %w = %c0 to %n step %c1 : i64 {
      %o = arith.muli %w, %c4 : i64
      %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = scf.if %isgp -> (!llvm.ptr) {
        %x = work.spawn @gp_worker(%cx) io
        scf.yield %x : !llvm.ptr
      } else {
        %x = work.spawn @commit_worker(%cx) io
        scf.yield %x : !llvm.ptr
      }
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %e = scf.for %w = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %x = work.join %t
      %none = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %none, %x, %err : i64
      scf.yield %e2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    return %e, %dt : i64, i64
  }
  // FLUSH requests sent to dev so far (blk_stat 11 and 12, io/blk.mlir).
  func.func private @flushes(%dev: !llvm.ptr) -> i64 {
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %a = llvm.call @blk_stat(%dev, %c11) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
    %r = arith.addi %a, %b : i64
    return %r : i64
  }
  func.func private @bench_body(%st: !llvm.ptr, %dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %c500 = arith.constant 500 : i64
    %c4096 = arith.constant 4096 : i64
    %bil = arith.constant 1000000000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %n = arith.maxui %cpus, %c4 : i64
    %cb = arith.muli %n, %c32 : i64
    %cxs = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    %sti = llvm.ptrtoint %st : !llvm.ptr to i64
    %e0 = scf.for %w = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %o = arith.muli %w, %c4 : i64
      %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %sti, %cx : i64, !llvm.ptr
      %sh = arith.remui %w, %c4 : i64
      %seed = arith.addi %w, %c100 : i64
      %id = func.call @mk(%st, %sh, %c4096, %seed) : (!llvm.ptr, i64, i64, i64) -> i64
      %ip = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %sp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %sh, %sp : i64, !llvm.ptr
      %bad = arith.cmpi slt, %id, %c0 : i64
      %e2 = arith.select %bad, %id, %err : i64
      scf.yield %e2 : i64
    }
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %a0 = llvm.call @t_expect_eq(%c0, %e0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %gp:2 = func.call @run_workers(%cxs, %n, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %cm:2 = func.call @run_workers(%cxs, %n, %c1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %a1 = llvm.call @t_expect_eq(%a0, %cm#0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %calls = arith.muli %n, %c500 : i64
    %nsper = arith.divui %gp#1, %calls : i64
    %commits = arith.muli %n, %c100 : i64
    %cbil = arith.muli %commits, %bil : i64
    %dt1 = arith.maxui %cm#1, %c1 : i64
    %cps = arith.divui %cbil, %dt1 : i64
    %m0 = llvm.mlir.addressof @m_gp : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_gpns : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nsper) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_cm : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%cps) : (i64) -> ()
    // A cleaner pass with nothing committed since the last checkpoint.
    %y2 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %a2 = llvm.call @t_expect_eq(%a1, %y2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %f0 = func.call @flushes(%dev) : (!llvm.ptr) -> i64
    %ct0 = llvm.call @monotonic_ns() : () -> i64
    %cp = llvm.call @cleaner_pass(%st) : (!llvm.ptr) -> i64
    %ct1 = llvm.call @monotonic_ns() : () -> i64
    %f1 = func.call @flushes(%dev) : (!llvm.ptr) -> i64
    %cpok = arith.cmpi sge, %cp, %c0 : i64
    %a3 = llvm.call @t_expect(%a2, %cpok, %c4) : (i64, i1, i64) -> i64
    %df = arith.subi %f1, %f0 : i64
    %cdt = arith.subi %ct1, %ct0 : i64
    %c1000 = arith.constant 1000 : i64
    %cus = arith.divui %cdt, %c1000 : i64
    %m4 = llvm.mlir.addressof @m_cl : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%df) : (i64) -> ()
    %m5 = llvm.mlir.addressof @m_clus : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    llvm.call @putu64(%cus) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    %wa = func.call @wa_body(%st) : (!llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = llvm.call @t_expect_eq(%a3, %wa, %c0, %c5) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }
  // Skewed overwrites (see the header, (d)): 0 | first error.
  func.func private @wa_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c100 = arith.constant 100 : i64
    %c1024 = arith.constant 1024 : i64
    %c1000 = arith.constant 1000 : i64
    %obj = arith.constant 131072 : i64
    %piece = arith.constant 65536 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %ids = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
    %e0 = scf.for %i = %c0 to %c32 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %sh = arith.remui %i, %c4 : i64
      %seed = arith.addi %i, %c1024 : i64
      %id = func.call @mk(%st, %sh, %obj, %seed) : (!llvm.ptr, i64, i64, i64) -> i64
      %p = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %p : i64, !llvm.ptr
      %bad = arith.cmpi slt, %id, %c0 : i64
      %e2 = arith.select %bad, %id, %err : i64
      scf.yield %e2 : i64
    }
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %st0 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
    %rl0 = llvm.call @store_stat(%st, %c11) : (!llvm.ptr, i64) -> i64
    %buf = llvm.call @alloc(%piece) : (i64) -> !llvm.ptr
    %res:2 = scf.for %k = %c0 to %c1000 step %c1 iter_args(%err = %e0, %x = %c33) -> (i64, i64) : i64 {
      %x1a = arith.muli %x, %mul : i64
      %x1 = arith.addi %x1a, %inc : i64
      %r = arith.shrui %x1, %c33 : i64
      %pick = arith.remui %r, %c10 : i64
      %hot = arith.cmpi ult, %pick, %c4 : i64
      %hot9 = arith.cmpi ult, %pick, %c10 : i64
      %r2 = arith.shrui %r, %c4 : i64
      %ih = arith.remui %r2, %c4 : i64
      %ic0 = arith.remui %r2, %c28 : i64
      %ic = arith.addi %ic0, %c4 : i64
      // 9 in 10 hot: pick 0..8 hot, 9 cold.
      %c9 = arith.constant 9 : i64
      %iscold = arith.cmpi eq, %pick, %c9 : i64
      %i = arith.select %iscold, %ic, %ih : i64
      %half = arith.shrui %r, %c15 : i64
      %slot = arith.andi %half, %c1 : i64
      %off = arith.muli %slot, %piece : i64
      %p = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %p : !llvm.ptr -> i64
      llvm.call @stt_fill(%buf, %c0, %piece, %x1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %w = llvm.call @obj_write(%st, %id, %off, %buf, %piece) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      %c50 = arith.constant 50 : i64
      %km = arith.remui %k1, %c50 : i64
      %cm = arith.cmpi eq, %km, %c0 : i64
      %c = scf.if %cm -> (i64) {
        %y2 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        scf.yield %y2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %wbad = arith.cmpi slt, %w, %c0 : i64
      %we = arith.select %wbad, %w, %c0 : i64
      %e1 = arith.minsi %we, %c : i64
      %none = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %none, %e1, %err : i64
      scf.yield %e2, %x1 : i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %st1 = llvm.call @store_stat(%st, %c8) : (!llvm.ptr, i64) -> i64
    %rl1 = llvm.call @store_stat(%st, %c11) : (!llvm.ptr, i64) -> i64
    %stored = arith.subi %st1, %st0 : i64
    %rel = arith.subi %rl1, %rl0 : i64
    %tot = arith.addi %stored, %rel : i64
    %t100 = arith.muli %tot, %c100 : i64
    %sd = arith.maxui %stored, %c1 : i64
    %wax = arith.divui %t100, %sd : i64
    %skib = arith.divui %stored, %c1024 : i64
    %rkib = arith.divui %rel, %c1024 : i64
    %m0 = llvm.mlir.addressof @m_wa : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%skib) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_rel : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%rkib) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_wax : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%wax) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    return %res#0 : i64
  }
  func.func @test_store_sync_bench() -> i64 attributes {test.cases = "store", test.exclusive, test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %f, %c0 : i64
      %e = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %x = func.call @bench_body(%st, %dev) : (!llvm.ptr, !llvm.ptr) -> i64
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %x : i64
      } else {
        %c100 = arith.constant 100 : i64
        scf.yield %c100 : i64
      }
      func.call @report(%e) : (i64) -> ()
      scf.yield %e : i64
    }
    return %r : i64
  }
}
