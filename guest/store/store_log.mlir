// Object store volume: device I/O, log-structured segments, metadata
// blocks, frees, the B+tree callbacks, the extent table and the commit
// protocol (store/store_log.mlir).
//
// ---- Commit protocol (spec §13.2-13.3) ----------------------------------
// Each shard has a commit stream: commit record k (one block; 0 magic
// "R0CREC01" 8 uuid 16 shard 24 seq 32 type 40 txn id 48 coordinator
// 56 crc 64 state) lives at the address reserved by record k - 1 (the
// checkpoint names the first).  A commit, executed by the flat-combining
// owner of the shard's commit queue (core/delegate.mlir, so concurrent
// commit calls share one I/O round): under the shard lock it writes every
// dirty B+tree node (copy-on-write, store/bptree.mlir) into the log (the
// addresses allocated in post-order, then each node's child addresses,
// crc32c and copy into the segment image as parallel loop iterations,
// bpt_flush; cb_write runs concurrently: per-segment summary locks, disjoint
// image bytes), reserves the next record slot and captures the segment
// ranges to write;
// then, without the lock, writes the ranges, FLUSH, writes the record,
// FLUSH.  Only then is the commit acknowledged and are the blocks it freed
// returned to their segments.  Recovery reads the superblock with the
// highest valid generation, its checkpoint, and follows each shard's chain
// while records validate (magic, crc, uuid, shard, seq): a torn or missing
// record ends the chain.  Checkpoints (every 64 records of a shard, on
// store_sync and unmount) bound the chain: they quiesce every commit queue,
// write the checkpoint block and the alternate superblock slot, then free
// the chain blocks they supersede.
//
// Cross-shard transactions (spec §13.4, store/txn.mlir) are two-phase:
// every participant writes a PREPARED record (type 2) naming the txn id
// (coordinator shard << 56 | its prepared record seq) while the participants'
// commit queues are held; then the coordinator writes a DECISION record
// (type 3, its durable state).  Recovery applies a PREPARED record only when
// the coordinator's chain holds the decision; an undecided one ends its
// shard's chain, and mount overwrites it before the volume is used (store/
// store_sb.mlir), since its slot and sequence are reused and so can the
// txn id be.  So a PREPARED record is never followed by another record of
// its shard unless its decision is durable: the participants' queues stay
// held until then, and any failure to prepare or decide (an error in any
// member's preparation, the group's I/O, or the decision) fails the volume
// instead of letting later commits chain after an undecided record.  The
// participants' preparation and decision may open the segments of the
// relocation reserve (@shard::@reserve_ok, as the cleaner does): the
// transaction is already visible in RAM and these records are what makes
// it durable.  Blocks freed by a prepared commit return to the segments,
// and the participants' durable frontiers advance, only after the decision
// is durable (st_decided).
//
// ---- Space accounting and reclamation (spec §13.5, §14.4) ---------------
// Segment table entry (@seg, guest/layout/store.mlir): live bytes, newest
// write time, owner shard, RAM image (4 MiB, present while open or not yet
// fully written), bytes written (the device writes of [0, written) have
// completed: published by st_write_ranges when a range write finishes, so
// a reader that sees a location below it may name those bytes from
// another shard, whose own commit FLUSH then covers them), state (0 free,
// 1 open, 2 closed, 3 sealed), end of appended data, residual flag
// (cleaned, but the current checkpoint or commit records still pin blocks
// there), start of the RAM image's valid bytes (a reopened segment's
// earlier contents are only on the disk), the victim-bin and dirty-queue
// links (store/segacct.mlir) and the summary with its lock.
// When no free segment may be taken, a sealed segment with at least 64 KiB
// after its last appended byte is reopened and appended to after that
// point (its earlier blocks are never rewritten).  At mount a segment's
// end is the end of its last live item, so the tail left by the crash or
// by an open segment at unmount is reused instead of waiting for the
// cleaner.
// Appends add to the live count; frees are queued on the shard and applied
// after the commit that dropped the last reference is durable.  A sealed
// segment whose live count reaches zero becomes free after a reader-epoch
// grace period (readers that copied an old location finish first).
// Live counts and write times change by atomic read-modify-writes (add,
// unsigned max) without any lock; the segment is then queued for
// re-filing in the cleaner's victim bins (st_seg_dirty, a lock-free queue
// drained by the segment-lock holder before it reads the bins,
// store/segacct.mlir), and each segment's summary has its own lock
// (@seg::@sum_lock).  A free that empties a sealed segment, and a commit
// that seals one, name it as a release candidate (release_segs) instead
// of a scan of the segment table.  So the volume-wide segment lock is
// taken only for segment state changes and victim selection: appends,
// frees and summary entries of different shards never meet on it
// (test_store_segacct measures acquisitions per extent written).  The
// live counts are not persisted: mount recomputes them by walking every
// retained root (trees, extent table, chain blocks), so anything a crash
// left unreferenced is reclaimed (spec §13.2).
// Segment summaries (RAM, @seg::@sum): every B+tree node written into a
// segment (cb_write) and every extent placed there (st_ext_add, the
// cleaner's relocation) appends {kind | tree << 8 | shard << 16, node
// address or extent id} to the segment's summary at write time; mount
// rebuilds them during the same walk that recomputes the live counts, and
// a segment's summary is dropped when the segment becomes free.  Entries
// are never removed earlier: the cleaner (store/cleaner.mlir) checks each
// against the trees, so its work is proportional to what was written to
// the victim, not to the size of the trees.
// Trees are loaded lazily (store/bptree.mlir): mount installs the roots,
// the walk below faults each node in and lets it go again, and at most
// @BPT_RESIDENT_MAX clean node images per tree stay in RAM.  A node read
// by a restartable section happens with the shard lock dropped (pager,
// below cb_read: deferred, read, the section resumed or restarted): the
// object read path (read_obj, geom_at), every read-only lookup section of
// object.mlir (obj_class, obj_col_chunks, obj_next, the view and prefetch
// chunk records, ogeom) and view.mlir (view_lookup's tree answer, the
// list batches) through st_paged, the name mirror's load (names.mlir: a
// deferred read ends the batch), and the cleaner.  Mount-time scans (the
// name preload) run before the volume has other users, so they read under
// the lock.  Every other read happens under the shard lock, a sleeping
// mutex: the holder waits for the device interrupt asleep and its waiters
// park (store/store_api.mlir st_lock).  Those are write sections, whose
// earlier calls modify the trees before a later node read, so they cannot
// restart without undo.  They read ahead instead (object.mlir wra_run):
// before the write section, a read-only pager pass looks up every key it
// will touch (prepare_ex's head and chunk records with their extents;
// objw_check / objw_apply's head, chunk records, the extent table's
// insertion point, the @FP_IDX entries and the replaced or shared
// extents; transactions run it per write before taking their shard
// locks, txn.mlir), each deferred node read with the lock
// dropped, at most @WRA_FILLS per pass over at most @WRA_CHUNKS chunk
// records, so the write section finds its root-to-leaf paths resident; a
// node evicted or split in between still faults under the lock.  The
// dedup lookup and a shifting write's head lookup are read-only and run
// as restartable st_paged sections.  Cost:
// one extra lookup per key when the paths are resident.  Measured
// (test_store_write_cold: 400 x 4 KiB objects on one shard remounted
// cold, two writers overwrite 200 while two readers read the other 200;
// 6 interleaved rounds of one boot without and one with the read-ahead,
// 4 vCPUs pinned to host E-cores 12-15 under SCHED_RR, medians): longest shard-lock wait 1392 ->
// 691 us, mean wait 680 -> 498 ns, writers 33.2 -> 30.0 ms, readers
// 15.8 -> 14.1 ms; node reads done with the lock dropped 17-19 -> 43-48.
// A node is a RAM copy while the segment still has its image.
// Snapshots (store/snapshot.mlir) are versions inside the trees: a
// replaced entry that a snapshot still sees stays as a history entry with
// its extent references, so the extent refcounts, the live counts and the
// cleaner need no snapshot-specific state.
//
// ---- Deduplication fingerprint index (spec §34.5) ------------------------
// Every fingerprinted extent has an index entry (@FP_IDX, fingerprint word
// 0, extent id) in the shard's index tree, written and removed with its
// descriptor (st_ext_add, ext_forget_dev); st_fp_find returns the lowest
// extent id under a fingerprint.  In front of the tree sits a per-shard
// blocked Bloom filter of the indexed fingerprints (@shard::@fpf,
// lib/container/bloom.mlir; 10 bits per key, k = 6, at most ~1% false
// positives at its sizing): built at mount from the tree, added to by
// st_ext_add, rebuilt for twice the entries when outgrown; a negative
// answer returns 0 without the O(log n) descent (see "fingerprint
// pre-check" below).
module {
  llvm.func @ext_composite(!llvm.ptr) -> i1
  llvm.func @st_cdc_release(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @st_dev_note(!llvm.ptr, i64, i64, i64)
  llvm.func @sidx_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_del_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_mods(!llvm.ptr) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bloom_new(i64, i64) -> !llvm.ptr
  llvm.func @bloom_add(!llvm.ptr, i64)
  llvm.func @bloom_maybe(!llvm.ptr, i64) -> i1
  llvm.func @bloom_full(!llvm.ptr) -> i1
  llvm.func @bloom_free(!llvm.ptr)
  llvm.func @ext_inline(!llvm.ptr) -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @blk_req_init(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @blk_sync(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @blk_dev_flush(!llvm.ptr) -> i64
  llvm.func @pmem_get(i64, i64) -> !llvm.ptr
  llvm.func @pmem_put()
  llvm.func @pmem_writeback(!llvm.ptr, i64)
  llvm.func @pmem_flush() -> i64
  llvm.func @fc_apply(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @fc_lock(!llvm.ptr)
  llvm.func @fc_unlock(!llvm.ptr)
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_flush(!llvm.ptr, i64, i64) -> i64
  llvm.func @cache_drop(i64) -> i64
  llvm.func @cleaner_pass(!llvm.ptr) -> i64
  llvm.func @st_seg_note(!llvm.ptr, i64, i1)
  llvm.func @st_seg_dirty(!llvm.ptr, i64)
  llvm.func @st_seg_take(!llvm.ptr, i64) -> i64
  llvm.func @st_seg_need(!llvm.ptr, i1) -> i64
  llvm.func @st_seg_freed(!llvm.ptr, i64)
  llvm.func @st_lag_apply(!llvm.ptr) -> i64
  func.func private @st_blk_crc(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @st_pv_push(!llvm.ptr, i64, i64) -> i64
  func.func private @st_pv_take(!llvm.ptr) -> (!llvm.ptr, i64)
  func.func private @st_pv_at(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @st_free_opt(!llvm.ptr)
  func.func private @st_lock(!llvm.ptr)
  func.func private @st_unlock(!llvm.ptr)
  func.func private @st_rd_enter(!llvm.ptr) -> i64
  func.func private @st_rd_exit(!llvm.ptr, i64)
  func.func private @st_failed(!llvm.ptr) -> i64
  func.func private @st_set_failed(!llvm.ptr, i64)
  func.func private @st_cache_key(!llvm.ptr, i64, i64) -> i64
  func.func private @st_now(!llvm.ptr) -> i64
  func.func private @st_rd_sync(!llvm.ptr)

  // ---- device I/O -------------------------------------------------------
  // op 0 read / 1 write of len bytes (multiple of 512) at byte address addr;
  // cls is the blkfair class (0 read, 1 sync write, 2 bulk).  Each completed
  // request reports its service time (st_dev_note, store/codec.mlir).
  func.func @st_dev_io(%s: !llvm.ptr, %op: i64, %addr: i64, %buf: !llvm.ptr, %len: i64, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %isw = arith.cmpi eq, %op, %c1 : i64
    %dev = layout.load %s, @store::@dev : !llvm.ptr -> !llvm.ptr
    %spsz = layout.size @sg
    %span = llvm.alloca %spsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%span, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %reqsz = layout.size @blk_req
    %req = llvm.alloca %reqsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sec = arith.shrui %addr, %c9 : i64
    %ns = arith.shrui %len, %c9 : i64
    llvm.call @blk_req_init(%req, %op, %sec, %span, %c1, %ns, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    layout.store %cls, %req, @blk_req::@class : i64, !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %st = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %neg = arith.cmpi slt, %st, %c0 : i64
    // The device's service time per byte feeds the codec cost model.
    %good = arith.cmpi sge, %st, %c0 : i64
    scf.if %good {
      %dt = arith.subi %t1, %t0 : i64
      llvm.call @st_dev_note(%s, %op, %len, %dt) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %r = arith.select %neg, %st, %c0 : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    %wfail = arith.andi %bad, %isw : i1
    scf.if %wfail {
      func.call @st_set_failed(%s, %r) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }
  func.func private @dev_flush(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %dev = layout.load %s, @store::@dev : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      func.call @st_set_failed(%s, %r) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }
  func.func @st_is_pmem(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = layout.load %s, @store::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %c1 : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  func.func @st_pm_addr(%a: i64) -> i1 {
    %c62 = arith.constant 62 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.shrui %a, %c62 : i64
    %r = arith.cmpi eq, %t, %c1 : i64
    return %r : i1
  }
  // Pointer to 4 KiB slot `slot` of the pmem window with a pmem reference
  // (pmem_put once done), or null (no device: nothing to put).
  func.func private @pm_slot_get(%s: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %base = layout.load %s, @store::@pmem_off : !llvm.ptr -> i64
    %o = arith.shli %slot, %c12 : i64
    %a = arith.addi %base, %o : i64
    %p = llvm.call @pmem_get(%a, %c4096) : (i64, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // Writes one 4 KiB block into the pmem window: the copy and its CLWB
  // write-back (pmem_writeback), no SFENCE.  Every caller makes its
  // writes durable with st_durable, whose pm_flush fences once
  // (pmem_flush) before the FLUSH request: one SFENCE per commit (and
  // per checkpoint) instead of one per block.  A commit's node blocks are
  // written back by the parallel iterations that write them (bpt_flush,
  // cb_write), so no striped pass over them is needed (the slots of a
  // commit are not one range, and 4 KiB is far below
  // PMEM_PERSIST_PAR_MIN).  Measured (test_store_pmem_fence, case
  // store-pmem, 4 vCPUs pinned to host CPUs 16-19 under SCHED_RR, 2
  // boots, 8 alternating rounds of 64 blocks): one SFENCE per block best
  // 95.5 / 95.4 us (median 100.0 / 99.4) against one after the last
  // block 83.0 / 83.6 us (median 87.2 / 89.3), 1.15x; a commit of 32 new
  // objects on 2 shards takes 7.7-11.6 ms (best), dominated by the FLUSH
  // round trips, so the fences were about 0.2 us of it per block.
  func.func @st_pm_write(%s: !llvm.ptr, %slot: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %p = func.call @pm_slot_get(%s, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %null69 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %p, %null69 : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %eio : i64
    } else {
      %m = llvm.call @memcpy(%p, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @pmem_writeback(%p, %c4096) : (!llvm.ptr, i64) -> ()
      llvm.call @pmem_put() : () -> ()
      scf.yield %c0 : i64
    }
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      func.call @st_set_failed(%s, %r) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }
  func.func private @pm_flush(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = llvm.call @pmem_flush() : () -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      func.call @st_set_failed(%s, %r) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }
  // Makes everything written so far durable: the disk FLUSH, plus the pmem
  // FLUSH when metadata lives there.
  func.func @st_durable(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = func.call @dev_flush(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %f, %c0 : i64
    %pm = func.call @st_is_pmem(%s) : (!llvm.ptr) -> i1
    %both = arith.andi %ok, %pm : i1
    %r = scf.if %both -> (i64) {
      %p = func.call @pm_flush(%s) : (!llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %f : i64
    }
    return %r : i64
  }

  // ---- segments -------------------------------------------------------------
  // Segment table entry (cleaner: seg lock taken by st_seg_lock).
  func.func @st_seg_ent(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %t = layout.load %s, @store::@segs : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @seg
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func @st_seg_base(%i: i64) -> i64 {
    %c22 = arith.constant 22 : i64
    %c8192 = arith.constant 8192 : i64
    %o = arith.shli %i, %c22 : i64
    %a = arith.addi %o, %c8192 : i64
    return %a : i64
  }
  func.func @st_seg_of(%a: i64) -> i64 {
    %c22 = arith.constant 22 : i64
    %c8192 = arith.constant 8192 : i64
    %o = arith.subi %a, %c8192 : i64
    %i = arith.shrui %o, %c22 : i64
    return %i : i64
  }
  // The segment lock serialises segment state changes (open, close, seal,
  // free, reopen), the victim bins and the cleaner's victim pick; the hot
  // paths (live counts, write times, summary entries) take none (store_stat
  // 83 counts the acquisitions).
  func.func @st_seg_lock(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %l = layout.addr %s, @store::@seg_lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %cp = layout.addr %s, @store::@seg_locks : !llvm.ptr
    %o = llvm.atomicrmw add %cp, %c1 monotonic : !llvm.ptr, i64
    return
  }
  func.func @st_seg_unlock(%s: !llvm.ptr) {
    %l = layout.addr %s, @store::@seg_lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  // Adds len live bytes at addr (segment or pmem slot) written at time t.
  func.func @st_acct_add(%s: !llvm.ptr, %addr: i64, %len: i64, %t: i64) {
    %c12 = arith.constant 12 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    scf.if %pm {
      %off = arith.andi %addr, %mask : i64
      %slot = arith.shrui %off, %c12 : i64
      func.call @pm_mark(%s, %slot, %pm) : (!llvm.ptr, i64, i1) -> ()
    } else {
      %i = func.call @st_seg_of(%addr) : (i64) -> i64
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %lp = layout.addr %e, @seg::@live : !llvm.ptr
      %l = llvm.atomicrmw add %lp, %len acq_rel : !llvm.ptr, i64
      %mp = layout.addr %e, @seg::@wtime : !llvm.ptr
      %m = llvm.atomicrmw umax %mp, %t acq_rel : !llvm.ptr, i64
      llvm.call @st_seg_dirty(%s, %i) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  // Removes live bytes; returns the segment when it is sealed and became
  // empty (a candidate for release_segs), else -1.
  func.func private @acct_sub(%s: !llvm.ptr, %addr: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    %r = scf.if %pm -> (i64) {
      %off = arith.andi %addr, %mask : i64
      %slot = arith.shrui %off, %c12 : i64
      %f = arith.constant false
      func.call @pm_mark(%s, %slot, %f) : (!llvm.ptr, i64, i1) -> ()
      scf.yield %cm1 : i64
    } else {
      %i = func.call @st_seg_of(%addr) : (i64) -> i64
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %lp = layout.addr %e, @seg::@live : !llvm.ptr
      %l = llvm.atomicrmw sub %lp, %len acq_rel : !llvm.ptr, i64
      %l2 = arith.subi %l, %len : i64
      %state = layout.load %e, @seg::@state atomic acquire : !llvm.ptr -> i64
      llvm.call @st_seg_dirty(%s, %i) : (!llvm.ptr, i64) -> ()
      %empty = arith.cmpi eq, %l2, %c0 : i64
      %sealed = arith.cmpi eq, %state, %c3 : i64
      %both = arith.andi %empty, %sealed : i1
      %v = arith.select %both, %i, %cm1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Frees those of the n candidate segments cand[] (i64 indices, -1
  // skipped) that are sealed with no live bytes; a candidate is a segment
  // that became empty while sealed (acct_sub) or was sealed (st_seal_
  // written), so no scan of the segment table is needed.  The callers ran
  // a reader grace period after the last references were dropped.
  // O(n) under the segment lock.
  func.func private @release_segs(%s: !llvm.ptr, %cand: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    func.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
    %freed = scf.for %j = %c0 to %n step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %cp = llvm.getelementptr %cand[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ci = llvm.load %cp : !llvm.ptr -> i64
      %valid = arith.cmpi sge, %ci, %c0 : i64
      %i = arith.select %valid, %ci, %c0 : i64
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = layout.load %e, @seg::@live atomic acquire : !llvm.ptr -> i64
      %state0 = layout.load %e, @seg::@state : !llvm.ptr -> i64
      %state = arith.select %valid, %state0, %c0 : i64
      %empty = arith.cmpi eq, %l, %c0 : i64
      %sealed = arith.cmpi eq, %state, %c3 : i64
      %go = arith.andi %empty, %sealed : i1
      %f2 = scf.if %go -> (i64) {
        layout.store %c0, %e, @seg::@state : i64, !llvm.ptr
        layout.store %cm1, %e, @seg::@owner : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@residual : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@written atomic release : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@end : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@valid : i64, !llvm.ptr
        %nm = arith.constant false
        llvm.call @st_seg_note(%s, %i, %nm) : (!llvm.ptr, i64, i1) -> ()
        llvm.call @st_seg_freed(%s, %i) : (!llvm.ptr, i64) -> ()
        %sum = layout.addr %e, @seg::@sum : !llvm.ptr
        %sl = layout.addr %e, @seg::@sum_lock : !llvm.ptr
        llvm.call @spin_lock(%sl) : (!llvm.ptr) -> ()
        %sv:2 = func.call @st_pv_take(%sum) : (!llvm.ptr) -> (!llvm.ptr, i64)
        llvm.call @spin_unlock(%sl) : (!llvm.ptr) -> ()
        func.call @st_free_opt(%sv#0) : (!llvm.ptr) -> ()
        %f1 = arith.addi %f, %c1 : i64
        scf.yield %f1 : i64
      } else {
        scf.yield %f : i64
      }
      scf.yield %f2 : i64
    }
    %nf = layout.load %s, @store::@free_segs : !llvm.ptr -> i64
    %nf2 = arith.addi %nf, %freed : i64
    layout.store %nf2, %s, @store::@free_segs : i64, !llvm.ptr
    func.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
    return
  }
  // Reopens the sealed segment with the longest tail (at least 64 KiB) for
  // appending after its last block (segment lock held).  Returns the
  // segment or -ENOSPC.
  func.func private @seg_reopen(%s: !llvm.ptr, %idx: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %minfree = arith.constant 65536 : i64
    %enospc = arith.constant -28 : i64
    %n = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    %best:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bi = %cm1, %bt = %c0) -> (i64, i64) : i64 {
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @seg::@state : !llvm.ptr -> i64
      %end = layout.load %e, @seg::@end : !llvm.ptr -> i64
      %eu = arith.addi %end, %c4095 : i64
      %ea = arith.andi %eu, %cm4096 : i64
      %tail = arith.subi %seg, %ea : i64
      %sealed = arith.cmpi eq, %state, %c3 : i64
      %roomy = arith.cmpi uge, %tail, %minfree : i64
      %longer = arith.cmpi ugt, %tail, %bt : i64
      %c01 = arith.andi %sealed, %roomy : i1
      %take = arith.andi %c01, %longer : i1
      %ni = arith.select %take, %i, %bi : i64
      %nt = arith.select %take, %tail, %bt : i64
      scf.yield %ni, %nt : i64, i64
    }
    %ok = arith.cmpi sge, %best#0, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %e = func.call @st_seg_ent(%s, %best#0) : (!llvm.ptr, i64) -> !llvm.ptr
      %end = layout.load %e, @seg::@end : !llvm.ptr -> i64
      %eu = arith.addi %end, %c4095 : i64
      %ea = arith.andi %eu, %cm4096 : i64
      %now = func.call @st_now(%s) : (!llvm.ptr) -> i64
      layout.store %now, %e, @seg::@wtime : i64, !llvm.ptr
      layout.store %idx, %e, @seg::@owner : i64, !llvm.ptr
      layout.store %buf, %e, @seg::@img : !llvm.ptr, !llvm.ptr
      layout.store %ea, %e, @seg::@written atomic release : i64, !llvm.ptr
      layout.store %c1, %e, @seg::@state : i64, !llvm.ptr
      layout.store %ea, %e, @seg::@end : i64, !llvm.ptr
      layout.store %ea, %e, @seg::@valid : i64, !llvm.ptr
      layout.store %c0, %e, @seg::@residual : i64, !llvm.ptr
      %nm = arith.constant false
      llvm.call @st_seg_note(%s, %best#0, %nm) : (!llvm.ptr, i64, i1) -> ()
      scf.yield %best#0 : i64
    } else {
      scf.yield %enospc : i64
    }
    return %r : i64
  }
  // Enters (d = 1) or leaves (d = -1) an operation of shard sh that may
  // open segments of the relocation reserve (seg_open): a relocation of
  // the cleaner, a two-phase commit's records.
  func.func @st_reserve_ok(%sh: !llvm.ptr, %d: i64) {
    %p = layout.addr %sh, @shard::@reserve_ok : !llvm.ptr
    %o = llvm.atomicrmw add %p, %d acq_rel : !llvm.ptr, i64
    return
  }
  // Opens a free segment for the shard (shard lock held).  Writers leave
  // the relocation reserve (store/segalloc.mlir st_seg_need, sized from the
  // shards that can relocate at once) to the cleaner (the task running a
  // cleaner pass) and to the shard's operations that must complete
  // (@shard::@reserve_ok: a relocation, a two-phase commit).  A direct
  // segment (@PLACE_DIRECT) gets no RAM image: its data is written to the
  // device by the writer itself (store/object.mlir objw_direct).  Returns
  // the segment or -ENOSPC / -ENOMEM.
  func.func private @seg_open(%sh: !llvm.ptr, %direct: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %cleaning = layout.load %sh, @shard::@reserve_ok atomic monotonic : !llvm.ptr -> i64
    %owner = layout.load %s, @store::@cleaner atomic acquire : !llvm.ptr -> i64
    %me = llvm.call @sched_current() : () -> !llvm.ptr
    %mei = llvm.ptrtoint %me : !llvm.ptr to i64
    %iscleaner = arith.cmpi eq, %owner, %mei : i64
    %flag = arith.cmpi ne, %cleaning, %c0 : i64
    %mayres = arith.ori %flag, %iscleaner : i1
    %need = llvm.call @st_seg_need(%sh, %mayres) : (!llvm.ptr, i1) -> i64
    %null70 = llvm.mlir.zero : !llvm.ptr
    %buf = scf.if %direct -> (!llvm.ptr) {
      scf.yield %null70 : !llvm.ptr
    } else {
      %b = llvm.call @alloc(%seg) : (i64) -> !llvm.ptr
      scf.yield %b : !llvm.ptr
    }
    %nobuf0 = llvm.icmp "eq" %buf, %null70 : !llvm.ptr
    %t70 = arith.constant true
    %imaged = arith.xori %direct, %t70 : i1
    %nobuf = arith.andi %nobuf0, %imaged : i1
    %r = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      func.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
      // A free segment from the shard's batch cache or the shared pool
      // (store/segalloc.mlir), unless fewer than `need` are free.
      %found = llvm.call @st_seg_take(%sh, %need) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %found, %c0 : i64
      scf.if %ok {
        %e = func.call @st_seg_ent(%s, %found) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %c0, %e, @seg::@live : i64, !llvm.ptr
        %now = func.call @st_now(%s) : (!llvm.ptr) -> i64
        layout.store %now, %e, @seg::@wtime : i64, !llvm.ptr
        layout.store %idx, %e, @seg::@owner : i64, !llvm.ptr
        layout.store %buf, %e, @seg::@img : !llvm.ptr, !llvm.ptr
        layout.store %c0, %e, @seg::@written atomic release : i64, !llvm.ptr
        layout.store %c1, %e, @seg::@state : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@end : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@residual : i64, !llvm.ptr
        layout.store %c0, %e, @seg::@valid : i64, !llvm.ptr
      }
      // No free segment may be taken: reopen the sealed segment with the
      // longest unused tail.
      %nospace = arith.cmpi eq, %found, %enospc : i64
      %got = scf.if %nospace -> (i64) {
        %ro = func.call @seg_reopen(%s, %idx, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %ro : i64
      } else {
        scf.yield %found : i64
      }
      func.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
      %bad = arith.cmpi slt, %got, %c0 : i64
      %freeb = arith.andi %bad, %imaged : i1
      scf.if %freeb {
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
      }
      scf.yield %got : i64
    }
    return %r : i64
  }
  // Reserves len bytes in the open segment of placement class cls (shard
  // lock held), first aligning to 4 KiB when align is set.  A class other
  // than @PLACE_HOT without an open segment shares the hot stream while
  // fewer than a quarter of the segments are free; while they are scarce a
  // class whose stream (after that folding) has no open segment takes the
  // first open imaged stream of the shard with room (hot, metadata, cold)
  // instead of opening one, and a reservation that cannot open a segment
  // falls back to the hot stream and then to such a stream.  So small or
  // full volumes keep working with the streams a shard already has: the
  // cleaner's per-shard relocation tasks of one pass (store/cleaner.mlir)
  // each need no free segment of their own when their shard has an open
  // stream with room.  Returns the byte address.
  func.func @st_reserve(%sh: !llvm.ptr, %cls: i64, %len: i64, %align: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %hot = layout.constant @PLACE_HOT
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %ishot = arith.cmpi eq, %cls, %hot : i64
    %cur = layout.load %sh, @shard::@open_seg[%cls] : !llvm.ptr -> i64
    %noseg = arith.cmpi slt, %cur, %c0 : i64
    %nf = layout.load %s, @store::@free_segs atomic monotonic : !llvm.ptr -> i64
    %ns = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    %nf4 = arith.muli %nf, %c4 : i64
    %scarce = arith.cmpi ult, %nf4, %ns : i64
    %fold0 = arith.andi %noseg, %scarce : i1
    %t = arith.constant true
    %nothot = arith.xori %ishot, %t : i1
    %fold = arith.andi %fold0, %nothot : i1
    %ecls0 = arith.select %fold, %hot, %cls : i64
    %ecur = layout.load %sh, @shard::@open_seg[%ecls0] : !llvm.ptr -> i64
    %enoseg = arith.cmpi slt, %ecur, %c0 : i64
    %share = arith.andi %enoseg, %scarce : i1
    %ecls = scf.if %share -> (i64) {
      %o = func.call @open_with_room(%sh, %len, %align) : (!llvm.ptr, i64, i1) -> i64
      %has = arith.cmpi sge, %o, %c0 : i64
      %x = arith.select %has, %o, %ecls0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %ecls0 : i64
    }
    %a = func.call @reserve_in(%sh, %ecls, %len, %align) : (!llvm.ptr, i64, i64, i1) -> i64
    %bad = arith.cmpi slt, %a, %c0 : i64
    %enot = arith.cmpi ne, %ecls, %hot : i64
    %retry = arith.andi %bad, %enot : i1
    %a2 = scf.if %retry -> (i64) {
      %x = func.call @reserve_in(%sh, %hot, %len, %align) : (!llvm.ptr, i64, i64, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %a : i64
    }
    %bad2 = arith.cmpi slt, %a2, %c0 : i64
    %r = scf.if %bad2 -> (i64) {
      %o = func.call @open_with_room(%sh, %len, %align) : (!llvm.ptr, i64, i1) -> i64
      %has = arith.cmpi sge, %o, %c0 : i64
      %x = scf.if %has -> (i64) {
        %y = func.call @reserve_in(%sh, %o, %len, %align) : (!llvm.ptr, i64, i64, i1) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %a2 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  // The first of the shard's hot, metadata and cold streams whose open
  // segment has room for len bytes (after 4 KiB alignment when align is
  // set), or -1 (shard lock held).  These streams' segments have RAM
  // images.
  func.func private @open_with_room(%sh: !llvm.ptr, %len: i64, %align: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %khot = layout.constant @PLACE_HOT
    %kmeta = layout.constant @PLACE_META
    %kcold = layout.constant @PLACE_COLD
    %r = scf.for %i = %c0 to %c3 step %c1 iter_args(%got = %cm1) -> (i64) : i64 {
      %i0 = arith.cmpi eq, %i, %c0 : i64
      %i1 = arith.cmpi eq, %i, %c1 : i64
      %k1 = arith.select %i1, %kmeta, %kcold : i64
      %k = arith.select %i0, %khot, %k1 : i64
      %none = arith.cmpi slt, %got, %c0 : i64
      %cur = layout.load %sh, @shard::@open_seg[%k] : !llvm.ptr -> i64
      %open = arith.cmpi sge, %cur, %c0 : i64
      %off0 = layout.load %sh, @shard::@open_off[%k] : !llvm.ptr -> i64
      %up = arith.addi %off0, %c4095 : i64
      %al = arith.andi %up, %cm4096 : i64
      %off = arith.select %align, %al, %off0 : i64
      %end = arith.addi %off, %len : i64
      %fits = arith.cmpi ule, %end, %seg : i64
      %ok0 = arith.andi %none, %open : i1
      %ok = arith.andi %ok0, %fits : i1
      %g = arith.select %ok, %k, %got : i64
      scf.yield %g : i64
    }
    return %r : i64
  }
  func.func private @reserve_in(%sh: !llvm.ptr, %cls: i64, %len: i64, %align: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %c2 = arith.constant 2 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %z8 = arith.constant 0 : i8
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %r = scf.while (%tries = %c0) : (i64) -> i64 {
      %cur = layout.load %sh, @shard::@open_seg[%cls] : !llvm.ptr -> i64
      %off0 = layout.load %sh, @shard::@open_off[%cls] : !llvm.ptr -> i64
      %up = arith.addi %off0, %c4095 : i64
      %al = arith.andi %up, %cm4096 : i64
      %off = arith.select %align, %al, %off0 : i64
      %end = arith.addi %off, %len : i64
      %has = arith.cmpi sge, %cur, %c0 : i64
      %fits = arith.cmpi ule, %end, %seg : i64
      %ok = arith.andi %has, %fits : i1
      %res:2 = scf.if %ok -> (i1, i64) {
        %e = func.call @st_seg_ent(%s, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
        %buf = layout.load %e, @seg::@img : !llvm.ptr -> !llvm.ptr
        %pad = arith.subi %off, %off0 : i64
        %nul = llvm.mlir.zero : !llvm.ptr
        %img = llvm.icmp "ne" %buf, %nul : !llvm.ptr
        scf.if %img {
          %pp = llvm.getelementptr %buf[%off0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @memset(%pp, %z8, %pad) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        }
        layout.store %end, %sh, @shard::@open_off[%cls] : i64, !llvm.ptr
        layout.store %end, %e, @seg::@end : i64, !llvm.ptr
        %base = func.call @st_seg_base(%cur) : (i64) -> i64
        %addr = arith.addi %base, %off : i64
        %now = func.call @st_now(%s) : (!llvm.ptr) -> i64
        func.call @st_acct_add(%s, %addr, %len, %now) : (!llvm.ptr, i64, i64, i64) -> ()
        %f = arith.constant false
        scf.yield %f, %addr : i1, i64
      } else {
        // Close the current segment (written out by the next commit) and
        // open another.
        scf.if %has {
          %e = func.call @st_seg_ent(%s, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
          layout.store %c2, %e, @seg::@state : i64, !llvm.ptr
          func.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
          %pv51 = layout.addr %sh, @shard::@closed : !llvm.ptr
          %pr = func.call @st_pv_push(%pv51, %cur, %c0) : (!llvm.ptr, i64, i64) -> i64
          %cm1 = arith.constant -1 : i64
          layout.store %cm1, %sh, @shard::@open_seg[%cls] : i64, !llvm.ptr
        }
        %kdir = layout.constant @PLACE_DIRECT
        %isdir = arith.cmpi eq, %cls, %kdir : i64
        %ns = func.call @seg_open(%sh, %isdir) : (!llvm.ptr, i1) -> i64
        %bad = arith.cmpi slt, %ns, %c0 : i64
        %c1 = arith.constant 1 : i64
        %again = arith.cmpi ult, %tries, %c1 : i64
        %t = arith.constant true
        %good = arith.xori %bad, %t : i1
        %cont = arith.andi %good, %again : i1
        scf.if %good {
          layout.store %ns, %sh, @shard::@open_seg[%cls] : i64, !llvm.ptr
          %ne = func.call @st_seg_ent(%s, %ns) : (!llvm.ptr, i64) -> !llvm.ptr
          %start = layout.load %ne, @seg::@written : !llvm.ptr -> i64
          layout.store %start, %sh, @shard::@open_off[%cls] : i64, !llvm.ptr
        }
        %v = arith.select %bad, %ns, %c0 : i64
        scf.yield %cont, %v : i1, i64
      }
      scf.condition(%res#0) %res#1 : i64
    } do {
    ^bb0(%x: i64):
      %c1b = arith.constant 1 : i64
      scf.yield %c1b : i64
    }
    return %r : i64
  }
  // RAM image pointer of a segment byte address, or null once written out.
  func.func private @seg_ptr(%s: !llvm.ptr, %addr: i64) -> !llvm.ptr {
    %i = func.call @st_seg_of(%addr) : (i64) -> i64
    %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %bufp = layout.addr %e, @seg::@img : !llvm.ptr
    %buf = llvm.load %bufp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null71 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %buf, %null71 : !llvm.ptr
    %base = func.call @st_seg_base(%i) : (i64) -> i64
    %o = arith.subi %addr, %base : i64
    %vf = layout.load %e, @seg::@valid : !llvm.ptr -> i64
    %early = arith.cmpi ult, %o, %vf : i64
    %disk = arith.ori %none, %early : i1
    %r = scf.if %disk -> (!llvm.ptr) {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    } else {
      %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // RAM image pointer of a data address, null when its bytes are only on the
  // device (written out, or a direct segment).
  func.func @st_img_ptr(%s: !llvm.ptr, %addr: i64) -> !llvm.ptr {
    %p = func.call @seg_ptr(%s, %addr) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // Reserves len bytes, 4 KiB aligned, in the shard's direct stream (shard
  // lock held): byte address | -errno.  When segments are scarce the class
  // folds into the hot stream (st_reserve), whose segment has an image:
  // the caller checks st_img_ptr and copies into it instead.
  func.func @st_reserve_direct(%sh: !llvm.ptr, %len: i64) -> i64 {
    %t = arith.constant true
    %k = layout.constant @PLACE_DIRECT
    %a = func.call @st_reserve(%sh, %k, %len, %t) : (!llvm.ptr, i64, i64, i1) -> i64
    return %a : i64
  }
  // Appends len bytes of data to the shard's log stream of placement class
  // cls (shard lock held).
  func.func @st_append(%sh: !llvm.ptr, %cls: i64, %src: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %a = func.call @st_reserve(%sh, %cls, %len, %f) : (!llvm.ptr, i64, i64, i1) -> i64
    %ok = arith.cmpi sgt, %a, %c0 : i64
    scf.if %ok {
      %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
      %p = func.call @seg_ptr(%s, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = llvm.call @memcpy(%p, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %a : i64
  }
  // Appends {a, b} to the summary of the segment holding addr (under the
  // segment's own @sum_lock, so writers on different segments never
  // meet).  pmem addresses have no segment and no summary.  0 | -ENOMEM.
  func.func private @sum_add(%s: !llvm.ptr, %addr: i64, %a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    %r = scf.if %pm -> (i64) {
      scf.yield %c0 : i64
    } else {
      %i = func.call @st_seg_of(%addr) : (i64) -> i64
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sum = layout.addr %e, @seg::@sum : !llvm.ptr
      %sl = layout.addr %e, @seg::@sum_lock : !llvm.ptr
      llvm.call @spin_lock(%sl) : (!llvm.ptr) -> ()
      %p = func.call @st_pv_push(%sum, %a, %b) : (!llvm.ptr, i64, i64) -> i64
      llvm.call @spin_unlock(%sl) : (!llvm.ptr) -> ()
      scf.yield %p : i64
    }
    return %r : i64
  }
  // Summary entry of extent eid of shard sh placed at lba.  0 | -ENOMEM.
  func.func @st_sum_extent(%sh: !llvm.ptr, %eid: i64, %lba: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %kind = layout.constant @SUM_EXTENT
    %hi = arith.shli %idx, %c16 : i64
    %a = arith.ori %kind, %hi : i64
    %r = func.call @sum_add(%s, %lba, %a, %eid) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }
  // Summary entry of a node of tree `tag` (shard << 8 | tree, the tag of
  // its image) written at addr.  0 | -ENOMEM.
  func.func @st_sum_node(%s: !llvm.ptr, %tag: i64, %addr: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %kind = layout.constant @SUM_NODE
    %hi = arith.shli %tag, %c8 : i64
    %a = arith.ori %kind, %hi : i64
    %r = func.call @sum_add(%s, %addr, %a, %addr) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }
  // Reads len bytes at a data address into dst: from the segment's RAM
  // image while it has one, else from the disk (st_read_dev).
  // [addr, addr + len) lies in one segment (the image is the segment's 4
  // MiB; the next segment may have an image the disk read would miss).
  // The caller is inside a reader epoch.
  func.func @st_read(%s: !llvm.ptr, %addr: i64, %dst: !llvm.ptr, %len: i64, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @seg_ptr(%s, %addr) : (!llvm.ptr, i64) -> !llvm.ptr
    %ram = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %ram -> (i64) {
      %m = llvm.call @memcpy(%dst, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %x = func.call @st_read_dev(%s, %addr, %dst, %len, %cls) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Reads len bytes at a data address into dst from the device (the
  // covering 4 KiB blocks into a bounce buffer), whatever RAM image the
  // segment has: what a scrub verifies (store/scrub.mlir).  0 | -errno.
  func.func @st_read_dev(%s: !llvm.ptr, %addr: i64, %dst: !llvm.ptr, %len: i64, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lo = arith.andi %addr, %cm4096 : i64
    %end = arith.addi %addr, %len : i64
    %eu = arith.addi %end, %c4095 : i64
    %hi = arith.andi %eu, %cm4096 : i64
    %n = arith.subi %hi, %lo : i64
    %tmp = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %r = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      %io = func.call @st_dev_io(%s, %c0, %lo, %tmp, %n, %cls) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %io, %c0 : i64
      scf.if %ok {
        %d = arith.subi %addr, %lo : i64
        %sp = llvm.getelementptr %tmp[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%dst, %sp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      llvm.call @free(%tmp) : (!llvm.ptr) -> ()
      scf.yield %io : i64
    }
    return %r : i64
  }

  // ---- metadata blocks ---------------------------------------------------
  // pmem slot map: one bit per 4 KiB slot of the window (slots 0/1 hold
  // the superblocks), set while the slot holds a live block.  Marking and
  // allocation are lock-free: a slot is claimed by a CAS that sets its bit
  // in a word whose free bits cttz finds, and freed by an atomic and.  Each
  // shard starts its search at its own share of the map (its index x words
  // / shards, @store::@pmem_rot advances it past the last word that had a
  // free slot, as segalloc's per-shard caches do for segments), so shards
  // allocating at once claim different words.  Alloc O(1) amortised
  // (O(words) when the window is nearly full), mark O(1); 1 bit per slot.
  func.func private @pm_mark(%s: !llvm.ptr, %slot: i64, %used: i1) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %cm1 = arith.constant -1 : i64
    %map = layout.load %s, @store::@pmem_map : !llvm.ptr -> !llvm.ptr
    %wi = arith.shrui %slot, %c6 : i64
    %bi = arith.andi %slot, %c63 : i64
    %bit = arith.shli %c1, %bi : i64
    %wp = llvm.getelementptr %map[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    scf.if %used {
      %o = llvm.atomicrmw _or %wp, %bit acq_rel : !llvm.ptr, i64
    } else {
      %nb = arith.xori %bit, %cm1 : i64
      %o = llvm.atomicrmw _and %wp, %nb acq_rel : !llvm.ptr, i64
    }
    return
  }
  // A free pmem slot for shard sh: its tagged address or -ENOSPC.
  func.func private @pm_alloc(%s: !llvm.ptr, %sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %tag = arith.constant 4611686018427387904 : i64
    %enospc = arith.constant -28 : i64
    %map = layout.load %s, @store::@pmem_map : !llvm.ptr -> !llvm.ptr
    %n = layout.load %s, @store::@pmem_slots : !llvm.ptr -> i64
    %n63 = arith.addi %n, %c63 : i64
    %nw = arith.shrui %n63, %c6 : i64
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %rp = layout.addr %sh, @shard::@pmem_rot : !llvm.ptr
    %rot = llvm.load %rp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %nsh = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %share0 = arith.muli %idx, %nw : i64
    %share = arith.divui %share0, %nsh : i64
    %start0 = arith.addi %share, %rot : i64
    %start = arith.remui %start0, %nw : i64
    // (words tried, slot found or -1)
    %res:2 = scf.while (%k = %c0, %got = %cm1) : (i64, i64) -> (i64, i64) {
      %none = arith.cmpi slt, %got, %c0 : i64
      %more = arith.cmpi ult, %k, %nw : i64
      %go = arith.andi %none, %more : i1
      scf.condition(%go) %k, %got : i64, i64
    } do {
    ^bb0(%k0: i64, %g0: i64):
      %wi0 = arith.addi %start, %k0 : i64
      %wi = arith.remui %wi0, %nw : i64
      %wp = llvm.getelementptr %map[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      // Bits past the last slot count as used.
      %base = arith.shli %wi, %c6 : i64
      %left = arith.subi %n, %base : i64
      %full = arith.cmpi uge, %left, %c64 : i64
      %lb = arith.shli %c1, %left : i64
      %lm = arith.subi %lb, %c1 : i64
      %valid = arith.select %full, %cm1, %lm : i64
      %claim = scf.while (%t = %c0) : (i64) -> i64 {
        %w = llvm.load %wp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %inv = arith.xori %w, %cm1 : i64
        %free = arith.andi %inv, %valid : i64
        %has = arith.cmpi ne, %free, %c0 : i64
        %r = scf.if %has -> (i64) {
          %b = math.cttz %free : i64
          %bit = arith.shli %c1, %b : i64
          %nwv = arith.ori %w, %bit : i64
          %x = llvm.cmpxchg %wp, %w, %nwv acq_rel monotonic : !llvm.ptr, i64
          %ok = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          %slot = arith.addi %base, %b : i64
          %km2 = arith.constant -2 : i64
          %v = arith.select %ok, %slot, %km2 : i64
          scf.yield %v : i64
        } else {
          scf.yield %cm1 : i64
        }
        // -2: lost the CAS, try the word again.
        %km2b = arith.constant -2 : i64
        %retry = arith.cmpi eq, %r, %km2b : i64
        scf.condition(%retry) %r : i64
      } do {
      ^bb0(%r2: i64):
        scf.yield %r2 : i64
      }
      %found = arith.cmpi sge, %claim, %c0 : i64
      scf.if %found {
        llvm.store %k0, %rp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %k1 = arith.addi %k0, %c1 : i64
      scf.yield %k1, %claim : i64, i64
    }
    %ok = arith.cmpi sge, %res#1, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %o = arith.shli %res#1, %c12 : i64
      %a = arith.ori %o, %tag : i64
      scf.yield %a : i64
    } else {
      scf.yield %enospc : i64
    }
    return %r : i64
  }
  // A new metadata block address for the shard (shard lock held).
  func.func @st_meta_alloc(%sh: !llvm.ptr) -> i64 {
    %c4096 = arith.constant 4096 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %pm = func.call @st_is_pmem(%s) : (!llvm.ptr) -> i1
    %r = scf.if %pm -> (i64) {
      %a = func.call @pm_alloc(%s, %sh) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %a : i64
    } else {
      %t = arith.constant true
      %km = layout.constant @PLACE_META
      %a = func.call @st_reserve(%sh, %km, %c4096, %t) : (!llvm.ptr, i64, i64, i1) -> i64
      scf.yield %a : i64
    }
    return %r : i64
  }
  // Stores a metadata block image: into the segment image (written by the
  // commit's range writes) or into the pmem slot (persisted now).
  func.func @st_meta_put(%s: !llvm.ptr, %addr: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    %r = scf.if %pm -> (i64) {
      %off = arith.andi %addr, %mask : i64
      %slot = arith.shrui %off, %c12 : i64
      %w = func.call @st_pm_write(%s, %slot, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %w : i64
    } else {
      %p = func.call @seg_ptr(%s, %addr) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = llvm.call @memcpy(%p, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func @st_meta_read(%s: !llvm.ptr, %addr: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    %r = scf.if %pm -> (i64) {
      %off = arith.andi %addr, %mask : i64
      %slot = arith.shrui %off, %c12 : i64
      %p = func.call @pm_slot_get(%s, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %null74 = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %p, %null74 : !llvm.ptr
      %rr = scf.if %none -> (i64) {
        scf.yield %eio : i64
      } else {
        %m = llvm.call @memcpy(%buf, %p, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.call @pmem_put() : () -> ()
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      %c0r = arith.constant 0 : i64
      %rr = func.call @st_read(%s, %addr, %buf, %c4096, %c0r) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // ---- frees and pins ------------------------------------------------------
  // Queues len bytes at addr to be returned after the next durable commit
  // (shard lock held).
  func.func @st_free(%sh: !llvm.ptr, %addr: i64, %len: i64) {
    %pv52 = layout.addr %sh, @shard::@frees : !llvm.ptr
    %r = func.call @st_pv_push(%pv52, %addr, %len) : (!llvm.ptr, i64, i64) -> i64
    %one18 = arith.constant 1 : i64
    layout.store %one18, %sh, @shard::@dirty : i64, !llvm.ptr
    return
  }
  // Applies a detached free list (after a reader grace period: a reader
  // may still copy from a location it looked up before the references were
  // dropped); frees the list.
  func.func @st_apply_frees(%s: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      func.call @st_rd_sync(%s) : (!llvm.ptr) -> ()
    }
    // The candidates overwrite the consumed pairs' first words in place
    // (entry k <= i of the list).
    %emptied = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %pe = func.call @st_pv_at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = layout.load %pe, @pair::@a : !llvm.ptr -> i64
      %l = layout.load %pe, @pair::@b : !llvm.ptr -> i64
      %x = func.call @acct_sub(%s, %a, %l) : (!llvm.ptr, i64, i64) -> i64
      %hit = arith.cmpi sge, %x, %c0 : i64
      %k2 = scf.if %hit -> (i64) {
        %cp = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %x, %cp : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k2 : i64
    }
    %any = arith.cmpi ne, %emptied, %c0 : i64
    scf.if %any {
      func.call @release_segs(%s, %p, %emptied) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @st_free_opt(%p) : (!llvm.ptr) -> ()
    return
  }

  // ---- B+tree callbacks (ctx = shard) --------------------------------------
  // A replaced or dropped node returns to its segment after the commit.
  func.func private @cb_release(%sh: !llvm.ptr, %addr: i64) {
    %c4096 = arith.constant 4096 : i64
    func.call @st_free(%sh, %addr, %c4096) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // A node read for a tree of shard sh (shard lock held, or a read-ahead
  // task of the holder).  Inside a pager section (@shard::@pager): an
  // address in the stash is copied from it; a node whose bytes are only on
  // the device is not read when the section defers, but named in
  // @st_pager::@miss and answered -EAGAIN (the tree is left unchanged,
  // store/bptree.mlir), so the section's owner reads it with the lock
  // dropped (st_pager_fill).  RAM-image and pmem nodes are copied at once.
  func.func private @cb_read(%sh: !llvm.ptr, %addr: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %pg = layout.load %sh, @shard::@pager : !llvm.ptr -> !llvm.ptr
    %in = llvm.icmp "ne" %pg, %null : !llvm.ptr
    %r = scf.if %in -> (i64) {
      %page = func.call @pager_find(%pg, %addr) : (!llvm.ptr, i64) -> !llvm.ptr
      %hit = llvm.icmp "ne" %page, %null : !llvm.ptr
      %x = scf.if %hit -> (i64) {
        %m = llvm.call @memcpy(%buf, %page, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %df = layout.load %pg, @st_pager::@defer : !llvm.ptr -> i64
        %defer = arith.cmpi ne, %df, %c0 : i64
        // A pmem node is cheap to read in place; a log address is cheap
        // while its segment image is in RAM (seg_ptr takes log addresses
        // only).
        %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
        %cheap = scf.if %pm -> (i1) {
          scf.yield %pm : i1
        } else {
          %ip = func.call @seg_ptr(%s, %addr) : (!llvm.ptr, i64) -> !llvm.ptr
          %inram = llvm.icmp "ne" %ip, %null : !llvm.ptr
          scf.yield %inram : i1
        }
        %t = arith.constant true
        %dev = arith.xori %cheap, %t : i1
        %skip = arith.andi %defer, %dev : i1
        %y = scf.if %skip -> (i64) {
          layout.store %addr, %pg, @st_pager::@miss atomic monotonic : i64, !llvm.ptr
          scf.yield %eagain : i64
        } else {
          %v = func.call @st_meta_read(%s, %addr, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %v = func.call @st_meta_read(%s, %addr, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // ---- node reads outside the shard lock (pager) -------------------------
  // A B+tree node fault holds the shard lock (a sleeping mutex) for the
  // device read, stalling every reader and writer of the shard.  A
  // restartable section (one whose calls modify nothing before their node
  // reads, as every bpt_* call faults its path before shadowing it, or a
  // read-only one) runs inside a pager (@st_pager, on the owner's stack):
  //   st_pager_init(pg)                      empty stash, no deferral
  //   st_pager_begin(sh, pg, defer)          after st_lock: device node reads
  //                                          defer when defer != 0
  //   st_pager_end(sh)                       before st_unlock
  //   st_pager_missed(pg) -> i1              the last calls hit a deferred read
  //   st_pager_fill(sh, pg) -> 0 | -errno    lock held, a miss pending: drops
  //       the lock, reads and keeps the missed node image, retakes the
  //       lock; the caller then retries its call (or resumes its section
  //       when st_shard_ver is unchanged, i.e. no tree changed meanwhile)
  //   st_pager_add(pg, addr, page)           stashes an image read ahead
  //                                          (the cleaner's summary nodes)
  //   st_pager_free(pg)                      frees the stash
  //   st_shard_ver(sh) -> i64                sum of the trees' bpt_mods
  //   st_paged(sh, fn, ctx) -> fn's result | -errno of a read
  //       a read-only section as a whole: takes a reader epoch and the
  //       shard lock, runs fn(ctx) in a deferring pager and, after each
  //       miss, reads the node with the lock dropped and runs fn again
  //       (a read-only fn sees the trees afresh, so a rerun needs no
  //       version check); from the @READ_RESTARTS-th rerun on its reads
  //       happen under the lock (progress under a stream of writers).
  //       The pager is on st_paged's stack.  fn: (ctx) -> i64, modifying
  //       no tree; O(1) beyond fn's runs.
  // The stash holds the last @PAGER_MAX images (a ring); a deferred node
  // address stays valid while the owner holds the reader epoch (its
  // segment is freed and reused only after a grace period), and the image
  // is verified as usual when the tree installs it.  This is the latch-
  // release-on-I/O protocol of buffer managers (the page is read without
  // the latch, the operation restarted; Graefe, "A Survey of B-Tree
  // Locking Techniques", ACM TODS 35(3), 2010, §5) with the optimistic
  // validation of OLFIT (Cha et al., VLDB 2001) at section level.  Cost:
  // O(@PAGER_MAX) per stash lookup, O(1) per deferral.
  func.func @st_pager_init(%pg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %pg, @st_pager::@defer : i64, !llvm.ptr
    layout.store %c0, %pg, @st_pager::@miss : i64, !llvm.ptr
    layout.store %c0, %pg, @st_pager::@n : i64, !llvm.ptr
    return
  }
  func.func @st_pager_begin(%sh: !llvm.ptr, %pg: !llvm.ptr, %defer: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %defer, %pg, @st_pager::@defer : i64, !llvm.ptr
    layout.store %c0, %pg, @st_pager::@miss : i64, !llvm.ptr
    layout.store %pg, %sh, @shard::@pager : !llvm.ptr, !llvm.ptr
    return
  }
  func.func @st_pager_end(%sh: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %sh, @shard::@pager : !llvm.ptr, !llvm.ptr
    return
  }
  func.func @st_pager_missed(%pg: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %m = layout.load %pg, @st_pager::@miss atomic monotonic : !llvm.ptr -> i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }
  // Stashed image of addr, or null.
  func.func private @pager_find(%pg: !llvm.ptr, %addr: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @PAGER_MAX
    %n0 = layout.load %pg, @st_pager::@n : !llvm.ptr -> i64
    %n = arith.minui %n0, %max : i64
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%f = %null) -> (!llvm.ptr) : i64 {
      %a = layout.load %pg, @st_pager::@addr[%k] : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %a, %addr : i64
      %p = layout.load %pg, @st_pager::@page[%k] : !llvm.ptr -> !llvm.ptr
      %v = arith.select %eq, %p, %f : !llvm.ptr
      scf.yield %v : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func @st_pager_add(%pg: !llvm.ptr, %addr: i64, %page: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %max = layout.constant @PAGER_MAX
    %n = layout.load %pg, @st_pager::@n : !llvm.ptr -> i64
    %k = arith.remui %n, %max : i64
    %full = arith.cmpi uge, %n, %max : i64
    scf.if %full {
      %old = layout.load %pg, @st_pager::@page[%k] : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%old) : (!llvm.ptr) -> ()
    }
    layout.store %addr, %pg, @st_pager::@addr[%k] : i64, !llvm.ptr
    layout.store %page, %pg, @st_pager::@page[%k] : !llvm.ptr, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %pg, @st_pager::@n : i64, !llvm.ptr
    return
  }
  func.func @st_pager_free(%pg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @PAGER_MAX
    %n0 = layout.load %pg, @st_pager::@n : !llvm.ptr -> i64
    %n = arith.minui %n0, %max : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %p = layout.load %pg, @st_pager::@page[%k] : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    layout.store %c0, %pg, @st_pager::@n : i64, !llvm.ptr
    return
  }
  func.func @st_pager_fill(%sh: !llvm.ptr, %pg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %a = layout.load %pg, @st_pager::@miss atomic monotonic : !llvm.ptr -> i64
    layout.store %c0, %pg, @st_pager::@miss : i64, !llvm.ptr
    %df = layout.load %pg, @st_pager::@defer : !llvm.ptr -> i64
    func.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
    func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %kr = layout.constant @SHST_NODE_UNLOCKED
    %ka = layout.addr %sh, @shard::@stats[%kr] : !llvm.ptr
    %one = arith.constant 1 : i64
    %ko = llvm.atomicrmw add %ka, %one monotonic : !llvm.ptr, i64
    %page = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %nop = llvm.icmp "eq" %page, %null : !llvm.ptr
    %r = scf.if %nop -> (i64) {
      scf.yield %enomem : i64
    } else {
      %rd = func.call @st_meta_read(%s, %a, %page) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %rd : i64
    }
    func.call @st_lock(%sh) : (!llvm.ptr) -> ()
    func.call @st_pager_begin(%sh, %pg, %df) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      func.call @st_pager_add(%pg, %a, %page) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    } else {
      func.call @st_free_opt(%page) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }
  func.func @st_shard_ver(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nt = layout.constant @TREES
    %v = scf.for %k = %c0 to %nt step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %t = layout.addr %sh, @shard::@trees[%k] : !llvm.ptr
      %m = llvm.call @bpt_mods(%t) : (!llvm.ptr) -> i64
      %a2 = arith.addi %a, %m : i64
      scf.yield %a2 : i64
    }
    return %v : i64
  }
  func.func @st_paged(%sh: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %maxr = layout.constant @READ_RESTARTS
    %pgsz = layout.size @st_pager
    %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
    %rd = func.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    func.call @st_lock(%sh) : (!llvm.ptr) -> ()
    func.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    // (again, restarts) -> result
    %r:2 = scf.while (%again = %t, %rs = %c0) : (i1, i64) -> (i64, i64) {
      %v = llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
      %m = func.call @st_pager_missed(%pg) : (!llvm.ptr) -> i1
      %res:3 = scf.if %m -> (i1, i64, i64) {
        %f = func.call @st_pager_fill(%sh, %pg) : (!llvm.ptr, !llvm.ptr) -> i64
        %fok = arith.cmpi eq, %f, %c0 : i64
        %rs1 = arith.addi %rs, %c1 : i64
        %last = arith.cmpi uge, %rs1, %maxr : i64
        scf.if %last {
          func.call @st_pager_begin(%sh, %pg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        scf.yield %fok, %f, %rs1 : i1, i64, i64
      } else {
        %f = arith.constant false
        scf.yield %f, %v, %rs : i1, i64, i64
      }
      scf.condition(%res#0) %res#1, %res#2 : i64, i64
    } do {
    ^bb0(%x: i64, %n: i64):
      scf.yield %t, %n : i1, i64
    }
    func.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
    func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    func.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    func.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
    return %r#0 : i64
  }
  func.func private @cb_alloc(%sh: !llvm.ptr) -> i64 {
    %a = func.call @st_meta_alloc(%sh) : (!llvm.ptr) -> i64
    return %a : i64
  }
  // The node goes into its segment's summary first: a node written there
  // is always found by the cleaner.  Called concurrently by bpt_flush for
  // different addresses (summary under the segment's @sum_lock, the image
  // into its own bytes of the segment image or pmem slot).
  func.func private @cb_write(%sh: !llvm.ptr, %addr: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %t16 = layout.load %img, @bpt_img::@tag : !llvm.ptr -> i16
    %tag = arith.extui %t16 : i16 to i64
    %sa = func.call @st_sum_node(%s, %tag, %addr) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %sa, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %w = func.call @st_meta_put(%s, %addr, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %w : i64
    } else {
      scf.yield %sa : i64
    }
    return %r : i64
  }
  func.func @st_make_ops() -> !llvm.ptr {
    %c32 = arith.constant 32 : i64
    %t = llvm.call @alloc(%c32) : (i64) -> !llvm.ptr
    %null75 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %null75 : !llvm.ptr
    scf.if %none {
    } else {
      %p0 = work.fn_addr @cb_release
      %p1 = work.fn_addr @cb_read
      %p2 = work.fn_addr @cb_alloc
      %p3 = work.fn_addr @cb_write
      layout.store %p0, %t, @bpt_ops::@release : !llvm.ptr, !llvm.ptr
      layout.store %p1, %t, @bpt_ops::@read : !llvm.ptr, !llvm.ptr
      layout.store %p2, %t, @bpt_ops::@alloc : !llvm.ptr, !llvm.ptr
      layout.store %p3, %t, @bpt_ops::@write : !llvm.ptr, !llvm.ptr
    }
    return %t : !llvm.ptr
  }

  // ---- extent table (shard lock held) --------------------------------------
  // Extent descriptor (@extent, 64 B, extent tree value; key (eid, 0, 0)):
  //   0 lba  8 stored | logical << 32  16 codec | crc32c << 32  24 refs
  //   32 birth time  40/48 BLAKE3-128 fingerprint of the logical bytes
  //   56 owner: the object a delta extent belongs to, else 0
  // 1 found (descriptor copied) | 0 | -errno.
  func.func @st_ext_get(%sh: !llvm.ptr, %eid: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %li19 = layout.constant @TREE_EXT
    %t = layout.addr %sh, @shard::@trees[%li19] : !llvm.ptr
    %r = llvm.call @bpt_get(%t, %eid, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @st_ext_put(%sh: !llvm.ptr, %eid: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %li20 = layout.constant @TREE_EXT
    %t = layout.addr %sh, @shard::@trees[%li20] : !llvm.ptr
    %r = llvm.call @bpt_put(%t, %eid, %c0, %c0, %d) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %one21 = arith.constant 1 : i64
    layout.store %one21, %sh, @shard::@dirty : i64, !llvm.ptr
    return %r : i64
  }
  // Inserts a new extent with refcount 1, enters it into its segment's
  // summary and enters its fingerprint into the @FP_IDX index (a zero
  // fingerprint, used by delta extents, is not indexed); returns its id or
  // -errno with no descriptor left (summary entries of the failed id are
  // dropped by the cleaner, which checks each against the trees).
  func.func @st_ext_add(%sh: !llvm.ptr, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %la22 = layout.addr %sh, @shard::@ws : !llvm.ptr
    %eid = layout.load %la22, @shard_state::@next_ext : !llvm.ptr -> i64
    %n1 = arith.addi %eid, %c1 : i64
    %la23 = layout.addr %sh, @shard::@ws : !llvm.ptr
    layout.store %n1, %la23, @shard_state::@next_ext : i64, !llvm.ptr
    layout.store %c1, %d, @extent::@refs : i64, !llvm.ptr
    // An inline extent has no device bytes: no summary, no fingerprint.
    %inl = llvm.call @ext_inline(%d) : (!llvm.ptr) -> i1
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %sa0 = scf.if %inl -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = func.call @st_sum_extent(%sh, %eid, %lba) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    // The second copy lies in another segment: its summary names it too.
    %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
    %hasm0 = arith.cmpi ne, %mir, %c0 : i64
    %tru = arith.constant true
    %ninl = arith.xori %inl, %tru : i1
    %hasm = arith.andi %hasm0, %ninl : i1
    %sa1 = scf.if %hasm -> (i64) {
      %x = func.call @st_sum_extent(%sh, %eid, %mir) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %sa = arith.minsi %sa0, %sa1 : i64
    %saok = arith.cmpi eq, %sa, %c0 : i64
    %r = scf.if %saok -> (i64) {
      %p = func.call @st_ext_put(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %sa : i64
    }
    %bad = arith.cmpi slt, %r, %c0 : i64
    %res = scf.if %bad -> (i64) {
      scf.yield %r : i64
    } else {
      // The candidate index entry is written with the descriptor (same
      // commit); every extent of a fingerprint is indexed.
      %li2 = arith.constant 0 : i64
      %fp = layout.load %d, @extent::@fp[%li2] : !llvm.ptr -> i64
      %hasfp = arith.cmpi ne, %fp, %c0 : i64
      %idxit = arith.andi %hasfp, %ninl : i1
      %ix = scf.if %idxit -> (i64) {
        %kfi = layout.constant @FP_IDX
        %p = llvm.call @sidx_put_locked(%sh, %kfi, %fp, %eid) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %p : i64
      } else {
        scf.yield %c0 : i64
      }
      %ixbad = arith.cmpi slt, %ix, %c0 : i64
      scf.if %idxit {
        scf.if %ixbad {
          // All or nothing: the descriptor goes again (its leaf is
          // resident and dirty); the caller keeps the appended bytes.
          %li3 = layout.constant @TREE_EXT
          %te = layout.addr %sh, @shard::@trees[%li3] : !llvm.ptr
          %dx = llvm.call @bpt_del(%te, %eid, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        } else {
          func.call @fpf_note(%sh, %fp) : (!llvm.ptr, i64) -> ()
        }
      }
      %ixr = arith.select %ixbad, %ix, %eid : i64
      scf.yield %ixr : i64
    }
    return %res : i64
  }
  // ---- fingerprint pre-check (shard lock held) -----------------------------
  // @shard::@fpf is a blocked Bloom filter (lib/container/bloom.mlir) over
  // the fingerprints of the shard's @FP_IDX entries, so the common
  // negative dedup lookup (a unique chunk) skips the index-tree descent.
  // Mount builds it from the tree once replay has installed the roots
  // (st_fpf_load), so it covers every entry; st_ext_add adds each new
  // fingerprint; deleted fingerprints keep their bits (a false positive
  // only costs the tree descent).  When more keys were added than it was
  // sized for (bloom_full) it is rebuilt from the tree for twice the
  // present entries (at least @FPF_MIN_KEYS): a rebuild of n entries
  // follows at least n adds, O(1) amortised per add.  A failed rebuild (no
  // memory under the shard lock) drops the filter: st_fp_find then answers
  // from the tree alone, exactly, until the next mount.  Measured
  // (test_store_fp_bloom, 16384 entries): a miss costs 13-38 ns against
  // a 353-644 ns descent over resident nodes, 120-281 ns against
  // 0.6-12 ms on a mounted volume (a first_ge descent reads its path from
  // the device); 274 ppm false positives at half the sizing.

  // bpt_scan callbacks over the @FP_IDX range: count entries / add them.
  func.func private @fpf_count_cb(%n: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %x = llvm.load %n : !llvm.ptr -> i64
    %x1 = arith.addi %x, %c1 : i64
    llvm.store %x1, %n : i64, !llvm.ptr
    return %c0 : i64
  }
  func.func private @fpf_add_cb(%f: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %p1 = llvm.getelementptr %k[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %fp = llvm.load %p1 : !llvm.ptr -> i64
    llvm.call @bloom_add(%f, %fp) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }
  // A filter of every @FP_IDX fingerprint in the shard's index tree,
  // sized for twice their number, or null and -ENOMEM | the scan's -errno.
  // O(n) for n entries (two scans of the @FP_IDX range).
  func.func private @fpf_build(%sh: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kfi = layout.constant @FP_IDX
    %ti = layout.constant @TREE_SIDX
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %np = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %np : i64, !llvm.ptr
    %ccb = work.fn_addr @fpf_count_cb
    %sc = llvm.call @bpt_scan(%t, %kfi, %c0, %c0, %kfi, %cmax, %cmax, %ccb, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %n2 = arith.addi %n, %n : i64
    %minn = layout.constant @FPF_MIN_KEYS
    %cap = arith.maxui %n2, %minn : i64
    %bpk = layout.constant @FPF_BITS_PER_KEY
    %scok = arith.cmpi eq, %sc, %c0 : i64
    %r:2 = scf.if %scok -> (!llvm.ptr, i64) {
      %f = llvm.call @bloom_new(%cap, %bpk) : (i64, i64) -> !llvm.ptr
      %nof = llvm.icmp "eq" %f, %null : !llvm.ptr
      %x:2 = scf.if %nof -> (!llvm.ptr, i64) {
        scf.yield %null, %enomem : !llvm.ptr, i64
      } else {
        %acb = work.fn_addr @fpf_add_cb
        %sa = llvm.call @bpt_scan(%t, %kfi, %c0, %c0, %kfi, %cmax, %cmax, %acb, %f) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %saok = arith.cmpi eq, %sa, %c0 : i64
        %y:2 = scf.if %saok -> (!llvm.ptr, i64) {
          scf.yield %f, %c0 : !llvm.ptr, i64
        } else {
          llvm.call @bloom_free(%f) : (!llvm.ptr) -> ()
          scf.yield %null, %sa : !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1 : !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    } else {
      scf.yield %null, %sc : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // Builds the shard's filter at mount (trees loaded, shard not yet
  // shared).  0 | -ENOMEM | -errno of reading the index tree.
  func.func @st_fpf_load(%sh: !llvm.ptr) -> i64 {
    %f:2 = func.call @fpf_build(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
    layout.store %f#0, %sh, @shard::@fpf : !llvm.ptr, !llvm.ptr
    return %f#1 : i64
  }
  // A fingerprint was just indexed: into the filter when it exists, which
  // is rebuilt bigger once over its sizing (the fingerprint is already in
  // the tree, so the rebuild has it).
  func.func private @fpf_note(%sh: !llvm.ptr, %fp: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %f = layout.load %sh, @shard::@fpf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %f, %null : !llvm.ptr
    scf.if %has {
      llvm.call @bloom_add(%f, %fp) : (!llvm.ptr, i64) -> ()
      %full = llvm.call @bloom_full(%f) : (!llvm.ptr) -> i1
      scf.if %full {
        %nf:2 = func.call @fpf_build(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
        llvm.call @bloom_free(%f) : (!llvm.ptr) -> ()
        layout.store %nf#0, %sh, @shard::@fpf : !llvm.ptr, !llvm.ptr
      }
    }
    return
  }
  // The dedup candidate for a fingerprint (first 64 bits): the lowest
  // extent id indexed under it, or 0 (shard locked).  O(1) when the
  // pre-check filter rules the fingerprint out, else O(log n) (the index
  // tree descent).
  func.func @st_fp_find(%sh: !llvm.ptr, %fp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = layout.load %sh, @shard::@fpf : !llvm.ptr -> !llvm.ptr
    %hasf = llvm.icmp "ne" %f, %null : !llvm.ptr
    %maybe = scf.if %hasf -> (i1) {
      %m = llvm.call @bloom_maybe(%f, %fp) : (!llvm.ptr, i64) -> i1
      scf.yield %m : i1
    } else {
      %t1 = arith.constant true
      scf.yield %t1 : i1
    }
    %r = scf.if %maybe -> (i64) {
      %kfi = layout.constant @FP_IDX
      %ti = layout.constant @TREE_SIDX
      %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
      %k = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g = llvm.call @bpt_first_ge(%t, %kfi, %fp, %c0, %k, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %k0 = llvm.load %k : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %k[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %k1 = llvm.load %p1 : !llvm.ptr -> i64
      %p2 = llvm.getelementptr %k[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %k2 = llvm.load %p2 : !llvm.ptr -> i64
      %got = arith.cmpi eq, %g, %c1 : i64
      %e0 = arith.cmpi eq, %k0, %kfi : i64
      %e1 = arith.cmpi eq, %k1, %fp : i64
      %e01 = arith.andi %e0, %e1 : i1
      %hit = arith.andi %got, %e01 : i1
      %x = arith.select %hit, %k2, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Drops an extent entry for good: index, fingerprint, cache; its bytes
  // are freed with the next commit.  0 | -errno (nothing changed).
  func.func private @ext_drop(%sh: !llvm.ptr, %eid: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %li24 = layout.constant @TREE_EXT
    %t = layout.addr %sh, @shard::@trees[%li24] : !llvm.ptr
    %x = llvm.call @bpt_del(%t, %eid, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %bad = arith.cmpi slt, %x, %c0 : i64
    scf.if %bad {
    } else {
      func.call @ext_forget(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    %r = arith.select %bad, %x, %c0 : i64
    return %r : i64
  }
  // The deleted extent's bytes, fingerprint entry and cached chunk go.
  func.func private @ext_forget(%sh: !llvm.ptr, %eid: i64, %d: !llvm.ptr) {
    %inl = llvm.call @ext_inline(%d) : (!llvm.ptr) -> i1
    scf.if %inl {
    } else {
      func.call @ext_forget_dev(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    // A composite's pieces lose the references it held (store/cdc.mlir).
    %comp = llvm.call @ext_composite(%d) : (!llvm.ptr) -> i1
    scf.if %comp {
      llvm.call @st_cdc_release(%sh, %eid) : (!llvm.ptr, i64) -> ()
    }
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %shard = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %key = func.call @st_cache_key(%s, %shard, %eid) : (!llvm.ptr, i64, i64) -> i64
    %cd = llvm.call @cache_drop(%key) : (i64) -> i64
    return
  }
  // A device extent's bytes and fingerprint entry go.
  func.func private @ext_forget_dev(%sh: !llvm.ptr, %eid: i64, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m32 = arith.constant 4294967295 : i64
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
    %stored = arith.andi %sl, %m32 : i64
    func.call @st_free(%sh, %lba, %stored) : (!llvm.ptr, i64, i64) -> ()
    %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
    %hasm = arith.cmpi ne, %mir, %c0 : i64
    scf.if %hasm {
      func.call @st_free(%sh, %mir, %stored) : (!llvm.ptr, i64, i64) -> ()
    }
    %li3 = arith.constant 0 : i64
    %fp = layout.load %d, @extent::@fp[%li3] : !llvm.ptr -> i64
    %hasfp = arith.cmpi ne, %fp, %c0 : i64
    scf.if %hasfp {
      %kfi = layout.constant @FP_IDX
      %y = llvm.call @sidx_del_locked(%sh, %kfi, %fp, %eid) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    return
  }
  // Adjusts an extent's refcount by delta (+1 share, -1 drop); the count
  // covers every live and history chunk version naming the extent.  At zero
  // the extent is freed.  Returns the new count, or -ENOENT | -errno.
  func.func @st_ext_ref(%sh: !llvm.ptr, %eid: i64, %delta: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %dsz = layout.size @extent
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %f = func.call @st_ext_get(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %found = arith.cmpi sgt, %f, %c0 : i64
    %r = scf.if %found -> (i64) {
      %refs = layout.load %d, @extent::@refs : !llvm.ptr -> i64
      %n = arith.addi %refs, %delta : i64
      %zero = arith.cmpi eq, %n, %c0 : i64
      %w = scf.if %zero -> (i64) {
        %x = func.call @ext_drop(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        layout.store %n, %d, @extent::@refs : i64, !llvm.ptr
        %p = func.call @st_ext_put(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %p : i64
      }
      %wbad = arith.cmpi slt, %w, %c0 : i64
      %v = arith.select %wbad, %w, %n : i64
      scf.yield %v : i64
    } else {
      %fbad = arith.cmpi slt, %f, %c0 : i64
      %miss = arith.select %fbad, %f, %enoent : i64
      scf.yield %miss : i64
    }
    return %r : i64
  }

  // ---- commit ---------------------------------------------------------------
  // Shard state (working state, ws at 280) -> record/checkpoint image.
  func.func private @fill_record(%sh: !llvm.ptr, %img: !llvm.ptr, %seq: i64, %type: i64, %txn: i64, %coord: i64, %state: !llvm.ptr) {
    %ssz = layout.size @shard_state
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %magic = arith.constant 3544406871752519762 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %m = llvm.call @memset(%img, %z8, %c4096) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %magic, %img, @crec::@magic : i64, !llvm.ptr
    %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
    layout.store %uuid, %img, @crec::@uuid : i64, !llvm.ptr
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    layout.store %idx, %img, @crec::@shard : i64, !llvm.ptr
    layout.store %seq, %img, @crec::@seq : i64, !llvm.ptr
    layout.store %type, %img, @crec::@type : i64, !llvm.ptr
    layout.store %txn, %img, @crec::@txn : i64, !llvm.ptr
    layout.store %coord, %img, @crec::@coord : i64, !llvm.ptr
    %dst = layout.addr %img, @crec::@state : !llvm.ptr
    %m2 = llvm.call @memcpy(%dst, %state, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cf64 = layout.addr %img, @crec::@crc : !llvm.ptr
    %c = func.call @st_blk_crc(%img, %cf64) : (!llvm.ptr, !llvm.ptr) -> i64
    layout.store %c, %img, @crec::@crc : i64, !llvm.ptr
    return
  }
  // Collects the shard's unwritten segment ranges {addr, len, buf} into an
  // alloc'd array, rounding every open segment's append point up to a
  // block (shard lock held).  The ranges' @seg::@written advances only when
  // their writes complete (st_write_ranges); a direct segment's appended
  // bytes were written by their writers before anything names them, so
  // its @written moves to the rounded end at once.  Returns (array, n),
  // or (null, -ENOMEM) with nothing changed.
  func.func @st_take_ranges(%sh: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %c3 = layout.constant @PLACE_CLASSES
    %la4 = layout.addr %sh, @shard::@closed : !llvm.ptr
    %nclosed = layout.load %la4, @pvec::@n : !llvm.ptr -> i64
    %total = arith.addi %nclosed, %c3 : i64
    %rsz = layout.size @range
    %bytes = arith.muli %total, %rsz : i64
    %arr = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nomem = llvm.icmp "eq" %arr, %null : !llvm.ptr
    %n = scf.if %nomem -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Round every open segment's append point (zeros up to the block).
      scf.for %cl = %c0 to %c3 step %c1 : i64 {
        %cur = layout.load %sh, @shard::@open_seg[%cl] : !llvm.ptr -> i64
        %has = arith.cmpi sge, %cur, %c0 : i64
        scf.if %has {
          %off = layout.load %sh, @shard::@open_off[%cl] : !llvm.ptr -> i64
          %up = arith.addi %off, %c4095 : i64
          %al = arith.andi %up, %cm4096 : i64
          %e = func.call @st_seg_ent(%s, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
          %buf = layout.load %e, @seg::@img : !llvm.ptr -> !llvm.ptr
          %img = llvm.icmp "ne" %buf, %null : !llvm.ptr
          scf.if %img {
            %pp = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %pad = arith.subi %al, %off : i64
            "llvm.intr.memset"(%pp, %z8, %pad) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
          }
          layout.store %al, %sh, @shard::@open_off[%cl] : i64, !llvm.ptr
          layout.store %al, %e, @seg::@end : i64, !llvm.ptr
        }
      }
      %closed = layout.load %la4, @pvec::@buf : !llvm.ptr -> !llvm.ptr
      %cnt = scf.for %i = %c0 to %total step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %isopen = arith.cmpi uge, %i, %nclosed : i64
        %seg = scf.if %isopen -> (i64) {
          %cl = arith.subi %i, %nclosed : i64
          %cur = layout.load %sh, @shard::@open_seg[%cl] : !llvm.ptr -> i64
          scf.yield %cur : i64
        } else {
          %pe = func.call @st_pv_at(%closed, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = layout.load %pe, @pair::@a : !llvm.ptr -> i64
          scf.yield %v : i64
        }
        %valid = arith.cmpi sge, %seg, %c0 : i64
        %k2 = scf.if %valid -> (i64) {
          %e = func.call @st_seg_ent(%s, %seg) : (!llvm.ptr, i64) -> !llvm.ptr
          %w = layout.load %e, @seg::@written : !llvm.ptr -> i64
          %end0 = layout.load %e, @seg::@end : !llvm.ptr -> i64
          %eu = arith.addi %end0, %c4095 : i64
          %end = arith.andi %eu, %cm4096 : i64
          %some0 = arith.cmpi ult, %w, %end : i64
          %buf = layout.load %e, @seg::@img : !llvm.ptr -> !llvm.ptr
          %dimg = llvm.icmp "ne" %buf, %null : !llvm.ptr
          %t1 = arith.constant true
          %direct = arith.xori %dimg, %t1 : i1
          %dskip = arith.andi %some0, %direct : i1
          scf.if %dskip {
            layout.store %end, %e, @seg::@written atomic release : i64, !llvm.ptr
          }
          %some = arith.andi %some0, %dimg : i1
          %k3 = scf.if %some -> (i64) {
            %base = func.call @st_seg_base(%seg) : (i64) -> i64
            %a = arith.addi %base, %w : i64
            %l = arith.subi %end, %w : i64
            %bp = llvm.getelementptr %buf[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %ro = arith.muli %k, %rsz : i64
            %re = llvm.getelementptr %arr[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %a, %re, @range::@addr : i64, !llvm.ptr
            layout.store %l, %re, @range::@len : i64, !llvm.ptr
            layout.store %bp, %re, @range::@buf : !llvm.ptr, !llvm.ptr
            %kk = arith.addi %k, %c1 : i64
            scf.yield %kk : i64
          } else {
            scf.yield %k : i64
          }
          scf.yield %k3 : i64
        } else {
          scf.yield %k : i64
        }
        scf.yield %k2 : i64
      }
      scf.yield %cnt : i64
    }
    return %arr, %n : !llvm.ptr, i64
  }
  // Publishes a completed write of [addr, addr + len) of a segment: its
  // @seg::@written covers it (atomic unsigned max, release: store/
  // object.mlir loc_durable reads it with acquire).  pmem addresses have
  // no segment.
  func.func private @written_to(%s: !llvm.ptr, %addr: i64, %len: i64) {
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    scf.if %pm {
    } else {
      %i = func.call @st_seg_of(%addr) : (i64) -> i64
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %base = func.call @st_seg_base(%i) : (i64) -> i64
      %o = arith.subi %addr, %base : i64
      %end = arith.addi %o, %len : i64
      %wp = layout.addr %e, @seg::@written : !llvm.ptr
      %old = llvm.atomicrmw umax %wp, %end release : !llvm.ptr, i64
    }
    return
  }
  // Writes the n ranges of arr (then frees arr): one range in the caller,
  // several as concurrent writes, one child task of a fork/join group per
  // range (work.group_*), so the device queue holds every range of a
  // commit (or of a group commit, st_commit_all) at once instead of one at
  // a time: queue-depth parallelism, the latency of the slowest range
  // instead of the sum (as a block layer plug and its batched dispatch,
  // Axboe, "Efficient IO with io_uring", 2019).  Result: 0 or the first
  // error in range order.
  func.func @st_write_ranges(%s: !llvm.ptr, %arr: !llvm.ptr, %n: i64, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @range
    %several = arith.cmpi ugt, %n, %c1 : i64
    %r = scf.if %several -> (i64) {
      %jsz = layout.size @range_job
      %jb = arith.muli %n, %jsz : i64
      %jobs = llvm.call @alloc_zeroed(%jb) : (i64) -> !llvm.ptr
      %nomem = llvm.icmp "eq" %jobs, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        %g = work.group_new
        scf.for %i = %c0 to %n step %c1 : i64 {
          %o = arith.muli %i, %rsz : i64
          %re = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %jo = arith.muli %i, %jsz : i64
          %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %s, %j, @range_job::@store : !llvm.ptr, !llvm.ptr
          layout.store %re, %j, @range_job::@range : !llvm.ptr, !llvm.ptr
          layout.store %cls, %j, @range_job::@cls : i64, !llvm.ptr
          work.group_spawn %g, @range_io(%j) io
        }
        work.group_wait %g
        %first = scf.for %i = %c0 to %n step %c1 iter_args(%rc = %c0) -> (i64) : i64 {
          %jo = arith.muli %i, %jsz : i64
          %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %e = layout.load %j, @range_job::@rc : !llvm.ptr -> i64
          %none = arith.cmpi eq, %rc, %c0 : i64
          %rc2 = arith.select %none, %e, %rc : i64
          scf.yield %rc2 : i64
        }
        llvm.call @free(%jobs) : (!llvm.ptr) -> ()
        scf.yield %first : i64
      }
      scf.yield %x : i64
    } else {
      %some = arith.cmpi eq, %n, %c1 : i64
      %y = scf.if %some -> (i64) {
        %w = func.call @range_write(%s, %arr, %cls) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %w : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %y : i64
    }
    func.call @st_free_opt(%arr) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // One range of st_write_ranges (a group child): its status to @rc.
  func.func private @range_io(%j: !llvm.ptr) -> i64 {
    %s = layout.load %j, @range_job::@store : !llvm.ptr -> !llvm.ptr
    %re = layout.load %j, @range_job::@range : !llvm.ptr -> !llvm.ptr
    %cls = layout.load %j, @range_job::@cls : !llvm.ptr -> i64
    %w = func.call @range_write(%s, %re, %cls) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %w, %j, @range_job::@rc : i64, !llvm.ptr
    return %w : i64
  }
  // Writes one @range and, once the write completed, publishes it in its
  // segment's @seg::@written (written_to).  0 | -errno (the volume fails:
  // st_dev_io).
  func.func private @range_write(%s: !llvm.ptr, %re: !llvm.ptr, %cls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = layout.load %re, @range::@addr : !llvm.ptr -> i64
    %l = layout.load %re, @range::@len : !llvm.ptr -> i64
    %b = layout.load %re, @range::@buf : !llvm.ptr -> !llvm.ptr
    %w = func.call @st_dev_io(%s, %c1, %a, %b, %l, %cls) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %w, %c0 : i64
    scf.if %ok {
      func.call @written_to(%s, %a, %l) : (!llvm.ptr, i64, i64) -> ()
    }
    return %w : i64
  }
  // Closed segments now fully written become sealed; their RAM images are
  // freed after a reader grace period.
  func.func @st_seal_written(%sh: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %la6 = layout.addr %sh, @shard::@closed : !llvm.ptr
    %n = layout.load %la6, @pvec::@n : !llvm.ptr -> i64
    %la7 = layout.addr %sh, @shard::@closed : !llvm.ptr
    %list = layout.load %la7, @pvec::@buf : !llvm.ptr -> !llvm.ptr
    %c3b = arith.constant 3 : i64
    %n8 = arith.shli %n, %c3b : i64
    %c8b = arith.constant 8 : i64
    %n8b = arith.addi %n8, %c8b : i64
    %bufs = llvm.call @alloc_zeroed(%n8b) : (i64) -> !llvm.ptr
    // Indices of the segments sealed now (release candidates).
    %segv = llvm.call @alloc_zeroed(%n8b) : (i64) -> !llvm.ptr
    %keep = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %pe = func.call @st_pv_at(%list, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seg = layout.load %pe, @pair::@a : !llvm.ptr -> i64
      %e = func.call @st_seg_ent(%s, %seg) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = layout.load %e, @seg::@written : !llvm.ptr -> i64
      %end0 = layout.load %e, @seg::@end : !llvm.ptr -> i64
      %eu = arith.addi %end0, %c4095 : i64
      %end = arith.andi %eu, %cm4096 : i64
      %done = arith.cmpi uge, %w, %end : i64
      %k2 = scf.if %done -> (i64) {
        %buf = layout.load %e, @seg::@img : !llvm.ptr -> !llvm.ptr
        %bp0 = llvm.getelementptr %bufs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %buf, %bp0 : !llvm.ptr, !llvm.ptr
        %ns0 = arith.subi %i, %k : i64
        %sp0 = llvm.getelementptr %segv[%ns0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %seg, %sp0 : i64, !llvm.ptr
        %bp = layout.addr %e, @seg::@img : !llvm.ptr
        llvm.store %z, %bp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        func.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
        layout.store %c3, %e, @seg::@state : i64, !llvm.ptr
        %nm = arith.constant false
        llvm.call @st_seg_note(%s, %seg, %nm) : (!llvm.ptr, i64, i1) -> ()
        func.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
        scf.yield %k : i64
      } else {
        %pk = func.call @st_pv_at(%list, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %seg, %pk, @pair::@a : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      scf.yield %k2 : i64
    }
    %la8 = layout.addr %sh, @shard::@closed : !llvm.ptr
    layout.store %keep, %la8, @pvec::@n : i64, !llvm.ptr
    func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %sealed = arith.subi %n, %keep : i64
    %any = arith.cmpi ne, %sealed, %c0 : i64
    scf.if %any {
      func.call @st_rd_sync(%s) : (!llvm.ptr) -> ()
      scf.for %i = %c0 to %n step %c1 : i64 {
        %bp1 = llvm.getelementptr %bufs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %b = llvm.load %bp1 : !llvm.ptr -> !llvm.ptr
        func.call @st_free_opt(%b) : (!llvm.ptr) -> ()
      }
      // A sealed segment may already be empty (everything freed while it
      // was still being filled).
      func.call @release_segs(%s, %segv, %sealed) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @st_free_opt(%bufs) : (!llvm.ptr) -> ()
    func.call @st_free_opt(%segv) : (!llvm.ptr) -> ()
    return
  }

  // ---- commit phases ---------------------------------------------------------
  // A commit is split into phases so one shard's commit (st_commit_owned)
  // and the group commit of every shard (st_commit_all) share them:
  //   commit_prep   under the shard lock: fold the lagging time index,
  //                 write every dirty node into the log, reserve the next
  //                 record slot (st_rec_slot), fill the record image, take
  //                 the free list and the ranges to write
  //   (ranges written, FLUSH, record written, FLUSH: by the caller)
  //   commit_done   publish the durable state (or fail the volume)
  // The commit context (@commit_cx) carries the record address (> 0; 0
  // nothing to do; < 0 an error), the record type, the image, the frees
  // and the ranges.  A normal commit's -ENOSPC (no segment for the nodes
  // or the record slot) or failed index fold leaves the shard dirty and
  // the volume running (the caller cleans and retries); every other error,
  // and any error of a prepared commit, fails the volume, since the
  // shard's state may have advanced past what its chain holds.
  // Returns the record address.
  func.func private @commit_prep(%sh: !llvm.ptr, %type: i64, %txn: i64, %coord: i64, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ntrees = layout.constant @TREES
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    layout.store %sh, %cx, @commit_cx::@sh : !llvm.ptr, !llvm.ptr
    layout.store %null, %cx, @commit_cx::@img : !llvm.ptr, !llvm.ptr
    layout.store %null, %cx, @commit_cx::@frees : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @commit_cx::@nfrees : i64, !llvm.ptr
    layout.store %null, %cx, @commit_cx::@ranges : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @commit_cx::@nranges : i64, !llvm.ptr
    layout.store %type, %cx, @commit_cx::@type : i64, !llvm.ptr
    %normal = arith.cmpi eq, %type, %c1 : i64
    %failed = func.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isfailed = arith.cmpi ne, %failed, %c0 : i64
    %res = scf.if %isfailed -> (i64) {
      scf.yield %failed : i64
    } else {
      %img = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %noimg = llvm.icmp "eq" %img, %null : !llvm.ptr
      %r0 = scf.if %noimg -> (i64) {
        // Nothing changed: a prepared commit still fails the volume below.
        scf.yield %enomem : i64
      } else {
        func.call @st_lock(%sh) : (!llvm.ptr) -> ()
        // The lagging time index catches up first, so the commit holds
        // the index entries of every head it holds (store/lagidx.mlir); a
        // fold that fails leaves its changes queued and the commit undone.
        %lag = llvm.call @st_lag_apply(%sh) : (!llvm.ptr) -> i64
        %lagbad = arith.cmpi slt, %lag, %c0 : i64
        %dirty = layout.load %sh, @shard::@dirty : !llvm.ptr -> i64
        %la9 = layout.addr %sh, @shard::@frees : !llvm.ptr
        %npend = layout.load %la9, @pvec::@n : !llvm.ptr -> i64
        %isdirty = arith.cmpi ne, %dirty, %c0 : i64
        %haspend = arith.cmpi ne, %npend, %c0 : i64
        %t = arith.constant true
        %notnormal = arith.xori %normal, %t : i1
        %w1 = arith.ori %isdirty, %haspend : i1
        %work = arith.ori %w1, %notnormal : i1
        %r1 = scf.if %lagbad -> (i64) {
          scf.yield %lag : i64
        } else {
          %r2 = scf.if %work -> (i64) {
            %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
            %q = layout.load %ws, @shard_state::@rec_seq : !llvm.ptr -> i64
            %a = layout.load %ws, @shard_state::@rec_addr : !llvm.ptr -> i64
            %now = func.call @st_now(%s) : (!llvm.ptr) -> i64
            // Write every dirty node (copy-on-write) into the log.
            %fl = scf.for %k = %c0 to %ntrees step %c1 iter_args(%e = %c0) -> (i64) : i64 {
              %ok = arith.cmpi eq, %e, %c0 : i64
              %e2 = scf.if %ok -> (i64) {
                %tr = layout.addr %sh, @shard::@trees[%k] : !llvm.ptr
                %root = llvm.call @bpt_flush(%tr, %q, %now) : (!llvm.ptr, i64, i64) -> i64
                %bad = arith.cmpi slt, %root, %c0 : i64
                %e3 = scf.if %bad -> (i64) {
                  scf.yield %root : i64
                } else {
                  layout.store %root, %ws, @shard_state::@roots[%k] : i64, !llvm.ptr
                  scf.yield %c0 : i64
                }
                scf.yield %e3 : i64
              } else {
                scf.yield %e : i64
              }
              scf.yield %e2 : i64
            }
            %flok = arith.cmpi eq, %fl, %c0 : i64
            %next = scf.if %flok -> (i64) {
              %n = func.call @st_rec_slot(%sh) : (!llvm.ptr) -> i64
              scf.yield %n : i64
            } else {
              scf.yield %fl : i64
            }
            %good = arith.cmpi sgt, %next, %c0 : i64
            %r3 = scf.if %good -> (i64) {
              %pv53 = layout.addr %sh, @shard::@chain : !llvm.ptr
              %pc = func.call @st_pv_push(%pv53, %a, %c4096) : (!llvm.ptr, i64, i64) -> i64
              layout.store %next, %ws, @shard_state::@rec_addr : i64, !llvm.ptr
              %q1 = arith.addi %q, %c1 : i64
              layout.store %q1, %ws, @shard_state::@rec_seq : i64, !llvm.ptr
              layout.store %now, %ws, @shard_state::@time : i64, !llvm.ptr
              func.call @fill_record(%sh, %img, %q, %type, %txn, %coord, %ws) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
              scf.yield %a : i64
            } else {
              scf.yield %next : i64
            }
            scf.yield %r3 : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %r2 : i64
        }
        // r1: record address (> 0), 0 nothing to do, < 0 error.
        %go = arith.cmpi sgt, %r1, %c0 : i64
        %r4 = scf.if %go -> (i64) {
          %rg:2 = func.call @st_take_ranges(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
          %rgok = arith.cmpi sge, %rg#1, %c0 : i64
          %r5 = scf.if %rgok -> (i64) {
            %pv54 = layout.addr %sh, @shard::@frees : !llvm.ptr
            %fr:2 = func.call @st_pv_take(%pv54) : (!llvm.ptr) -> (!llvm.ptr, i64)
            layout.store %c0, %sh, @shard::@dirty : i64, !llvm.ptr
            layout.store %img, %cx, @commit_cx::@img : !llvm.ptr, !llvm.ptr
            layout.store %fr#0, %cx, @commit_cx::@frees : !llvm.ptr, !llvm.ptr
            layout.store %fr#1, %cx, @commit_cx::@nfrees : i64, !llvm.ptr
            layout.store %rg#0, %cx, @commit_cx::@ranges : !llvm.ptr, !llvm.ptr
            layout.store %rg#1, %cx, @commit_cx::@nranges : i64, !llvm.ptr
            scf.yield %r1 : i64
          } else {
            scf.yield %rg#1 : i64
          }
          scf.yield %r5 : i64
        } else {
          scf.yield %r1 : i64
        }
        func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        %done = arith.cmpi sgt, %r4, %c0 : i64
        scf.if %done {
        } else {
          llvm.call @free(%img) : (!llvm.ptr) -> ()
        }
        // A record address with no ranges captured (-ENOMEM above): the
        // shard's state advanced past its chain.
        %lost = arith.cmpi slt, %r4, %c0 : i64
        %stray = arith.andi %lost, %go : i1
        %nospace = arith.cmpi eq, %r1, %enospc : i64
        %retry0 = arith.ori %nospace, %lagbad : i1
        %t2 = arith.constant true
        %noretry = arith.xori %retry0, %t2 : i1
        %bad1 = arith.andi %lost, %noretry : i1
        %bad2 = arith.ori %bad1, %stray : i1
        %fatal0 = arith.ori %bad2, %notnormal : i1
        %fatal = arith.andi %fatal0, %lost : i1
        scf.if %fatal {
          func.call @st_set_failed(%s, %r4) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %r4 : i64
      }
      // Without even a record image a prepared commit cannot proceed.
      %nomem = arith.cmpi slt, %r0, %c0 : i64
      %pfail = arith.andi %nomem, %noimg : i1
      %t3 = arith.constant true
      %notn = arith.xori %normal, %t3 : i1
      %pf = arith.andi %pfail, %notn : i1
      scf.if %pf {
        func.call @st_set_failed(%s, %r0) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %r0 : i64
    }
    layout.store %res, %cx, @commit_cx::@rec : i64, !llvm.ptr
    return %res : i64
  }
  // Reserves the block of the shard's next commit record (shard lock
  // held): a metadata block (st_meta_alloc) zeroed in its segment image,
  // since the range writes that precede the record cover it and the image
  // (alloc'd, store/store_log.mlir seg_open) would carry stale heap memory
  // to the disk (pmem slots are written whole by the record).  The address
  // or -errno.
  func.func @st_rec_slot(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %a = func.call @st_meta_alloc(%sh) : (!llvm.ptr) -> i64
    %ok = arith.cmpi sgt, %a, %c0 : i64
    %pm = func.call @st_pm_addr(%a) : (i64) -> i1
    %t = arith.constant true
    %dev = arith.xori %pm, %t : i1
    %clear = arith.andi %ok, %dev : i1
    scf.if %clear {
      %p = func.call @seg_ptr(%s, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %inram = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.if %inram {
        "llvm.intr.memset"(%p, %z8, %c4096) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      }
    }
    return %a : i64
  }
  // After the record was written and made durable (rc 0) the record's
  // state becomes the durable state, and a normal record advances the
  // durable frontier (a prepared one only once its decision is durable,
  // st_decided); otherwise (rc < 0) the volume fails and the frees are
  // dropped.  Frees the record image; the frees stay in the context for
  // the caller (rc 0).
  func.func private @commit_done(%cx: !llvm.ptr, %rc: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ssz = layout.size @shard_state
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = layout.load %cx, @commit_cx::@sh : !llvm.ptr -> !llvm.ptr
    %img = layout.load %cx, @commit_cx::@img : !llvm.ptr -> !llvm.ptr
    %type = layout.load %cx, @commit_cx::@type : !llvm.ptr -> i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %done = arith.cmpi eq, %rc, %c0 : i64
    scf.if %done {
      %dsp = layout.addr %sh, @shard::@ds : !llvm.ptr
      %src = layout.addr %img, @crec::@state : !llvm.ptr
      %m = llvm.call @memcpy(%dsp, %src, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      // The durable frontier (store/frontier.mlir) passes the group
      // this record captured.
      %normal = arith.cmpi eq, %type, %c1 : i64
      scf.if %normal {
        %dq = layout.load %dsp, @shard_state::@rec_seq : !llvm.ptr -> i64
        layout.store %dq, %sh, @shard::@durable atomic release : i64, !llvm.ptr
      }
      %li30 = layout.constant @SHST_COMMITS
      %la31 = layout.addr %sh, @shard::@stats[%li30] : !llvm.ptr
      %lo32 = llvm.atomicrmw add %la31, %c1 monotonic : !llvm.ptr, i64
      %la10 = layout.addr %s, @store::@since_ckpt : !llvm.ptr
      %ocs = llvm.atomicrmw add %la10, %c1 monotonic : !llvm.ptr, i64
    } else {
      %fr = layout.load %cx, @commit_cx::@frees : !llvm.ptr -> !llvm.ptr
      func.call @st_free_opt(%fr) : (!llvm.ptr) -> ()
      layout.store %null, %cx, @commit_cx::@frees : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cx, @commit_cx::@nfrees : i64, !llvm.ptr
      func.call @st_set_failed(%s, %rc) : (!llvm.ptr, i64) -> ()
    }
    llvm.call @free(%img) : (!llvm.ptr) -> ()
    layout.store %null, %cx, @commit_cx::@img : !llvm.ptr, !llvm.ptr
    return
  }

  // Commits the shard with a normal record (the caller owns its commit
  // queue: the flat-combining owner or an fc_lock holder).  0 or a
  // negative errno.
  func.func @st_commit_owned(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %cxsz = layout.size @commit_cx
    %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r1 = func.call @commit_prep(%sh, %c1, %c0, %c0, %cx) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %go = arith.cmpi sgt, %r1, %c0 : i64
    %out = scf.if %go -> (i64) {
      %img = layout.load %cx, @commit_cx::@img : !llvm.ptr -> !llvm.ptr
      %rgp = layout.load %cx, @commit_cx::@ranges : !llvm.ptr -> !llvm.ptr
      %rgn = layout.load %cx, @commit_cx::@nranges : !llvm.ptr -> i64
      %w = func.call @st_write_ranges(%s, %rgp, %rgn, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %wok = arith.cmpi eq, %w, %c0 : i64
      %d1 = scf.if %wok -> (i64) {
        %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
        scf.yield %d : i64
      } else {
        scf.yield %w : i64
      }
      %dok = arith.cmpi eq, %d1, %c0 : i64
      %d2 = scf.if %dok -> (i64) {
        %wr = func.call @write_record(%s, %r1, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %wr : i64
      } else {
        scf.yield %d1 : i64
      }
      func.call @commit_done(%cx, %d2) : (!llvm.ptr, i64) -> ()
      %done = arith.cmpi eq, %d2, %c0 : i64
      scf.if %done {
        %frp = layout.load %cx, @commit_cx::@frees : !llvm.ptr -> !llvm.ptr
        %frn = layout.load %cx, @commit_cx::@nfrees : !llvm.ptr -> i64
        func.call @st_apply_frees(%s, %frp, %frn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @st_seal_written(%sh) : (!llvm.ptr) -> ()
      }
      scf.yield %d2 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %out : i64
  }

  // Group commit of every shard (store_sync, spec §13.2-13.3).  0 or the
  // first error in shard order (st_commit_group).
  func.func @st_commit_all(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %sh1 = arith.shli %c1, %n : i64
    %mask = arith.subi %sh1, %c1 : i64
    %t = arith.constant true
    %r = func.call @st_commit_group(%s, %mask, %c1, %c0, %c0, %t) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
    return %r : i64
  }

  // Group commit of the shards in mask (bit i: shard i) with record type
  // `type` (1 normal; 2 the PREPARED records of a cross-shard transaction
  // txn with coordinator coord, store/txn.mlir make_durable): with every
  // member's commit queue held (fc_lock in shard order, as a checkpoint
  // does; taken and released here when own is set, else held by the
  // caller), the members' commit_prep run as parallel loop iterations (node
  // images and their CRCs are the CPU cost of a commit); then the ranges
  // of all members are written together (st_write_ranges: concurrent
  // writes), ONE FLUSH, all records written together, ONE FLUSH, and each
  // member publishes its durable state.  The order each shard's chain
  // needs (its ranges durable before its record, its record durable before
  // the commit is acknowledged) holds for every member at once, so S shards
  // cost two FLUSHes instead of 2 S (group commit, DeWitt et al.,
  // "Implementation techniques for main memory database systems", SIGMOD
  // 1984; flushes shared across log streams as in ScaleLFS, FAST 2025);
  // two-phase commit needs only every PREPARED record durable before its
  // DECISION record is written, which the second FLUSH gives for all of
  // them at once.  The blocks freed by all members return after one reader
  // grace period; a prepared group's wait in each member's held list until
  // the decision is durable (st_decided).  A normal commit of a shard out
  // of space is committed again afterwards through store_commit
  // (foreground cleaning).  A prepared group writes its PREPARED records
  // only when every member prepared: any member's error has failed the
  // volume (commit_prep), so no PREPARED record is left undecided while
  // later commits of its shard follow it (store/store_log.mlir header).
  // 0 or the first error in shard order.
  func.func @st_commit_group(%s: !llvm.ptr, %mask: i64, %type: i64, %txn: i64, %coord: i64, %own: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hold = arith.cmpi eq, %type, %c2 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %cxsz = layout.size @commit_cx
    %rsz = layout.size @range
    %psz = layout.size @pair
    %cxb = arith.muli %n, %cxsz : i64
    %cxs = llvm.call @alloc_zeroed(%cxb) : (i64) -> !llvm.ptr
    %nomem = llvm.icmp "eq" %cxs, %null : !llvm.ptr
    %res = scf.if %nomem -> (i64) {
      // A prepared group that cannot run leaves the transaction installed
      // in RAM with no way to make it durable atomically.
      scf.if %hold {
        func.call @st_set_failed(%s, %enomem) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %enomem : i64
    } else {
      scf.if %own {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %bit = arith.shli %c1, %i : i64
          %b = arith.andi %mask, %bit : i64
          %in = arith.cmpi ne, %b, %c0 : i64
          scf.if %in {
            %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
            %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
            llvm.call @fc_lock(%fc) : (!llvm.ptr) -> ()
          }
        }
      }
      // Non-members keep their zeroed context (record 0: nothing to do).
      %one = arith.constant 1 : i64
      work.parallel_for %c0 to %n grain %one {
      ^bb0(%i: i64):
        %bit = arith.shli %c1, %i : i64
        %b = arith.andi %mask, %bit : i64
        %in = arith.cmpi ne, %b, %c0 : i64
        scf.if %in {
          %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
          %co = arith.muli %i, %cxsz : i64
          %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %r = func.call @commit_prep(%sh, %type, %txn, %coord, %cx) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        }
        work.parallel_yield
      }
      // Every shard's ranges, then every record, as one batch each; the
      // first member error (a prepared group writes nothing then).
      %tot:3 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %c0, %nr = %c0, %fe = %c0) -> (i64, i64, i64) : i64 {
        %co = arith.muli %i, %cxsz : i64
        %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k = layout.load %cx, @commit_cx::@nranges : !llvm.ptr -> i64
        %rec = layout.load %cx, @commit_cx::@rec : !llvm.ptr -> i64
        %go = arith.cmpi sgt, %rec, %c0 : i64
        %g = arith.extui %go : i1 to i64
        %t2 = arith.addi %t, %k : i64
        %nr2 = arith.addi %nr, %g : i64
        %neg = arith.cmpi slt, %rec, %c0 : i64
        %none = arith.cmpi eq, %fe, %c0 : i64
        %take = arith.andi %neg, %none : i1
        %fe2 = arith.select %take, %rec, %fe : i64
        scf.yield %t2, %nr2, %fe2 : i64, i64, i64
      }
      %memberr = arith.cmpi ne, %tot#2, %c0 : i64
      %bail = arith.andi %hold, %memberr : i1
      %slots = arith.addi %tot#0, %c1 : i64
      %ab = arith.muli %slots, %rsz : i64
      %arr = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
      %rslots = arith.addi %tot#1, %c1 : i64
      %rb = arith.muli %rslots, %rsz : i64
      %recs = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
      %na = llvm.icmp "eq" %arr, %null : !llvm.ptr
      %nrr = llvm.icmp "eq" %recs, %null : !llvm.ptr
      %oom0 = arith.ori %na, %nrr : i1
      %any = arith.cmpi ne, %tot#1, %c0 : i64
      %oom = arith.ori %oom0, %bail : i1
      %err0 = arith.select %bail, %tot#2, %enomem : i64
      %rc = scf.if %any -> (i64) {
        %x = scf.if %oom -> (i64) {
          func.call @st_free_opt(%arr) : (!llvm.ptr) -> ()
          func.call @st_free_opt(%recs) : (!llvm.ptr) -> ()
          scf.yield %err0 : i64
        } else {
          %fill:2 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %m = %c0) -> (i64, i64) : i64 {
            %co = arith.muli %i, %cxsz : i64
            %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %rec = layout.load %cx, @commit_cx::@rec : !llvm.ptr -> i64
            %go = arith.cmpi sgt, %rec, %c0 : i64
            %o:2 = scf.if %go -> (i64, i64) {
              %rgp = layout.load %cx, @commit_cx::@ranges : !llvm.ptr -> !llvm.ptr
              %rgn = layout.load %cx, @commit_cx::@nranges : !llvm.ptr -> i64
              %ko = arith.muli %k, %rsz : i64
              %dst = llvm.getelementptr %arr[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %bytes = arith.muli %rgn, %rsz : i64
              %cp = llvm.call @memcpy(%dst, %rgp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              func.call @st_free_opt(%rgp) : (!llvm.ptr) -> ()
              layout.store %null, %cx, @commit_cx::@ranges : !llvm.ptr, !llvm.ptr
              %k2 = arith.addi %k, %rgn : i64
              // The record's range: written as a range unless it lives in
              // pmem (written there, after the FLUSH, by record_put).
              %img = layout.load %cx, @commit_cx::@img : !llvm.ptr -> !llvm.ptr
              %mo = arith.muli %m, %rsz : i64
              %re = llvm.getelementptr %recs[%mo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              layout.store %rec, %re, @range::@addr : i64, !llvm.ptr
              layout.store %c4096, %re, @range::@len : i64, !llvm.ptr
              layout.store %img, %re, @range::@buf : !llvm.ptr, !llvm.ptr
              %m2 = arith.addi %m, %c1 : i64
              scf.yield %k2, %m2 : i64, i64
            } else {
              scf.yield %k, %m : i64, i64
            }
            scf.yield %o#0, %o#1 : i64, i64
          }
          %w = func.call @st_write_ranges(%s, %arr, %fill#0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %wok = arith.cmpi eq, %w, %c0 : i64
          %d1 = scf.if %wok -> (i64) {
            %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
            scf.yield %d : i64
          } else {
            scf.yield %w : i64
          }
          %dok = arith.cmpi eq, %d1, %c0 : i64
          %d2 = scf.if %dok -> (i64) {
            %wr = func.call @records_put(%s, %recs, %fill#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %rok = arith.cmpi eq, %wr, %c0 : i64
            %d3 = scf.if %rok -> (i64) {
              %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
              scf.yield %d : i64
            } else {
              scf.yield %wr : i64
            }
            scf.yield %d3 : i64
          } else {
            func.call @st_free_opt(%recs) : (!llvm.ptr) -> ()
            scf.yield %d1 : i64
          }
          scf.yield %d2 : i64
        }
        scf.yield %x : i64
      } else {
        func.call @st_free_opt(%arr) : (!llvm.ptr) -> ()
        func.call @st_free_opt(%recs) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      // Publish, then return every shard's frees after one grace period.
      %nf = scf.for %i = %c0 to %n step %c1 iter_args(%t = %c0) -> (i64) : i64 {
        %co = arith.muli %i, %cxsz : i64
        %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rec = layout.load %cx, @commit_cx::@rec : !llvm.ptr -> i64
        %go = arith.cmpi sgt, %rec, %c0 : i64
        %t2 = scf.if %go -> (i64) {
          %rgp = layout.load %cx, @commit_cx::@ranges : !llvm.ptr -> !llvm.ptr
          func.call @st_free_opt(%rgp) : (!llvm.ptr) -> ()
          func.call @commit_done(%cx, %rc) : (!llvm.ptr, i64) -> ()
          %k = layout.load %cx, @commit_cx::@nfrees : !llvm.ptr -> i64
          %t3 = arith.addi %t, %k : i64
          scf.yield %t3 : i64
        } else {
          scf.yield %t : i64
        }
        scf.yield %t2 : i64
      }
      %fsl = arith.addi %nf, %c1 : i64
      %fb = arith.muli %fsl, %psz : i64
      %all = scf.if %hold -> (!llvm.ptr) {
        // Prepared: each member's frees wait in its held list.
        scf.for %i = %c0 to %n step %c1 : i64 {
          %co = arith.muli %i, %cxsz : i64
          %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %frp = layout.load %cx, @commit_cx::@frees : !llvm.ptr -> !llvm.ptr
          %frn = layout.load %cx, @commit_cx::@nfrees : !llvm.ptr -> i64
          %some = arith.cmpi ne, %frn, %c0 : i64
          scf.if %some {
            %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
            func.call @st_lock(%sh) : (!llvm.ptr) -> ()
            %pv = layout.addr %sh, @shard::@held : !llvm.ptr
            scf.for %j = %c0 to %frn step %c1 : i64 {
              %pe = func.call @st_pv_at(%frp, %j) : (!llvm.ptr, i64) -> !llvm.ptr
              %fa = layout.load %pe, @pair::@a : !llvm.ptr -> i64
              %fl2 = layout.load %pe, @pair::@b : !llvm.ptr -> i64
              %pr = func.call @st_pv_push(%pv, %fa, %fl2) : (!llvm.ptr, i64, i64) -> i64
            }
            func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
          }
          func.call @st_free_opt(%frp) : (!llvm.ptr) -> ()
          layout.store %null, %cx, @commit_cx::@frees : !llvm.ptr, !llvm.ptr
          layout.store %c0, %cx, @commit_cx::@nfrees : i64, !llvm.ptr
        }
        scf.yield %null : !llvm.ptr
      } else {
        %a = llvm.call @alloc(%fb) : (i64) -> !llvm.ptr
        scf.yield %a : !llvm.ptr
      }
      %fnone = llvm.icmp "eq" %all, %null : !llvm.ptr
      %nall = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %co = arith.muli %i, %cxsz : i64
        %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %frp = layout.load %cx, @commit_cx::@frees : !llvm.ptr -> !llvm.ptr
        %frn = layout.load %cx, @commit_cx::@nfrees : !llvm.ptr -> i64
        %k2 = scf.if %fnone -> (i64) {
          // No room to merge: return this shard's frees on their own.
          func.call @st_apply_frees(%s, %frp, %frn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          scf.yield %k : i64
        } else {
          %ko = arith.muli %k, %psz : i64
          %dst = llvm.getelementptr %all[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bytes = arith.muli %frn, %psz : i64
          %some = arith.cmpi ne, %frn, %c0 : i64
          scf.if %some {
            %cp = llvm.call @memcpy(%dst, %frp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          func.call @st_free_opt(%frp) : (!llvm.ptr) -> ()
          %k3 = arith.addi %k, %frn : i64
          scf.yield %k3 : i64
        }
        scf.yield %k2 : i64
      }
      scf.if %fnone {
      } else {
        func.call @st_apply_frees(%s, %all, %nall) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %ok = arith.cmpi eq, %rc, %c0 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %co = arith.muli %i, %cxsz : i64
        %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rec = layout.load %cx, @commit_cx::@rec : !llvm.ptr -> i64
        %go = arith.cmpi sgt, %rec, %c0 : i64
        %seal = arith.andi %go, %ok : i1
        scf.if %seal {
          %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
          func.call @st_seal_written(%sh) : (!llvm.ptr) -> ()
        }
      }
      %nm1 = arith.subi %n, %c1 : i64
      scf.if %own {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %j = arith.subi %nm1, %i : i64
          %bit = arith.shli %c1, %j : i64
          %b = arith.andi %mask, %bit : i64
          %in = arith.cmpi ne, %b, %c0 : i64
          scf.if %in {
            %sh = layout.load %s, @store::@shards[%j] : !llvm.ptr -> !llvm.ptr
            %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
            llvm.call @fc_unlock(%fc) : (!llvm.ptr) -> ()
          }
        }
      }
      // First error in shard order; shards out of space commit again with
      // foreground cleaning (normal commits only).
      %normal = arith.cmpi eq, %type, %c1 : i64
      %first = scf.for %i = %c0 to %n step %c1 iter_args(%e = %rc) -> (i64) : i64 {
        %co = arith.muli %i, %cxsz : i64
        %cx = llvm.getelementptr %cxs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rec = layout.load %cx, @commit_cx::@rec : !llvm.ptr -> i64
        %full0 = arith.cmpi eq, %rec, %enospc : i64
        %full = arith.andi %full0, %normal : i1
        %r = scf.if %full -> (i64) {
          %x = func.call @store_commit(%s, %i) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %neg = arith.cmpi slt, %rec, %c0 : i64
          %x = arith.select %neg, %rec, %c0 : i64
          scf.yield %x : i64
        }
        %none = arith.cmpi eq, %e, %c0 : i64
        %e2 = arith.select %none, %r, %e : i64
        scf.yield %e2 : i64
      }
      llvm.call @free(%cxs) : (!llvm.ptr) -> ()
      scf.yield %first : i64
    }
    return %res : i64
  }
  // Writes the n commit records of recs (@range: address, 4096, image;
  // frees recs) without a FLUSH: pmem slots directly, segment blocks also
  // into the segment's RAM image while it has one, then all device blocks
  // as concurrent writes.  0 or the first error.
  func.func private @records_put(%s: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %rsz = layout.size @range
    %null = llvm.mlir.zero : !llvm.ptr
    // Device records are compacted to the front of recs.
    %out:2 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %e = %c0) -> (i64, i64) : i64 {
      %io = arith.muli %i, %rsz : i64
      %re = llvm.getelementptr %recs[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = layout.load %re, @range::@addr : !llvm.ptr -> i64
      %img = layout.load %re, @range::@buf : !llvm.ptr -> !llvm.ptr
      %pm = func.call @st_pm_addr(%a) : (i64) -> i1
      %o:2 = scf.if %pm -> (i64, i64) {
        %off = arith.andi %a, %mask : i64
        %slot = arith.shrui %off, %c12 : i64
        %r = func.call @st_pm_write(%s, %slot, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %none = arith.cmpi eq, %e, %c0 : i64
        %e2 = arith.select %none, %r, %e : i64
        scf.yield %k, %e2 : i64, i64
      } else {
        %p = func.call @seg_ptr(%s, %a) : (!llvm.ptr, i64) -> !llvm.ptr
        %inram = llvm.icmp "ne" %p, %null : !llvm.ptr
        scf.if %inram {
          %m = llvm.call @memcpy(%p, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %ko = arith.muli %k, %rsz : i64
        %dst = llvm.getelementptr %recs[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %a, %dst, @range::@addr : i64, !llvm.ptr
        layout.store %c4096, %dst, @range::@len : i64, !llvm.ptr
        layout.store %img, %dst, @range::@buf : !llvm.ptr, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1, %e : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    %w = func.call @st_write_ranges(%s, %recs, %out#0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %none = arith.cmpi eq, %out#1, %c0 : i64
    %r = arith.select %none, %w, %out#1 : i64
    return %r : i64
  }
  // Writes a commit record at its reserved block and makes it durable.
  func.func private @write_record(%s: !llvm.ptr, %a: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rsz = layout.size @range
    %c4096 = arith.constant 4096 : i64
    %recs = llvm.call @alloc(%rsz) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %recs, %null : !llvm.ptr
    %r = scf.if %nomem -> (i64) {
      %enomem = arith.constant -12 : i64
      scf.yield %enomem : i64
    } else {
      layout.store %a, %recs, @range::@addr : i64, !llvm.ptr
      layout.store %c4096, %recs, @range::@len : i64, !llvm.ptr
      layout.store %img, %recs, @range::@buf : !llvm.ptr, !llvm.ptr
      %w = func.call @records_put(%s, %recs, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
        scf.yield %d : i64
      } else {
        scf.yield %w : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Coordinator's decision record for a prepared transaction: its durable
  // state (no new tree writes), chained to a newly reserved slot.
  func.func @st_commit_decision(%sh: !llvm.ptr, %txn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ssz = layout.size @shard_state
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %img = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %st = llvm.call @alloc(%ssz) : (i64) -> !llvm.ptr
    %null78 = llvm.mlir.zero : !llvm.ptr
    %bad1 = llvm.icmp "eq" %img, %null78 : !llvm.ptr
    %null79 = llvm.mlir.zero : !llvm.ptr
    %bad2 = llvm.icmp "eq" %st, %null79 : !llvm.ptr
    %bad = arith.ori %bad1, %bad2 : i1
    %r = scf.if %bad -> (i64) {
      func.call @st_free_opt(%img) : (!llvm.ptr) -> ()
      func.call @st_free_opt(%st) : (!llvm.ptr) -> ()
      scf.yield %enomem : i64
    } else {
      func.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %la33 = layout.addr %sh, @shard::@ws : !llvm.ptr
      %q = layout.load %la33, @shard_state::@rec_seq : !llvm.ptr -> i64
      %la34 = layout.addr %sh, @shard::@ws : !llvm.ptr
      %a = layout.load %la34, @shard_state::@rec_addr : !llvm.ptr -> i64
      %next = func.call @st_rec_slot(%sh) : (!llvm.ptr) -> i64
      %ok = arith.cmpi sgt, %next, %c0 : i64
      scf.if %ok {
        %pv56 = layout.addr %sh, @shard::@chain : !llvm.ptr
        %pc = func.call @st_pv_push(%pv56, %a, %c4096) : (!llvm.ptr, i64, i64) -> i64
        %la35 = layout.addr %sh, @shard::@ws : !llvm.ptr
        layout.store %next, %la35, @shard_state::@rec_addr : i64, !llvm.ptr
        %q1 = arith.addi %q, %c1 : i64
        %la36 = layout.addr %sh, @shard::@ws : !llvm.ptr
        layout.store %q1, %la36, @shard_state::@rec_seq : i64, !llvm.ptr
        %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
        %m = llvm.call @memcpy(%st, %ds, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %next, %st, @shard_state::@rec_addr : i64, !llvm.ptr
        layout.store %q1, %st, @shard_state::@rec_seq : i64, !llvm.ptr
        %shard = layout.load %sh, @shard::@index : !llvm.ptr -> i64
        func.call @fill_record(%sh, %img, %q, %c3, %txn, %shard, %st) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
      }
      func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %r2 = scf.if %ok -> (i64) {
        %w = func.call @write_record(%s, %a, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %wok = arith.cmpi eq, %w, %c0 : i64
        scf.if %wok {
          %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
          %m = llvm.call @memcpy(%ds, %st, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %dq = layout.load %ds, @shard_state::@rec_seq : !llvm.ptr -> i64
          layout.store %dq, %sh, @shard::@durable atomic release : i64, !llvm.ptr
          %la10 = layout.addr %s, @store::@since_ckpt : !llvm.ptr
          %ocs = llvm.atomicrmw add %la10, %c1 monotonic : !llvm.ptr, i64
        } else {
          func.call @st_set_failed(%s, %w) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %w : i64
      } else {
        func.call @st_set_failed(%s, %next) : (!llvm.ptr, i64) -> ()
        scf.yield %next : i64
      }
      llvm.call @free(%img) : (!llvm.ptr) -> ()
      llvm.call @free(%st) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // The decision of the shard's prepared commit is durable: the shard's
  // durable frontier passes the prepared record (store/frontier.mlir) and
  // the blocks the prepared commit freed return to their segments.
  func.func @st_decided(%sh: !llvm.ptr) {
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
    %dq = layout.load %ds, @shard_state::@rec_seq : !llvm.ptr -> i64
    %dp = layout.addr %sh, @shard::@durable : !llvm.ptr
    %o = llvm.atomicrmw umax %dp, %dq release : !llvm.ptr, i64
    func.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %pv57 = layout.addr %sh, @shard::@held : !llvm.ptr
    %h:2 = func.call @st_pv_take(%pv57) : (!llvm.ptr) -> (!llvm.ptr, i64)
    func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    func.call @st_apply_frees(%s, %h#0, %h#1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func @st_fc(%sh: !llvm.ptr) -> !llvm.ptr {
    %li11 = arith.constant 0 : i64
    %p = layout.addr %sh, @shard::@commitq : !llvm.ptr
    return %p : !llvm.ptr
  }
  // Flat-combining handler of a shard's commit queue: one commit serves the
  // whole batch (every request is a commit; result at +40).
  func.func @st_commit_batch(%sh: !llvm.ptr, %batch: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rc = func.call @st_commit_owned(%sh) : (!llvm.ptr) -> i64
    %end = scf.while (%r = %batch) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %z : !llvm.ptr
      scf.condition(%more) %r : !llvm.ptr
    } do {
    ^bb0(%r2: !llvm.ptr):
      layout.store %rc, %r2, @commit_req::@result : i64, !llvm.ptr
      %nx = layout.load %r2, @commit_req::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    return
  }
  func.func private @shard_checked(%s: !llvm.ptr, %shard: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %p = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func private @submit(%s: !llvm.ptr, %shard: i64, %op: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_checked(%s, %shard) : (!llvm.ptr, i64) -> !llvm.ptr
    %null80 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %null80 : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %rsz = layout.size @commit_req
      %rec = llvm.alloca %rsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      layout.store %op, %rec, @commit_req::@op : i64, !llvm.ptr
      %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
      %v = llvm.call @fc_apply(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Commit without foreground cleaning (used by the cleaner itself).
  func.func @st_commit(%s: !llvm.ptr, %shard: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cop = layout.constant @COMMIT_OP
    %r = func.call @submit(%s, %shard, %cop) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  // A commit that runs out of segments cleans in the foreground (spec
  // §14.5: progress is guaranteed) and retries while cleaning frees space.
  func.func @store_commit(%s: !llvm.ptr, %shard: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %enospc = arith.constant -28 : i64
    %r = scf.while (%u = %c1) : (i64) -> i64 {
      %x = func.call @st_commit(%s, %shard) : (!llvm.ptr, i64) -> i64
      %full = arith.cmpi eq, %x, %enospc : i64
      %again = scf.if %full -> (i1) {
        %p = llvm.call @cleaner_pass(%s) : (!llvm.ptr) -> i64
        %progress = arith.cmpi sgt, %p, %c0 : i64
        scf.yield %progress : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%again) %x : i64
    } do {
    ^bb0(%y: i64):
      scf.yield %y : i64
    }
    return %r : i64
  }
  // Cleaner exclusion: 1 = the caller now cleans (st_clean_end after),
  // 0 = the caller is the cleaning task itself (no recursion), 2 = another
  // task was cleaning and has finished (retry the allocation).
  func.func @st_clean_begin(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ns = arith.constant 200000 : i64
    %me = llvm.call @sched_current() : () -> !llvm.ptr
    %mei = llvm.ptrtoint %me : !llvm.ptr to i64
    %slot = layout.addr %s, @store::@cleaner : !llvm.ptr
    %res = llvm.cmpxchg %slot, %c0, %mei acq_rel acquire : !llvm.ptr, i64
    %got = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
    %holder = llvm.extractvalue %res[0] : !llvm.struct<(i64, i1)>
    %r = scf.if %got -> (i64) {
      scf.yield %c1 : i64
    } else {
      %self = arith.cmpi eq, %holder, %mei : i64
      %r2 = scf.if %self -> (i64) {
        scf.yield %c0 : i64
      } else {
        scf.while : () -> () {
          %h = layout.load %s, @store::@cleaner atomic acquire : !llvm.ptr -> i64
          %busy = arith.cmpi ne, %h, %c0 : i64
          scf.condition(%busy)
        } do {
          %x = llvm.call @sleep_ns(%ns) : (i64) -> i1
          scf.yield
        }
        scf.yield %c2 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  func.func @st_clean_end(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %s, @store::@cleaner atomic release : i64, !llvm.ptr
    return
  }
}
