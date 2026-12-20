// Object store volume (spec §12-§15): on-disk layout, segments, shards,
// commit protocol, cross-shard two-phase commit, checkpoints, recovery and
// the background maintenance task (cleaning, snapshot sweeps).  The object,
// extent, collection, snapshot, transaction and cleaner modules in
// guest/store build on the st_* functions exported here (store-internal
// API, below the public one).
//
// ---- Concurrency ---------------------------------------------------------
// Shard lock (a scheduler-aware mutex, st_lock: its holder may sleep in a
// node read, its waiters spin only while it runs) guards the shard's
// trees, counters and free queue; the segment lock guards the segment
// table.  Readers that copy a location out
// of a tree and then read it enter the store's reader epoch (st_rd_enter/
// exit, per-CPU lock/unlock counts as in Linux SRCU) before the lookup;
// segment reuse and freeing a segment image wait for the epoch to drain
// (st_rd_sync, a sleeping grace period summing the per-CPU counts, shared
// by concurrent callers).
//
// ---- Public API (errors are negative errno values) ----------------------
//   store_format(dev, shards, pmem_off, pmem_len) -> 0|err  shards 1..8;
//       pmem_len 0 keeps metadata on the disk; -ENOSPC under two segments
//   store_mount(dev, out_st) -> 0|err   -ENOENT: no valid superblock
//   store_unmount(st, sync) -> 0|err    sync 0 discards uncommitted state;
//       the default store stops being store_default() first (poweroff)
//   store_commit(st, shard) -> 0|err    durable commit of one shard
//   store_sync(st) -> 0|err             publish pending partitioned-collection
//       edits, commit every shard, then checkpoint
//   store_checkpoint(st) -> 0|err
//   store_shards(st), store_objects(st), store_stat(st, k)
//       k: 0 commits 1 checkpoints 2 free segments 3 segments 4 dedup hits
//          5 delta writes 6 extents written 7 logical bytes 8 stored bytes
//          9 cleaner passes 10 segments cleaned 11 bytes relocated
//          12 extents recompressed 13 history versions swept
//          14 generation 15 chunk merges 16 summary entries the cleaner
//          examined 17 B+tree nodes the cleaner shadowed 18 commit-queue
//          combining passes 19 commit records served by combiners
//          (core/delegate.mlir fc_stat, summed over shards) 20 chunks
//          stored raw without a compression attempt (incompressible
//          bytes or the cost model's choice, store/codec.mlir) 21 most
//          segments one cleaner pass cleaned (store/cleaner.mlir parallel
//          passes) 22-26 scrub and redundancy counters (store/scrub.mlir):
//          extents scrubbed, damaged copies found, copies rewritten,
//          extents lost, reads served by a second copy 27-29 write-path
//          chunks stored with LZ4 level 1, LZ4 level 9, Zstandard level 3
//          30 chunks the cost model stored raw because no codec's CPU cost
//          was below the device time it saves 31 probe encodes (exploration
//          of the model) 32 write-path encode CPU ns 33 device write ns
//          per KiB the model uses (measured EWMA or store_set_codec_dev)
//          34 CPU ns billed to the volume's maintenance job (cleaning and
//          cold recompression, store/codec.mlir st_maint_enter) 35 chunks
//          a write prepared in parallel chunk tasks (store/object.mlir)
//          36 cold recompressions given an older dictionary than the
//          current one because it is more similar (store/codec.mlir
//          st_dict_pick) 37 sealed segments filed in the cleaner's
//          victim bins (store/segacct.mlir) 38-41 typed column scans
//          (store/tcol.mlir): blocks rejected by their summary, blocks
//          accepted whole, blocks compared after unpacking, chunks
//          scanned in decoded form
//          42-44 resident name index (store/names.mlir): lookups answered
//          from RAM, lookups that read the name tree, small vectors
//          promoted to ARTs 45-47 tracing collection (store/gc.mlir):
//          cycles, objects marked, objects deleted
//          48-52 segment allocation (store/segalloc.mlir): free segments
//          held in shard caches, relocation reserve in segments, batched
//          cache refills, segments taken from another shard's cache,
//          reclaimable bytes in the victim bins (approximate free-space
//          summary) 53-56 cleaner memory reserve (store/mres.mlir):
//          buffers in the reserve, buffers handed out, takers that
//          waited, buffers free now
//          60-62 object metadata (store/heads.mlir): resident heads, head
//          table hits, head table misses 63-65 overwrite policy
//          (store/object.mlir): deltas refused for chain depth, deltas
//          refused for a read-hot object, write-hot rewrites stored raw
//          66 extents of large writes written straight from their prepared
//          buffers (direct stream) 67 run reads 68 chunks served by run
//          reads 69-75 partitioned collections (store/partition.mlir):
//          batches closed by count, by deadline and on request, edits
//          installed, edits folded away, root vectors published,
//          bulk-loaded entries 76-78 lagging time index (store/
//          lagidx.mlir): head changes queued, index operations applied
//          after folding, batches folded 79-82 typed tables and the
//          mutable tail (store/tcoltab.mlir): appended partial column
//          chunks kept raw, table chunks encoded, table columns encoded
//          as differences from a reference column, reference columns
//          decoded by one-column scans 83 segment lock acquisitions
//          (store/store_log.mlir: appends, frees, summary entries and
//          durability checks take none) 84 B+tree nodes read with the
//          shard lock dropped (store/store_log.mlir pager) 85 extents a
//          scrub skipped because a copy's device write had not completed
//          (store/scrub.mlir)
//   store_seg_live(st, seg) -> live bytes | -EINVAL
//   store_set_cold_age(st, ns)          cleaner recompression age (1 h)
//   store_set_codec_dev(st, ns_per_kib) device cost for the codec model;
//       0 measures it (store/codec.mlir)
//   store_boot() -> 0|err               mount (or format a blank) blk_main
//   store_default() -> st | null
// Complexity: commit O(dirty nodes + written bytes); mount O(metadata
// nodes + extents) block reads, never payload, leaving at most
// @BPT_RESIDENT_MAX clean node images per tree in RAM; checkpoint
// O(shards); segment summaries take 16 bytes per node or extent written.
//
// This part (store/store_api.mlir): shared helpers, pair vectors, the
// struct accessors, the reader epoch, queries and knobs and the production
// store.  On-disk superblocks, volume construction, mount and the
// maintenance task are store/store_sb.mlir; device I/O, segments, metadata
// blocks, extents and the commit protocol store/store_log.mlir.
module {
  llvm.func @st_heads_stat(!llvm.ptr, i64) -> i64
  llvm.func @fc_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_codec_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_segacct_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_names_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_gc_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_tcol_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_segalloc_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_mres_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_lag_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_parts_stat(!llvm.ptr, i64) -> i64
  func.func private @st_fc(!llvm.ptr) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @rtc_wall_ns() -> i64
  llvm.func @blk_main() -> !llvm.ptr
  func.func private @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @st_seg_lock(!llvm.ptr)
  func.func private @st_seg_unlock(!llvm.ptr)
  func.func private @st_raw_read(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @store_format(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @store_mount(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global external @st_default_store() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal constant @m_store("store: objects \00")
  llvm.mlir.global internal constant @m_shards(" shards \00")
  llvm.mlir.global internal constant @m_gen(" generation \00")
  llvm.mlir.global internal constant @m_unavail("store: unavailable \00")
  llvm.mlir.global internal constant @m_format("store: formatted blank disk\0A\00")

  // ---- memory helpers ----------------------------------------------------
  func.func private @umax(%a: i64, %b: i64) -> i64 {
    %r = arith.maxui %a, %b : i64
    return %r : i64
  }
  func.func @st_crc(%p: !llvm.ptr, %n: i64) -> i64 {
    %z = arith.constant 0 : i32
    %c = algo.crc crc32c %z, %p, %n
    %r = arith.extui %c : i32 to i64
    return %r : i64
  }
  // CRC32C of a 4 KiB block whose checksum field (at f) is zero.
  func.func @st_blk_crc(%b: !llvm.ptr, %f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %old = llvm.load %f {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.store %c0, %f {alignment = 8 : i64} : i64, !llvm.ptr
    %c = func.call @st_crc(%b, %c4096) : (!llvm.ptr, i64) -> i64
    llvm.store %old, %f {alignment = 8 : i64} : i64, !llvm.ptr
    return %c : i64
  }

  // ---- pair vectors (@pvec of 16-byte @pair) ---------------------------------
  func.func @st_pv_push(%v: !llvm.ptr, %a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %psz = layout.size @pair
    %n = layout.load %v, @pvec::@n : !llvm.ptr -> i64
    %cap = layout.load %v, @pvec::@cap : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %cap : i64
    %ok = scf.if %full -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c16 : i64
      %bytes = arith.muli %ncap, %psz : i64
      %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %good = llvm.icmp "ne" %np, %z : !llvm.ptr
      scf.if %good {
        %old = layout.load %v, @pvec::@buf : !llvm.ptr -> !llvm.ptr
        %none = llvm.icmp "eq" %old, %z : !llvm.ptr
        scf.if %none {
        } else {
          %ob = arith.muli %n, %psz : i64
          %m = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %np, %v, @pvec::@buf : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %v, @pvec::@cap : i64, !llvm.ptr
      }
      scf.yield %good : i1
    } else {
      %t2 = arith.constant true
      scf.yield %t2 : i1
    }
    %r = scf.if %ok -> (i64) {
      %p = layout.load %v, @pvec::@buf : !llvm.ptr -> !llvm.ptr
      %e = llvm.getelementptr %p[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
      layout.store %a, %e, @pair::@a : i64, !llvm.ptr
      layout.store %b, %e, @pair::@b : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %v, @pvec::@n : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }
  // Detaches the vector: returns its buffer (caller frees) and length.
  func.func @st_pv_take(%v: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %p = layout.load %v, @pvec::@buf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %v, @pvec::@n : !llvm.ptr -> i64
    layout.store %z, %v, @pvec::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %v, @pvec::@n : i64, !llvm.ptr
    layout.store %c0, %v, @pvec::@cap : i64, !llvm.ptr
    return %p, %n : !llvm.ptr, i64
  }
  // Element i of a detached pair array.
  func.func @st_pv_at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %e = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
    return %e : !llvm.ptr
  }
  func.func @st_free_opt(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %p, %z : !llvm.ptr
    scf.if %none {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // ---- struct accessors ----------------------------------------------------
  // Store, shard and segment records: guest/layout/store.mlir.
  // Shard lock: the scheduler-aware mutex of sync/mutex.mlir (the Linux
  // mutex: one CAS uncontended, optimistic spinning while the owner runs,
  // then a FIFO wait list with direct handoff and urgency donation).  The
  // holder may block: a B+tree node read under the lock (bpt_fault ->
  // st_meta_read) waits for the device interrupt asleep instead of polling
  // with preemption disabled, and the tasks queued behind it park instead
  // of spinning on its line for the whole device latency (test_store_
  // shard_lock_bench measures the CPU a waiter burns while the holder
  // waits).  Task context only, as for every store call.
  func.func @st_lock(%sh: !llvm.ptr) {
    %m = layout.addr %sh, @shard::@lock : !llvm.ptr
    llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
    return
  }
  func.func @st_unlock(%sh: !llvm.ptr) {
    %m = layout.addr %sh, @shard::@lock : !llvm.ptr
    llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
    return
  }
  func.func @st_failed(%s: !llvm.ptr) -> i64 {
    %v = layout.load %s, @store::@failed atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @st_set_failed(%s: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %a = layout.addr %s, @store::@failed : !llvm.ptr
    %r = llvm.cmpxchg %a, %c0, %e seq_cst seq_cst : !llvm.ptr, i64
    return
  }
  // Cache key of an extent: mount id (12 bits), shard (8), extent id (44).
  func.func @st_cache_key(%s: !llvm.ptr, %shard: i64, %eid: i64) -> i64 {
    %c52 = arith.constant 52 : i64
    %c44 = arith.constant 44 : i64
    %m44 = arith.constant 17592186044415 : i64
    %mid = layout.load %s, @store::@mount_id : !llvm.ptr -> i64
    %a = arith.shli %mid, %c52 : i64
    %b = arith.shli %shard, %c44 : i64
    %e = arith.andi %eid, %m44 : i64
    %ab = arith.ori %a, %b : i64
    %k = arith.ori %ab, %e : i64
    return %k : i64
  }

  // Store time: the wall clock when a virtio-rtc device provides it, else
  // the newest persisted time plus the monotonic time since mount.
  func.func @st_now(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %w = llvm.call @rtc_wall_ns() : () -> i64
    %ok = arith.cmpi sge, %w, %c0 : i64
    %r = scf.if %ok -> (i64) {
      scf.yield %w : i64
    } else {
      %b = layout.load %s, @store::@time_base : !llvm.ptr -> i64
      %m = layout.load %s, @store::@mono_base : !llvm.ptr -> i64
      %n = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %n, %m : i64
      %t = arith.addi %b, %d : i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  // ---- reader epoch (SRCU with per-CPU counters) ---------------------------
  // Readers that copy a location out of a tree and then read it are
  // counted in one of two epochs (bit 0 of @store::@rd_epoch).  As in
  // Linux SRCU (per-CPU srcu_lock_count / srcu_unlock_count,
  // kernel/rcu/srcutree.c; McKenney, "Sleepable RCU", LWN 2006), each CPU
  // has its own cache line (@rd_slot in @store::@rd_pcpu) with lock and
  // unlock counts per epoch: enter increments this CPU's lock count, exit
  // this CPU's unlock count (a reader that migrated in between counts its
  // exit elsewhere; only the sums matter), so readers on different CPUs
  // never share a line.  st_rd_sync flips the epoch and waits until the
  // old epoch's summed unlock and lock counts agree (unlocks summed first,
  // then a fence, then locks: every counted unlock's lock is counted too),
  // then does the same for the other epoch.  Enter re-checks the epoch
  // after counting and backs out (an unlock) and retries if it moved, so a
  // reader is never left in an epoch a grace period already drained.
  // Enter and exit O(1) on a CPU-private line; a grace-period scan
  // O(@MAX_CPUS).  Measured by test_store_rd_epoch_bench (docs/SPEC.md
  // §13.7).
  func.func private @rd_slot(%s: !llvm.ptr) -> !llvm.ptr {
    %cpu = llvm.call @cpu_id() : () -> i64
    %b = layout.load %s, @store::@rd_pcpu : !llvm.ptr -> !llvm.ptr
    %ssz = layout.size @rd_slot
    %o = arith.muli %cpu, %ssz : i64
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func @st_rd_enter(%s: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %idx = scf.while (%u = %c1) : (i64) -> i64 {
      %e = layout.load %s, @store::@rd_epoch atomic acquire : !llvm.ptr -> i64
      %i = arith.andi %e, %c1 : i64
      %slot = func.call @rd_slot(%s) : (!llvm.ptr) -> !llvm.ptr
      %lp = layout.addr %slot, @rd_slot::@lock[%i] : !llvm.ptr
      %o = llvm.atomicrmw add %lp, %c1 seq_cst : !llvm.ptr, i64
      %e2 = layout.load %s, @store::@rd_epoch atomic acquire : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %e, %e2 : i64
      scf.if %moved {
        %up = layout.addr %slot, @rd_slot::@unlock[%i] : !llvm.ptr
        %o2 = llvm.atomicrmw add %up, %c1 seq_cst : !llvm.ptr, i64
      }
      scf.condition(%moved) %i : i64
    } do {
    ^bb0(%x: i64):
      scf.yield %x : i64
    }
    return %idx : i64
  }
  func.func @st_rd_exit(%s: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %slot = func.call @rd_slot(%s) : (!llvm.ptr) -> !llvm.ptr
    %up = layout.addr %slot, @rd_slot::@unlock[%i] : !llvm.ptr
    %o = llvm.atomicrmw add %up, %c1 seq_cst : !llvm.ptr, i64
    return
  }
  // Readers still inside epoch i: summed lock counts minus unlock counts.
  func.func private @rd_active(%s: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %b = layout.load %s, @store::@rd_pcpu : !llvm.ptr -> !llvm.ptr
    %ssz = layout.size @rd_slot
    %n = layout.constant @MAX_CPUS
    %un = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %o = arith.muli %c, %ssz : i64
      %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = layout.load %p, @rd_slot::@unlock[%i] atomic acquire : !llvm.ptr -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    llvm.fence seq_cst
    %lk = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %o = arith.muli %c, %ssz : i64
      %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = layout.load %p, @rd_slot::@lock[%i] atomic acquire : !llvm.ptr -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    %d = arith.subi %lk, %un : i64
    return %d : i64
  }
  func.func private @rd_drain(%s: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %ns = arith.constant 20000 : i64
    scf.while : () -> () {
      %n = func.call @rd_active(%s, %i) : (!llvm.ptr, i64) -> i64
      %busy = arith.cmpi ne, %n, %c0 : i64
      scf.condition(%busy)
    } do {
      %x = llvm.call @sleep_ns(%ns) : (i64) -> i1
      scf.yield
    }
    return
  }
  // Waits until every reader that entered before the call has left.
  // Grace periods are shared (the sequence of Linux's rcu_seq_snap /
  // rcu_seq_done, kernel/rcu/rcu.h, as synchronize_srcu batches its
  // callers): @store::@grace holds (completed grace periods << 1) | busy.
  // The caller takes a snapshot after a full fence: the grace period it
  // needs is the next one to start, the one after the running one when one
  // runs (need = completed + 1 + busy).  It returns as soon as the
  // completed count reaches that, whoever drove it; otherwise it starts
  // one itself when none runs, or sleeps 20 us.  Concurrent callers (the
  // commits of several shards, image releases) thus share at most two
  // grace periods instead of running one each in turn.
  func.func @st_rd_sync(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = arith.constant 20000 : i64
    %t = arith.constant true
    %f = arith.constant false
    %g = layout.addr %s, @store::@grace : !llvm.ptr
    llvm.fence seq_cst
    %w0 = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %busy0 = arith.andi %w0, %c1 : i64
    %done0 = arith.shrui %w0, %c1 : i64
    %d1 = arith.addi %done0, %c1 : i64
    %need = arith.addi %d1, %busy0 : i64
    scf.while : () -> () {
      %w = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %d = arith.shrui %w, %c1 : i64
      %met = arith.cmpi uge, %d, %need : i64
      %more = scf.if %met -> (i1) {
        scf.yield %f : i1
      } else {
        %b = arith.andi %w, %c1 : i64
        %idle = arith.cmpi eq, %b, %c0 : i64
        scf.if %idle {
          %nw = arith.ori %w, %c1 : i64
          %cx = llvm.cmpxchg %g, %w, %nw seq_cst seq_cst : !llvm.ptr, i64
          %got = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
          scf.if %got {
            llvm.fence seq_cst
            %e = layout.load %s, @store::@rd_epoch atomic acquire : !llvm.ptr -> i64
            %old = arith.andi %e, %c1 : i64
            %e1 = arith.addi %e, %c1 : i64
            layout.store %e1, %s, @store::@rd_epoch atomic release : i64, !llvm.ptr
            func.call @rd_drain(%s, %old) : (!llvm.ptr, i64) -> ()
            %e2 = arith.addi %e1, %c1 : i64
            %new = arith.andi %e1, %c1 : i64
            layout.store %e2, %s, @store::@rd_epoch atomic release : i64, !llvm.ptr
            func.call @rd_drain(%s, %new) : (!llvm.ptr, i64) -> ()
            %dn = arith.addi %d, %c1 : i64
            %wn = arith.shli %dn, %c1 : i64
            llvm.store %wn, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
        } else {
          %x = llvm.call @sleep_ns(%ns) : (i64) -> i1
        }
        scf.yield %t : i1
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    return
  }

  // ---- queries and knobs ---------------------------------------------------
  func.func @store_shards(%s: !llvm.ptr) -> i64 {
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    return %n : i64
  }
  func.func @store_objects(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      func.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %la50 = layout.addr %sh, @shard::@ws : !llvm.ptr
      %v = layout.load %la50, @shard_state::@objects : !llvm.ptr -> i64
      func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  // Sum of a shard statistic over every shard.
  func.func private @shard_sum(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %v = layout.load %sh, @shard::@stats[%k] atomic acquire : !llvm.ptr -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  // fc_stat(k) of every shard's commit queue, summed.  O(shards).
  func.func private @fc_sum(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
      %v = llvm.call @fc_stat(%fc, %k) : (!llvm.ptr, i64) -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  func.func @store_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %k1208 = layout.constant @SHST_COMMITS
      %v = func.call @shard_sum(%s, %k1208) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %s, @store::@checkpoints atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %s, @store::@free_segs atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 4 {
      %k1216 = layout.constant @SHST_DEDUP
      %v = func.call @shard_sum(%s, %k1216) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 5 {
      %k1224 = layout.constant @SHST_DELTAS
      %v = func.call @shard_sum(%s, %k1224) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 6 {
      %k1232 = layout.constant @SHST_EXTENTS
      %v = func.call @shard_sum(%s, %k1232) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 7 {
      %k1240 = layout.constant @SHST_LOGICAL
      %v = func.call @shard_sum(%s, %k1240) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 8 {
      %k1248 = layout.constant @SHST_STORED
      %v = func.call @shard_sum(%s, %k1248) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 9 {
      %v = layout.load %s, @store::@cleaner_passes atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 10 {
      %v = layout.load %s, @store::@segs_cleaned atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 11 {
      %v = layout.load %s, @store::@bytes_relocated atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 12 {
      %v = layout.load %s, @store::@recompressed atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 13 {
      %v = layout.load %s, @store::@versions_swept atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 14 {
      %v = layout.load %s, @store::@generation : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 15 {
      %k1256 = layout.constant @SHST_MERGES
      %v = func.call @shard_sum(%s, %k1256) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 16 {
      %v = layout.load %s, @store::@summary_seen atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 17 {
      %v = layout.load %s, @store::@nodes_moved atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 18 {
      %c0f = arith.constant 0 : i64
      %v = func.call @fc_sum(%s, %c0f) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 19 {
      %c1f = arith.constant 1 : i64
      %v = func.call @fc_sum(%s, %c1f) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 20 {
      %kr = layout.constant @SHST_RAWSKIP
      %v = func.call @shard_sum(%s, %kr) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 21 {
      %v = layout.load %s, @store::@par_max atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 22 {
      %v = layout.load %s, @store::@scrubbed atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 23 {
      %v = layout.load %s, @store::@bad_copies atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 24 {
      %v = layout.load %s, @store::@rewritten atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 25 {
      %v = layout.load %s, @store::@lost atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 26 {
      %v = layout.load %s, @store::@mirror_reads atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 27 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 28 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 29 {
      %q = arith.constant 3 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 30 {
      %q = arith.constant 4 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 31 {
      %q = arith.constant 5 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 32 {
      %q = arith.constant 6 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 33 {
      %q = arith.constant 7 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 34 {
      %q = arith.constant 8 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 35 {
      %q = arith.constant 9 : i64
      %v = llvm.call @st_codec_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 36 {
      %v = layout.load %s, @store::@dict_sim atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 37 {
      %c0 = arith.constant 0 : i64
      %v = llvm.call @st_segacct_stat(%s, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 38 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 39 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 40 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 41 {
      %q = arith.constant 3 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
    case 42 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_names_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 43 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_names_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 44 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_names_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 45 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_gc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 46 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_gc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 47 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_gc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
    case 48 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_segalloc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 49 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_segalloc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 50 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_segalloc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 51 {
      %q = arith.constant 3 : i64
      %v = llvm.call @st_segalloc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 52 {
      %q = arith.constant 4 : i64
      %v = llvm.call @st_segalloc_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 53 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_mres_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 54 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_mres_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 55 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_mres_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 56 {
      %q = arith.constant 3 : i64
      %v = llvm.call @st_mres_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 60 {
      %c0 = arith.constant 0 : i64
      %v = llvm.call @st_heads_stat(%s, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 61 {
      %c1 = arith.constant 1 : i64
      %v = llvm.call @st_heads_stat(%s, %c1) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 62 {
      %c2 = arith.constant 2 : i64
      %v = llvm.call @st_heads_stat(%s, %c2) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 63 {
      %k63 = layout.constant @SHST_DELTA_DEPTH
      %v = func.call @shard_sum(%s, %k63) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 64 {
      %k64 = layout.constant @SHST_DELTA_READHOT
      %v = func.call @shard_sum(%s, %k64) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 65 {
      %k65 = layout.constant @SHST_RAW_REWRITE
      %v = func.call @shard_sum(%s, %k65) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 66 {
      %k66 = layout.constant @SHST_DIRECT
      %v = func.call @shard_sum(%s, %k66) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 67 {
      %k67 = layout.constant @SHST_RUN_READS
      %v = func.call @shard_sum(%s, %k67) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 68 {
      %k68 = layout.constant @SHST_RUN_CHUNKS
      %v = func.call @shard_sum(%s, %k68) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 69 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 70 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 71 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 72 {
      %q = arith.constant 3 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 73 {
      %q = arith.constant 4 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 74 {
      %q = arith.constant 5 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 75 {
      %q = arith.constant 6 : i64
      %v = llvm.call @st_parts_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 76 {
      %q = arith.constant 0 : i64
      %v = llvm.call @st_lag_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 77 {
      %q = arith.constant 1 : i64
      %v = llvm.call @st_lag_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 78 {
      %q = arith.constant 2 : i64
      %v = llvm.call @st_lag_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 79 {
      %q = arith.constant 4 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 80 {
      %q = arith.constant 5 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 81 {
      %q = arith.constant 6 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 82 {
      %q = arith.constant 7 : i64
      %v = llvm.call @st_tcol_stat(%s, %q) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 83 {
      %v = layout.load %s, @store::@seg_locks atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 84 {
      %k84 = layout.constant @SHST_NODE_UNLOCKED
      %v = func.call @shard_sum(%s, %k84) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 85 {
      %v = layout.load %s, @store::@scrub_skipped atomic acquire : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func @store_seg_live(%s: !llvm.ptr, %i: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %n = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    %ok = arith.cmpi ult, %i, %n : i64
    %r = scf.if %ok -> (i64) {
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = layout.load %e, @seg::@live atomic monotonic : !llvm.ptr -> i64
      scf.yield %l : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func @store_set_cold_age(%s: !llvm.ptr, %ns: i64) {
    layout.store %ns, %s, @store::@cold_age atomic release : i64, !llvm.ptr
    return
  }
  func.func @st_cold_age(%s: !llvm.ptr) -> i64 {
    %v = layout.load %s, @store::@cold_age atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }

  // ---- production store ------------------------------------------------------
  func.func @store_default() -> !llvm.ptr {
    %d = llvm.mlir.addressof @st_default_store : !llvm.ptr
    %p = llvm.load %d atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // Mounts the store on the first block device; a blank disk (both
  // superblock blocks all zero) is formatted with four shards first.
  func.func @store_boot() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8192 = arith.constant 8192 : i64
    %enoent = arith.constant -2 : i64
    %enodev = arith.constant -19 : i64
    %nl = arith.constant 10 : i8
    %dev = llvm.call @blk_main() : () -> !llvm.ptr
    %null94 = llvm.mlir.zero : !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null94 : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = scf.if %nodev -> (i64) {
      scf.yield %enodev : i64
    } else {
      %m = func.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %missing = arith.cmpi eq, %m, %enoent : i64
      %m2 = scf.if %missing -> (i64) {
        %buf = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
        %rd = func.call @st_raw_read(%dev, %c0, %buf, %c8192) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %c8 = arith.constant 8 : i64
        %acc = scf.for %i = %c0 to %c8192 step %c8 iter_args(%a = %c0) -> (i64) : i64 {
          %vp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %vp {alignment = 8 : i64} : !llvm.ptr -> i64
          %a2 = arith.ori %a, %v : i64
          scf.yield %a2 : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %blank0 = arith.cmpi eq, %acc, %c0 : i64
        %rdok = arith.cmpi eq, %rd, %c0 : i64
        %blank = arith.andi %blank0, %rdok : i1
        %m3 = scf.if %blank -> (i64) {
          %f = func.call @store_format(%dev, %c4, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          %fok = arith.cmpi eq, %f, %c0 : i64
          %m4 = scf.if %fok -> (i64) {
            %mf = llvm.mlir.addressof @m_format : !llvm.ptr
            llvm.call @puts(%mf) : (!llvm.ptr) -> ()
            %mm = func.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %mm : i64
          } else {
            scf.yield %f : i64
          }
          scf.yield %m4 : i64
        } else {
          scf.yield %m : i64
        }
        scf.yield %m3 : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m2 : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %s = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %d = llvm.mlir.addressof @st_default_store : !llvm.ptr
      llvm.store %s, %d atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %ms = llvm.mlir.addressof @m_store : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      %n = func.call @store_objects(%s) : (!llvm.ptr) -> i64
      llvm.call @putu64(%n) : (i64) -> ()
      %msh = llvm.mlir.addressof @m_shards : !llvm.ptr
      llvm.call @puts(%msh) : (!llvm.ptr) -> ()
      %ns = func.call @store_shards(%s) : (!llvm.ptr) -> i64
      llvm.call @putu64(%ns) : (i64) -> ()
      %mg = llvm.mlir.addressof @m_gen : !llvm.ptr
      llvm.call @puts(%mg) : (!llvm.ptr) -> ()
      %c14 = arith.constant 14 : i64
      %g = func.call @store_stat(%s, %c14) : (!llvm.ptr, i64) -> i64
      llvm.call @putu64(%g) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    } else {
      %mu = llvm.mlir.addressof @m_unavail : !llvm.ptr
      llvm.call @puts(%mu) : (!llvm.ptr) -> ()
      %neg = arith.subi %c0, %r : i64
      %minus = arith.constant 45 : i8
      llvm.call @putc(%minus) : (i8) -> ()
      llvm.call @putu64(%neg) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }
}
