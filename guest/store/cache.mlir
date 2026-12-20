// Unified chunk cache (spec 15.2-15.3): the store's one coherent cache of
// decompressed chunks, shared by every mount and caller.  Keys are opaque
// u64 chosen by the store (mount id, shard and extent id); values are
// copies of chunk bytes (at most @CHUNK_MAX, 256 KiB, each) in alloc_var buffers (the
// shared TLSF pool, mm/tlsf.mlir: a 64 KiB chunk plus its header takes
// 64 KiB + 80 bytes rather than a 128 KiB page block).
//
// Replacement is sharded: S = next_pow2(2 x cpu_count) shards (fixed at
// cache_init) chosen by mix64(key) & (S - 1), each with its own lock,
// replacement policy instance and key index.  Three policies
// (cache_set_policy, spec §15.3):
//   * W-TinyLFU, the default (Einziger, Friedman, Manes, "TinyLFU: A
//     Highly Efficient Cache Admission Policy", ACM TOS 2017, §5; the
//     policy of Caffeine): a window SIEVE of capacity / @CACHE_WINDOW_DIV
//     chunks (at least 1) that every new chunk enters, and a main SIEVE
//     with the rest.  The window's victim is the admission candidate: when
//     the main segment is full it enters only if the shard's TinyLFU
//     frequency sketch (lib/container/tinylfu.mlir: aged 4-bit count-min
//     with a doorkeeper, fed by every access) estimates it more frequent
//     than the main segment's own victim (sieve_victim), or the victim is
//     a key whose buffer was dropped (no data: it never wins); otherwise
//     the candidate is evicted.  One-hit wonders and scans thus pass through
//     the window without displacing the frequently used chunks, while the
//     window still absorbs bursts of recency;
//   * S3-FIFO (Yang, Zhang, Qiu, Yue, Vinayak, "FIFO queues are all you
//     need for cache eviction", SOSP 2023; lib/container/s3fifo.mlir),
//     scan-resistant through its small queue and ghost list;
//   * SIEVE (Zhang, Yang, Yue, Vigfusson, Rashmi, "SIEVE is Simpler than
//     LRU", NSDI 2024; lib/container/sieve.mlir), one FIFO with a visited
//     bit and a moving hand, whose hit only sets a bit.
//
// Lock-free hits.  A hit takes no lock and writes nothing shared by every
// CPU:
//   * lookup: the shard's key index (@cache_idx) is an open-addressing
//     table of buffer addresses (linear probing from mix64(key), deletion
//     by tombstone, so a reader never misses a key that stays resident)
//     read inside an RCU read-side section (sync/rcu.mlir, QSBR; McKenney
//     and Slingwine 1998).  Writers change it under the shard lock; a
//     table that needs room (or has too many tombstones) is rehashed into
//     a new one, published with a release store, and the old one is freed
//     after a grace period;
//   * lifetime: the cache's reference on a buffer that leaves the index is
//     dropped only after a grace period (call_rcu, one callback per
//     unlocked operation), so a buffer found inside the section is alive
//     and still holds that reference: the reader copies from it or takes
//     its own reference with one atomic add;
//   * recency: SIEVE's hit is a store of 1 to the key's visited word
//     (SIEVE §3: hits need no lock), reached through the buffer's @vis
//     pointer into its policy node (sieve_flag), kept under the lock when
//     the key enters a SIEVE or moves between window and main; a racing
//     eviction that reuses the node at worst marks its new key, and policy
//     instances replaced by a rebuild are freed after a grace period;
//   * frequency: the access is recorded in one of the shard's per-CPU
//     striped ring buffers (the stripe of cpu_id; Caffeine's
//     BoundedBuffer / StripedBuffer read buffers, B. Manes): a bounded
//     MPSC ring of @CACHE_RING (key, sequence) cells claimed by a CAS on
//     the tail.  Every operation that takes the shard lock first drains
//     the shard's rings into the TinyLFU sketch (and, under S3-FIFO, the
//     policy's access, the only policy whose hit is more than a bit); a
//     producer that finds its ring full tries the lock and drains, and
//     drops the record when the lock is busy (the buffer is lossy, as
//     Caffeine's: the sketch is a sample anyway).
// Hits are counted per stripe.  Misses, puts, drops and evictions take the
// shard lock as before (a miss is followed by a device read anyway).
//
// Accounting for the controller and the miss-ratio curve (spec §15.6):
//   * ghost hits: each shard keeps a ghost ring of the last `cap` keys its
//     policy evicted (keys only, with a hash map key -> push sequence, as
//     ARC's B lists; Megiddo, Modha, "ARC: A Self-Tuning, Low Overhead
//     Replacement Cache", FAST 2003).  A miss on a key still in the ring is
//     a hit the cache would have had with twice its capacity: one point of
//     the miss-ratio curve, the marginal gain of growing it;
//   * every access adds the sketch's frequency estimate of its key to a
//     sum (the mean estimate per access measures reuse skew; hits are
//     summed when their stripe drains) and a miss whose key the sketch
//     has seen before in the current sample (estimate >= 2) counts as a
//     recurring miss;
//   * duplicate variants: a chunk put with a content fingerprint (the
//     extent's BLAKE3-128, (0, 0) for none) is indexed fingerprint -> key
//     in S index shards (@cache_fpx, a spinlock and hash map each, nested
//     inside the shard locks).  A put whose content is already resident
//     under another key (same fingerprint and length: foreign descriptors
//     or another mount naming the same bytes) stores nothing and counts a
//     duplicate avoided; cache_get_fp serves a miss from that copy (a
//     duplicate hit, a lock-free hit of that key) without device I/O.  An
//     index entry leaves with its buffer.  An index insertion that cannot
//     allocate leaves the chunk unindexed (it is then simply not shared).
// The policy decides residency: its eviction callback detaches the buffer
// of every key that leaves the cache.  It may still track a key whose buffer
// was dropped (cache_drop, cache_drop_prefix); the callback then finds
// nothing to free and a later cache_put_ref of the key simply counts as an
// access.  Thus every key in a shard's index is tracked by its policy
// (pinned buffers aside, below) and a shard never holds more than its
// capacity in chunks.
//
// Each shard also threads its buffers on an intrusive doubly linked list
// so cache_drop_prefix and shrinking can enumerate them.  Shard locks are
// spinlocks taken with interrupts disabled (native.irq_save /
// irq_restore).  A control mutex (sync/mutex.mlir) serialises cache_init
// and the capacity and policy changes; those run their shards as parallel
// tasks (work.parallel_for, grain from the shards' entries: a task handles
// at least @CACHE_PAR_ENTRIES entries, so a small cache is processed by
// the caller alone), then wait one grace period for everything they
// detached or replaced and free it.
//
// Zero-copy entries (spec §15.2): buffers are reference counted (@refs).
// Residency in a shard holds one reference; cache_get_ref hands a reader
// the chunk bytes themselves with another, so a whole cached chunk is read
// without a copy, and an eviction, drop or rebuild only drops the cache's
// reference: the memory is freed when the last reader calls cache_release.
// A loader decodes straight into a cache_ref_alloc buffer and makes that
// very buffer resident (cache_put_ref), so a miss costs no copy into the
// cache either.  cache_get copies inside the read-side section.
//
// Memory pressure (core/pressure.mlir): cache_init registers a shrinker
// that calls cache_shrink(level).  Level 2 (medium) halves every shard's
// capacity (minimum 2), level >= 3 (critical) keeps the capacity; both
// rebuild every shard's policy, index and sketch empty, freeing all buffers
// (after the grace period, before cache_shrink returns).  The capacity
// grows back through cache_reset_capacity, which the store's maintenance
// task (store/store_sb.mlir) calls while the pressure level is 0.  If a
// rebuild cannot allocate, the shard's buffers are still dropped and its
// capacity stays unchanged.
//
// Layouts (guest/layout/cache.mlir): @cache_shard (256 bytes: one line read
// by hits, three under the lock) followed by the @cache_fpx index shards in
// one page-aligned block, @cache_stripe (384 bytes, @CACHE_STRIPES_MAX at
// most per shard), @cache_idx (32-byte header, then the slots) and
// @cache_buf (80-byte buffer header followed by the chunk bytes).
//
// API (negative errno on failure):
//   cache_init(total_chunks) -> 0 | -ENOMEM | -ENOSPC
//       capacity max(2, total_chunks / S) chunks per shard; idempotent (a
//       later call returns 0 and keeps the first size); registers the
//       pressure shrinker (-ENOSPC: registry full, the cache is usable
//       without it); task context (as every call that changes capacity
//       or policy)
//   cache_get(key, dst, off, len) -> bytes | -ENOENT
//       hit: copies min(len, chunk_len - off) bytes from offset off (0 when
//       off >= chunk_len) and records an access; a miss inserts nothing
//   cache_get_ref(key, lenp) -> chunk bytes | null (miss): a referenced
//       view, *lenp = its length; counted like cache_get
//   cache_get_fp_ref(fp0, fp1, len) -> chunk bytes | null: a referenced
//       view of the resident chunk with that fingerprint and exactly len
//       bytes (a duplicate hit)
//   cache_release(bytes): drops a reference taken by cache_get_ref,
//       cache_get_fp_ref, cache_ref_alloc or cache_retain
//   cache_retain(bytes, n): n more references to a view
//   cache_ref_alloc(len) -> bytes | null (-ENOMEM, len > @CHUNK_MAX): a
//       private referenced buffer, not resident
//   cache_put_ref(key, bytes, fp0, fp1, hint) -> 0 | -ENOMEM | -EINVAL: makes a
//       cache_ref_alloc buffer resident without copying (the caller keeps
//       its reference; -EINVAL: the buffer was made resident before;
//       -ENOMEM also before cache_init); replaces any cached chunk
//       of key; (fp0, fp1) is the content fingerprint, (0, 0) none:
//       content already resident under another key is not stored again
//       (0, a duplicate avoided); hint (guest/layout/hint.mlir, app
//       hints of spec §15.6): reuse priority p records p more accesses
//       (policy and sketch), a pin of t ms keeps the chunk resident for t
//       ms even when its policy evicts it (outside the policy, at most
//       capacity / 2 such chunks per shard, cache_tick ends them)
//   cache_drop(key) -> 1 removed | 0 absent
//   cache_drop_prefix(mask, prefix) -> keys removed with key & mask = prefix
//   cache_shrink(level) -> pages released (sum of buffer sizes / 4096);
//       level < 2 does nothing
//   cache_reset_capacity() -> 0 | -ENOMEM: shards whose capacity differs
//       from the target (cache_init, cache_set_capacity) are rebuilt
//       empty at it
//   cache_set_policy(p) -> 0 | -EINVAL | -ENOMEM: @CACHE_S3FIFO (0),
//       @CACHE_SIEVE (1) or @CACHE_TINYLFU (2, the default); every shard
//       is rebuilt empty under p
//   cache_stat(k) -> 0 hits, 1 misses, 2 entries, 3 bytes, 4 evictions
//       (admission rejections included), 5 shrinks (calls with level >=
//       2), 6 capacity (chunks, all shards), 7 resident B+tree node
//       images, 8 B+tree node images evicted, 9 replacement policy,
//       10 W-TinyLFU admission rejections, 11 ghost hits, 12 sum of the
//       sketch estimate over accesses, 13 recurring misses, 14 duplicate
//       puts avoided, 15 duplicate hits, 16 sketch agings, 17 pinned
//       buffers kept outside the policy, 18 shards;
//       -EINVAL for other k; 0-4, 6, 10-18 are 0 before cache_init
//   cache_set_capacity(total) -> 0 | -ENOMEM: max(2, total / S) chunks per
//       shard from now on (also what cache_reset_capacity restores); each
//       shard is resized keeping its chunks (the policy evicts the excess
//       when it shrinks) - the joint controller's capacity knob
//   cache_tick(now) -> buffers evicted: pinned buffers kept outside the
//       policy whose pin ended by monotonic time now
//   cache_nodes_add(d), cache_nodes_evicted(n): B+tree residency accounting
//       (store/bptree.mlir: images read in or created, LRU evictions); the
//       node images live in their trees, which evict them on their own
//       (per-tree LRU with a resident cap), so they take no chunk slots
//
// Complexity: a hit O(1) expected lock-free (one index probe sequence, one
// atomic add on the stripe's hit count, one CAS on its ring) plus the copy;
// get misses, puts and drops O(1) expected under the shard lock plus the
// drain of the shard's rings (O(records), each record drained once);
// drop_prefix, shrink, reset and the policy and capacity changes O(entries
// + capacity) work in O((entries + capacity) / P) time on P CPUs plus one
// grace period.  Space per shard: S3-FIFO 16 (cap + gcap) + 16 index slots
// + 136 bytes (SIEVE / W-TinyLFU 32 cap + its index), the sketch about 24
// bytes per chunk of capacity, the ghost ring 8 cap + its map, the key
// index 8 x next_pow2(4 cap) (at least 16 slots) + 32, min(next_pow2(CPUs),
// @CACHE_STRIPES_MAX) stripes of 384 bytes, 320 bytes of shard and
// fingerprint-index header, plus 80 + len per chunk and a fingerprint
// index slot (20 bytes) per fingerprinted chunk.
//
// Grain (measured, test_cache_par_bench, 4 vCPUs, host load ~70): a
// drop_prefix of E entries in one shard against E spread over every shard
// took 38/41 us (E 256), 142/168 (1024), 608/766 (4096), 3971/3670
// (16384): shard tasks pay from about 16384 entries, @CACHE_PAR_ENTRIES.
// Hits: 244 ns per hit with one task, 2941 ns per task-hit with 4 tasks
// on the loaded host (wall 2341 ns per hit).
module {
  llvm.mlir.global internal @cache_base(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_nsh(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_nstr(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_ctl(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal @cache_target(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_shrinks(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_nodes(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_policy(2 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cache_node_evicts(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @alloc_var(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @mix64(i64) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @spin_trylock(!llvm.ptr) -> i1
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @synchronize_rcu()
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @s3_create(i64) -> !llvm.ptr
  llvm.func @s3_destroy(!llvm.ptr)
  llvm.func @s3_access(!llvm.ptr, i64) -> i64
  llvm.func @s3_set_evict(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @sieve_create(i64) -> !llvm.ptr
  llvm.func @sieve_destroy(!llvm.ptr)
  llvm.func @sieve_access(!llvm.ptr, i64) -> i64
  llvm.func @sieve_set_evict(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @sieve_victim(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sieve_flag(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tlfu_create(i64) -> !llvm.ptr
  llvm.func @tlfu_destroy(!llvm.ptr)
  llvm.func @tlfu_record(!llvm.ptr, i64)
  llvm.func @tlfu_admit(!llvm.ptr, i64, i64) -> i1
  llvm.func @tlfu_estimate(!llvm.ptr, i64) -> i64
  llvm.func @tlfu_resets(!llvm.ptr) -> i64
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @pressure_register(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64

  // ---- helpers -------------------------------------------------------------

  // Shard array base, null before cache_init.
  func.func private @cache_shards() -> !llvm.ptr {
    %g = llvm.mlir.addressof @cache_base : !llvm.ptr
    %b = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p = llvm.inttoptr %b : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  // Shard count (fixed before the base is published).
  func.func private @cache_n() -> i64 {
    %g = llvm.mlir.addressof @cache_nsh : !llvm.ptr
    %n = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func private @cache_shard_at(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @cache_shard
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @cache_shard_of(%base: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %n = func.call @cache_n() : () -> i64
    %m = arith.subi %n, %c1 : i64
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %i = arith.andi %h, %m : i64
    %p = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Smallest power of two >= x (x >= 1).
  func.func private @pow2_ceil(%x: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %xm = arith.subi %x, %c1 : i64
    %lz = math.ctlz %xm : i64
    %sh = arith.subi %c64, %lz : i64
    %r = arith.shli %c1, %sh : i64
    return %r : i64
  }

  // Raw spinlock with interrupts disabled (the fingerprint index shards).
  func.func private @cache_lock(%l: !llvm.ptr) -> i64 {
    %fl = native.irq_save
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @cache_unlock(%l: !llvm.ptr, %fl: i64) {
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }
  func.func private @shard_lock(%sh: !llvm.ptr) -> i64 {
    %l = layout.addr %sh, @cache_shard::@lock : !llvm.ptr
    %fl = func.call @cache_lock(%l) : (!llvm.ptr) -> i64
    return %fl : i64
  }
  func.func private @shard_unlock(%sh: !llvm.ptr, %fl: i64) {
    %l = layout.addr %sh, @cache_shard::@lock : !llvm.ptr
    func.call @cache_unlock(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
  // Unlocks after an operation that may have detached buffers or replaced
  // the index: what it retired is released after a grace period (lock-free
  // readers may still hold it), one call_rcu per list.
  func.func private @shard_unlock_retire(%sh: !llvm.ptr, %fl: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %bufs = layout.load %sh, @cache_shard::@limbo : !llvm.ptr -> !llvm.ptr
    %tabs = layout.load %sh, @cache_shard::@idx_old : !llvm.ptr -> !llvm.ptr
    layout.store %null, %sh, @cache_shard::@limbo : !llvm.ptr, !llvm.ptr
    layout.store %null, %sh, @cache_shard::@idx_old : !llvm.ptr, !llvm.ptr
    func.call @shard_unlock(%sh, %fl) : (!llvm.ptr, i64) -> ()
    %hb = llvm.icmp "ne" %bufs, %null : !llvm.ptr
    scf.if %hb {
      %fb = work.fn_addr @rcu_bufs
      llvm.call @call_rcu(%fb, %bufs) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %ht = llvm.icmp "ne" %tabs, %null : !llvm.ptr
    scf.if %ht {
      %ft = work.fn_addr @rcu_tabs
      llvm.call @call_rcu(%ft, %tabs) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }
  // call_rcu callbacks: the cache's references on a retired buffer chain;
  // a chain of replaced index tables.
  func.func private @rcu_bufs(%chain: !llvm.ptr) {
    %b = func.call @cache_free_chain(%chain) : (!llvm.ptr) -> i64
    return
  }
  func.func private @rcu_tabs(%chain: !llvm.ptr) {
    func.call @free_tabs(%chain) : (!llvm.ptr) -> ()
    return
  }
  func.func private @free_tabs(%chain: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %e = scf.while (%t = %chain) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %t, %null : !llvm.ptr
      scf.condition(%more) %t : !llvm.ptr
    } do {
    ^bb0(%t: !llvm.ptr):
      %nx = layout.load %t, @cache_idx::@next : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%t) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  func.func private @cache_free_nonnull(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %some {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // Fingerprint index shard j, after the shard array.
  func.func private @fpx_at(%base: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %n = func.call @cache_n() : () -> i64
    %ss = layout.size @cache_shard
    %sz = layout.size @cache_fpx
    %off = arith.muli %n, %ss : i64
    %o = arith.muli %j, %sz : i64
    %a = arith.addi %off, %o : i64
    %p = llvm.getelementptr %base[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Index shard of a fingerprint (its words are uniform hash bits).
  func.func private @fpx_of(%base: !llvm.ptr, %fp0: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %n = func.call @cache_n() : () -> i64
    %m = arith.subi %n, %c1 : i64
    %j = arith.andi %fp0, %m : i64
    %p = func.call @fpx_at(%base, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // Control slot i, after the fingerprint index shards.
  func.func private @cslot_at(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %n = func.call @cache_n() : () -> i64
    %ss = layout.size @cache_shard
    %fs = layout.size @cache_fpx
    %cs = layout.size @cache_cslot
    %per = arith.addi %ss, %fs : i64
    %off = arith.muli %n, %per : i64
    %o = arith.muli %i, %cs : i64
    %a = arith.addi %off, %o : i64
    %p = llvm.getelementptr %base[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @has_fp(%fp0: i64, %fp1: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %o = arith.ori %fp0, %fp1 : i64
    %r = arith.cmpi ne, %o, %c0 : i64
    return %r : i1
  }
  // Indexes buf's fingerprint under its key (shard lock held).
  func.func private @fpx_note(%buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp0 = layout.load %buf, @cache_buf::@fp[%c0] : !llvm.ptr -> i64
    %fp1 = layout.load %buf, @cache_buf::@fp[%c1] : !llvm.ptr -> i64
    %has = func.call @has_fp(%fp0, %fp1) : (i64, i64) -> i1
    scf.if %has {
      %base = func.call @cache_shards() : () -> !llvm.ptr
      %fx = func.call @fpx_of(%base, %fp0) : (!llvm.ptr, i64) -> !llvm.ptr
      %key = layout.load %buf, @cache_buf::@key : !llvm.ptr -> i64
      llvm.call @spin_lock(%fx) : (!llvm.ptr) -> ()
      %hm = layout.load %fx, @cache_fpx::@hm : !llvm.ptr -> !llvm.ptr
      %p = llvm.call @hm_put(%hm, %fp0, %key) : (!llvm.ptr, i64, i64) -> i64
      llvm.call @spin_unlock(%fx) : (!llvm.ptr) -> ()
    }
    return
  }
  // Removes buf's index entry if it still names buf's key (shard lock held).
  func.func private @fpx_forget(%buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %fp0 = layout.load %buf, @cache_buf::@fp[%c0] : !llvm.ptr -> i64
    %fp1 = layout.load %buf, @cache_buf::@fp[%c1] : !llvm.ptr -> i64
    %has = func.call @has_fp(%fp0, %fp1) : (i64, i64) -> i1
    scf.if %has {
      %slot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.store %cm1, %slot : i64, !llvm.ptr
      %base = func.call @cache_shards() : () -> !llvm.ptr
      %fx = func.call @fpx_of(%base, %fp0) : (!llvm.ptr, i64) -> !llvm.ptr
      %key = layout.load %buf, @cache_buf::@key : !llvm.ptr -> i64
      llvm.call @spin_lock(%fx) : (!llvm.ptr) -> ()
      %hm = layout.load %fx, @cache_fpx::@hm : !llvm.ptr -> !llvm.ptr
      %f = llvm.call @hm_get(%hm, %fp0, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %k = llvm.load %slot : !llvm.ptr -> i64
      %found = arith.cmpi ne, %f, %c0 : i64
      %mine = arith.cmpi eq, %k, %key : i64
      %drop = arith.andi %found, %mine : i1
      scf.if %drop {
        %d = llvm.call @hm_del(%hm, %fp0) : (!llvm.ptr, i64) -> i64
      }
      llvm.call @spin_unlock(%fx) : (!llvm.ptr) -> ()
    }
    return
  }

  // ---- key index -------------------------------------------------------------

  // Slots for a shard of capacity cap: next_pow2(4 cap), at least 16 (the
  // pinned buffers outside the policy add at most cap / 2).
  func.func private @idx_slots(%cap: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %q = arith.muli %cap, %c4 : i64
    %m = arith.maxui %q, %c16 : i64
    %r = func.call @pow2_ceil(%m) : (i64) -> i64
    return %r : i64
  }
  // An empty table of `slots` (a power of two) slots | null.
  func.func private @idx_new(%slots: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hdr = layout.size @cache_idx
    %b0 = arith.muli %slots, %c8 : i64
    %b = arith.addi %b0, %hdr : i64
    %t = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %ok {
      %m = arith.subi %slots, %c1 : i64
      layout.store %m, %t, @cache_idx::@mask : i64, !llvm.ptr
    }
    return %t : !llvm.ptr
  }
  func.func private @idx_slot(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %hdr = layout.size @cache_idx
    %o0 = arith.muli %i, %c8 : i64
    %o = arith.addi %o0, %hdr : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // The buffer indexed under key in table t, null when absent.  Lock-free
  // inside an RCU read-side section (or under the shard lock): slots are
  // published with release stores, a buffer's key is fixed before it is
  // indexed, and every buffer a slot ever named is alive until a grace
  // period after it left the table.
  func.func private @idx_find(%t: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %del = layout.constant @CACHE_IDX_DEL
    %mask = layout.load %t, @cache_idx::@mask : !llvm.ptr -> i64
    %h0 = llvm.call @mix64(%key) : (i64) -> i64
    %h = arith.andi %h0, %mask : i64
    %r:3 = scf.while (%i = %h, %n = %c0, %f = %null) : (i64, i64, !llvm.ptr) -> (i64, i64, !llvm.ptr) {
      %sp = func.call @idx_slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %v, %c0 : i64
      %tomb = arith.cmpi eq, %v, %del : i64
      %skip = arith.ori %empty, %tomb : i1
      %b = llvm.inttoptr %v : i64 to !llvm.ptr
      %hit = scf.if %skip -> (i1) {
        scf.yield %false : i1
      } else {
        %k = layout.load %b, @cache_buf::@key : !llvm.ptr -> i64
        %e = arith.cmpi eq, %k, %key : i64
        scf.yield %e : i1
      }
      %over = arith.cmpi ugt, %n, %mask : i64
      %s0 = arith.ori %empty, %hit : i1
      %stop = arith.ori %s0, %over : i1
      %res = llvm.select %hit, %b, %null : i1, !llvm.ptr
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %i, %n, %res : i64, i64, !llvm.ptr
    } do {
    ^bb0(%i: i64, %n: i64, %f: !llvm.ptr):
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.andi %i1, %mask : i64
      %n1 = arith.addi %n, %c1 : i64
      scf.yield %i2, %n1, %f : i64, i64, !llvm.ptr
    }
    return %r#2 : !llvm.ptr
  }
  // Stores buf (whose key is absent) in the first free or deleted slot of
  // its probe sequence; 1 when that slot was empty.  Shard lock held, or a
  // table not yet published.
  func.func private @idx_place(%t: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %del = layout.constant @CACHE_IDX_DEL
    %mask = layout.load %t, @cache_idx::@mask : !llvm.ptr -> i64
    %key = layout.load %buf, @cache_buf::@key : !llvm.ptr -> i64
    %h0 = llvm.call @mix64(%key) : (i64) -> i64
    %h = arith.andi %h0, %mask : i64
    %r:2 = scf.while (%i = %h) : (i64) -> (i64, i64) {
      %sp = func.call @idx_slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %sp : !llvm.ptr -> i64
      %busy = arith.cmpi ugt, %v, %del : i64
      scf.condition(%busy) %i, %v : i64, i64
    } do {
    ^bb0(%i: i64, %v: i64):
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.andi %i1, %mask : i64
      scf.yield %i2 : i64
    }
    %sp = func.call @idx_slot(%t, %r#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = llvm.ptrtoint %buf : !llvm.ptr to i64
    llvm.store %a, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %c0 = arith.constant 0 : i64
    %was = arith.cmpi eq, %r#1, %c0 : i64
    %e = arith.extui %was : i1 to i64
    return %e : i64
  }
  // Indexes buf (shard lock held, its key absent): 0 | -ENOMEM.  A table
  // whose occupied slots (buffers and tombstones) would pass 3/4 is
  // rehashed into one of idx_slots(live + 1) / 4 x 4 slots, published, and
  // the old one retired (@idx_old).
  func.func private @idx_put(%sh: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %del = layout.constant @CACHE_IDX_DEL
    %t = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
    %mask = layout.load %t, @cache_idx::@mask : !llvm.ptr -> i64
    %live = layout.load %t, @cache_idx::@live : !llvm.ptr -> i64
    %used = layout.load %t, @cache_idx::@used : !llvm.ptr -> i64
    %slots = arith.addi %mask, %c1 : i64
    %u1 = arith.addi %used, %c1 : i64
    %u4 = arith.muli %u1, %c4 : i64
    %s3 = arith.muli %slots, %c3 : i64
    %need = arith.cmpi ugt, %u4, %s3 : i64
    %x:2 = scf.if %need -> (!llvm.ptr, i64) {
      %l1 = arith.addi %live, %c1 : i64
      %want = func.call @idx_slots(%l1) : (i64) -> i64
      %nt = func.call @idx_new(%want) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %nt, %null : !llvm.ptr
      %y:2 = scf.if %none -> (!llvm.ptr, i64) {
        scf.yield %t, %enomem : !llvm.ptr, i64
      } else {
        scf.for %i = %c0 to %slots step %c1 : i64 {
          %sp = func.call @idx_slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = llvm.load %sp : !llvm.ptr -> i64
          %isbuf = arith.cmpi ugt, %v, %del : i64
          scf.if %isbuf {
            %b = llvm.inttoptr %v : i64 to !llvm.ptr
            %w = func.call @idx_place(%nt, %b) : (!llvm.ptr, !llvm.ptr) -> i64
          }
        }
        layout.store %live, %nt, @cache_idx::@live : i64, !llvm.ptr
        layout.store %live, %nt, @cache_idx::@used : i64, !llvm.ptr
        layout.store %nt, %sh, @cache_shard::@idx atomic release : !llvm.ptr, !llvm.ptr
        %old = layout.load %sh, @cache_shard::@idx_old : !llvm.ptr -> !llvm.ptr
        layout.store %old, %t, @cache_idx::@next : !llvm.ptr, !llvm.ptr
        layout.store %t, %sh, @cache_shard::@idx_old : !llvm.ptr, !llvm.ptr
        scf.yield %nt, %c0 : !llvm.ptr, i64
      }
      scf.yield %y#0, %y#1 : !llvm.ptr, i64
    } else {
      scf.yield %t, %c0 : !llvm.ptr, i64
    }
    %ok = arith.cmpi eq, %x#1, %c0 : i64
    scf.if %ok {
      %took = func.call @idx_place(%x#0, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
      %lv = layout.load %x#0, @cache_idx::@live : !llvm.ptr -> i64
      %lv1 = arith.addi %lv, %c1 : i64
      layout.store %lv1, %x#0, @cache_idx::@live : i64, !llvm.ptr
      %us = layout.load %x#0, @cache_idx::@used : !llvm.ptr -> i64
      %us1 = arith.addi %us, %took : i64
      layout.store %us1, %x#0, @cache_idx::@used : i64, !llvm.ptr
    }
    return %x#1 : i64
  }
  // Replaces buf's slot by a tombstone (shard lock held; buf indexed).
  func.func private @idx_del(%sh: !llvm.ptr, %buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %del = layout.constant @CACHE_IDX_DEL
    %t = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
    %mask = layout.load %t, @cache_idx::@mask : !llvm.ptr -> i64
    %key = layout.load %buf, @cache_buf::@key : !llvm.ptr -> i64
    %a = llvm.ptrtoint %buf : !llvm.ptr to i64
    %h0 = llvm.call @mix64(%key) : (i64) -> i64
    %h = arith.andi %h0, %mask : i64
    %r:3 = scf.while (%i = %h, %n = %c0) : (i64, i64) -> (i64, i64, i1) {
      %sp = func.call @idx_slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %sp : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %v, %a : i64
      %empty = arith.cmpi eq, %v, %c0 : i64
      %over = arith.cmpi ugt, %n, %mask : i64
      %s0 = arith.ori %mine, %empty : i1
      %stop = arith.ori %s0, %over : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %i, %n, %mine : i64, i64, i1
    } do {
    ^bb0(%i: i64, %n: i64, %m: i1):
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.andi %i1, %mask : i64
      %n1 = arith.addi %n, %c1 : i64
      scf.yield %i2, %n1 : i64, i64
    }
    scf.if %r#2 {
      %sp = func.call @idx_slot(%t, %r#0) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %del, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %lv = layout.load %t, @cache_idx::@live : !llvm.ptr -> i64
      %lv1 = arith.subi %lv, %c1 : i64
      layout.store %lv1, %t, @cache_idx::@live : i64, !llvm.ptr
    }
    return
  }

  // ---- access rings ----------------------------------------------------------------

  func.func private @stripe_at(%sh: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %ss = layout.load %sh, @cache_shard::@stripes : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @cache_stripe
    %o = arith.muli %j, %sz : i64
    %p = llvm.getelementptr %ss[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Appends key to the stripe's ring; false when it is full.
  func.func private @ring_push(%st: !llvm.ptr, %key: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ring = layout.constant @CACHE_RING
    %rm = arith.subi %ring, %c1 : i64
    %tp = layout.addr %st, @cache_stripe::@tail : !llvm.ptr
    %hp = layout.addr %st, @cache_stripe::@head : !llvm.ptr
    %t0 = llvm.load %tp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %r:3 = scf.while (%t = %t0) : (i64) -> (i64, i1, i1) {
      %h = llvm.load %hp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %d = arith.subi %t, %h : i64
      %full = arith.cmpi uge, %d, %ring : i64
      %x:2 = scf.if %full -> (i64, i1) {
        scf.yield %t, %false : i64, i1
      } else {
        %t1 = arith.addi %t, %c1 : i64
        %pair = llvm.cmpxchg %tp, %t, %t1 monotonic monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %old = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.yield %old, %ok : i64, i1
      }
      %done = arith.ori %full, %x#1 : i1
      %go = arith.xori %done, %true : i1
      scf.condition(%go) %x#0, %x#1, %full : i64, i1, i1
    } do {
    ^bb0(%t: i64, %ok: i1, %full: i1):
      scf.yield %t : i64
    }
    scf.if %r#1 {
      %i = arith.andi %r#0, %rm : i64
      %si = arith.muli %i, %c2 : i64
      %ki = arith.addi %si, %c1 : i64
      %kp = layout.addr %st, @cache_stripe::@cell[%ki] : !llvm.ptr
      llvm.store %key, %kp : i64, !llvm.ptr
      %sp = layout.addr %st, @cache_stripe::@cell[%si] : !llvm.ptr
      %seq = arith.addi %r#0, %c1 : i64
      llvm.store %seq, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return %r#1 : i1
  }
  // One recorded access of key (shard lock held): the sketch and the
  // estimate sum; under S3-FIFO the policy's hit (its frequency counter)
  // when the key is still resident in the policy.
  func.func private @note_access(%sh: !llvm.ptr, %key: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %sk = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
    llvm.call @tlfu_record(%sk, %key) : (!llvm.ptr, i64) -> ()
    %est = llvm.call @tlfu_estimate(%sk, %key) : (!llvm.ptr, i64) -> i64
    %esp = layout.addr %sh, @cache_shard::@est_sum : !llvm.ptr
    func.call @bump(%esp, %est) : (!llvm.ptr, i64) -> ()
    %k3 = layout.constant @CACHE_S3FIFO
    %policy = layout.load %sh, @cache_shard::@policy : !llvm.ptr -> i64
    %s3 = arith.cmpi eq, %policy, %k3 : i64
    scf.if %s3 {
      %t = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
      %buf = func.call @idx_find(%t, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      %res = llvm.icmp "ne" %buf, %null : !llvm.ptr
      scf.if %res {
        %seg = layout.load %buf, @cache_buf::@seg : !llvm.ptr -> i64
        func.call @pol_access(%sh, %key, %seg) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }
  // Drains every stripe's ring of the shard (shard lock held).
  func.func private @shard_drain(%sh: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ring = layout.constant @CACHE_RING
    %rm = arith.subi %ring, %c1 : i64
    %g = llvm.mlir.addressof @cache_nstr : !llvm.ptr
    %ns = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %j = %c0 to %ns step %c1 : i64 {
      %st = func.call @stripe_at(%sh, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %hp = layout.addr %st, @cache_stripe::@head : !llvm.ptr
      %h0 = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %he = scf.while (%h = %h0) : (i64) -> i64 {
        %i = arith.andi %h, %rm : i64
        %si = arith.muli %i, %c2 : i64
        %sp = layout.addr %st, @cache_stripe::@cell[%si] : !llvm.ptr
        %s = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %want = arith.addi %h, %c1 : i64
        %ready = arith.cmpi eq, %s, %want : i64
        scf.condition(%ready) %h : i64
      } do {
      ^bb0(%h: i64):
        %i = arith.andi %h, %rm : i64
        %si = arith.muli %i, %c2 : i64
        %ki = arith.addi %si, %c1 : i64
        %kp = layout.addr %st, @cache_stripe::@cell[%ki] : !llvm.ptr
        %key = llvm.load %kp : !llvm.ptr -> i64
        func.call @note_access(%sh, %key) : (!llvm.ptr, i64) -> ()
        %h1 = arith.addi %h, %c1 : i64
        scf.yield %h1 : i64
      }
      llvm.store %he, %hp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }
  // A lock-free hit of buf (key) inside the read-side section: the SIEVE
  // visited word, `hit` added to this CPU's stripe's hit count, the access
  // appended to its ring (a full ring is drained by whoever gets the shard
  // lock at once; when it is busy the record is dropped).
  func.func private @hit_note(%sh: !llvm.ptr, %buf: !llvm.ptr, %key: i64, %hit: i64) {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %vp = layout.load %buf, @cache_buf::@vis atomic monotonic : !llvm.ptr -> !llvm.ptr
    %hv = llvm.icmp "ne" %vp, %null : !llvm.ptr
    scf.if %hv {
      llvm.store %c1, %vp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %g = llvm.mlir.addressof @cache_nstr : !llvm.ptr
    %ns = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %nm = arith.subi %ns, %c1 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %j = arith.andi %cpu, %nm : i64
    %st = func.call @stripe_at(%sh, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %hp = layout.addr %st, @cache_stripe::@hits : !llvm.ptr
    %o = llvm.atomicrmw add %hp, %hit monotonic : !llvm.ptr, i64
    %pushed = func.call @ring_push(%st, %key) : (!llvm.ptr, i64) -> i1
    %full = arith.xori %pushed, %true : i1
    scf.if %full {
      %l = layout.addr %sh, @cache_shard::@lock : !llvm.ptr
      %fl = native.irq_save
      %got = llvm.call @spin_trylock(%l) : (!llvm.ptr) -> i1
      scf.if %got {
        func.call @shard_drain(%sh) : (!llvm.ptr) -> ()
        func.call @note_access(%sh, %key) : (!llvm.ptr, i64) -> ()
        llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
      }
      native.irq_restore %fl
    }
    return
  }

  // ---- ghost ring (shard lock held) -------------------------------------------

  // Remembers an evicted key, forgetting the oldest when the ring is full.
  func.func private @ghost_push(%sh: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %slot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %cm1, %slot : i64, !llvm.ptr
    %ring = layout.load %sh, @cache_shard::@ghost : !llvm.ptr -> !llvm.ptr
    %ghm = layout.load %sh, @cache_shard::@ghm : !llvm.ptr -> !llvm.ptr
    %seq = layout.load %sh, @cache_shard::@gseq : !llvm.ptr -> i64
    %gcap = layout.load %sh, @cache_shard::@gcap : !llvm.ptr -> i64
    %pos = arith.remui %seq, %gcap : i64
    %p = llvm.getelementptr %ring[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %full = arith.cmpi uge, %seq, %gcap : i64
    scf.if %full {
      %old = llvm.load %p : !llvm.ptr -> i64
      %f = llvm.call @hm_get(%ghm, %old, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %s = llvm.load %slot : !llvm.ptr -> i64
      %was = arith.subi %seq, %gcap : i64
      %fo = arith.cmpi ne, %f, %c0 : i64
      %same = arith.cmpi eq, %s, %was : i64
      %drop = arith.andi %fo, %same : i1
      scf.if %drop {
        %d = llvm.call @hm_del(%ghm, %old) : (!llvm.ptr, i64) -> i64
      }
    }
    llvm.store %key, %p : i64, !llvm.ptr
    // Cannot grow: the map holds at most gcap keys, its initial room.
    %x = llvm.call @hm_put(%ghm, %key, %seq) : (!llvm.ptr, i64, i64) -> i64
    %seq1 = arith.addi %seq, %c1 : i64
    layout.store %seq1, %sh, @cache_shard::@gseq : i64, !llvm.ptr
    return
  }
  // True (and forgotten) when key is among the last gcap evicted keys.
  func.func private @ghost_take(%sh: !llvm.ptr, %key: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %ghm = layout.load %sh, @cache_shard::@ghm : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @hm_del(%ghm, %key) : (!llvm.ptr, i64) -> i64
    %r = arith.cmpi ne, %d, %c0 : i64
    return %r : i1
  }
  func.func private @bump(%f: !llvm.ptr, %d: i64) {
    %v = llvm.load %f : !llvm.ptr -> i64
    %v1 = arith.addi %v, %d : i64
    llvm.store %v1, %f : i64, !llvm.ptr
    return
  }

  // ---- shard state (shard lock held) ---------------------------------------

  func.func private @cache_link(%sh: !llvm.ptr, %buf: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %hp = layout.addr %sh, @cache_shard::@head : !llvm.ptr
    %head = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    layout.store %head, %buf, @cache_buf::@next : !llvm.ptr, !llvm.ptr
    layout.store %null, %buf, @cache_buf::@prev : !llvm.ptr, !llvm.ptr
    %some = llvm.icmp "ne" %head, %null : !llvm.ptr
    scf.if %some {
      layout.store %buf, %head, @cache_buf::@prev : !llvm.ptr, !llvm.ptr
    }
    llvm.store %buf, %hp : !llvm.ptr, !llvm.ptr
    return
  }

  func.func private @cache_unlink(%sh: !llvm.ptr, %buf: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %next = layout.load %buf, @cache_buf::@next : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %buf, @cache_buf::@prev : !llvm.ptr -> !llvm.ptr
    %first = llvm.icmp "eq" %prev, %null : !llvm.ptr
    scf.if %first {
      layout.store %next, %sh, @cache_shard::@head : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %next, %prev, @cache_buf::@next : !llvm.ptr, !llvm.ptr
    }
    %more = llvm.icmp "ne" %next, %null : !llvm.ptr
    scf.if %more {
      layout.store %prev, %next, @cache_buf::@prev : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Removes buf from the index, the list and the counters; the cache's
  // reference stays with the caller (retire_buf, or a control chain).
  func.func private @cache_detach(%sh: !llvm.ptr, %buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %len = layout.load %buf, @cache_buf::@len : !llvm.ptr -> i64
    func.call @idx_del(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    %seg = layout.load %buf, @cache_buf::@seg : !llvm.ptr -> i64
    %kp = layout.constant @CACHE_SEG_PINNED
    %wasp = arith.cmpi eq, %seg, %kp : i64
    %pv = arith.select %wasp, %cm1, %c0 : i64
    %pp = layout.addr %sh, @cache_shard::@pinned : !llvm.ptr
    func.call @bump(%pp, %pv) : (!llvm.ptr, i64) -> ()
    func.call @fpx_forget(%buf) : (!llvm.ptr) -> ()
    func.call @cache_unlink(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    %av1 = layout.load %sh, @cache_shard::@entries : !llvm.ptr -> i64
    %an1 = arith.addi %av1, %cm1 : i64
    layout.store %an1, %sh, @cache_shard::@entries : i64, !llvm.ptr
    %neg = arith.subi %c0, %len : i64
    %av2 = layout.load %sh, @cache_shard::@bytes : !llvm.ptr -> i64
    %an2 = arith.addi %av2, %neg : i64
    layout.store %an2, %sh, @cache_shard::@bytes : i64, !llvm.ptr
    return
  }
  // A detached buffer's residency reference goes after a grace period
  // (shard_unlock_retire).
  func.func private @retire_buf(%sh: !llvm.ptr, %buf: !llvm.ptr) {
    %l = layout.load %sh, @cache_shard::@limbo : !llvm.ptr -> !llvm.ptr
    layout.store %l, %buf, @cache_buf::@next : !llvm.ptr, !llvm.ptr
    layout.store %buf, %sh, @cache_shard::@limbo : !llvm.ptr, !llvm.ptr
    return
  }

  // Detaches key's buffer and returns it; null when key has none.
  func.func private @cache_take(%sh: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
    %buf = func.call @idx_find(%t, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %hit = llvm.icmp "ne" %buf, %null : !llvm.ptr
    scf.if %hit {
      func.call @cache_detach(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %buf : !llvm.ptr
  }

  // Detaches every buffer whose key & mask = prefix (mask 0 = all); returns
  // them chained through their next field, and their number.
  func.func private @cache_detach_matching(%sh: !llvm.ptr, %mask: i64, %prefix: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %sh, @cache_shard::@head : !llvm.ptr -> !llvm.ptr
    %fin:3 = scf.while (%cur = %head, %chain = %null, %n = %c0) : (!llvm.ptr, !llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr, i64) {
      %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
      scf.condition(%more) %cur, %chain, %n : !llvm.ptr, !llvm.ptr, i64
    } do {
    ^bb0(%b: !llvm.ptr, %ch: !llvm.ptr, %k: i64):
      %next = layout.load %b, @cache_buf::@next : !llvm.ptr -> !llvm.ptr
      %key = layout.load %b, @cache_buf::@key : !llvm.ptr -> i64
      %km = arith.andi %key, %mask : i64
      %match = arith.cmpi eq, %km, %prefix : i64
      %out:2 = scf.if %match -> (!llvm.ptr, i64) {
        func.call @cache_detach(%sh, %b) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %ch, %b, @cache_buf::@next : !llvm.ptr, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %b, %k1 : !llvm.ptr, i64
      } else {
        scf.yield %ch, %k : !llvm.ptr, i64
      }
      scf.yield %next, %out#0, %out#1 : !llvm.ptr, !llvm.ptr, i64
    }
    return %fin#1, %fin#2 : !llvm.ptr, i64
  }

  // Releases a detached chain; returns the bytes it occupied (header + len
  // each).
  func.func private @cache_free_chain(%chain: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %hdr = layout.size @cache_buf
    %null = llvm.mlir.zero : !llvm.ptr
    %fin:2 = scf.while (%cur = %chain, %acc = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
      scf.condition(%more) %cur, %acc : !llvm.ptr, i64
    } do {
    ^bb0(%b: !llvm.ptr, %a: i64):
      %next = layout.load %b, @cache_buf::@next : !llvm.ptr -> !llvm.ptr
      %len = layout.load %b, @cache_buf::@len : !llvm.ptr -> i64
      %sz = arith.addi %len, %hdr : i64
      %a1 = arith.addi %a, %sz : i64
      func.call @buf_release(%b) : (!llvm.ptr) -> ()
      scf.yield %next, %a1 : !llvm.ptr, i64
    }
    return %fin#1 : i64
  }

  // ---- replacement policy ----------------------------------------------------
  // New instances of `policy` with capacity cap whose evictions detach the
  // shard's buffers: (the sole or W-TinyLFU main instance, the W-TinyLFU
  // window or null); (null, null) on -ENOMEM.
  func.func private @pol_new(%policy: i64, %cap: i64, %sh: !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = work.fn_addr @cache_evicted
    %ks = layout.constant @CACHE_SIEVE
    %kt = layout.constant @CACHE_TINYLFU
    %sieve = arith.cmpi eq, %policy, %ks : i64
    %tiny = arith.cmpi eq, %policy, %kt : i64
    %r:2 = scf.if %tiny -> (!llvm.ptr, !llvm.ptr) {
      %div = layout.constant @CACHE_WINDOW_DIV
      %w0 = arith.divui %cap, %div : i64
      %wcap = arith.maxui %w0, %c1 : i64
      %m0 = arith.subi %cap, %wcap : i64
      %big = arith.cmpi ugt, %cap, %wcap : i64
      %mcap = arith.select %big, %m0, %c1 : i64
      %m = llvm.call @sieve_create(%mcap) : (i64) -> !llvm.ptr
      %w = llvm.call @sieve_create(%wcap) : (i64) -> !llvm.ptr
      %okm = llvm.icmp "ne" %m, %null : !llvm.ptr
      %okw = llvm.icmp "ne" %w, %null : !llvm.ptr
      %ok = arith.andi %okm, %okw : i1
      %x:2 = scf.if %ok -> (!llvm.ptr, !llvm.ptr) {
        %wp = work.fn_addr @cache_win_evicted
        llvm.call @sieve_set_evict(%m, %ep, %sh) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        llvm.call @sieve_set_evict(%w, %wp, %sh) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        scf.yield %m, %w : !llvm.ptr, !llvm.ptr
      } else {
        scf.if %okm {
          llvm.call @sieve_destroy(%m) : (!llvm.ptr) -> ()
        }
        scf.if %okw {
          llvm.call @sieve_destroy(%w) : (!llvm.ptr) -> ()
        }
        scf.yield %null, %null : !llvm.ptr, !llvm.ptr
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, !llvm.ptr
    } else {
      %p = scf.if %sieve -> (!llvm.ptr) {
        %x = llvm.call @sieve_create(%cap) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %x, %null : !llvm.ptr
        scf.if %ok {
          llvm.call @sieve_set_evict(%x, %ep, %sh) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %x : !llvm.ptr
      } else {
        %x = llvm.call @s3_create(%cap) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %x, %null : !llvm.ptr
        scf.if %ok {
          llvm.call @s3_set_evict(%x, %ep, %sh) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %x : !llvm.ptr
      }
      scf.yield %p, %null : !llvm.ptr, !llvm.ptr
    }
    return %r#0, %r#1 : !llvm.ptr, !llvm.ptr
  }
  func.func private @pol_free(%policy: i64, %p: !llvm.ptr, %w: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %k3 = layout.constant @CACHE_S3FIFO
    %has = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %has {
      %s3 = arith.cmpi eq, %policy, %k3 : i64
      scf.if %s3 {
        llvm.call @s3_destroy(%p) : (!llvm.ptr) -> ()
      } else {
        llvm.call @sieve_destroy(%p) : (!llvm.ptr) -> ()
      }
    }
    %hasw = llvm.icmp "ne" %w, %null : !llvm.ptr
    scf.if %hasw {
      llvm.call @sieve_destroy(%w) : (!llvm.ptr) -> ()
    }
    return
  }
  // Records an access of key, whose buffer sits in W-TinyLFU segment seg
  // (0 window, 1 main), in the shard's policy (shard lock held).  A pinned
  // buffer its policy let go (@CACHE_SEG_PINNED) has no slot to touch.
  func.func private @pol_access(%sh: !llvm.ptr, %key: i64, %seg: i64) {
    %c0 = arith.constant 0 : i64
    %ks = layout.constant @CACHE_SIEVE
    %kt = layout.constant @CACHE_TINYLFU
    %kp = layout.constant @CACHE_SEG_PINNED
    %p = layout.load %sh, @cache_shard::@pol : !llvm.ptr -> !llvm.ptr
    %policy = layout.load %sh, @cache_shard::@policy : !llvm.ptr -> i64
    %sieve = arith.cmpi eq, %policy, %ks : i64
    %tiny = arith.cmpi eq, %policy, %kt : i64
    %held = arith.cmpi ne, %seg, %kp : i64
    scf.if %held {
      scf.if %tiny {
        %main = arith.cmpi ne, %seg, %c0 : i64
        scf.if %main {
          %x = llvm.call @sieve_access(%p, %key) : (!llvm.ptr, i64) -> i64
        } else {
          %w = layout.load %sh, @cache_shard::@win : !llvm.ptr -> !llvm.ptr
          %x = llvm.call @sieve_access(%w, %key) : (!llvm.ptr, i64) -> i64
        }
      } else {
        scf.if %sieve {
          %x = llvm.call @sieve_access(%p, %key) : (!llvm.ptr, i64) -> i64
        } else {
          %x = llvm.call @s3_access(%p, %key) : (!llvm.ptr, i64) -> i64
        }
      }
    }
    return
  }
  // Points buf's @vis at its key's visited word in the SIEVE that holds it
  // (shard lock held): the window or main SIEVE of W-TinyLFU, the SIEVE;
  // null under S3-FIFO and for a pinned buffer outside the policy.
  func.func private @set_vis(%sh: !llvm.ptr, %buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @CACHE_SIEVE
    %kt = layout.constant @CACHE_TINYLFU
    %kp = layout.constant @CACHE_SEG_PINNED
    %key = layout.load %buf, @cache_buf::@key : !llvm.ptr -> i64
    %seg = layout.load %buf, @cache_buf::@seg : !llvm.ptr -> i64
    %policy = layout.load %sh, @cache_shard::@policy : !llvm.ptr -> i64
    %p = layout.load %sh, @cache_shard::@pol : !llvm.ptr -> !llvm.ptr
    %w = layout.load %sh, @cache_shard::@win : !llvm.ptr -> !llvm.ptr
    %sieve = arith.cmpi eq, %policy, %ks : i64
    %tiny = arith.cmpi eq, %policy, %kt : i64
    %held = arith.cmpi ne, %seg, %kp : i64
    %any = arith.ori %sieve, %tiny : i1
    %go = arith.andi %any, %held : i1
    %vp = scf.if %go -> (!llvm.ptr) {
      %win = arith.cmpi eq, %seg, %c0 : i64
      %inw = arith.andi %tiny, %win : i1
      %inst = llvm.select %inw, %w, %p : i1, !llvm.ptr
      %f = llvm.call @sieve_flag(%inst, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %f : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    layout.store %vp, %buf, @cache_buf::@vis atomic monotonic : !llvm.ptr, !llvm.ptr
    return
  }

  // Policy eviction callback (shard lock held by the pol_access caller).
  // A buffer pinned into the future stays resident outside the policy
  // (app hints, spec §15.6) while the shard holds fewer than capacity / 2
  // such buffers; cache_tick evicts it when the pin expires.
  func.func private @cache_evicted(%sh: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
    %buf = func.call @idx_find(%t, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %buf, %null : !llvm.ptr
    scf.if %has {
      %pin = layout.load %buf, @cache_buf::@pin : !llvm.ptr -> i64
      %pinned = layout.load %sh, @cache_shard::@pinned : !llvm.ptr -> i64
      %cap = layout.load %sh, @cache_shard::@cap : !llvm.ptr -> i64
      %half = arith.shrui %cap, %c1 : i64
      %room = arith.cmpi ult, %pinned, %half : i64
      %pinset = arith.cmpi ne, %pin, %c0 : i64
      %cand = arith.andi %pinset, %room : i1
      %keep = scf.if %cand -> (i1) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %live = arith.cmpi ugt, %pin, %now : i64
        scf.yield %live : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %keep {
        %kp = layout.constant @CACHE_SEG_PINNED
        layout.store %kp, %buf, @cache_buf::@seg : i64, !llvm.ptr
        layout.store %null, %buf, @cache_buf::@vis atomic monotonic : !llvm.ptr, !llvm.ptr
        %pp = layout.addr %sh, @cache_shard::@pinned : !llvm.ptr
        func.call @bump(%pp, %c1) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @cache_detach(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
        %ep = layout.addr %sh, @cache_shard::@evicts : !llvm.ptr
        func.call @bump(%ep, %c1) : (!llvm.ptr, i64) -> ()
        func.call @ghost_push(%sh, %key) : (!llvm.ptr, i64) -> ()
        func.call @retire_buf(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // W-TinyLFU window eviction callback (shard lock held): the candidate
  // enters the main SIEVE when it has room, when the main segment's victim
  // is a key whose buffer was dropped (cache_drop, cache_drop_prefix: the
  // policy still tracks it, but it holds no data, so its sketch count must
  // not keep a resident chunk out), or when the sketch rates the candidate
  // above the victim (whose eviction by the insertion then detaches it);
  // otherwise the candidate's buffer goes.  A candidate whose buffer was
  // dropped is simply forgotten.
  func.func private @cache_win_evicted(%sh: !llvm.ptr, %cand: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %vslot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
    %buf = func.call @idx_find(%t, %cand) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %buf, %null : !llvm.ptr
    scf.if %has {
      %main = layout.load %sh, @cache_shard::@pol : !llvm.ptr -> !llvm.ptr
      %full = llvm.call @sieve_victim(%main, %vslot) : (!llvm.ptr, !llvm.ptr) -> i64
      %isfull = arith.cmpi ne, %full, %c0 : i64
      %admit = scf.if %isfull -> (i1) {
        %v = llvm.load %vslot : !llvm.ptr -> i64
        %sk = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
        %same = arith.cmpi eq, %v, %cand : i64
        %vbuf = func.call @idx_find(%t, %v) : (!llvm.ptr, i64) -> !llvm.ptr
        %stale = llvm.icmp "eq" %vbuf, %null : !llvm.ptr
        %better = llvm.call @tlfu_admit(%sk, %cand, %v) : (!llvm.ptr, i64, i64) -> i1
        %y0 = arith.ori %same, %stale : i1
        %y = arith.ori %y0, %better : i1
        scf.yield %y : i1
      } else {
        scf.yield %true : i1
      }
      scf.if %admit {
        layout.store %c1, %buf, @cache_buf::@seg : i64, !llvm.ptr
        %x = llvm.call @sieve_access(%main, %cand) : (!llvm.ptr, i64) -> i64
        func.call @set_vis(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %rj = layout.load %sh, @cache_shard::@rejects : !llvm.ptr -> i64
        %rj1 = arith.addi %rj, %c1 : i64
        layout.store %rj1, %sh, @cache_shard::@rejects : i64, !llvm.ptr
        func.call @cache_evicted(%sh, %cand) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // ---- capacity and policy (control mutex held, shard tasks) --------------

  // Empties the shard and, when a new policy, index, sketch and ghost ring
  // of `cap` can be allocated, installs them with capacity cap.  The
  // detached buffers and the replaced parts go to slot (freed after the
  // grace period); slot @done 1 rebuilt, -1 capacity unchanged.
  func.func private @cache_rebuild(%sh: !llvm.ptr, %cap: i64, %slot: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gp = llvm.mlir.addressof @cache_policy : !llvm.ptr
    %npol = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %np:2 = func.call @pol_new(%npol, %cap, %sh) : (i64, i64, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
    %islots = func.call @idx_slots(%cap) : (i64) -> i64
    %nidx = func.call @idx_new(%islots) : (i64) -> !llvm.ptr
    %nsk = llvm.call @tlfu_create(%cap) : (i64) -> !llvm.ptr
    %gbytes = arith.muli %cap, %c8 : i64
    %nring = llvm.call @alloc(%gbytes) : (i64) -> !llvm.ptr
    %nghm = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    %a = llvm.icmp "ne" %np#0, %null : !llvm.ptr
    %b = llvm.icmp "ne" %nidx, %null : !llvm.ptr
    %k = llvm.icmp "ne" %nsk, %null : !llvm.ptr
    %g1 = llvm.icmp "ne" %nring, %null : !llvm.ptr
    %g2 = llvm.icmp "ne" %nghm, %null : !llvm.ptr
    %ab = arith.andi %a, %b : i1
    %abk = arith.andi %ab, %k : i1
    %gg = arith.andi %g1, %g2 : i1
    %ok = arith.andi %abk, %gg : i1
    %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
    func.call @shard_drain(%sh) : (!llvm.ptr) -> ()
    %det:2 = func.call @cache_detach_matching(%sh, %c0, %c0) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
    layout.store %det#0, %slot, @cache_cslot::@chain : !llvm.ptr, !llvm.ptr
    layout.store %det#1, %slot, @cache_cslot::@n : i64, !llvm.ptr
    scf.if %ok {
      %opol = layout.load %sh, @cache_shard::@policy : !llvm.ptr -> i64
      %o1 = layout.load %sh, @cache_shard::@pol : !llvm.ptr -> !llvm.ptr
      %o2 = layout.load %sh, @cache_shard::@win : !llvm.ptr -> !llvm.ptr
      %o3 = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
      %o4 = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
      %o5 = layout.load %sh, @cache_shard::@ghost : !llvm.ptr -> !llvm.ptr
      %o6 = layout.load %sh, @cache_shard::@ghm : !llvm.ptr -> !llvm.ptr
      %old = layout.load %sh, @cache_shard::@idx_old : !llvm.ptr -> !llvm.ptr
      layout.store %old, %o3, @cache_idx::@next : !llvm.ptr, !llvm.ptr
      layout.store %null, %sh, @cache_shard::@idx_old : !llvm.ptr, !llvm.ptr
      layout.store %opol, %slot, @cache_cslot::@policy : i64, !llvm.ptr
      layout.store %o1, %slot, @cache_cslot::@pol : !llvm.ptr, !llvm.ptr
      layout.store %o2, %slot, @cache_cslot::@win : !llvm.ptr, !llvm.ptr
      layout.store %o3, %slot, @cache_cslot::@idx : !llvm.ptr, !llvm.ptr
      layout.store %o4, %slot, @cache_cslot::@sketch : !llvm.ptr, !llvm.ptr
      layout.store %o5, %slot, @cache_cslot::@ghost : !llvm.ptr, !llvm.ptr
      layout.store %o6, %slot, @cache_cslot::@ghm : !llvm.ptr, !llvm.ptr
      layout.store %nring, %sh, @cache_shard::@ghost : !llvm.ptr, !llvm.ptr
      layout.store %nghm, %sh, @cache_shard::@ghm : !llvm.ptr, !llvm.ptr
      layout.store %c0, %sh, @cache_shard::@gseq : i64, !llvm.ptr
      layout.store %cap, %sh, @cache_shard::@gcap : i64, !llvm.ptr
      layout.store %np#0, %sh, @cache_shard::@pol : !llvm.ptr, !llvm.ptr
      layout.store %np#1, %sh, @cache_shard::@win : !llvm.ptr, !llvm.ptr
      layout.store %nidx, %sh, @cache_shard::@idx atomic release : !llvm.ptr, !llvm.ptr
      layout.store %nsk, %sh, @cache_shard::@sketch : !llvm.ptr, !llvm.ptr
      layout.store %cap, %sh, @cache_shard::@cap : i64, !llvm.ptr
      layout.store %npol, %sh, @cache_shard::@policy : i64, !llvm.ptr
      layout.store %c1, %slot, @cache_cslot::@done : i64, !llvm.ptr
    } else {
      %old = layout.load %sh, @cache_shard::@idx_old : !llvm.ptr -> !llvm.ptr
      layout.store %old, %slot, @cache_cslot::@idx : !llvm.ptr, !llvm.ptr
      layout.store %null, %sh, @cache_shard::@idx_old : !llvm.ptr, !llvm.ptr
      layout.store %cm1, %slot, @cache_cslot::@done : i64, !llvm.ptr
    }
    func.call @shard_unlock(%sh, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %ok {
    } else {
      // Never published: freed at once.
      func.call @cache_free_nonnull(%nring) : (!llvm.ptr) -> ()
      scf.if %g2 {
        llvm.call @hm_destroy(%nghm) : (!llvm.ptr) -> ()
      }
      func.call @pol_free(%npol, %np#0, %np#1) : (i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @cache_free_nonnull(%nidx) : (!llvm.ptr) -> ()
      scf.if %k {
        llvm.call @tlfu_destroy(%nsk) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Moves the shard to capacity cap keeping its chunks: fresh policy
  // instances and ghost ring are filled from the shard's buffer list (the
  // index keeps them; lock-free hits go on meanwhile), the policy evicting
  // what no longer fits; the sketch keeps its history.  Slot @done 1
  // resized, -1 unchanged (-ENOMEM).
  func.func private @cache_resize(%sh: !llvm.ptr, %cap: i64, %slot: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kp = layout.constant @CACHE_SEG_PINNED
    %pol = layout.load %sh, @cache_shard::@policy : !llvm.ptr -> i64
    %np:2 = func.call @pol_new(%pol, %cap, %sh) : (i64, i64, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
    %gbytes = arith.muli %cap, %c8 : i64
    %nring = llvm.call @alloc(%gbytes) : (i64) -> !llvm.ptr
    %nghm = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    %a = llvm.icmp "ne" %np#0, %null : !llvm.ptr
    %g1 = llvm.icmp "ne" %nring, %null : !llvm.ptr
    %g2 = llvm.icmp "ne" %nghm, %null : !llvm.ptr
    %gg = arith.andi %g1, %g2 : i1
    %ok = arith.andi %a, %gg : i1
    scf.if %ok {
      %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
      func.call @shard_drain(%sh) : (!llvm.ptr) -> ()
      %chain = layout.load %sh, @cache_shard::@head : !llvm.ptr -> !llvm.ptr
      layout.store %null, %sh, @cache_shard::@head : !llvm.ptr, !llvm.ptr
      layout.store %c0, %sh, @cache_shard::@entries : i64, !llvm.ptr
      layout.store %c0, %sh, @cache_shard::@bytes : i64, !llvm.ptr
      layout.store %c0, %sh, @cache_shard::@pinned : i64, !llvm.ptr
      %opol = layout.load %sh, @cache_shard::@pol : !llvm.ptr -> !llvm.ptr
      %owin = layout.load %sh, @cache_shard::@win : !llvm.ptr -> !llvm.ptr
      %oring = layout.load %sh, @cache_shard::@ghost : !llvm.ptr -> !llvm.ptr
      %oghm = layout.load %sh, @cache_shard::@ghm : !llvm.ptr -> !llvm.ptr
      layout.store %pol, %slot, @cache_cslot::@policy : i64, !llvm.ptr
      layout.store %opol, %slot, @cache_cslot::@pol : !llvm.ptr, !llvm.ptr
      layout.store %owin, %slot, @cache_cslot::@win : !llvm.ptr, !llvm.ptr
      layout.store %oring, %slot, @cache_cslot::@ghost : !llvm.ptr, !llvm.ptr
      layout.store %oghm, %slot, @cache_cslot::@ghm : !llvm.ptr, !llvm.ptr
      layout.store %np#0, %sh, @cache_shard::@pol : !llvm.ptr, !llvm.ptr
      layout.store %np#1, %sh, @cache_shard::@win : !llvm.ptr, !llvm.ptr
      layout.store %nring, %sh, @cache_shard::@ghost : !llvm.ptr, !llvm.ptr
      layout.store %nghm, %sh, @cache_shard::@ghm : !llvm.ptr, !llvm.ptr
      layout.store %c0, %sh, @cache_shard::@gseq : i64, !llvm.ptr
      layout.store %cap, %sh, @cache_shard::@gcap : i64, !llvm.ptr
      layout.store %cap, %sh, @cache_shard::@cap : i64, !llvm.ptr
      // Every buffer re-enters: a policy eviction can only name a key
      // already re-entered (the new policy holds no other).
      %fin = scf.while (%cur = %chain) : (!llvm.ptr) -> !llvm.ptr {
        %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
        scf.condition(%more) %cur : !llvm.ptr
      } do {
      ^bb0(%bf: !llvm.ptr):
        %next = layout.load %bf, @cache_buf::@next : !llvm.ptr -> !llvm.ptr
        %key = layout.load %bf, @cache_buf::@key : !llvm.ptr -> i64
        %len = layout.load %bf, @cache_buf::@len : !llvm.ptr -> i64
        %s0 = layout.load %bf, @cache_buf::@seg : !llvm.ptr -> i64
        %waspin = arith.cmpi eq, %s0, %kp : i64
        %seg = arith.select %waspin, %kp, %c0 : i64
        layout.store %seg, %bf, @cache_buf::@seg : i64, !llvm.ptr
        func.call @cache_link(%sh, %bf) : (!llvm.ptr, !llvm.ptr) -> ()
        %ep = layout.addr %sh, @cache_shard::@entries : !llvm.ptr
        func.call @bump(%ep, %c1) : (!llvm.ptr, i64) -> ()
        %bp = layout.addr %sh, @cache_shard::@bytes : !llvm.ptr
        func.call @bump(%bp, %len) : (!llvm.ptr, i64) -> ()
        %pv = arith.extui %waspin : i1 to i64
        %pp = layout.addr %sh, @cache_shard::@pinned : !llvm.ptr
        func.call @bump(%pp, %pv) : (!llvm.ptr, i64) -> ()
        func.call @pol_access(%sh, %key, %seg) : (!llvm.ptr, i64, i64) -> ()
        func.call @set_vis(%sh, %bf) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %next : !llvm.ptr
      }
      %lb = layout.load %sh, @cache_shard::@limbo : !llvm.ptr -> !llvm.ptr
      %lt = layout.load %sh, @cache_shard::@idx_old : !llvm.ptr -> !llvm.ptr
      layout.store %null, %sh, @cache_shard::@limbo : !llvm.ptr, !llvm.ptr
      layout.store %null, %sh, @cache_shard::@idx_old : !llvm.ptr, !llvm.ptr
      layout.store %lb, %slot, @cache_cslot::@chain : !llvm.ptr, !llvm.ptr
      layout.store %lt, %slot, @cache_cslot::@idx : !llvm.ptr, !llvm.ptr
      layout.store %c1, %slot, @cache_cslot::@done : i64, !llvm.ptr
      func.call @shard_unlock(%sh, %fl) : (!llvm.ptr, i64) -> ()
    } else {
      func.call @pol_free(%pol, %np#0, %np#1) : (i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @cache_free_nonnull(%nring) : (!llvm.ptr) -> ()
      scf.if %g2 {
        llvm.call @hm_destroy(%nghm) : (!llvm.ptr) -> ()
      }
      layout.store %cm1, %slot, @cache_cslot::@done : i64, !llvm.ptr
    }
    return
  }

  // Shard task i of control operation op: 0 drop keys & a = b, 1 shrink
  // (a: critical), 2 reset to capacity a, 3 rebuild under the current
  // policy, 4 resize to capacity a.
  func.func private @ctl_shard(%base: !llvm.ptr, %op: i64, %i: i64, %a: i64, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %slot = func.call @cslot_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %cap = layout.load %sh, @cache_shard::@cap : !llvm.ptr -> i64
    %oi = arith.index_cast %op : i64 to index
    scf.index_switch %oi
    case 0 {
      %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
      %det:2 = func.call @cache_detach_matching(%sh, %a, %b) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      layout.store %det#0, %slot, @cache_cslot::@chain : !llvm.ptr, !llvm.ptr
      layout.store %det#1, %slot, @cache_cslot::@n : i64, !llvm.ptr
      func.call @shard_unlock(%sh, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    case 1 {
      %crit = arith.cmpi ne, %a, %c0 : i64
      %half = arith.shrui %cap, %c1 : i64
      %hm = arith.maxui %half, %c2 : i64
      %ncap = arith.select %crit, %cap, %hm : i64
      func.call @cache_rebuild(%sh, %ncap, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      scf.yield
    }
    case 2 {
      %differs = arith.cmpi ne, %cap, %a : i64
      scf.if %differs {
        func.call @cache_rebuild(%sh, %a, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
      scf.yield
    }
    case 3 {
      func.call @cache_rebuild(%sh, %cap, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      scf.yield
    }
    default {
      %differs = arith.cmpi ne, %cap, %a : i64
      scf.if %differs {
        func.call @cache_resize(%sh, %a, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
      scf.yield
    }
    return
  }
  // Frees what shard task i left in its slot (after the grace period);
  // the bytes of the buffers released.
  func.func private @ctl_free(%base: !llvm.ptr, %i: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = func.call @cslot_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %policy = layout.load %slot, @cache_cslot::@policy : !llvm.ptr -> i64
    %p = layout.load %slot, @cache_cslot::@pol : !llvm.ptr -> !llvm.ptr
    %w = layout.load %slot, @cache_cslot::@win : !llvm.ptr -> !llvm.ptr
    func.call @pol_free(%policy, %p, %w) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    %t = layout.load %slot, @cache_cslot::@idx : !llvm.ptr -> !llvm.ptr
    func.call @free_tabs(%t) : (!llvm.ptr) -> ()
    %sk = layout.load %slot, @cache_cslot::@sketch : !llvm.ptr -> !llvm.ptr
    %hk = llvm.icmp "ne" %sk, %null : !llvm.ptr
    scf.if %hk {
      llvm.call @tlfu_destroy(%sk) : (!llvm.ptr) -> ()
    }
    %g = layout.load %slot, @cache_cslot::@ghost : !llvm.ptr -> !llvm.ptr
    func.call @cache_free_nonnull(%g) : (!llvm.ptr) -> ()
    %gh = layout.load %slot, @cache_cslot::@ghm : !llvm.ptr -> !llvm.ptr
    %hg = llvm.icmp "ne" %gh, %null : !llvm.ptr
    scf.if %hg {
      llvm.call @hm_destroy(%gh) : (!llvm.ptr) -> ()
    }
    %ch = layout.load %slot, @cache_cslot::@chain : !llvm.ptr -> !llvm.ptr
    %bytes = func.call @cache_free_chain(%ch) : (!llvm.ptr) -> i64
    return %bytes : i64
  }
  // Runs control operation op on every shard as parallel tasks (grain:
  // shards per task so that a task covers @CACHE_PAR_ENTRIES of the work,
  // entries plus capacity for a rebuild or resize, entries for a drop; a
  // smaller cache runs in the caller), waits one grace period for what
  // they detached or replaced when there is any, and frees it.  Control
  // mutex held.  (keys detached, bytes released, shards left unchanged
  // for lack of memory).
  func.func private @ctl_run(%base: !llvm.ptr, %op: i64, %a: i64, %b: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @cache_n() : () -> i64
    %s0 = func.call @cslot_at(%base, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %csz = layout.size @cache_cslot
    %all = arith.muli %n, %csz : i64
    %ms = llvm.call @memset(%s0, %z8, %all) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %drop = arith.cmpi eq, %op, %c0 : i64
    %work = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sh = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = layout.load %sh, @cache_shard::@entries atomic monotonic : !llvm.ptr -> i64
      %cp = layout.load %sh, @cache_shard::@cap atomic monotonic : !llvm.ptr -> i64
      %ec = arith.addi %e, %cp : i64
      %w = arith.select %drop, %e, %ec : i64
      %acc1 = arith.addi %acc, %w : i64
      scf.yield %acc1 : i64
    }
    %cut = layout.constant @CACHE_PAR_ENTRIES
    %w1 = arith.maxui %work, %c1 : i64
    %num = arith.muli %n, %cut : i64
    %wm1 = arith.subi %w1, %c1 : i64
    %num1 = arith.addi %num, %wm1 : i64
    %g0 = arith.divui %num1, %w1 : i64
    %g1 = arith.maxui %g0, %c1 : i64
    %grain = arith.minui %g1, %n : i64
    work.parallel_for %c0 to %n grain %grain {
    ^bb0(%i: i64):
      func.call @ctl_shard(%base, %op, %i, %a, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      work.parallel_yield
    }
    // (keys detached, unchanged shards, anything to free)
    %sum:3 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %bad = %c0, %any = %c0) -> (i64, i64, i64) : i64 {
      %slot = func.call @cslot_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kn = layout.load %slot, @cache_cslot::@n : !llvm.ptr -> i64
      %dn = layout.load %slot, @cache_cslot::@done : !llvm.ptr -> i64
      %ch = layout.load %slot, @cache_cslot::@chain : !llvm.ptr -> !llvm.ptr
      %pl = layout.load %slot, @cache_cslot::@pol : !llvm.ptr -> !llvm.ptr
      %ix = layout.load %slot, @cache_cslot::@idx : !llvm.ptr -> !llvm.ptr
      %chi = llvm.ptrtoint %ch : !llvm.ptr to i64
      %pli = llvm.ptrtoint %pl : !llvm.ptr to i64
      %ixi = llvm.ptrtoint %ix : !llvm.ptr to i64
      %o1 = arith.ori %chi, %pli : i64
      %o2 = arith.ori %o1, %ixi : i64
      %any1 = arith.ori %any, %o2 : i64
      %k1 = arith.addi %k, %kn : i64
      %failed = arith.cmpi eq, %dn, %cm1 : i64
      %fv = arith.extui %failed : i1 to i64
      %bad1 = arith.addi %bad, %fv : i64
      scf.yield %k1, %bad1, %any1 : i64, i64, i64
    }
    %some = arith.cmpi ne, %sum#2, %c0 : i64
    %bytes = scf.if %some -> (i64) {
      llvm.call @synchronize_rcu() : () -> ()
      %fb = work.parallel_reduce addi %c0 to %n grain %grain {
      ^bb0(%i: i64):
        %x = func.call @ctl_free(%base, %i) : (!llvm.ptr, i64) -> i64
        work.reduce_yield %x
      }
      scf.yield %fb : i64
    } else {
      scf.yield %c0 : i64
    }
    return %sum#0, %bytes, %sum#1 : i64, i64, i64
  }
  func.func private @ctl_lock() -> !llvm.ptr {
    %m = llvm.mlir.addressof @cache_ctl : !llvm.ptr
    llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
    return %m : !llvm.ptr
  }

  // ---- API -----------------------------------------------------------------

  // Initialises shard i's policy, index, sketch, ghost ring and fingerprint
  // index shard with capacity cap; false when something could not be
  // allocated (cache_init then frees every shard).
  func.func private @shard_init(%base: !llvm.ptr, %i: i64, %cap: i64, %pol: i64, %stripes: !llvm.ptr) -> i1 {
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @cache_nstr : !llvm.ptr
    %ns = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %ssz = layout.size @cache_stripe
    %per = arith.muli %ns, %ssz : i64
    %so = arith.muli %i, %per : i64
    %sp = llvm.getelementptr %stripes[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %sp, %sh, @cache_shard::@stripes : !llvm.ptr, !llvm.ptr
    %s3:2 = func.call @pol_new(%pol, %cap, %sh) : (i64, i64, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
    %islots = func.call @idx_slots(%cap) : (i64) -> i64
    %idx = func.call @idx_new(%islots) : (i64) -> !llvm.ptr
    %sk = llvm.call @tlfu_create(%cap) : (i64) -> !llvm.ptr
    layout.store %s3#0, %sh, @cache_shard::@pol : !llvm.ptr, !llvm.ptr
    layout.store %s3#1, %sh, @cache_shard::@win : !llvm.ptr, !llvm.ptr
    layout.store %pol, %sh, @cache_shard::@policy : i64, !llvm.ptr
    layout.store %idx, %sh, @cache_shard::@idx : !llvm.ptr, !llvm.ptr
    layout.store %sk, %sh, @cache_shard::@sketch : !llvm.ptr, !llvm.ptr
    layout.store %cap, %sh, @cache_shard::@cap : i64, !llvm.ptr
    %gbytes = arith.muli %cap, %c8 : i64
    %ring = llvm.call @alloc(%gbytes) : (i64) -> !llvm.ptr
    %ghm = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    layout.store %ring, %sh, @cache_shard::@ghost : !llvm.ptr, !llvm.ptr
    layout.store %ghm, %sh, @cache_shard::@ghm : !llvm.ptr, !llvm.ptr
    layout.store %cap, %sh, @cache_shard::@gcap : i64, !llvm.ptr
    %fx = func.call @fpx_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %fhm = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    layout.store %fhm, %fx, @cache_fpx::@hm : !llvm.ptr, !llvm.ptr
    %a0 = llvm.icmp "ne" %s3#0, %null : !llvm.ptr
    %a1 = llvm.icmp "ne" %idx, %null : !llvm.ptr
    %a2 = llvm.icmp "ne" %sk, %null : !llvm.ptr
    %a3 = llvm.icmp "ne" %ring, %null : !llvm.ptr
    %a4 = llvm.icmp "ne" %ghm, %null : !llvm.ptr
    %a5 = llvm.icmp "ne" %fhm, %null : !llvm.ptr
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %a4, %a5 : i1
    %b3 = arith.andi %b0, %b1 : i1
    %ok = arith.andi %b3, %b2 : i1
    return %ok : i1
  }
  // Frees what shard_init allocated for shard i (any part may be null).
  func.func private @shard_fini(%base: !llvm.ptr, %i: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %pol = layout.load %sh, @cache_shard::@policy : !llvm.ptr -> i64
    %p = layout.load %sh, @cache_shard::@pol : !llvm.ptr -> !llvm.ptr
    %w = layout.load %sh, @cache_shard::@win : !llvm.ptr -> !llvm.ptr
    func.call @pol_free(%pol, %p, %w) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    %idx = layout.load %sh, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
    func.call @cache_free_nonnull(%idx) : (!llvm.ptr) -> ()
    %sk = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
    %hk = llvm.icmp "ne" %sk, %null : !llvm.ptr
    scf.if %hk {
      llvm.call @tlfu_destroy(%sk) : (!llvm.ptr) -> ()
    }
    %rb = layout.load %sh, @cache_shard::@ghost : !llvm.ptr -> !llvm.ptr
    func.call @cache_free_nonnull(%rb) : (!llvm.ptr) -> ()
    %ghb = layout.load %sh, @cache_shard::@ghm : !llvm.ptr -> !llvm.ptr
    %hg = llvm.icmp "ne" %ghb, %null : !llvm.ptr
    scf.if %hg {
      llvm.call @hm_destroy(%ghb) : (!llvm.ptr) -> ()
    }
    %fx = func.call @fpx_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %fb = layout.load %fx, @cache_fpx::@hm : !llvm.ptr -> !llvm.ptr
    %hf = llvm.icmp "ne" %fb, %null : !llvm.ptr
    scf.if %hf {
      llvm.call @hm_destroy(%fb) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @cache_init(%total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4095 = arith.constant 4095 : i64
    %cpage = arith.constant -4096 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gb = llvm.mlir.addressof @cache_base : !llvm.ptr
    %ctl = func.call @ctl_lock() : () -> !llvm.ptr
    %cur = llvm.load %gb atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %cur, %c0 : i64
    // Result: 0 already initialised, 1 built now, -ENOMEM.
    %st = scf.if %fresh -> (i64) {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %cpus0 = llvm.load %cg : !llvm.ptr -> i64
      %cpus = arith.maxui %cpus0, %c1 : i64
      %twice = arith.muli %cpus, %c2 : i64
      %n = func.call @pow2_ceil(%twice) : (i64) -> i64
      %p2 = func.call @pow2_ceil(%cpus) : (i64) -> i64
      %smax = layout.constant @CACHE_STRIPES_MAX
      %ns = arith.minui %p2, %smax : i64
      %gn = llvm.mlir.addressof @cache_nsh : !llvm.ptr
      llvm.store %n, %gn atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %gs = llvm.mlir.addressof @cache_nstr : !llvm.ptr
      llvm.store %ns, %gs atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %per0 = arith.divui %total, %n : i64
      %cap = arith.maxui %per0, %c2 : i64
      // Shards, fingerprint index shards and control slots, page aligned.
      %ss = layout.size @cache_shard
      %fs = layout.size @cache_fpx
      %cs = layout.size @cache_cslot
      %e1 = arith.addi %ss, %fs : i64
      %e2 = arith.addi %e1, %cs : i64
      %raw = arith.muli %n, %e2 : i64
      %rp = arith.addi %raw, %c4095 : i64
      %blk = arith.andi %rp, %cpage : i64
      %base = llvm.call @alloc_zeroed(%blk) : (i64) -> !llvm.ptr
      %stsz = layout.size @cache_stripe
      %sper = arith.muli %ns, %stsz : i64
      %sall = arith.muli %n, %sper : i64
      %stripes = llvm.call @alloc_zeroed(%sall) : (i64) -> !llvm.ptr
      %nb = llvm.icmp "eq" %base, %null : !llvm.ptr
      %nst = llvm.icmp "eq" %stripes, %null : !llvm.ptr
      %either = arith.ori %nb, %nst : i1
      %r = scf.if %either -> (i64) {
        func.call @cache_free_nonnull(%base) : (!llvm.ptr) -> ()
        func.call @cache_free_nonnull(%stripes) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        %gp = llvm.mlir.addressof @cache_policy : !llvm.ptr
        %pol = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %good = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %ok = func.call @shard_init(%base, %i, %cap, %pol, %stripes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
          %v = arith.extui %ok : i1 to i64
          %acc1 = arith.addi %acc, %v : i64
          scf.yield %acc1 : i64
        }
        %failed = arith.cmpi ne, %good, %n : i64
        %r2 = scf.if %failed -> (i64) {
          scf.for %j = %c0 to %n step %c1 : i64 {
            func.call @shard_fini(%base, %j) : (!llvm.ptr, i64) -> ()
          }
          llvm.call @free(%stripes) : (!llvm.ptr) -> ()
          llvm.call @free(%base) : (!llvm.ptr) -> ()
          scf.yield %enomem : i64
        } else {
          %gi = llvm.mlir.addressof @cache_target : !llvm.ptr
          llvm.store %cap, %gi : i64, !llvm.ptr
          %bi = llvm.ptrtoint %base : !llvm.ptr to i64
          llvm.store %bi, %gb atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          scf.yield %c1 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @mutex_unlock(%ctl) : (!llvm.ptr) -> ()
    %built = arith.cmpi eq, %st, %c1 : i64
    %res = scf.if %built -> (i64) {
      %pp = work.fn_addr @cache_pressure
      %reg = llvm.call @pressure_register(%pp, %null) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %reg : i64
    } else {
      scf.yield %st : i64
    }
    return %res : i64
  }

  // A miss of key (shard lock held): the shard's rings drained, the access
  // recorded in the sketch, the miss, recurring-miss and ghost-hit counts.
  func.func private @shard_miss(%sh: !llvm.ptr, %key: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    func.call @shard_drain(%sh) : (!llvm.ptr) -> ()
    %sk = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
    llvm.call @tlfu_record(%sk, %key) : (!llvm.ptr, i64) -> ()
    %est = llvm.call @tlfu_estimate(%sk, %key) : (!llvm.ptr, i64) -> i64
    %esp = layout.addr %sh, @cache_shard::@est_sum : !llvm.ptr
    func.call @bump(%esp, %est) : (!llvm.ptr, i64) -> ()
    %mp = layout.addr %sh, @cache_shard::@misses : !llvm.ptr
    func.call @bump(%mp, %c1) : (!llvm.ptr, i64) -> ()
    %recur = arith.cmpi uge, %est, %c2 : i64
    %rv = arith.extui %recur : i1 to i64
    %fmp = layout.addr %sh, @cache_shard::@freq_misses : !llvm.ptr
    func.call @bump(%fmp, %rv) : (!llvm.ptr, i64) -> ()
    %gh = func.call @ghost_take(%sh, %key) : (!llvm.ptr, i64) -> i1
    %gv = arith.extui %gh : i1 to i64
    %ghp = layout.addr %sh, @cache_shard::@ghits : !llvm.ptr
    func.call @bump(%ghp, %gv) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @miss(%sh: !llvm.ptr, %key: i64) {
    %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
    func.call @shard_miss(%sh, %key) : (!llvm.ptr, i64) -> ()
    func.call @shard_unlock(%sh, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Drops one reference to a buffer (null: none); the last one frees it.
  func.func private @buf_release(%buf: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %buf, %null : !llvm.ptr
    scf.if %some {
      %rp = layout.addr %buf, @cache_buf::@refs : !llvm.ptr
      %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %o, %c1 : i64
      scf.if %last {
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
      }
    }
    return
  }
  // A reader's reference.  On a buffer found in the index inside the
  // read-side section the residency reference is still held (it goes a
  // grace period after the buffer left the index), so a plain increment
  // cannot revive a dead buffer.
  func.func private @buf_ref(%buf: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %buf, @cache_buf::@refs : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
    return
  }

  func.func @cache_get(%key: i64, %dst: !llvm.ptr, %off: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @cache_buf
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (i64) {
      %sh = func.call @cache_shard_of(%base, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @rcu_read_lock() : () -> ()
      %t = layout.load %sh, @cache_shard::@idx atomic acquire : !llvm.ptr -> !llvm.ptr
      %buf = func.call @idx_find(%t, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      %hit = llvm.icmp "ne" %buf, %null : !llvm.ptr
      %r = scf.if %hit -> (i64) {
        %clen = layout.load %buf, @cache_buf::@len : !llvm.ptr -> i64
        %inside = arith.cmpi ult, %off, %clen : i64
        %rest = arith.subi %clen, %off : i64
        %want = arith.minui %len, %rest : i64
        %n = arith.select %inside, %want, %c0 : i64
        %some = arith.cmpi ne, %n, %c0 : i64
        scf.if %some {
          %data = llvm.getelementptr %buf[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %src = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        func.call @hit_note(%sh, %buf, %key, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        scf.yield %n : i64
      } else {
        scf.yield %enoent : i64
      }
      llvm.call @rcu_read_unlock() : () -> ()
      scf.if %hit {
      } else {
        func.call @miss(%sh, %key) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %r : i64
    } else {
      scf.yield %enoent : i64
    }
    return %res : i64
  }

  func.func @cache_get_ref(%key: i64, %lenp: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @cache_buf
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (!llvm.ptr) {
      %sh = func.call @cache_shard_of(%base, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @rcu_read_lock() : () -> ()
      %t = layout.load %sh, @cache_shard::@idx atomic acquire : !llvm.ptr -> !llvm.ptr
      %buf = func.call @idx_find(%t, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      %hit = llvm.icmp "ne" %buf, %null : !llvm.ptr
      %r = scf.if %hit -> (!llvm.ptr) {
        func.call @buf_ref(%buf) : (!llvm.ptr) -> ()
        %clen = layout.load %buf, @cache_buf::@len : !llvm.ptr -> i64
        llvm.store %clen, %lenp : i64, !llvm.ptr
        func.call @hit_note(%sh, %buf, %key, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %data = llvm.getelementptr %buf[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %data : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      llvm.call @rcu_read_unlock() : () -> ()
      scf.if %hit {
      } else {
        func.call @miss(%sh, %key) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %r : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  // Adds n references to a referenced view (coalesced readers sharing one
  // load, store/extent.mlir).
  func.func @cache_retain(%data: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %hdr = layout.size @cache_buf
    %neg = arith.subi %c0, %hdr : i64
    %buf = llvm.getelementptr %data[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rp = layout.addr %buf, @cache_buf::@refs : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %n monotonic : !llvm.ptr, i64
    return
  }

  func.func @cache_release(%data: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %hdr = layout.size @cache_buf
    %neg = arith.subi %c0, %hdr : i64
    %buf = llvm.getelementptr %data[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @buf_release(%buf) : (!llvm.ptr) -> ()
    return
  }

  func.func @cache_ref_alloc(%len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %hdr = layout.size @cache_buf
    %max = layout.constant @CHUNK_MAX
    %null = llvm.mlir.zero : !llvm.ptr
    %big = arith.cmpi ugt, %len, %max : i64
    %res = scf.if %big -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %sz = arith.addi %len, %hdr : i64
      %buf = llvm.call @alloc_var(%sz) : (i64) -> !llvm.ptr
      %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %r = scf.if %nobuf -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        layout.store %len, %buf, @cache_buf::@len : i64, !llvm.ptr
        layout.store %c0, %buf, @cache_buf::@key : i64, !llvm.ptr
        layout.store %null, %buf, @cache_buf::@next : !llvm.ptr, !llvm.ptr
        layout.store %null, %buf, @cache_buf::@prev : !llvm.ptr, !llvm.ptr
        layout.store %cm1, %buf, @cache_buf::@seg : i64, !llvm.ptr
        layout.store %c0, %buf, @cache_buf::@fp[%c0] : i64, !llvm.ptr
        layout.store %c0, %buf, @cache_buf::@fp[%c1] : i64, !llvm.ptr
        layout.store %c1, %buf, @cache_buf::@refs : i64, !llvm.ptr
        layout.store %c0, %buf, @cache_buf::@pin : i64, !llvm.ptr
        layout.store %null, %buf, @cache_buf::@vis : !llvm.ptr, !llvm.ptr
        %data = llvm.getelementptr %buf[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %data : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  // True when content fp0/fp1 of len bytes is resident under a key other
  // than key (counted as a duplicate avoided).
  func.func private @cache_dup(%base: !llvm.ptr, %key: i64, %len: i64, %fp0: i64, %fp1: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %key, %slot : i64, !llvm.ptr
    %fx = func.call @fpx_of(%base, %fp0) : (!llvm.ptr, i64) -> !llvm.ptr
    %fl = func.call @cache_lock(%fx) : (!llvm.ptr) -> i64
    %fhm = layout.load %fx, @cache_fpx::@hm : !llvm.ptr -> !llvm.ptr
    %f = llvm.call @hm_get(%fhm, %fp0, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @cache_unlock(%fx, %fl) : (!llvm.ptr, i64) -> ()
    %k2 = llvm.load %slot : !llvm.ptr -> i64
    %found = arith.cmpi ne, %f, %c0 : i64
    %other = arith.cmpi ne, %k2, %key : i64
    %look = arith.andi %found, %other : i1
    %r = scf.if %look -> (i1) {
      %sh2 = func.call @cache_shard_of(%base, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl2 = func.call @shard_lock(%sh2) : (!llvm.ptr) -> i64
      %t2 = layout.load %sh2, @cache_shard::@idx : !llvm.ptr -> !llvm.ptr
      %b2 = func.call @idx_find(%t2, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
      %res2 = llvm.icmp "ne" %b2, %null : !llvm.ptr
      %same = scf.if %res2 -> (i1) {
        %l2 = layout.load %b2, @cache_buf::@len : !llvm.ptr -> i64
        %g0 = layout.load %b2, @cache_buf::@fp[%c0] : !llvm.ptr -> i64
        %g1 = layout.load %b2, @cache_buf::@fp[%c1] : !llvm.ptr -> i64
        %e0 = arith.cmpi eq, %l2, %len : i64
        %e1 = arith.cmpi eq, %g0, %fp0 : i64
        %e2 = arith.cmpi eq, %g1, %fp1 : i64
        %e01 = arith.andi %e0, %e1 : i1
        %e = arith.andi %e01, %e2 : i1
        scf.yield %e : i1
      } else {
        scf.yield %false : i1
      }
      scf.if %same {
        %dp = layout.addr %sh2, @cache_shard::@dup_avoided : !llvm.ptr
        func.call @bump(%dp, %c1) : (!llvm.ptr, i64) -> ()
      }
      func.call @shard_unlock(%sh2, %fl2) : (!llvm.ptr, i64) -> ()
      scf.yield %same : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Makes a never-inserted buffer (seg -1) resident under key with
  // fingerprint fp0/fp1: the cache takes its own reference, the caller
  // keeps its one.  0 | -ENOMEM (the index could not grow; the buffer stays
  // the caller's, unshared).
  func.func private @put_buf(%base: !llvm.ptr, %key: i64, %buf: !llvm.ptr, %fp0: i64, %fp1: i64, %hint: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ms = arith.constant 1000000 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %buf, @cache_buf::@len : !llvm.ptr -> i64
    // Hint word (guest/layout/hint.mlir): reuse priority and pin.
    %kps = layout.constant @HINTW_PRIO_SHIFT
    %kpm = layout.constant @HINTW_PRIO_MASK
    %kns = layout.constant @HINTW_PIN_SHIFT
    %knm = layout.constant @HINTW_PIN_MASK
    %ph = arith.shrui %hint, %kps : i64
    %prio = arith.andi %ph, %kpm : i64
    %nh = arith.shrui %hint, %kns : i64
    %pinms = arith.andi %nh, %knm : i64
    %haspin = arith.cmpi ne, %pinms, %c0 : i64
    %until = scf.if %haspin -> (i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %d = arith.muli %pinms, %ms : i64
      %u = arith.addi %now, %d : i64
      scf.yield %u : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %until, %buf, @cache_buf::@pin : i64, !llvm.ptr
    layout.store %key, %buf, @cache_buf::@key : i64, !llvm.ptr
    layout.store %fp0, %buf, @cache_buf::@fp[%c0] : i64, !llvm.ptr
    layout.store %fp1, %buf, @cache_buf::@fp[%c1] : i64, !llvm.ptr
    func.call @buf_ref(%buf) : (!llvm.ptr) -> ()
    %sh = func.call @cache_shard_of(%base, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
    func.call @shard_drain(%sh) : (!llvm.ptr) -> ()
    %old = func.call @cache_take(%sh, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    // A replacement keeps its W-TinyLFU segment; a new key enters the
    // window, and so does the replacement of a buffer pinned outside the
    // policy (its key left the policy when it was pinned, and the detach
    // above took it off the pinned count).
    %hasold = llvm.icmp "ne" %old, %null : !llvm.ptr
    %seg = scf.if %hasold -> (i64) {
      %os = layout.load %old, @cache_buf::@seg : !llvm.ptr -> i64
      func.call @retire_buf(%sh, %old) : (!llvm.ptr, !llvm.ptr) -> ()
      %kpin = layout.constant @CACHE_SEG_PINNED
      %waspin = arith.cmpi eq, %os, %kpin : i64
      %ns = arith.select %waspin, %c0, %os : i64
      scf.yield %ns : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %seg, %buf, @cache_buf::@seg : i64, !llvm.ptr
    %p = func.call @idx_put(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %p, %c0 : i64
    scf.if %ok {
      func.call @cache_link(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
      %ep = layout.addr %sh, @cache_shard::@entries : !llvm.ptr
      func.call @bump(%ep, %c1) : (!llvm.ptr, i64) -> ()
      %bp = layout.addr %sh, @cache_shard::@bytes : !llvm.ptr
      func.call @bump(%bp, %len) : (!llvm.ptr, i64) -> ()
      func.call @fpx_note(%buf) : (!llvm.ptr) -> ()
      func.call @pol_access(%sh, %key, %seg) : (!llvm.ptr, i64, i64) -> ()
      // Reuse priority p: p more recorded accesses, so the policy and the
      // admission sketch rate the chunk as already reused.
      %sk = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
      scf.for %i = %c0 to %prio step %c1 : i64 {
        llvm.call @tlfu_record(%sk, %key) : (!llvm.ptr, i64) -> ()
        %sg = layout.load %buf, @cache_buf::@seg : !llvm.ptr -> i64
        func.call @pol_access(%sh, %key, %sg) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @set_vis(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @shard_unlock_retire(%sh, %fl) : (!llvm.ptr, i64) -> ()
    %r = scf.if %ok -> (i64) {
      scf.yield %c0 : i64
    } else {
      layout.store %cm1, %buf, @cache_buf::@seg : i64, !llvm.ptr
      func.call @buf_release(%buf) : (!llvm.ptr) -> ()
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  // True when the put of key with content fp0/fp1 of len bytes is a
  // duplicate variant (cache_dup); false without a fingerprint.
  func.func private @put_is_dup(%base: !llvm.ptr, %key: i64, %len: i64, %fp0: i64, %fp1: i64) -> i1 {
    %false = arith.constant false
    %hasfp = func.call @has_fp(%fp0, %fp1) : (i64, i64) -> i1
    %r = scf.if %hasfp -> (i1) {
      %d = func.call @cache_dup(%base, %key, %len, %fp0, %fp1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      scf.yield %d : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @cache_put_ref(%key: i64, %data: !llvm.ptr, %fp0: i64, %fp1: i64, %hint: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %hdr = layout.size @cache_buf
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %neg = arith.subi %c0, %hdr : i64
    %buf = llvm.getelementptr %data[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %seg = layout.load %buf, @cache_buf::@seg : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %seg, %cm1 : i64
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %down = llvm.icmp "eq" %base, %null : !llvm.ptr
    %res = scf.if %fresh -> (i64) {
      %r = scf.if %down -> (i64) {
        scf.yield %enomem : i64
      } else {
        %len = layout.load %buf, @cache_buf::@len : !llvm.ptr -> i64
        %dup = func.call @put_is_dup(%base, %key, %len, %fp0, %fp1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %x = scf.if %dup -> (i64) {
          scf.yield %c0 : i64
        } else {
          %y = func.call @put_buf(%base, %key, %buf, %fp0, %fp1, %hint) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  func.func @cache_get_fp_ref(%fp0: i64, %fp1: i64, %len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @cache_buf
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %slot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %hasfp = func.call @has_fp(%fp0, %fp1) : (i64, i64) -> i1
    %go = arith.andi %up, %hasfp : i1
    %res = scf.if %go -> (!llvm.ptr) {
      %fx = func.call @fpx_of(%base, %fp0) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = func.call @cache_lock(%fx) : (!llvm.ptr) -> i64
      %fhm = layout.load %fx, @cache_fpx::@hm : !llvm.ptr -> !llvm.ptr
      %f = llvm.call @hm_get(%fhm, %fp0, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      func.call @cache_unlock(%fx, %fl) : (!llvm.ptr, i64) -> ()
      %found = arith.cmpi ne, %f, %c0 : i64
      %r = scf.if %found -> (!llvm.ptr) {
        %k2 = llvm.load %slot : !llvm.ptr -> i64
        %sh2 = func.call @cache_shard_of(%base, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @rcu_read_lock() : () -> ()
        %t2 = layout.load %sh2, @cache_shard::@idx atomic acquire : !llvm.ptr -> !llvm.ptr
        %b2 = func.call @idx_find(%t2, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
        %res2 = llvm.icmp "ne" %b2, %null : !llvm.ptr
        %same = scf.if %res2 -> (i1) {
          %l2 = layout.load %b2, @cache_buf::@len : !llvm.ptr -> i64
          %g0 = layout.load %b2, @cache_buf::@fp[%c0] : !llvm.ptr -> i64
          %g1 = layout.load %b2, @cache_buf::@fp[%c1] : !llvm.ptr -> i64
          %e0 = arith.cmpi eq, %l2, %len : i64
          %e1 = arith.cmpi eq, %g0, %fp0 : i64
          %e2 = arith.cmpi eq, %g1, %fp1 : i64
          %e01 = arith.andi %e0, %e1 : i1
          %e = arith.andi %e01, %e2 : i1
          scf.yield %e : i1
        } else {
          scf.yield %false : i1
        }
        %y = scf.if %same -> (!llvm.ptr) {
          func.call @buf_ref(%b2) : (!llvm.ptr) -> ()
          func.call @hit_note(%sh2, %b2, %k2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %dh = layout.addr %sh2, @cache_shard::@dup_hits : !llvm.ptr
          %o = llvm.atomicrmw add %dh, %c1 monotonic : !llvm.ptr, i64
          %data = llvm.getelementptr %b2[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          scf.yield %data : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        llvm.call @rcu_read_unlock() : () -> ()
        scf.yield %y : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  func.func @cache_drop(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (i64) {
      %sh = func.call @cache_shard_of(%base, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
      %buf = func.call @cache_take(%sh, %key) : (!llvm.ptr, i64) -> !llvm.ptr
      %some = llvm.icmp "ne" %buf, %null : !llvm.ptr
      scf.if %some {
        func.call @retire_buf(%sh, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      func.call @shard_unlock_retire(%sh, %fl) : (!llvm.ptr, i64) -> ()
      %r = arith.select %some, %c1, %c0 : i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @cache_drop_prefix(%mask: i64, %prefix: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (i64) {
      %ctl = func.call @ctl_lock() : () -> !llvm.ptr
      %r:3 = func.call @ctl_run(%base, %c0, %mask, %prefix) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      llvm.call @mutex_unlock(%ctl) : (!llvm.ptr) -> ()
      scf.yield %r#0 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @cache_shrink(%level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %hard = arith.cmpi sge, %level, %c2 : i64
    %act = arith.andi %up, %hard : i1
    %res = scf.if %act -> (i64) {
      %crit = arith.cmpi sge, %level, %c3 : i64
      %cv = arith.extui %crit : i1 to i64
      %ctl = func.call @ctl_lock() : () -> !llvm.ptr
      %r:3 = func.call @ctl_run(%base, %c1, %cv, %c0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      %gs = llvm.mlir.addressof @cache_shrinks : !llvm.ptr
      %old = llvm.atomicrmw add %gs, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      llvm.call @mutex_unlock(%ctl) : (!llvm.ptr) -> ()
      %pages = arith.shrui %r#1, %c12 : i64
      scf.yield %pages : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  // Pressure shrinker: fn(ctx, level) -> pages released.
  func.func private @cache_pressure(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %r = func.call @cache_shrink(%level) : (i64) -> i64
    return %r : i64
  }

  func.func @cache_reset_capacity() -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (i64) {
      %ctl = func.call @ctl_lock() : () -> !llvm.ptr
      %gi = llvm.mlir.addressof @cache_target : !llvm.ptr
      %want = llvm.load %gi : !llvm.ptr -> i64
      %r:3 = func.call @ctl_run(%base, %c2, %want, %c0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      llvm.call @mutex_unlock(%ctl) : (!llvm.ptr) -> ()
      %bad = arith.cmpi ne, %r#2, %c0 : i64
      %e = arith.select %bad, %enomem, %c0 : i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @cache_set_capacity(%total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (i64) {
      %n = func.call @cache_n() : () -> i64
      %per = arith.divui %total, %n : i64
      %cap = arith.maxui %per, %c2 : i64
      %ctl = func.call @ctl_lock() : () -> !llvm.ptr
      %gt = llvm.mlir.addressof @cache_target : !llvm.ptr
      llvm.store %cap, %gt : i64, !llvm.ptr
      %r:3 = func.call @ctl_run(%base, %c4, %cap, %c0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      llvm.call @mutex_unlock(%ctl) : (!llvm.ptr) -> ()
      %bad = arith.cmpi ne, %r#2, %c0 : i64
      %e = arith.select %bad, %enomem, %c0 : i64
      scf.yield %e : i64
    } else {
      scf.yield %enomem : i64
    }
    return %res : i64
  }

  func.func @cache_tick(%now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kp = layout.constant @CACHE_SEG_PINNED
    %base = func.call @cache_shards() : () -> !llvm.ptr
    %up = llvm.icmp "ne" %base, %null : !llvm.ptr
    %res = scf.if %up -> (i64) {
      %ns = func.call @cache_n() : () -> i64
      %n = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %sh = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
        %pinned = layout.load %sh, @cache_shard::@pinned : !llvm.ptr -> i64
        %some = arith.cmpi ne, %pinned, %c0 : i64
        %k = scf.if %some -> (i64) {
          %head = layout.load %sh, @cache_shard::@head : !llvm.ptr -> !llvm.ptr
          %fin:2 = scf.while (%cur = %head, %cnt = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
            %more = llvm.icmp "ne" %cur, %null : !llvm.ptr
            scf.condition(%more) %cur, %cnt : !llvm.ptr, i64
          } do {
          ^bb0(%bf: !llvm.ptr, %c: i64):
            %next = layout.load %bf, @cache_buf::@next : !llvm.ptr -> !llvm.ptr
            %seg = layout.load %bf, @cache_buf::@seg : !llvm.ptr -> i64
            %pin = layout.load %bf, @cache_buf::@pin : !llvm.ptr -> i64
            %out = arith.cmpi eq, %seg, %kp : i64
            %due = arith.cmpi ule, %pin, %now : i64
            %go = arith.andi %out, %due : i1
            %c2 = scf.if %go -> (i64) {
              %key = layout.load %bf, @cache_buf::@key : !llvm.ptr -> i64
              func.call @cache_detach(%sh, %bf) : (!llvm.ptr, !llvm.ptr) -> ()
              %ep = layout.addr %sh, @cache_shard::@evicts : !llvm.ptr
              func.call @bump(%ep, %c1) : (!llvm.ptr, i64) -> ()
              func.call @ghost_push(%sh, %key) : (!llvm.ptr, i64) -> ()
              func.call @retire_buf(%sh, %bf) : (!llvm.ptr, !llvm.ptr) -> ()
              %cc = arith.addi %c, %c1 : i64
              scf.yield %cc : i64
            } else {
              scf.yield %c : i64
            }
            scf.yield %next, %c2 : !llvm.ptr, i64
          }
          scf.yield %fin#1 : i64
        } else {
          scf.yield %c0 : i64
        }
        func.call @shard_unlock_retire(%sh, %fl) : (!llvm.ptr, i64) -> ()
        %acc1 = arith.addi %acc, %k : i64
        scf.yield %acc1 : i64
      }
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  // Selects the replacement policy of every shard (@CACHE_S3FIFO,
  // @CACHE_SIEVE or @CACHE_TINYLFU): each is rebuilt empty
  // with its current capacity under the new policy (later cache_init and
  // rebuilds use it too).  0 | -EINVAL (unknown policy) | -ENOMEM (a shard
  // that could not be rebuilt keeps its old policy).
  func.func @cache_set_policy(%policy: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kt = layout.constant @CACHE_TINYLFU
    %known = arith.cmpi ule, %policy, %kt : i64
    %res = scf.if %known -> (i64) {
      %ctl = func.call @ctl_lock() : () -> !llvm.ptr
      %gp = llvm.mlir.addressof @cache_policy : !llvm.ptr
      llvm.store %policy, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %base = func.call @cache_shards() : () -> !llvm.ptr
      %up = llvm.icmp "ne" %base, %null : !llvm.ptr
      %err = scf.if %up -> (i64) {
        %r:3 = func.call @ctl_run(%base, %c3, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
        %bad = arith.cmpi ne, %r#2, %c0 : i64
        %e = arith.select %bad, %enomem, %c0 : i64
        scf.yield %e : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.call @mutex_unlock(%ctl) : (!llvm.ptr) -> ()
      scf.yield %err : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  func.func @cache_nodes_add(%d: i64) {
    %g = llvm.mlir.addressof @cache_nodes : !llvm.ptr
    %o = llvm.atomicrmw add %g, %d monotonic : !llvm.ptr, i64
    return
  }

  func.func @cache_nodes_evicted(%n: i64) {
    %g = llvm.mlir.addressof @cache_node_evicts : !llvm.ptr
    %o = llvm.atomicrmw add %g, %n monotonic : !llvm.ptr, i64
    return
  }

  // Hits of shard sh: the sum over its stripes.
  func.func private @shard_hits(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @cache_nstr : !llvm.ptr
    %ns = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %s = scf.for %j = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %st = func.call @stripe_at(%sh, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = layout.load %st, @cache_stripe::@hits atomic monotonic : !llvm.ptr -> i64
      %a1 = arith.addi %acc, %h : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  func.func @cache_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c18 = arith.constant 18 : i64
    %valid = arith.cmpi ule, %k, %c18 : i64
    %res = scf.if %valid -> (i64) {
      %ki = arith.index_cast %k : i64 to index
      %r = scf.index_switch %ki -> i64
      case 9 {
        %gp = llvm.mlir.addressof @cache_policy : !llvm.ptr
        %n = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %n : i64
      }
      case 5 {
        %gs = llvm.mlir.addressof @cache_shrinks : !llvm.ptr
        %n = llvm.load %gs atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %n : i64
      }
      case 7 {
        %gn = llvm.mlir.addressof @cache_nodes : !llvm.ptr
        %n = llvm.load %gn atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %n : i64
      }
      case 8 {
        %ge = llvm.mlir.addressof @cache_node_evicts : !llvm.ptr
        %n = llvm.load %ge atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %n : i64
      }
      case 18 {
        %base = func.call @cache_shards() : () -> !llvm.ptr
        %up = llvm.icmp "ne" %base, %null : !llvm.ptr
        %n = func.call @cache_n() : () -> i64
        %v = arith.select %up, %n, %c0 : i64
        scf.yield %v : i64
      }
      default {
        // Stat k -> shard field.
        %base = func.call @cache_shards() : () -> !llvm.ptr
        %up = llvm.icmp "ne" %base, %null : !llvm.ptr
        %sum = scf.if %up -> (i64) {
          %ns = func.call @cache_n() : () -> i64
          %s = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
            %sh = func.call @cache_shard_at(%base, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %fl = func.call @shard_lock(%sh) : (!llvm.ptr) -> i64
            %v = scf.index_switch %ki -> i64
            case 0 {
              %x = func.call @shard_hits(%sh) : (!llvm.ptr) -> i64
              scf.yield %x : i64
            }
            case 1 {
              %x = layout.load %sh, @cache_shard::@misses : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 2 {
              %x = layout.load %sh, @cache_shard::@entries : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 3 {
              %x = layout.load %sh, @cache_shard::@bytes : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 4 {
              %x = layout.load %sh, @cache_shard::@evicts : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 10 {
              %x = layout.load %sh, @cache_shard::@rejects : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 11 {
              %x = layout.load %sh, @cache_shard::@ghits : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 12 {
              func.call @shard_drain(%sh) : (!llvm.ptr) -> ()
              %x = layout.load %sh, @cache_shard::@est_sum : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 13 {
              %x = layout.load %sh, @cache_shard::@freq_misses : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 14 {
              %x = layout.load %sh, @cache_shard::@dup_avoided : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 15 {
              %x = layout.load %sh, @cache_shard::@dup_hits atomic monotonic : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 17 {
              %x = layout.load %sh, @cache_shard::@pinned : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            case 16 {
              %sk = layout.load %sh, @cache_shard::@sketch : !llvm.ptr -> !llvm.ptr
              %x = llvm.call @tlfu_resets(%sk) : (!llvm.ptr) -> i64
              scf.yield %x : i64
            }
            default {
              %x = layout.load %sh, @cache_shard::@cap : !llvm.ptr -> i64
              scf.yield %x : i64
            }
            func.call @shard_unlock(%sh, %fl) : (!llvm.ptr, i64) -> ()
            %acc1 = arith.addi %acc, %v : i64
            scf.yield %acc1 : i64
          }
          scf.yield %s : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %sum : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }
}
