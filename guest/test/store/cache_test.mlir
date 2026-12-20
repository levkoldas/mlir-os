// Unified chunk cache tests.  The cache is global: every test calls
// cache_init (idempotent), measures deltas instead of assuming an empty
// cache, and drops its keys afterwards.  Test keys carry 0xC7 in the top
// byte, the test number in byte 6 and a group in byte 5 (ct_key).
//
// test_cache_basic: put/get round trip with offsets (inside, at the end,
//   past the end), -ENOENT for an absent key, replacement with a shorter
//   chunk, no buffer above @CHUNK_MAX (256 KiB), cache_drop, and cache_drop_prefix removing
//   exactly the resident keys of one group while another group survives.
// test_cache_evict: 4 x capacity distinct 4 KiB chunks with a hot key read
//   between inserts: entries stay <= capacity, evictions grow by at least
//   inserted - capacity, the hot key still hits with its bytes intact, and
//   dropping the test keys lowers entries and bytes by exactly the resident
//   count and 4 KiB per chunk.  A mounted store's joint controller
//   (store/ctl.mlir) may resize the cache meanwhile (a marginal-utility
//   step, a restore after memory pressure), which changes the capacity
//   under the round: a workload round across such a change is repeated (ct_evict_rounds; code 12 when all
//   three rounds were disturbed).
// test_cache_shrink: level 2 halves the capacity (min 2 per shard) and
//   drops the chunks (a round the mounted store's controller resized
//   around is repeated, at most 3, as for level 3), level 3 empties the cache and keeps the capacity,
//   level 1 does nothing, cache_reset_capacity restores the cache_init size;
//   the shrink counter counts levels >= 2.
// test_cache_sieve: cache_set_policy(SIEVE) rebuilds the shards empty
//   (stat 9 reports it); the evict workload under SIEVE keeps entries <=
//   capacity, evicts at least inserted - capacity and keeps the hot key
//   (its visited bit spares it while the hand sweeps one-time keys); an
//   unknown policy is -EINVAL; the default W-TinyLFU is restored.  Rounds
//   as in test_cache_evict (code 13).
// test_cache_tinylfu: under W-TinyLFU (stat 9 = 2) a hot set of capacity / 8
//   keys read 8 times each survives a scan of 4 x capacity one-hit wonders
//   (each read once, then filled) intact; at least half of the scan is
//   refused admission (stat 10); a key read 6 times before its fill is
//   admitted to the main segment and stays resident while capacity more
//   one-time keys pass through.
// test_cache_ghost: under SIEVE, capacity / 2 keys of group A then capacity
//   keys of group B are put; re-reading A misses on the evicted keys and
//   every such miss is a ghost hit (stat 11 grows by the misses, which are
//   at least capacity / 4); a key read twice while absent counts a
//   recurring miss (stat 13) and the estimate sum (stat 12) grows.
// test_cache_dup: a chunk put under key D1 with a fingerprint; the same
//   content and fingerprint under D2 is not stored (stat 14 + 1, entries
//   unchanged, D2 misses) and cache_get_fp returns D1's bytes (stat 15 + 1);
//   a different length or fingerprint misses; after dropping D1 the
//   fingerprint is gone and D2's put stores it.
// test_cache_ref: a cache_ref_alloc buffer made resident (cache_put_ref) is
//   the very buffer cache_get_ref returns (zero copy, its length); putting
//   it again is -EINVAL; after cache_drop the reader's view still holds the
//   bytes while the key misses; releasing both references frees it.
// test_cache_pin: under SIEVE a chunk put with a 60 s pin hint stays
//   resident (stat 17 counts it outside the policy) while 2 x capacity
//   one-time chunks pass through; cache_tick at a time past the pin evicts
//   it.
// test_cache_parallel: one task per CPU (at least 2), each doing 5000
//   random puts/gets with random offsets over 64 shared keys whose content
//   and length derive from the key; every hit must return the expected
//   length and bytes.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cache_init(i64) -> i64
  llvm.func @cache_get(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @cache_ref_alloc(i64) -> !llvm.ptr
  llvm.func @cache_put_ref(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @cache_tick(i64) -> i64
  llvm.func @cache_get_ref(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @cache_get_fp_ref(i64, i64, i64) -> !llvm.ptr
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @cache_drop(i64) -> i64
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @cache_shrink(i64) -> i64
  llvm.func @cache_reset_capacity() -> i64
  llvm.func @cache_stat(i64) -> i64
  llvm.func @cache_set_policy(i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64

  // ---- helpers -------------------------------------------------------------

  // Copies len bytes of src into a fresh cache buffer made resident under
  // key (cache_put_ref), keeping no reference.
  func.func private @ct_put(%key: i64, %src: !llvm.ptr, %len: i64, %fp0: i64, %fp1: i64) -> i64 {
    %c0h = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = llvm.call @cache_ref_alloc(%len) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %m = llvm.call @memcpy(%d, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %p = llvm.call @cache_put_ref(%key, %d, %fp0, %fp1, %c0h) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      llvm.call @cache_release(%d) : (!llvm.ptr) -> ()
      scf.yield %p : i64
    }
    return %r : i64
  }

  // cache_get_fp_ref copied into dst: len | -ENOENT.
  func.func private @ct_get_fp(%fp0: i64, %fp1: i64, %dst: !llvm.ptr, %len: i64) -> i64 {
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v = llvm.call @cache_get_fp_ref(%fp0, %fp1, %len) : (i64, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %v, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enoent : i64
    } else {
      %m = llvm.call @memcpy(%dst, %v, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
      scf.yield %len : i64
    }
    return %r : i64
  }

  func.func private @ct_key(%t: i64, %grp: i64, %i: i64) -> i64 {
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %c199 = arith.constant 199 : i64
    %top = arith.shli %c199, %c56 : i64
    %ts = arith.shli %t, %c48 : i64
    %gs = arith.shli %grp, %c40 : i64
    %a = arith.ori %top, %ts : i64
    %b = arith.ori %a, %gs : i64
    %k = arith.ori %b, %i : i64
    return %k : i64
  }

  // Drops every key of test t.
  func.func private @ct_cleanup(%t: i64) {
    %c0 = arith.constant 0 : i64
    %c48 = arith.constant 48 : i64
    %m16 = arith.constant 65535 : i64
    %mask = arith.shli %m16, %c48 : i64
    %prefix = func.call @ct_key(%t, %c0, %c0) : (i64, i64, i64) -> i64
    %n = llvm.call @cache_drop_prefix(%mask, %prefix) : (i64, i64) -> i64
    return
  }

  // The eviction workload of test t: the hot key, then 4 x capacity
  // one-time 4 KiB keys with the hot key read between inserts.  A round
  // during which the capacity or the shrink count changed (the cache was
  // rebuilt underneath it) is dropped and repeated, at most 3 rounds.
  // Returns (undisturbed, capacity, keys inserted, put errors ored,
  // entries after, evictions during the round).
  func.func private @ct_evict_rounds(%t: i64, %buf: !llvm.ptr, %dst: !llvm.ptr, %hot: i64) -> (i1, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %true = arith.constant true
    %false = arith.constant false
    func.call @ct_fill(%buf, %hot, %c4096) : (!llvm.ptr, i64, i64) -> ()
    %r:7 = scf.while (%k = %c0, %q = %false, %cap = %c0, %n = %c0, %perr = %c0, %en = %c0, %evd = %c0) : (i64, i1, i64, i64, i64, i64, i64) -> (i64, i1, i64, i64, i64, i64, i64) {
      %left = arith.cmpi slt, %k, %c3 : i64
      %nq = arith.xori %q, %true : i1
      %go = arith.andi %left, %nq : i1
      scf.condition(%go) %k, %q, %cap, %n, %perr, %en, %evd : i64, i1, i64, i64, i64, i64, i64
    } do {
    ^bb0(%k: i64, %q0: i1, %cap0: i64, %n0: i64, %p0: i64, %e0: i64, %d0: i64):
      func.call @ct_cleanup(%t) : (i64) -> ()
      %capa = llvm.call @cache_stat(%c6) : (i64) -> i64
      %sha = llvm.call @cache_stat(%c5) : (i64) -> i64
      %ev0 = llvm.call @cache_stat(%c4) : (i64) -> i64
      %nn = arith.muli %capa, %c4 : i64
      %ph = func.call @ct_put(%hot, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %pe = scf.for %i = %c0 to %nn step %c1 iter_args(%acc = %ph) -> (i64) : i64 {
        %ki = func.call @ct_key(%t, %c0, %i) : (i64, i64, i64) -> i64
        %pi = func.call @ct_put(%ki, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %g = llvm.call @cache_get(%hot, %dst, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
        %acc1 = arith.ori %acc, %pi : i64
        scf.yield %acc1 : i64
      }
      %en1 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %ev1 = llvm.call @cache_stat(%c4) : (i64) -> i64
      %capb = llvm.call @cache_stat(%c6) : (i64) -> i64
      %shb = llvm.call @cache_stat(%c5) : (i64) -> i64
      %same0 = arith.cmpi eq, %capa, %capb : i64
      %same1 = arith.cmpi eq, %sha, %shb : i64
      %quiet = arith.andi %same0, %same1 : i1
      %ed = arith.subi %ev1, %ev0 : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %quiet, %capa, %nn, %pe, %en1, %ed : i64, i1, i64, i64, i64, i64, i64
    }
    return %r#1, %r#2, %r#3, %r#4, %r#5, %r#6 : i1, i64, i64, i64, i64, i64
  }

  // cache_init(1024); true when the cache is usable.
  func.func private @ct_setup() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1024 = arith.constant 1024 : i64
    %enospc = arith.constant -28 : i64
    %r = llvm.call @cache_init(%c1024) : (i64) -> i64
    %a = arith.cmpi eq, %r, %c0 : i64
    %b = arith.cmpi eq, %r, %enospc : i64
    %ok = arith.ori %a, %b : i1
    return %ok : i1
  }

  // Byte j of the content derived from key.
  func.func private @ct_byte(%key: i64, %j: i64) -> i8 {
    %g = arith.constant -7046029254386353131 : i64
    %c32 = arith.constant 32 : i64
    %c167 = arith.constant 167 : i64
    %v = arith.muli %key, %g : i64
    %h = arith.shrui %v, %c32 : i64
    %s = arith.muli %j, %c167 : i64
    %x = arith.addi %h, %s : i64
    %b = arith.trunci %x : i64 to i8
    return %b : i8
  }

  func.func private @ct_fill(%buf: !llvm.ptr, %key: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %j = %c0 to %n step %c1 : i64 {
      %b = func.call @ct_byte(%key, %j) : (i64, i64) -> i8
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    return
  }

  // True when buf[0, n) holds bytes off .. off + n of key's content.
  func.func private @ct_check(%buf: !llvm.ptr, %key: i64, %off: i64, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %ok = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %o = arith.addi %off, %j : i64
      %want = func.call @ct_byte(%key, %o) : (i64, i64) -> i8
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = llvm.load %p : !llvm.ptr -> i8
      %same = arith.cmpi eq, %got, %want : i8
      %acc1 = arith.andi %acc, %same : i1
      scf.yield %acc1 : i1
    }
    return %ok : i1
  }

  // 1 when key is cached (a zero-length get, which counts as an access).
  func.func private @ct_has(%key: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = llvm.call @cache_get(%key, %dst, %c0, %c0) : (i64, !llvm.ptr, i64, i64) -> i64
    %hit = arith.cmpi sge, %r, %c0 : i64
    %v = arith.select %hit, %c1, %c0 : i64
    return %v : i64
  }

  // ---- basic ---------------------------------------------------------------

  func.func @test_cache_basic() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c99 = arith.constant 99 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %c256 = arith.constant 256 : i64
    %c1000 = arith.constant 1000 : i64
    %big = arith.constant 262145 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %up = func.call @ct_setup() : () -> i1
    %src = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
    %k1 = func.call @ct_key(%c1, %c0, %c1) : (i64, i64, i64) -> i64
    %res = scf.if %up -> (i64) {
      func.call @ct_fill(%src, %k1, %c100) : (!llvm.ptr, i64, i64) -> ()
      %p1 = func.call @ct_put(%k1, %src, %c100, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %ok2 = arith.cmpi eq, %p1, %c0 : i64
      %g1 = llvm.call @cache_get(%k1, %dst, %c0, %c200) : (i64, !llvm.ptr, i64, i64) -> i64
      %g1n = arith.cmpi eq, %g1, %c100 : i64
      %g1b = func.call @ct_check(%dst, %k1, %c0, %c100) : (!llvm.ptr, i64, i64, i64) -> i1
      %ok3 = arith.andi %g1n, %g1b : i1
      %g2 = llvm.call @cache_get(%k1, %dst, %c40, %c10) : (i64, !llvm.ptr, i64, i64) -> i64
      %g2n = arith.cmpi eq, %g2, %c10 : i64
      %g2b = func.call @ct_check(%dst, %k1, %c40, %c10) : (!llvm.ptr, i64, i64, i64) -> i1
      %ok4 = arith.andi %g2n, %g2b : i1
      %g3 = llvm.call @cache_get(%k1, %dst, %c100, %c10) : (i64, !llvm.ptr, i64, i64) -> i64
      %g4 = llvm.call @cache_get(%k1, %dst, %c150, %c10) : (i64, !llvm.ptr, i64, i64) -> i64
      %g3z = arith.cmpi eq, %g3, %c0 : i64
      %g4z = arith.cmpi eq, %g4, %c0 : i64
      %ok5 = arith.andi %g3z, %g4z : i1
      %kabs = func.call @ct_key(%c1, %c0, %c99) : (i64, i64, i64) -> i64
      %g5 = llvm.call @cache_get(%kabs, %dst, %c0, %c10) : (i64, !llvm.ptr, i64, i64) -> i64
      %ok6 = arith.cmpi eq, %g5, %enoent : i64
      // Replace with 50 bytes of another pattern.
      %kalt = arith.addi %k1, %c1000 : i64
      func.call @ct_fill(%src, %kalt, %c50) : (!llvm.ptr, i64, i64) -> ()
      %p2 = func.call @ct_put(%k1, %src, %c50, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %g6 = llvm.call @cache_get(%k1, %dst, %c0, %c200) : (i64, !llvm.ptr, i64, i64) -> i64
      %p2ok = arith.cmpi eq, %p2, %c0 : i64
      %g6n = arith.cmpi eq, %g6, %c50 : i64
      %g6b = func.call @ct_check(%dst, %kalt, %c0, %c50) : (!llvm.ptr, i64, i64, i64) -> i1
      %r7a = arith.andi %p2ok, %g6n : i1
      %ok7 = arith.andi %r7a, %g6b : i1
      %p3 = llvm.call @cache_ref_alloc(%big) : (i64) -> !llvm.ptr
      %nil3 = llvm.mlir.zero : !llvm.ptr
      %ok8 = llvm.icmp "eq" %p3, %nil3 : !llvm.ptr
      %d1 = llvm.call @cache_drop(%k1) : (i64) -> i64
      %g7 = llvm.call @cache_get(%k1, %dst, %c0, %c10) : (i64, !llvm.ptr, i64, i64) -> i64
      %d2 = llvm.call @cache_drop(%k1) : (i64) -> i64
      %d1ok = arith.cmpi eq, %d1, %c1 : i64
      %g7ok = arith.cmpi eq, %g7, %enoent : i64
      %d2ok = arith.cmpi eq, %d2, %c0 : i64
      %r9a = arith.andi %d1ok, %g7ok : i1
      %ok9 = arith.andi %r9a, %d2ok : i1
      // Group 0xB (one key) then group 0xA (three keys).
      %ga = arith.constant 10 : i64
      %gb = arith.constant 11 : i64
      %k5 = func.call @ct_key(%c1, %gb, %c5) : (i64, i64, i64) -> i64
      func.call @ct_fill(%src, %k5, %c100) : (!llvm.ptr, i64, i64) -> ()
      %p5 = func.call @ct_put(%k5, %src, %c100, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %perr = scf.for %i = %c2 to %c5 step %c1 iter_args(%acc = %p5) -> (i64) : i64 {
        %ki = func.call @ct_key(%c1, %ga, %i) : (i64, i64, i64) -> i64
        func.call @ct_fill(%src, %ki, %c100) : (!llvm.ptr, i64, i64) -> ()
        %pi = func.call @ct_put(%ki, %src, %c100, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %acc1 = arith.ori %acc, %pi : i64
        scf.yield %acc1 : i64
      }
      %resident = scf.for %i = %c2 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %ki = func.call @ct_key(%c1, %ga, %i) : (i64, i64, i64) -> i64
        %h = func.call @ct_has(%ki, %dst) : (i64, !llvm.ptr) -> i64
        %acc1 = arith.addi %acc, %h : i64
        scf.yield %acc1 : i64
      }
      %h5 = func.call @ct_has(%k5, %dst) : (i64, !llvm.ptr) -> i64
      %perrok = arith.cmpi eq, %perr, %c0 : i64
      %some = arith.cmpi uge, %resident, %c1 : i64
      %ok10 = arith.andi %perrok, %some : i1
      %c24 = arith.constant 24 : i64
      %c40b = arith.constant 40 : i64
      %m24 = arith.constant 16777215 : i64
      %gmask = arith.shli %m24, %c40b : i64
      %gpre = func.call @ct_key(%c1, %ga, %c0) : (i64, i64, i64) -> i64
      %dropped = llvm.call @cache_drop_prefix(%gmask, %gpre) : (i64, i64) -> i64
      %ok11 = arith.cmpi eq, %dropped, %resident : i64
      %left = scf.for %i = %c2 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %ki = func.call @ct_key(%c1, %ga, %i) : (i64, i64, i64) -> i64
        %h = func.call @ct_has(%ki, %dst) : (i64, !llvm.ptr) -> i64
        %acc1 = arith.addi %acc, %h : i64
        scf.yield %acc1 : i64
      }
      %ok12 = arith.cmpi eq, %left, %c0 : i64
      %h5b = func.call @ct_has(%k5, %dst) : (i64, !llvm.ptr) -> i64
      %ok13 = arith.cmpi eq, %h5b, %h5 : i64
      func.call @ct_cleanup(%c1) : (i64) -> ()
      %e13 = arith.constant 13 : i64
      %e12 = arith.constant 12 : i64
      %e11 = arith.constant 11 : i64
      %e10 = arith.constant 10 : i64
      %e9 = arith.constant 9 : i64
      %e8 = arith.constant 8 : i64
      %e7 = arith.constant 7 : i64
      %e6 = arith.constant 6 : i64
      %e5 = arith.constant 5 : i64
      %e4 = arith.constant 4 : i64
      %t13 = arith.select %ok13, %c0, %e13 : i64
      %t12 = arith.select %ok12, %t13, %e12 : i64
      %t11 = arith.select %ok11, %t12, %e11 : i64
      %t10 = arith.select %ok10, %t11, %e10 : i64
      %t9 = arith.select %ok9, %t10, %e9 : i64
      %t8 = arith.select %ok8, %t9, %e8 : i64
      %t7 = arith.select %ok7, %t8, %e7 : i64
      %t6 = arith.select %ok6, %t7, %e6 : i64
      %t5 = arith.select %ok5, %t6, %e5 : i64
      %t4 = arith.select %ok4, %t5, %e4 : i64
      %t3 = arith.select %ok3, %t4, %c3 : i64
      %t2 = arith.select %ok2, %t3, %c2 : i64
      scf.yield %t2 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- eviction ------------------------------------------------------------

  func.func @test_cache_evict() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c4096 = arith.constant 4096 : i64
    %m16 = arith.constant 65535 : i64
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %hot = func.call @ct_key(%c2, %c1, %c0) : (i64, i64, i64) -> i64
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %w:6 = func.call @ct_evict_rounds(%c2, %buf, %dst, %hot) : (i64, !llvm.ptr, !llvm.ptr, i64) -> (i1, i64, i64, i64, i64, i64)
      %rcok = arith.cmpi eq, %rc, %c0 : i64
      %perrok = arith.cmpi eq, %w#3, %c0 : i64
      %ok2 = arith.andi %rcok, %perrok : i1
      %ok3 = arith.cmpi ule, %w#4, %w#1 : i64
      %ins = arith.addi %w#2, %c1 : i64
      %minev = arith.subi %ins, %w#1 : i64
      %ok4 = arith.cmpi sge, %w#5, %minev : i64
      %gh = llvm.call @cache_get(%hot, %dst, %c0, %c4096) : (i64, !llvm.ptr, i64, i64) -> i64
      %ghn = arith.cmpi eq, %gh, %c4096 : i64
      %ghb = func.call @ct_check(%dst, %hot, %c0, %c4096) : (!llvm.ptr, i64, i64, i64) -> i1
      %ok5 = arith.andi %ghn, %ghb : i1
      %res0 = scf.for %i = %c0 to %w#2 step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
        %ki = func.call @ct_key(%c2, %c0, %i) : (i64, i64, i64) -> i64
        %h = func.call @ct_has(%ki, %dst) : (i64, !llvm.ptr) -> i64
        %acc1 = arith.addi %acc, %h : i64
        scf.yield %acc1 : i64
      }
      %resident = arith.select %ok5, %res0, %c0 : i64
      %b1 = llvm.call @cache_stat(%c3) : (i64) -> i64
      %e1 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %mask = arith.shli %m16, %c48 : i64
      %pre = func.call @ct_key(%c2, %c0, %c0) : (i64, i64, i64) -> i64
      %d = llvm.call @cache_drop_prefix(%mask, %pre) : (i64, i64) -> i64
      %b2 = llvm.call @cache_stat(%c3) : (i64) -> i64
      %e2 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %ok6 = arith.cmpi eq, %d, %resident : i64
      %bd = arith.subi %b1, %b2 : i64
      %dbytes = arith.muli %d, %c4096 : i64
      %ok7 = arith.cmpi eq, %bd, %dbytes : i64
      %ed = arith.subi %e1, %e2 : i64
      %ok8 = arith.cmpi eq, %ed, %d : i64
      %e8 = arith.constant 8 : i64
      %e7 = arith.constant 7 : i64
      %e6 = arith.constant 6 : i64
      %e5 = arith.constant 5 : i64
      %t8 = arith.select %ok8, %c0, %e8 : i64
      %t7 = arith.select %ok7, %t8, %e7 : i64
      %t6 = arith.select %ok6, %t7, %e6 : i64
      %t5 = arith.select %ok5, %t6, %e5 : i64
      %t4 = arith.select %ok4, %t5, %c4 : i64
      %t3 = arith.select %ok3, %t4, %c3 : i64
      %t2 = arith.select %ok2, %t3, %c2 : i64
      %e12 = arith.constant 12 : i64
      %t1 = arith.select %w#0, %t2, %e12 : i64
      scf.yield %t1 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : i64
  }


  // ---- SIEVE ---------------------------------------------------------------

  func.func @test_cache_sieve() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %hot = func.call @ct_key(%c5, %c1, %c0) : (i64, i64, i64) -> i64
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %sp = llvm.call @cache_set_policy(%c1) : (i64) -> i64
      %pol = llvm.call @cache_stat(%c9) : (i64) -> i64
      %ent0 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %a1 = llvm.call @t_expect_eq(%c0, %sp, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %pol, %c1, %k3) : (i64, i64, i64, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %ent0, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %w:6 = func.call @ct_evict_rounds(%c5, %buf, %dst, %hot) : (i64, !llvm.ptr, !llvm.ptr, i64) -> (i1, i64, i64, i64, i64, i64)
      %k13r = arith.constant 13 : i64
      %a3q = llvm.call @t_expect(%a3, %w#0, %k13r) : (i64, i1, i64) -> i64
      %a4 = llvm.call @t_expect_eq(%a3q, %w#3, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %ok6 = arith.cmpi ule, %w#4, %w#1 : i64
      %a5 = llvm.call @t_expect(%a4, %ok6, %c6) : (i64, i1, i64) -> i64
      %ins = arith.addi %w#2, %c1 : i64
      %minev = arith.subi %ins, %w#1 : i64
      %ok7 = arith.cmpi sge, %w#5, %minev : i64
      %a6 = llvm.call @t_expect(%a5, %ok7, %c7) : (i64, i1, i64) -> i64
      %gh = llvm.call @cache_get(%hot, %dst, %c0, %c4096) : (i64, !llvm.ptr, i64, i64) -> i64
      %ghn = arith.cmpi eq, %gh, %c4096 : i64
      %ghb = func.call @ct_check(%dst, %hot, %c0, %c4096) : (!llvm.ptr, i64, i64, i64) -> i1
      %ok8 = arith.andi %ghn, %ghb : i1
      %k8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect(%a6, %ok8, %k8) : (i64, i1, i64) -> i64
      %bad = llvm.call @cache_set_policy(%c7) : (i64) -> i64
      %einval = arith.constant -22 : i64
      %k9 = arith.constant 9 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %bad, %einval, %k9) : (i64, i64, i64, i64) -> i64
      func.call @ct_cleanup(%c5) : (i64) -> ()
      %back = llvm.call @cache_set_policy(%c2) : (i64) -> i64
      %pol2 = llvm.call @cache_stat(%c9) : (i64) -> i64
      %k10 = arith.constant 10 : i64
      %k12 = arith.constant 12 : i64
      %a8b = llvm.call @t_expect_eq(%a8, %back, %c0, %k12) : (i64, i64, i64, i64) -> i64
      %a9 = llvm.call @t_expect_eq(%a8b, %pol2, %c2, %k10) : (i64, i64, i64, i64) -> i64
      %rcok = arith.cmpi eq, %rc, %c0 : i64
      %k11 = arith.constant 11 : i64
      %a10 = llvm.call @t_expect(%a9, %rcok, %k11) : (i64, i1, i64) -> i64
      scf.yield %a10 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- W-TinyLFU -----------------------------------------------------------

  // Reads key (a 16-byte get) and fills it from buf on a miss.
  func.func private @ct_touch(%key: i64, %buf: !llvm.ptr, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %g = llvm.call @cache_get(%key, %dst, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
    %miss = arith.cmpi slt, %g, %c0 : i64
    scf.if %miss {
      %p = func.call @ct_put(%key, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    }
    return
  }

  func.func @test_cache_tinylfu() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %sp = llvm.call @cache_set_policy(%c2) : (i64) -> i64
      %pol = llvm.call @cache_stat(%c9) : (i64) -> i64
      %a1 = llvm.call @t_expect_eq(%c0, %sp, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %pol, %c2, %c2) : (i64, i64, i64, i64) -> i64
      %cap = llvm.call @cache_stat(%c6) : (i64) -> i64
      %nh = arith.divui %cap, %c8 : i64
      %ns = arith.muli %cap, %c4 : i64
      // Hot set: 8 rounds of reads, filled on a miss.
      scf.for %r = %c0 to %c8 step %c1 : i64 {
        scf.for %i = %c0 to %nh step %c1 : i64 {
          %k = func.call @ct_key(%c6, %c1, %i) : (i64, i64, i64) -> i64
          func.call @ct_touch(%k, %buf, %dst) : (i64, !llvm.ptr, !llvm.ptr) -> ()
        }
      }
      %rj0 = llvm.call @cache_stat(%c10) : (i64) -> i64
      // Scan of one-hit wonders.
      scf.for %i = %c0 to %ns step %c1 : i64 {
        %k = func.call @ct_key(%c6, %c2, %i) : (i64, i64, i64) -> i64
        func.call @ct_touch(%k, %buf, %dst) : (i64, !llvm.ptr, !llvm.ptr) -> ()
      }
      %rj1 = llvm.call @cache_stat(%c10) : (i64) -> i64
      %kept = scf.for %i = %c0 to %nh step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %k = func.call @ct_key(%c6, %c1, %i) : (i64, i64, i64) -> i64
        %h = func.call @ct_has(%k, %dst) : (i64, !llvm.ptr) -> i64
        %acc1 = arith.addi %acc, %h : i64
        scf.yield %acc1 : i64
      }
      %a3 = llvm.call @t_expect_eq(%a2, %kept, %nh, %c3) : (i64, i64, i64, i64) -> i64
      %rjd = arith.subi %rj1, %rj0 : i64
      %half = arith.divui %ns, %c2 : i64
      %many = arith.cmpi sge, %rjd, %half : i64
      %a4 = llvm.call @t_expect(%a3, %many, %c4) : (i64, i1, i64) -> i64
      // A key read 6 times before its fill wins admission over scan keys.
      %fk = func.call @ct_key(%c6, %c3, %c0) : (i64, i64, i64) -> i64
      scf.for %r = %c0 to %c6 step %c1 : i64 {
        %g = llvm.call @cache_get(%fk, %dst, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
      }
      %pf = func.call @ct_put(%fk, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      scf.for %i = %c0 to %cap step %c1 : i64 {
        %k = func.call @ct_key(%c6, %c4, %i) : (i64, i64, i64) -> i64
        func.call @ct_touch(%k, %buf, %dst) : (i64, !llvm.ptr, !llvm.ptr) -> ()
      }
      %fh = func.call @ct_has(%fk, %dst) : (i64, !llvm.ptr) -> i64
      %a5 = llvm.call @t_expect_eq(%a4, %fh, %c1, %c5) : (i64, i64, i64, i64) -> i64
      %a6 = llvm.call @t_expect_eq(%a5, %pf, %c0, %c6) : (i64, i64, i64, i64) -> i64
      func.call @ct_cleanup(%c6) : (i64) -> ()
      %k7 = arith.constant 7 : i64
      %a7 = llvm.call @t_expect_eq(%a6, %rc, %c0, %k7) : (i64, i64, i64, i64) -> i64
      scf.yield %a7 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- ghost and sketch accounting -----------------------------------------

  func.func @test_cache_ghost() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %t = arith.constant 8 : i64
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %sp = llvm.call @cache_set_policy(%c1) : (i64) -> i64
      %cap = llvm.call @cache_stat(%c6) : (i64) -> i64
      %na = arith.divui %cap, %c2 : i64
      scf.for %i = %c0 to %na step %c1 : i64 {
        %k = func.call @ct_key(%t, %c1, %i) : (i64, i64, i64) -> i64
        %p = func.call @ct_put(%k, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      }
      scf.for %i = %c0 to %cap step %c1 : i64 {
        %k = func.call @ct_key(%t, %c2, %i) : (i64, i64, i64) -> i64
        %p = func.call @ct_put(%k, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      }
      %m0 = llvm.call @cache_stat(%c1) : (i64) -> i64
      %g0 = llvm.call @cache_stat(%c11) : (i64) -> i64
      scf.for %i = %c0 to %na step %c1 : i64 {
        %k = func.call @ct_key(%t, %c1, %i) : (i64, i64, i64) -> i64
        %g = llvm.call @cache_get(%k, %dst, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
      }
      %m1 = llvm.call @cache_stat(%c1) : (i64) -> i64
      %g1 = llvm.call @cache_stat(%c11) : (i64) -> i64
      %md = arith.subi %m1, %m0 : i64
      %gd = arith.subi %g1, %g0 : i64
      %a1 = llvm.call @t_expect_eq(%c0, %sp, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %gd, %md, %c2) : (i64, i64, i64, i64) -> i64
      %quarter = arith.divui %cap, %c4 : i64
      %enough = arith.cmpi uge, %md, %quarter : i64
      %a3 = llvm.call @t_expect(%a2, %enough, %c3) : (i64, i1, i64) -> i64
      // Recurring miss and estimate sum.
      %e0 = llvm.call @cache_stat(%c12) : (i64) -> i64
      %f0 = llvm.call @cache_stat(%c13) : (i64) -> i64
      %kr = func.call @ct_key(%t, %c3, %c0) : (i64, i64, i64) -> i64
      %x1 = llvm.call @cache_get(%kr, %dst, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
      %x2 = llvm.call @cache_get(%kr, %dst, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
      %e1 = llvm.call @cache_stat(%c12) : (i64) -> i64
      %f1 = llvm.call @cache_stat(%c13) : (i64) -> i64
      %fd = arith.subi %f1, %f0 : i64
      %grew = arith.cmpi ugt, %e1, %e0 : i64
      %a4 = llvm.call @t_expect_eq(%a3, %fd, %c1, %c4) : (i64, i64, i64, i64) -> i64
      %a5 = llvm.call @t_expect(%a4, %grew, %c5) : (i64, i1, i64) -> i64
      func.call @ct_cleanup(%t) : (i64) -> ()
      %back = llvm.call @cache_set_policy(%c2) : (i64) -> i64
      %a6 = llvm.call @t_expect_eq(%a5, %back, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %a7 = llvm.call @t_expect_eq(%a6, %rc, %c0, %c7) : (i64, i64, i64, i64) -> i64
      scf.yield %a7 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- duplicate variants ----------------------------------------------------

  func.func @test_cache_dup() -> i64 {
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
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c300 = arith.constant 300 : i64
    %c299 = arith.constant 299 : i64
    %t = arith.constant 9 : i64
    %enoent = arith.constant -2 : i64
    %fa = arith.constant 6148914691236517205 : i64
    %fb = arith.constant -3689348814741910324 : i64
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c300) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c300) : (i64) -> !llvm.ptr
    %d1 = func.call @ct_key(%t, %c0, %c1) : (i64, i64, i64) -> i64
    %d2 = func.call @ct_key(%t, %c0, %c2) : (i64, i64, i64) -> i64
    %res = scf.if %up -> (i64) {
      func.call @ct_fill(%buf, %d1, %c300) : (!llvm.ptr, i64, i64) -> ()
      %p1 = func.call @ct_put(%d1, %buf, %c300, %fa, %fb) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %v0 = llvm.call @cache_stat(%c14) : (i64) -> i64
      %h0 = llvm.call @cache_stat(%c15) : (i64) -> i64
      %n0 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %p2 = func.call @ct_put(%d2, %buf, %c300, %fa, %fb) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %v1 = llvm.call @cache_stat(%c14) : (i64) -> i64
      %n1 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %vd = arith.subi %v1, %v0 : i64
      %a1 = llvm.call @t_expect_eq(%c0, %p1, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %p2, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %vd, %c1, %c3) : (i64, i64, i64, i64) -> i64
      %a4 = llvm.call @t_expect_eq(%a3, %n1, %n0, %c4) : (i64, i64, i64, i64) -> i64
      %g2 = llvm.call @cache_get(%d2, %dst, %c0, %c300) : (i64, !llvm.ptr, i64, i64) -> i64
      %a5 = llvm.call @t_expect_eq(%a4, %g2, %enoent, %c5) : (i64, i64, i64, i64) -> i64
      %gf = func.call @ct_get_fp(%fa, %fb, %dst, %c300) : (i64, i64, !llvm.ptr, i64) -> i64
      %same = func.call @ct_check(%dst, %d1, %c0, %c300) : (!llvm.ptr, i64, i64, i64) -> i1
      %h1 = llvm.call @cache_stat(%c15) : (i64) -> i64
      %hd = arith.subi %h1, %h0 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %gf, %c300, %c6) : (i64, i64, i64, i64) -> i64
      %a7 = llvm.call @t_expect(%a6, %same, %c7) : (i64, i1, i64) -> i64
      %a8 = llvm.call @t_expect_eq(%a7, %hd, %c1, %c8) : (i64, i64, i64, i64) -> i64
      %gl = func.call @ct_get_fp(%fa, %fb, %dst, %c299) : (i64, i64, !llvm.ptr, i64) -> i64
      %gx = func.call @ct_get_fp(%fa, %fa, %dst, %c300) : (i64, i64, !llvm.ptr, i64) -> i64
      %a9 = llvm.call @t_expect_eq(%a8, %gl, %enoent, %c9) : (i64, i64, i64, i64) -> i64
      %k10 = arith.constant 10 : i64
      %a10 = llvm.call @t_expect_eq(%a9, %gx, %enoent, %k10) : (i64, i64, i64, i64) -> i64
      %dr = llvm.call @cache_drop(%d1) : (i64) -> i64
      %ga = func.call @ct_get_fp(%fa, %fb, %dst, %c300) : (i64, i64, !llvm.ptr, i64) -> i64
      %k11 = arith.constant 11 : i64
      %a11 = llvm.call @t_expect_eq(%a10, %ga, %enoent, %k11) : (i64, i64, i64, i64) -> i64
      %p3 = func.call @ct_put(%d2, %buf, %c300, %fa, %fb) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %g3 = llvm.call @cache_get(%d2, %dst, %c0, %c300) : (i64, !llvm.ptr, i64, i64) -> i64
      %k12 = arith.constant 12 : i64
      %k13 = arith.constant 13 : i64
      %a12 = llvm.call @t_expect_eq(%a11, %p3, %c0, %k12) : (i64, i64, i64, i64) -> i64
      %a13 = llvm.call @t_expect_eq(%a12, %g3, %c300, %k13) : (i64, i64, i64, i64) -> i64
      func.call @ct_cleanup(%t) : (i64) -> ()
      scf.yield %a13 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- zero-copy references ---------------------------------------------------

  func.func @test_cache_ref() -> i64 {
    %c0h = arith.constant 0 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c300 = arith.constant 300 : i64
    %t = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %up = func.call @ct_setup() : () -> i1
    %k = func.call @ct_key(%t, %c0, %c1) : (i64, i64, i64) -> i64
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %d = llvm.call @cache_ref_alloc(%c300) : (i64) -> !llvm.ptr
      %dok = llvm.icmp "ne" %d, %null : !llvm.ptr
      %a1 = llvm.call @t_expect(%c0, %dok, %c1) : (i64, i1, i64) -> i64
      %r = scf.if %dok -> (i64) {
        func.call @ct_fill(%d, %k, %c300) : (!llvm.ptr, i64, i64) -> ()
        %p = llvm.call @cache_put_ref(%k, %d, %c0, %c0, %c0h) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %p2 = llvm.call @cache_put_ref(%k, %d, %c0, %c0, %c0h) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %v = llvm.call @cache_get_ref(%k, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
        %l = llvm.load %lp : !llvm.ptr -> i64
        %a2 = llvm.call @t_expect_eq(%a1, %p, %c0, %c2) : (i64, i64, i64, i64) -> i64
        %a3 = llvm.call @t_expect_eq(%a2, %p2, %einval, %c3) : (i64, i64, i64, i64) -> i64
        %same = llvm.icmp "eq" %v, %d : !llvm.ptr
        %a4 = llvm.call @t_expect(%a3, %same, %c4) : (i64, i1, i64) -> i64
        %a5 = llvm.call @t_expect_eq(%a4, %l, %c300, %c5) : (i64, i64, i64, i64) -> i64
        %dr = llvm.call @cache_drop(%k) : (i64) -> i64
        %gone = llvm.call @cache_get_ref(%k, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
        %miss = llvm.icmp "eq" %gone, %null : !llvm.ptr
        %held = func.call @ct_check(%v, %k, %c0, %c300) : (!llvm.ptr, i64, i64, i64) -> i1
        %ok6 = arith.andi %miss, %held : i1
        %a6 = llvm.call @t_expect(%a5, %ok6, %c6) : (i64, i1, i64) -> i64
        %a7 = llvm.call @t_expect_eq(%a6, %dr, %c1, %c7) : (i64, i64, i64, i64) -> i64
        llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
        llvm.call @cache_release(%d) : (!llvm.ptr) -> ()
        scf.yield %a7 : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %c1 : i64
    }
    return %res : i64
  }

  // ---- pins ----------------------------------------------------------------

  func.func @test_cache_pin() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c17 = arith.constant 17 : i64
    %c300 = arith.constant 300 : i64
    %t = arith.constant 11 : i64
    %pin = arith.constant 15360000 : i64
    %far = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c300) : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %sp = llvm.call @cache_set_policy(%c1) : (i64) -> i64
      %k = func.call @ct_key(%t, %c1, %c0) : (i64, i64, i64) -> i64
      %d = llvm.call @cache_ref_alloc(%c300) : (i64) -> !llvm.ptr
      func.call @ct_fill(%d, %k, %c300) : (!llvm.ptr, i64, i64) -> ()
      // Pin field (bits 8-31): 60000 ms.
      %p = llvm.call @cache_put_ref(%k, %d, %c0, %c0, %pin) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      llvm.call @cache_release(%d) : (!llvm.ptr) -> ()
      %cap = llvm.call @cache_stat(%c6) : (i64) -> i64
      %n = arith.muli %cap, %c2 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %ki = func.call @ct_key(%t, %c0, %i) : (i64, i64, i64) -> i64
        %pi = func.call @ct_put(%ki, %buf, %c300, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      }
      %pinned = llvm.call @cache_stat(%c17) : (i64) -> i64
      %v = llvm.call @cache_get_ref(%k, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
      %kept = llvm.icmp "ne" %v, %null : !llvm.ptr
      %same = scf.if %kept -> (i1) {
        %ck = func.call @ct_check(%v, %k, %c0, %c300) : (!llvm.ptr, i64, i64, i64) -> i1
        llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
        scf.yield %ck : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %ended = llvm.call @cache_tick(%far) : (i64) -> i64
      %gone = llvm.call @cache_get_ref(%k, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
      %miss = llvm.icmp "eq" %gone, %null : !llvm.ptr
      %a1 = llvm.call @t_expect_eq(%c0, %p, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect(%a1, %same, %c2) : (i64, i1, i64) -> i64
      %pok = arith.cmpi sge, %pinned, %c1 : i64
      %a3 = llvm.call @t_expect(%a2, %pok, %c3) : (i64, i1, i64) -> i64
      %eok = arith.cmpi sge, %ended, %c1 : i64
      %ok4 = arith.andi %eok, %miss : i1
      %a4 = llvm.call @t_expect(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
      func.call @ct_cleanup(%t) : (i64) -> ()
      %back = llvm.call @cache_set_policy(%c2) : (i64) -> i64
      %a5 = llvm.call @t_expect_eq(%a4, %back, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %s6 = arith.ori %sp, %rc : i64
      %a6 = llvm.call @t_expect_eq(%a5, %s6, %c0, %c6) : (i64, i64, i64, i64) -> i64
      scf.yield %a6 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // A chunk pinned outside the policy, then replaced by a put without a
  // pin, is tracked by the policy again: an expired-pin sweep keeps it and
  // the pinned count stays non-negative (a replacement that kept the
  // pinned segment uncounted was evicted by the sweep and wrapped the
  // shard's count below zero).
  func.func @test_cache_pin_replace() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c17 = arith.constant 17 : i64
    %c300 = arith.constant 300 : i64
    %t = arith.constant 12 : i64
    %pin = arith.constant 15360000 : i64
    %far = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c300) : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %sp = llvm.call @cache_set_policy(%c1) : (i64) -> i64
      %k = func.call @ct_key(%t, %c1, %c0) : (i64, i64, i64) -> i64
      %d = llvm.call @cache_ref_alloc(%c300) : (i64) -> !llvm.ptr
      func.call @ct_fill(%d, %k, %c300) : (!llvm.ptr, i64, i64) -> ()
      %p = llvm.call @cache_put_ref(%k, %d, %c0, %c0, %pin) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      llvm.call @cache_release(%d) : (!llvm.ptr) -> ()
      %cap = llvm.call @cache_stat(%c6) : (i64) -> i64
      %n = arith.muli %cap, %c2 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %ki = func.call @ct_key(%t, %c0, %i) : (i64, i64, i64) -> i64
        %pi = func.call @ct_put(%ki, %buf, %c300, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      }
      %pinned = llvm.call @cache_stat(%c17) : (i64) -> i64
      // The replacement carries no pin.
      func.call @ct_fill(%buf, %k, %c300) : (!llvm.ptr, i64, i64) -> ()
      %p2 = func.call @ct_put(%k, %buf, %c300, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %ended = llvm.call @cache_tick(%far) : (i64) -> i64
      %after = llvm.call @cache_stat(%c17) : (i64) -> i64
      %v = llvm.call @cache_get_ref(%k, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
      %kept = llvm.icmp "ne" %v, %null : !llvm.ptr
      %same = scf.if %kept -> (i1) {
        %ck = func.call @ct_check(%v, %k, %c0, %c300) : (!llvm.ptr, i64, i64, i64) -> i1
        llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
        scf.yield %ck : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %pp = arith.ori %p, %p2 : i64
      %a1 = llvm.call @t_expect_eq(%c0, %pp, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %pok = arith.cmpi sge, %pinned, %c1 : i64
      %a2 = llvm.call @t_expect(%a1, %pok, %c2) : (i64, i1, i64) -> i64
      %a3 = llvm.call @t_expect(%a2, %same, %c3) : (i64, i1, i64) -> i64
      %nonneg = arith.cmpi sge, %after, %c0 : i64
      %a4 = llvm.call @t_expect(%a3, %nonneg, %c4) : (i64, i1, i64) -> i64
      func.call @ct_cleanup(%t) : (i64) -> ()
      %back = llvm.call @cache_set_policy(%c2) : (i64) -> i64
      %s5 = arith.ori %sp, %rc : i64
      %s6 = arith.ori %s5, %back : i64
      %a5 = llvm.call @t_expect_eq(%a4, %s6, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %ev = arith.cmpi sge, %ended, %c0 : i64
      %a6 = llvm.call @t_expect(%a5, %ev, %c6) : (i64, i1, i64) -> i64
      scf.yield %a6 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- shrinking -----------------------------------------------------------

  func.func @test_cache_shrink() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %enoent = arith.constant -2 : i64
    %f3 = arith.constant false
    %up = func.call @ct_setup() : () -> i1
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %rc = llvm.call @cache_reset_capacity() : () -> i64
      %cap0 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %sh0 = llvm.call @cache_stat(%c5) : (i64) -> i64
      %perr = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %rc) -> (i64) : i64 {
        %ki = func.call @ct_key(%c3, %c0, %i) : (i64, i64, i64) -> i64
        func.call @ct_fill(%buf, %ki, %c4096) : (!llvm.ptr, i64, i64) -> ()
        %pi = func.call @ct_put(%ki, %buf, %c4096, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %acc1 = arith.ori %acc, %pi : i64
        scf.yield %acc1 : i64
      }
      %ok2 = arith.cmpi eq, %perr, %c0 : i64
      // Level 2 halves the capacity it finds; a round the store
      // controller resized around (see level 3 below) is repeated, at most
      // 3.  The first round's pages: the 16 chunks were cached then.
      %c18 = arith.constant 18 : i64
      %nsh = llvm.call @cache_stat(%c18) : (i64) -> i64
      %l2:3 = scf.while (%k = %c0, %done = %f3, %pg = %c0) : (i64, i1, i64) -> (i64, i1, i64) {
        %left = arith.cmpi slt, %k, %c3 : i64
        %tr2 = arith.constant true
        %nd = arith.xori %done, %tr2 : i1
        %go = arith.andi %left, %nd : i1
        scf.condition(%go) %k, %done, %pg : i64, i1, i64
      } do {
      ^bb0(%k: i64, %d0: i1, %pg0: i64):
        %capb = llvm.call @cache_stat(%c6) : (i64) -> i64
        %pgk = llvm.call @cache_shrink(%c2) : (i64) -> i64
        %cap1 = llvm.call @cache_stat(%c6) : (i64) -> i64
        %per = arith.divui %capb, %nsh : i64
        %half = arith.shrui %per, %c1 : i64
        %hm = arith.maxui %half, %c2 : i64
        %want1 = arith.muli %hm, %nsh : i64
        %eq = arith.cmpi eq, %cap1, %want1 : i64
        %first = arith.cmpi eq, %k, %c0 : i64
        %pg1 = arith.select %first, %pgk, %pg0 : i64
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1, %eq, %pg1 : i64, i1, i64
      }
      %ok3 = arith.andi %l2#1, %l2#1 : i1
      %ok4 = arith.cmpi sge, %l2#2, %c1 : i64
      %sh1 = llvm.call @cache_stat(%c5) : (i64) -> i64
      %sh0p1 = arith.addi %sh0, %l2#0 : i64
      %ok5 = arith.cmpi eq, %sh1, %sh0p1 : i64
      %gone = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %ki = func.call @ct_key(%c3, %c0, %i) : (i64, i64, i64) -> i64
        %g = llvm.call @cache_get(%ki, %buf, %c0, %c16) : (i64, !llvm.ptr, i64, i64) -> i64
        %miss = arith.cmpi eq, %g, %enoent : i64
        %acc1 = arith.addi %acc, %c1 : i64
        %acc2 = arith.select %miss, %acc1, %acc : i64
        scf.yield %acc2 : i64
      }
      %ok6 = arith.cmpi eq, %gone, %c16 : i64
      %k0 = func.call @ct_key(%c3, %c1, %c0) : (i64, i64, i64) -> i64
      func.call @ct_fill(%buf, %k0, %c16) : (!llvm.ptr, i64, i64) -> ()
      %p0 = func.call @ct_put(%k0, %buf, %c16, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %g0 = llvm.call @cache_get(%k0, %buf, %c0, %c4096) : (i64, !llvm.ptr, i64, i64) -> i64
      %p0ok = arith.cmpi eq, %p0, %c0 : i64
      %g0ok = arith.cmpi eq, %g0, %c16 : i64
      %ok7 = arith.andi %p0ok, %g0ok : i1
      // Level 3 keeps the capacity it finds.  A mounted store's controller
      // (store/ctl.mlir) may resize the cache around the call (its resize
      // waits on the control mutex the shrink holds): such a round is
      // repeated, at most 3.
      %l3:4 = scf.while (%k = %c0, %same = %f3, %pg = %c0, %cp = %c0) : (i64, i1, i64, i64) -> (i64, i1, i64, i64) {
        %left = arith.cmpi slt, %k, %c3 : i64
        %tr3 = arith.constant true
        %nq = arith.xori %same, %tr3 : i1
        %go = arith.andi %left, %nq : i1
        scf.condition(%go) %k, %same, %pg, %cp : i64, i1, i64, i64
      } do {
      ^bb0(%k: i64, %s0: i1, %pg0: i64, %cp0: i64):
        %capb = llvm.call @cache_stat(%c6) : (i64) -> i64
        %pg = llvm.call @cache_shrink(%c3) : (i64) -> i64
        %cpa = llvm.call @cache_stat(%c6) : (i64) -> i64
        %eq = arith.cmpi eq, %cpa, %capb : i64
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1, %eq, %pg, %cpa : i64, i1, i64, i64
      }
      %pages2 = arith.addi %l3#2, %c0 : i64
      %en = llvm.call @cache_stat(%c2) : (i64) -> i64
      %by = llvm.call @cache_stat(%c3) : (i64) -> i64
      %enz = arith.cmpi eq, %en, %c0 : i64
      %byz = arith.cmpi eq, %by, %c0 : i64
      %ok8 = arith.andi %enz, %byz : i1
      %cap2 = arith.addi %l3#3, %c0 : i64
      %ok9 = arith.andi %l3#1, %l3#1 : i1
      %sh2 = llvm.call @cache_stat(%c5) : (i64) -> i64
      %sh0p2 = arith.addi %sh0p1, %l3#0 : i64
      %ok10 = arith.cmpi eq, %sh2, %sh0p2 : i64
      %pages3 = llvm.call @cache_shrink(%c1) : (i64) -> i64
      %cap3 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %sh3 = llvm.call @cache_stat(%c5) : (i64) -> i64
      %p3z = arith.cmpi eq, %pages3, %c0 : i64
      %c3same = arith.cmpi eq, %cap3, %cap2 : i64
      %s3same = arith.cmpi eq, %sh3, %sh2 : i64
      %r11 = arith.andi %p3z, %c3same : i1
      %ok11 = arith.andi %r11, %s3same : i1
      %rr = llvm.call @cache_reset_capacity() : () -> i64
      %cap4 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %rrok = arith.cmpi eq, %rr, %c0 : i64
      %c4same = arith.cmpi eq, %cap4, %cap0 : i64
      %ok12 = arith.andi %rrok, %c4same : i1
      func.call @ct_cleanup(%c3) : (i64) -> ()
      %e12 = arith.constant 12 : i64
      %e11 = arith.constant 11 : i64
      %e10 = arith.constant 10 : i64
      %e9 = arith.constant 9 : i64
      %e8 = arith.constant 8 : i64
      %e7 = arith.constant 7 : i64
      %e6 = arith.constant 6 : i64
      %e5 = arith.constant 5 : i64
      %e4 = arith.constant 4 : i64
      %t12 = arith.select %ok12, %c0, %e12 : i64
      %t11 = arith.select %ok11, %t12, %e11 : i64
      %t10 = arith.select %ok10, %t11, %e10 : i64
      %t9 = arith.select %ok9, %t10, %e9 : i64
      %t8 = arith.select %ok8, %t9, %e8 : i64
      %t7 = arith.select %ok7, %t8, %e7 : i64
      %t6 = arith.select %ok6, %t7, %e6 : i64
      %t5 = arith.select %ok5, %t6, %e5 : i64
      %t4 = arith.select %ok4, %t5, %e4 : i64
      %t3 = arith.select %ok3, %t4, %c3 : i64
      %t2 = arith.select %ok2, %t3, %c2 : i64
      scf.yield %t2 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- parallel ------------------------------------------------------------

  // Length of the chunk stored under key index k.
  func.func private @ct_len(%k: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %m = arith.andi %k, %c7 : i64
    %s = arith.muli %m, %c100 : i64
    %n = arith.addi %s, %c64 : i64
    return %n : i64
  }

  // Worker: arg {index, hits}; returns 0 or a failure code.
  func.func private @ct_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c63 = arith.constant 63 : i64
    %c1024 = arith.constant 1024 : i64
    %iters = arith.constant 5000 : i64
    %golden = arith.constant -7046029254386353131 : i64
    %enoent = arith.constant -2 : i64
    %idx = llvm.load %arg : !llvm.ptr -> i64
    %src = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %i1 = arith.addi %idx, %c1 : i64
    %seed = arith.muli %i1, %golden : i64
    %fin:3 = scf.for %it = %c0 to %iters step %c1 iter_args(%x0 = %seed, %hits = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
      %a = arith.shli %x0, %c13 : i64
      %x1 = arith.xori %x0, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %c = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %c : i64
      %k = arith.andi %x3, %c63 : i64
      %key = func.call @ct_key(%c4, %c0, %k) : (i64, i64, i64) -> i64
      %len = func.call @ct_len(%k) : (i64) -> i64
      %opv = arith.shrui %x3, %c8 : i64
      %op = arith.andi %opv, %c3 : i64
      %isput = arith.cmpi eq, %op, %c0 : i64
      %out:2 = scf.if %isput -> (i64, i64) {
        func.call @ct_fill(%src, %key, %len) : (!llvm.ptr, i64, i64) -> ()
        %p = func.call @ct_put(%key, %src, %len, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %pok = arith.cmpi eq, %p, %c0 : i64
        %e2 = arith.constant 2 : i64
        %e = arith.select %pok, %c0, %e2 : i64
        scf.yield %c0, %e : i64, i64
      } else {
        %ov = arith.shrui %x3, %c16 : i64
        %oq = arith.andi %ov, %c3 : i64
        %off = arith.muli %oq, %c16 : i64
        %g = llvm.call @cache_get(%key, %dst, %off, %c1024) : (i64, !llvm.ptr, i64, i64) -> i64
        %miss = arith.cmpi eq, %g, %enoent : i64
        %r:2 = scf.if %miss -> (i64, i64) {
          scf.yield %c0, %c0 : i64, i64
        } else {
          %want = arith.subi %len, %off : i64
          %nok = arith.cmpi eq, %g, %want : i64
          %bok = scf.if %nok -> (i1) {
            %v = func.call @ct_check(%dst, %key, %off, %g) : (!llvm.ptr, i64, i64, i64) -> i1
            scf.yield %v : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          %e3 = arith.constant 3 : i64
          %e4 = arith.constant 4 : i64
          %eb = arith.select %bok, %c0, %e4 : i64
          %e = arith.select %nok, %eb, %e3 : i64
          scf.yield %c1, %e : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      }
      %hits1 = arith.addi %hits, %out#0 : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %err1 = arith.select %clean, %out#1, %err : i64
      scf.yield %x3, %hits1, %err1 : i64, i64, i64
    }
    %hp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fin#1, %hp : i64, !llvm.ptr
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %fin#2 : i64
  }

  func.func @test_cache_parallel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %up = func.call @ct_setup() : () -> i1
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %n = arith.maxui %ncpu, %c2 : i64
    %ab = arith.muli %n, %c16 : i64
    %tb = arith.muli %n, %c8 : i64
    %args = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %tasks = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %res = scf.if %up -> (i64) {
      %spawnerr = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %ao = arith.muli %i, %c2 : i64
        %ap = llvm.getelementptr %args[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %i, %ap : i64, !llvm.ptr
        %hp = llvm.getelementptr %ap[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %c0, %hp : i64, !llvm.ptr
        %t = work.spawn @ct_worker(%ap) interactive
        %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
        %bad = llvm.icmp "eq" %t, %null : !llvm.ptr
        %acc1 = arith.select %bad, %c2, %acc : i64
        scf.yield %acc1 : i64
      }
      %fin:2 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %spawnerr, %hits = %c0) -> (i64, i64) : i64 {
        %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %live = llvm.icmp "ne" %t, %null : !llvm.ptr
        %r = scf.if %live -> (i64) {
          %j = work.join %t
          scf.yield %j : i64
        } else {
          scf.yield %c0 : i64
        }
        %ao = arith.muli %i, %c2 : i64
        %ap = llvm.getelementptr %args[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %hp = llvm.getelementptr %ap[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %h = llvm.load %hp : !llvm.ptr -> i64
        %hits1 = arith.addi %hits, %h : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %err1 = arith.select %clean, %r, %err : i64
        scf.yield %err1, %hits1 : i64, i64
      }
      func.call @ct_cleanup(%c4) : (i64) -> ()
      %nohits = arith.cmpi eq, %fin#1, %c0 : i64
      %e5 = arith.constant 5 : i64
      %t = arith.select %nohits, %e5, %c0 : i64
      %ok = arith.cmpi eq, %fin#0, %c0 : i64
      %r = arith.select %ok, %t, %fin#0 : i64
      scf.yield %r : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%args) : (!llvm.ptr) -> ()
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    return %res : i64
  }
}
