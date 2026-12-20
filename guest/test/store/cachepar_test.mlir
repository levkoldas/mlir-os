// Chunk cache concurrency (store/cache.mlir: lock-free hits, striped
// access rings, shard tasks for capacity and policy changes).  Keys carry
// 0xC8 in the top byte, the test number in byte 6 and a group in byte 5.
//
//   cache_lockfree   the shard count is next_pow2(2 x CPUs) (stat 18);
//                    sieve_flag names a resident key's visited word, and a
//                    word set through it spares the key from the next
//                    sweep while unvisited older keys go; then one reader
//                    task per CPU (at least 4) reads 64 shared keys with
//                    cache_get_ref while a writer task replaces them with
//                    new versions and drops some: every hit holds one
//                    whole version of its key (key and version words and
//                    the bytes derived from them), and the hit count
//                    (stat 0) grew by at least the hits seen
//   cache_freq_rings 100 lock-free hits of one resident key reach the
//                    TinyLFU sketch through the access rings: the estimate
//                    sum (stat 12, which drains them) grows by >= 100
//   cache_par_ctl    with 12288 entries (above the parallel cutoff) in a
//                    cache resized to max(32768, 4096 x shards) chunks: cache_drop_prefix of
//                    one group returns exactly its resident keys and leaves
//                    every key of the other group resident; cache_shrink(2)
//                    empties the cache, halves every shard's capacity and
//                    reports the pages; cache_reset_capacity and
//                    cache_set_capacity restore the sizes
//   cache_par_bench  ns per lock-free hit with one task and with one task
//                    per CPU (no lock: the per-task cost should not grow;
//                    also the wall time per hit of all the tasks' hits);
//                    cache_drop_prefix of E entries all in one shard (one
//                    task does the work) against E entries spread over
//                    every shard (shard tasks), E = 256 .. 16384; the
//                    cutoff @CACHE_PAR_ENTRIES comes from these lines
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_hit("cache par: hit tasks \00")
  llvm.mlir.global internal constant @m_hns(" ns_per_hit \00")
  llvm.mlir.global internal constant @m_hw(" wall_ns_per_hit \00")
  llvm.mlir.global internal constant @m_h1(" one_task_ns_per_hit \00")
  llvm.mlir.global internal constant @m_drop("cache par: drop entries \00")
  llvm.mlir.global internal constant @m_one(" one_shard_us \00")
  llvm.mlir.global internal constant @m_all(" all_shards_us \00")
  llvm.mlir.global internal constant @m_sp(" speedup_x100 \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @mix64(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cache_init(i64) -> i64
  llvm.func @cache_get(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @cache_get_ref(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @cache_ref_alloc(i64) -> !llvm.ptr
  llvm.func @cache_put_ref(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @cache_drop(i64) -> i64
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @cache_shrink(i64) -> i64
  llvm.func @cache_reset_capacity() -> i64
  llvm.func @cache_set_capacity(i64) -> i64
  llvm.func @cache_stat(i64) -> i64
  llvm.func @sieve_create(i64) -> !llvm.ptr
  llvm.func @sieve_destroy(!llvm.ptr)
  llvm.func @sieve_access(!llvm.ptr, i64) -> i64
  llvm.func @sieve_flag(!llvm.ptr, i64) -> !llvm.ptr

  // ---- helpers -------------------------------------------------------------

  func.func private @cp_key(%t: i64, %grp: i64, %i: i64) -> i64 {
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %c200 = arith.constant 200 : i64
    %top = arith.shli %c200, %c56 : i64
    %ts = arith.shli %t, %c48 : i64
    %gs = arith.shli %grp, %c40 : i64
    %a = arith.ori %top, %ts : i64
    %b = arith.ori %a, %gs : i64
    %k = arith.ori %b, %i : i64
    return %k : i64
  }
  // Mask and prefix of test t's keys (grp < 0: every group) for
  // cache_drop_prefix.
  func.func private @cp_drop(%t: i64, %grp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c40 = arith.constant 40 : i64
    %m16 = arith.constant 65535 : i64
    %m24 = arith.constant 16777215 : i64
    %all = arith.cmpi slt, %grp, %c0 : i64
    %g = arith.select %all, %c0, %grp : i64
    %bits = arith.select %all, %m16, %m24 : i64
    %c48 = arith.constant 48 : i64
    %sh = arith.select %all, %c48, %c40 : i64
    %mask = arith.shli %bits, %sh : i64
    %prefix = func.call @cp_key(%t, %g, %c0) : (i64, i64, i64) -> i64
    %n = llvm.call @cache_drop_prefix(%mask, %prefix) : (i64, i64) -> i64
    return %n : i64
  }
  // Word j of version v of key's content (word 0 the key, 1 the version).
  func.func private @cp_word(%key: i64, %v: i64, %j: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = arith.constant -7046029254386353131 : i64
    %is0 = arith.cmpi eq, %j, %c0 : i64
    %is1 = arith.cmpi eq, %j, %c1 : i64
    %a = arith.muli %key, %g : i64
    %b = arith.addi %a, %v : i64
    %c = arith.muli %b, %j : i64
    %h = llvm.call @mix64(%c) : (i64) -> i64
    %x = arith.select %is1, %v, %h : i64
    %y = arith.select %is0, %key, %x : i64
    return %y : i64
  }
  // Puts version v of key (n words): 0 | err.
  func.func private @cp_put(%key: i64, %v: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = arith.muli %n, %c8 : i64
    %d = llvm.call @cache_ref_alloc(%len) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      scf.for %j = %c0 to %n step %c1 : i64 {
        %w = func.call @cp_word(%key, %v, %j) : (i64, i64, i64) -> i64
        %p = llvm.getelementptr %d[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %w, %p : i64, !llvm.ptr
      }
      %p = llvm.call @cache_put_ref(%key, %d, %c0, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      llvm.call @cache_release(%d) : (!llvm.ptr) -> ()
      scf.yield %p : i64
    }
    return %r : i64
  }
  // A lock-free read of key: 1 hit holding one whole version, 0 miss,
  // -1 a torn or foreign chunk.
  func.func private @cp_read(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = llvm.call @cache_get_ref(%key, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
    %hit = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %hit -> (i64) {
      %len = llvm.load %lp : !llvm.ptr -> i64
      %n = arith.divui %len, %c8 : i64
      %p1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %ver = llvm.load %p1 : !llvm.ptr -> i64
      %ok = scf.for %j = %c0 to %n step %c1 iter_args(%a = %true) -> (i1) : i64 {
        %p = llvm.getelementptr %v[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %w = llvm.load %p : !llvm.ptr -> i64
        %want = func.call @cp_word(%key, %ver, %j) : (i64, i64, i64) -> i64
        %e = arith.cmpi eq, %w, %want : i64
        %a2 = arith.andi %a, %e : i1
        scf.yield %a2 : i1
      }
      llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
      %x = arith.select %ok, %c1, %cm1 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func private @cp_setup() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1024 = arith.constant 1024 : i64
    %enospc = arith.constant -28 : i64
    %r = llvm.call @cache_init(%c1024) : (i64) -> i64
    %a = arith.cmpi eq, %r, %c0 : i64
    %b = arith.cmpi eq, %r, %enospc : i64
    %ok = arith.ori %a, %b : i1
    return %ok : i1
  }
  func.func private @cp_pow2(%x: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %xm = arith.subi %x, %c1 : i64
    %lz = math.ctlz %xm : i64
    %sh = arith.subi %c64, %lz : i64
    %r = arith.shli %c1, %sh : i64
    return %r : i64
  }
  func.func private @cp_xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // ---- lockfree ------------------------------------------------------------

  // sieve_flag: 0 | failing check.
  func.func private @cp_sieve_flag() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @sieve_create(%c4) : (i64) -> !llvm.ptr
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %ns = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %ns -> (i64) {
      scf.yield %c11 : i64
    } else {
      scf.for %k = %c1 to %c5 step %c1 : i64 {
        %x = llvm.call @sieve_access(%s, %k) : (!llvm.ptr, i64) -> i64
      }
      %c2 = arith.constant 2 : i64
      %f2 = llvm.call @sieve_flag(%s, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %fx = llvm.call @sieve_flag(%s, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
      %h2 = llvm.icmp "ne" %f2, %null : !llvm.ptr
      %nx = llvm.icmp "eq" %fx, %null : !llvm.ptr
      %a0 = arith.andi %h2, %nx : i1
      %e = scf.if %a0 -> (i64) {
        llvm.store %c1, %f2 atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        // Queue (tail first) 1 2* 3 4: inserting 5 evicts 1, inserting 6
        // clears 2's word and evicts 3.
        %x5 = llvm.call @sieve_access(%s, %c5) : (!llvm.ptr, i64) -> i64
        %x6 = llvm.call @sieve_access(%s, %c6) : (!llvm.ptr, i64) -> i64
        %g1 = llvm.call @sieve_flag(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
        %g2 = llvm.call @sieve_flag(%s, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
        %c3 = arith.constant 3 : i64
        %g3 = llvm.call @sieve_flag(%s, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
        %b1 = llvm.icmp "eq" %g1, %null : !llvm.ptr
        %b2 = llvm.icmp "ne" %g2, %null : !llvm.ptr
        %b3 = llvm.icmp "eq" %g3, %null : !llvm.ptr
        %b12 = arith.andi %b1, %b2 : i1
        %all = arith.andi %b12, %b3 : i1
        %y = scf.if %all -> (i64) {
          %w = llvm.load %g2 atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %cleared = arith.cmpi eq, %w, %c0 : i64
          %z = arith.select %cleared, %c0, %c14 : i64
          scf.yield %z : i64
        } else {
          scf.yield %c13 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c12 : i64
      }
      llvm.call @sieve_destroy(%s) : (!llvm.ptr) -> ()
      scf.yield %e : i64
    }
    return %r : i64
  }
  // Reader task: cx {seed, hits, error}; 5000 reads of random shared keys.
  func.func private @cp_reader(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %c5000 = arith.constant 5000 : i64
    %t = arith.constant 1 : i64
    %seed = llvm.load %cx : !llvm.ptr -> i64
    %r:3 = scf.for %i = %c0 to %c5000 step %c1 iter_args(%x = %seed, %h = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %x1 = func.call @cp_xs(%x) : (i64) -> i64
      %ki = arith.andi %x1, %c63 : i64
      %key = func.call @cp_key(%t, %c0, %ki) : (i64, i64, i64) -> i64
      %v = func.call @cp_read(%key) : (i64) -> i64
      %ishit = arith.cmpi eq, %v, %c1 : i64
      %torn = arith.cmpi slt, %v, %c0 : i64
      %hv = arith.extui %ishit : i1 to i64
      %bv = arith.extui %torn : i1 to i64
      %h1 = arith.addi %h, %hv : i64
      %b1 = arith.addi %bad, %bv : i64
      scf.yield %x1, %h1, %b1 : i64, i64, i64
    }
    %hp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#1, %hp : i64, !llvm.ptr
    %bp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#2, %bp : i64, !llvm.ptr
    return %c0 : i64
  }
  // Writer task: 4000 rounds replacing key r % 64 by version r (16 to 64
  // words), dropping key (r / 2) % 64 every 8th round.  0 | put error.
  func.func private @cp_writer(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c63 = arith.constant 63 : i64
    %c4000 = arith.constant 4000 : i64
    %t = arith.constant 1 : i64
    %e = scf.for %r = %c0 to %c4000 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ki = arith.andi %r, %c63 : i64
      %key = func.call @cp_key(%t, %c0, %ki) : (i64, i64, i64) -> i64
      %m = arith.remui %r, %c48 : i64
      %n = arith.addi %m, %c16 : i64
      %p = func.call @cp_put(%key, %r, %n) : (i64, i64, i64) -> i64
      %r7 = arith.andi %r, %c7 : i64
      %drop = arith.cmpi eq, %r7, %c0 : i64
      scf.if %drop {
        %h = arith.shrui %r, %c1 : i64
        %di = arith.andi %h, %c63 : i64
        %dk = func.call @cp_key(%t, %c0, %di) : (i64, i64, i64) -> i64
        %d = llvm.call @cache_drop(%dk) : (i64) -> i64
      }
      %ok = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %ok, %p, %err : i64
      scf.yield %e2 : i64
    }
    return %e : i64
  }
  func.func @test_cache_lockfree() -> i64 attributes {test.cases = "store", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c24 = arith.constant 24 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %up = func.call @cp_setup() : () -> i1
    %r = scf.if %up -> (i64) {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %cg : !llvm.ptr -> i64
      %two = arith.muli %ncpu, %c2 : i64
      %want = func.call @cp_pow2(%two) : (i64) -> i64
      %nsh = llvm.call @cache_stat(%c18) : (i64) -> i64
      %shok = arith.cmpi eq, %nsh, %want : i64
      %sf = func.call @cp_sieve_flag() : () -> i64
      %e0 = arith.select %shok, %sf, %c2 : i64
      %go = arith.cmpi eq, %e0, %c0 : i64
      %res = scf.if %go -> (i64) {
        %t = arith.constant 1 : i64
        // Every shared key resident first.
        %pe = scf.for %i = %c0 to %c64 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
          %key = func.call @cp_key(%t, %c0, %i) : (i64, i64, i64) -> i64
          %p = func.call @cp_put(%key, %c0, %c24) : (i64, i64, i64) -> i64
          %a2 = arith.ori %a, %p : i64
          scf.yield %a2 : i64
        }
        %h0 = llvm.call @cache_stat(%c0) : (i64) -> i64
        %n = arith.maxui %ncpu, %c4 : i64
        %cxb = arith.muli %n, %c24 : i64
        %cxs = llvm.call @alloc(%cxb) : (i64) -> !llvm.ptr
        %tb = arith.muli %n, %c8 : i64
        %tasks = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
        scf.for %i = %c0 to %n step %c1 : i64 {
          %o = arith.muli %i, %c3 : i64
          %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %seed = arith.addi %i, %c63 : i64
          llvm.store %seed, %cx : i64, !llvm.ptr
          %tk = work.spawn @cp_reader(%cx) interactive
          %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
        }
        %wt = work.spawn @cp_writer(%null) interactive
        %we = work.join %wt
        %agg:2 = scf.for %i = %c0 to %n step %c1 iter_args(%h = %c0, %bad = %c0) -> (i64, i64) : i64 {
          %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %tk = llvm.load %tp : !llvm.ptr -> !llvm.ptr
          %j = work.join %tk
          %o = arith.muli %i, %c3 : i64
          %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %hp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %bp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %hv = llvm.load %hp : !llvm.ptr -> i64
          %bv = llvm.load %bp : !llvm.ptr -> i64
          %h1 = arith.addi %h, %hv : i64
          %b1 = arith.addi %bad, %bv : i64
          scf.yield %h1, %b1 : i64, i64
        }
        %h1 = llvm.call @cache_stat(%c0) : (i64) -> i64
        llvm.call @free(%cxs) : (!llvm.ptr) -> ()
        llvm.call @free(%tasks) : (!llvm.ptr) -> ()
        %dn = arith.constant -1 : i64
        %x = func.call @cp_drop(%t, %dn) : (i64, i64) -> i64
        %dh = arith.subi %h1, %h0 : i64
        %c5 = arith.constant 5 : i64
        %c6 = arith.constant 6 : i64
        %c7 = arith.constant 7 : i64
        %c9 = arith.constant 9 : i64
        %okp = arith.cmpi eq, %pe, %c0 : i64
        %okw = arith.cmpi eq, %we, %c0 : i64
        %okb = arith.cmpi eq, %agg#1, %c0 : i64
        %okh = arith.cmpi uge, %dh, %agg#0 : i64
        %some = arith.cmpi ne, %agg#0, %c0 : i64
        %f1 = arith.select %some, %c0, %c9 : i64
        %f2 = arith.select %okh, %f1, %c7 : i64
        %f3 = arith.select %okb, %f2, %c6 : i64
        %f4 = arith.select %okw, %f3, %c5 : i64
        %f5 = arith.select %okp, %f4, %c4 : i64
        scf.yield %f5 : i64
      } else {
        scf.yield %e0 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // ---- freq_rings ----------------------------------------------------------

  func.func @test_cache_freq_rings() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c100 = arith.constant 100 : i64
    %up = func.call @cp_setup() : () -> i1
    %r = scf.if %up -> (i64) {
      %t = arith.constant 2 : i64
      %key = func.call @cp_key(%t, %c0, %c0) : (i64, i64, i64) -> i64
      %p = func.call @cp_put(%key, %c0, %c8) : (i64, i64, i64) -> i64
      %e0 = llvm.call @cache_stat(%c12) : (i64) -> i64
      %hits = scf.for %i = %c0 to %c100 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %v = func.call @cp_read(%key) : (i64) -> i64
        %a1 = arith.addi %a, %v : i64
        scf.yield %a1 : i64
      }
      %e1 = llvm.call @cache_stat(%c12) : (i64) -> i64
      %dn = arith.constant -1 : i64
      %x = func.call @cp_drop(%t, %dn) : (i64, i64) -> i64
      %d = arith.subi %e1, %e0 : i64
      %okp = arith.cmpi eq, %p, %c0 : i64
      %okh = arith.cmpi eq, %hits, %c100 : i64
      %oke = arith.cmpi uge, %d, %c100 : i64
      %f1 = arith.select %oke, %c0, %c4 : i64
      %f2 = arith.select %okh, %f1, %c3 : i64
      %f3 = arith.select %okp, %f2, %c2 : i64
      scf.yield %f3 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // ---- par_ctl -------------------------------------------------------------

  // Resident keys of test t, group g, indices [0, n).
  func.func private @cp_resident(%t: i64, %g: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %key = func.call @cp_key(%t, %g, %i) : (i64, i64, i64) -> i64
      %v = llvm.call @cache_get(%key, %buf, %c0, %c0) : (i64, !llvm.ptr, i64, i64) -> i64
      %hit = arith.cmpi sge, %v, %c0 : i64
      %hv = arith.extui %hit : i1 to i64
      %a1 = arith.addi %a, %hv : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }
  // Puts keys [0, n) of test t, group g (2 words each): errors ored.
  func.func private @cp_fill(%t: i64, %g: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %key = func.call @cp_key(%t, %g, %i) : (i64, i64, i64) -> i64
      %p = func.call @cp_put(%key, %c0, %c2) : (i64, i64, i64) -> i64
      %a1 = arith.ori %a, %p : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }
  func.func @test_cache_par_ctl() -> i64 attributes {test.cases = "store", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c18 = arith.constant 18 : i64
    %na = arith.constant 8192 : i64
    %nb = arith.constant 4096 : i64
    %big0 = arith.constant 32768 : i64
    %up = func.call @cp_setup() : () -> i1
    %r = scf.if %up -> (i64) {
      %t = arith.constant 3 : i64
      %cap0 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %nsh = llvm.call @cache_stat(%c18) : (i64) -> i64
      %c4096 = arith.constant 4096 : i64
      %b4 = arith.muli %nsh, %c4096 : i64
      %big = arith.maxui %b4, %big0 : i64
      %sc = llvm.call @cache_set_capacity(%big) : (i64) -> i64
      %fa = func.call @cp_fill(%t, %c0, %na) : (i64, i64, i64) -> i64
      %fb = func.call @cp_fill(%t, %c1, %nb) : (i64, i64, i64) -> i64
      %ra = func.call @cp_resident(%t, %c0, %na) : (i64, i64, i64) -> i64
      %rb = func.call @cp_resident(%t, %c1, %nb) : (i64, i64, i64) -> i64
      %d = func.call @cp_drop(%t, %c0) : (i64, i64) -> i64
      %ra2 = func.call @cp_resident(%t, %c0, %na) : (i64, i64, i64) -> i64
      %rb2 = func.call @cp_resident(%t, %c1, %nb) : (i64, i64, i64) -> i64
      %e2 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %pages = llvm.call @cache_shrink(%c2) : (i64) -> i64
      %e3 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %cap1 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %rb3 = func.call @cp_resident(%t, %c1, %nb) : (i64, i64, i64) -> i64
      %rr = llvm.call @cache_reset_capacity() : () -> i64
      %cap2 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %sc2 = llvm.call @cache_set_capacity(%cap0) : (i64) -> i64
      %cap3 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %dn = arith.constant -1 : i64
      %x = func.call @cp_drop(%t, %dn) : (i64, i64) -> i64
      // Shard capacity big / nsh, halved after the shrink.
      %per = arith.divui %big, %nsh : i64
      %half = arith.shrui %per, %c1 : i64
      %want1 = arith.muli %half, %nsh : i64
      %want2 = arith.muli %per, %nsh : i64
      %ok1 = arith.cmpi eq, %sc, %c0 : i64
      %fab = arith.ori %fa, %fb : i64
      %ok2 = arith.cmpi eq, %fab, %c0 : i64
      %all = arith.addi %na, %nb : i64
      %rab = arith.addi %ra, %rb : i64
      %ok3 = arith.cmpi eq, %rab, %all : i64
      %ok4 = arith.cmpi eq, %d, %ra : i64
      %ok5 = arith.cmpi eq, %ra2, %c0 : i64
      %ok6 = arith.cmpi eq, %rb2, %rb : i64
      %ok7 = arith.cmpi uge, %e2, %rb : i64
      %ok8 = arith.cmpi eq, %e3, %c0 : i64
      %ok9 = arith.cmpi ugt, %pages, %c0 : i64
      %ok10 = arith.cmpi eq, %cap1, %want1 : i64
      %ok11 = arith.cmpi eq, %rb3, %c0 : i64
      %rrok = arith.cmpi eq, %rr, %c0 : i64
      %c2ok = arith.cmpi eq, %cap2, %want2 : i64
      %ok12 = arith.andi %rrok, %c2ok : i1
      %sc2ok = arith.cmpi eq, %sc2, %c0 : i64
      %c3ok = arith.cmpi eq, %cap3, %cap0 : i64
      %ok13 = arith.andi %sc2ok, %c3ok : i1
      %e13 = arith.constant 13 : i64
      %e12 = arith.constant 12 : i64
      %e11 = arith.constant 11 : i64
      %e10 = arith.constant 10 : i64
      %e9 = arith.constant 9 : i64
      %e8 = arith.constant 8 : i64
      %e7 = arith.constant 7 : i64
      %e5 = arith.constant 5 : i64
      %v13 = arith.select %ok13, %c0, %e13 : i64
      %v12 = arith.select %ok12, %v13, %e12 : i64
      %v11 = arith.select %ok11, %v12, %e11 : i64
      %v10 = arith.select %ok10, %v11, %e10 : i64
      %v9 = arith.select %ok9, %v10, %e9 : i64
      %v8 = arith.select %ok8, %v9, %e8 : i64
      %v7 = arith.select %ok7, %v8, %e7 : i64
      %v6 = arith.select %ok6, %v7, %c6 : i64
      %v5 = arith.select %ok5, %v6, %e5 : i64
      %v4 = arith.select %ok4, %v5, %c4 : i64
      %v3 = arith.select %ok3, %v4, %c3 : i64
      %v2 = arith.select %ok2, %v3, %c2 : i64
      %v1 = arith.select %ok1, %v2, %c1 : i64
      scf.yield %v1 : i64
    } else {
      %c99 = arith.constant 99 : i64
      scf.yield %c99 : i64
    }
    return %r : i64
  }

  // ---- bench ---------------------------------------------------------------

  // Hit task: cx {seed, keys, iterations, ns}.
  func.func private @cp_hitter(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %seed = llvm.load %cx : !llvm.ptr -> i64
    %kp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %keys = llvm.load %kp : !llvm.ptr -> i64
    %ip = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %iters = llvm.load %ip : !llvm.ptr -> i64
    %km = arith.subi %keys, %c1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %x = scf.for %i = %c0 to %iters step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = func.call @cp_xs(%x) : (i64) -> i64
      %ki = arith.andi %x1, %km : i64
      %key = func.call @cp_key(%t, %c0, %ki) : (i64, i64, i64) -> i64
      %v = llvm.call @cache_get_ref(%key, %lp) : (i64, !llvm.ptr) -> !llvm.ptr
      %hit = llvm.icmp "ne" %v, %null : !llvm.ptr
      scf.if %hit {
        llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
      }
      scf.yield %x1 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %np = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dt, %np : i64, !llvm.ptr
    return %c0 : i64
  }
  // ns per hit with n tasks: (the mean of their per-task ns per hit, the
  // wall time from the first spawn to the last join per hit of all).
  func.func private @cp_hits(%n: i64, %keys: i64, %iters: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %cxb = arith.muli %n, %c32 : i64
    %cxs = llvm.call @alloc(%cxb) : (i64) -> !llvm.ptr
    %tb = arith.muli %n, %c8 : i64
    %tasks = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %w0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %c4 : i64
      %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %seed = arith.addi %i, %c32 : i64
      llvm.store %seed, %cx : i64, !llvm.ptr
      %kp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %keys, %kp : i64, !llvm.ptr
      %ip = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %iters, %ip : i64, !llvm.ptr
      %tk = work.spawn @cp_hitter(%cx) interactive
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
    }
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tk = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %j = work.join %tk
      %o = arith.muli %i, %c4 : i64
      %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %np = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %dt = llvm.load %np : !llvm.ptr -> i64
      %a1 = arith.addi %a, %dt : i64
      scf.yield %a1 : i64
    }
    %w1 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    %tot = arith.muli %iters, %n : i64
    %r = arith.divui %sum, %tot : i64
    %wall = arith.subi %w1, %w0 : i64
    %rw = arith.divui %wall, %tot : i64
    return %r, %rw : i64, i64
  }
  // Puts n keys of test 5, group g, all in shard 0 when one (keys whose
  // mix64 & (shards - 1) is 0), else consecutive; errors ored.
  func.func private @cp_fill_shards(%g: i64, %n: i64, %one: i1, %nsh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant 5 : i64
    %true = arith.constant true
    %m = arith.subi %nsh, %c1 : i64
    %r:3 = scf.while (%i = %c0, %k = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %k, %n : i64
      scf.condition(%more) %i, %k, %err : i64, i64, i64
    } do {
    ^bb0(%i: i64, %k: i64, %err: i64):
      %key = func.call @cp_key(%t, %g, %i) : (i64, i64, i64) -> i64
      %h = llvm.call @mix64(%key) : (i64) -> i64
      %s = arith.andi %h, %m : i64
      %in0 = arith.cmpi eq, %s, %c0 : i64
      %nb = arith.xori %one, %true : i1
      %take = arith.ori %in0, %nb : i1
      %x:2 = scf.if %take -> (i64, i64) {
        %p = func.call @cp_put(%key, %c0, %c2) : (i64, i64, i64) -> i64
        %e2 = arith.ori %err, %p : i64
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1, %e2 : i64, i64
      } else {
        scf.yield %k, %err : i64, i64
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %x#0, %x#1 : i64, i64, i64
    }
    return %r#2 : i64
  }
  // ns of cache_drop_prefix of n entries, one shard or all shards; the
  // keys dropped in *dropped.
  func.func private @cp_drop_time(%g: i64, %n: i64, %one: i1, %nsh: i64, %dropped: !llvm.ptr) -> i64 {
    %t = arith.constant 5 : i64
    %e = func.call @cp_fill_shards(%g, %n, %one, %nsh) : (i64, i64, i1, i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %d = func.call @cp_drop(%t, %g) : (i64, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    llvm.store %d, %dropped : i64, !llvm.ptr
    %dt = arith.subi %t1, %t0 : i64
    return %dt : i64
  }
  func.func @test_cache_par_bench() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c18 = arith.constant 18 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c256 = arith.constant 256 : i64
    %c16384 = arith.constant 16384 : i64
    %iters = arith.constant 200000 : i64
    %nl = arith.constant 10 : i8
    %true = arith.constant true
    %false = arith.constant false
    %dp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %up = func.call @cp_setup() : () -> i1
    %r = scf.if %up -> (i64) {
      %cap0 = llvm.call @cache_stat(%c6) : (i64) -> i64
      %nsh = llvm.call @cache_stat(%c18) : (i64) -> i64
      // Every shard can hold twice 16384 entries (the one-shard runs);
      // the drop runs need the shard count (stat 18).
      %known = arith.cmpi sgt, %nsh, %c0 : i64
      %c32768 = arith.constant 32768 : i64
      %big = arith.muli %c32768, %nsh : i64
      %sc = scf.if %known -> (i64) {
        %y = llvm.call @cache_set_capacity(%big) : (i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      // Hits: 256 resident keys.
      %t4 = arith.constant 4 : i64
      %fe = func.call @cp_fill(%t4, %c0, %c256) : (i64, i64, i64) -> i64
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %cg : !llvm.ptr -> i64
      %h1:2 = func.call @cp_hits(%c1, %c256, %iters) : (i64, i64, i64) -> (i64, i64)
      %hn:2 = func.call @cp_hits(%ncpu, %c256, %iters) : (i64, i64, i64) -> (i64, i64)
      %m0 = llvm.mlir.addressof @m_hit : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ncpu) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_hns : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%hn#0) : (i64) -> ()
      %mw = llvm.mlir.addressof @m_hw : !llvm.ptr
      llvm.call @puts(%mw) : (!llvm.ptr) -> ()
      llvm.call @putu64(%hn#1) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_h1 : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%h1#0) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      %dn = arith.constant -1 : i64
      %x = func.call @cp_drop(%t4, %dn) : (i64, i64) -> i64
      // Drops: E = 256, 1024, 4096, 16384 (best of 3 each).
      %nd = arith.select %known, %c4, %c0 : i64
      %bad = scf.for %s = %c0 to %nd step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %two = arith.muli %s, %c2 : i64
        %e = arith.shli %c256, %two : i64
        %best:2 = scf.for %k = %c0 to %c3 step %c1 iter_args(%b1 = %dn, %b2 = %dn) -> (i64, i64) : i64 {
          %g1 = arith.constant 1 : i64
          %g2 = arith.constant 2 : i64
          %t1 = func.call @cp_drop_time(%g1, %e, %true, %nsh, %dp) : (i64, i64, i1, i64, !llvm.ptr) -> i64
          %t2 = func.call @cp_drop_time(%g2, %e, %false, %nsh, %dp) : (i64, i64, i1, i64, !llvm.ptr) -> i64
          %n1 = arith.minui %b1, %t1 : i64
          %n2 = arith.minui %b2, %t2 : i64
          scf.yield %n1, %n2 : i64, i64
        }
        %d2 = llvm.load %dp : !llvm.ptr -> i64
        %m3 = llvm.mlir.addressof @m_drop : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        llvm.call @putu64(%e) : (i64) -> ()
        %m4 = llvm.mlir.addressof @m_one : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        %u1 = arith.divui %best#0, %c1000 : i64
        llvm.call @putu64(%u1) : (i64) -> ()
        %m5 = llvm.mlir.addressof @m_all : !llvm.ptr
        llvm.call @puts(%m5) : (!llvm.ptr) -> ()
        %u2 = arith.divui %best#1, %c1000 : i64
        llvm.call @putu64(%u2) : (i64) -> ()
        %m6 = llvm.mlir.addressof @m_sp : !llvm.ptr
        llvm.call @puts(%m6) : (!llvm.ptr) -> ()
        %t100 = arith.muli %best#0, %c100 : i64
        %b21 = arith.maxui %best#1, %c1 : i64
        %sp = arith.divui %t100, %b21 : i64
        llvm.call @putu64(%sp) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %all = arith.cmpi eq, %d2, %e : i64
        %acc1 = arith.select %all, %acc, %c3 : i64
        scf.yield %acc1 : i64
      }
      %sc2 = scf.if %known -> (i64) {
        %y = llvm.call @cache_set_capacity(%cap0) : (i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %ok1 = arith.cmpi eq, %sc, %c0 : i64
      %ok2 = arith.cmpi eq, %fe, %c0 : i64
      %ok3 = arith.cmpi eq, %sc2, %c0 : i64
      %v3 = arith.select %ok3, %bad, %c4 : i64
      %v2 = arith.select %ok2, %v3, %c2 : i64
      %v1 = arith.select %ok1, %v2, %c1 : i64
      scf.yield %v1 : i64
    } else {
      %c99 = arith.constant 99 : i64
      scf.yield %c99 : i64
    }
    return %r : i64
  }
}
