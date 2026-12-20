// Parallel store data paths (spec §29.5; pardata_test, beside the
// concurrency tests of par_test.mlir): results equal to the serial
// cutoff path, and benches printing serial-cutoff against parallel time
// (best of 3, monotonic_ns, speedup x100).  Against the scratch disk
// "r0store" (tools/verify.sh case store); without it the tests skip.
//
//   par_read        multi-chunk reads (read_chunks / read_runs chunk tasks)
//                   return the written bytes: whole and unaligned ranges,
//                   chunks with delta records, a sparse hole, an object
//                   snapshot read (snap path) after a full overwrite, all
//                   with the chunk cache emptied first
//   par_prefetch    obj_prefetch of a chunk range loads every chunk inside
//                   the size (chunk tasks), none past it; reads equal
//   par_scrub       a mirrored store of 4 shards x 160 extents (3 scrub
//                   blocks each): primaries and second copies damaged on
//                   the device in different blocks and shards, one extent
//                   with both copies damaged; store_scrub (shard tasks,
//                   block tasks, serial repairs) counts exactly the damaged
//                   copies, rewrites the repairable ones and counts the lost
//                   one; every other object reads back; a second scrub
//                   finds only the lost extent (one more lost, nothing
//                   rewritten)
//   par_scrub_bench the serial reference (every extent's copies read and
//                   CRC-checked in turn, as the single-task scrub did)
//                   against store_scrub on the same store
//   par_read_bench  32 one-chunk reads (the serial cutoff) against one
//                   32-chunk read; 32 one-chunk prefetches against one
//                   32-chunk prefetch, on a contiguous object (its chunks
//                   load as runs) and on one whose chunks lie in reverse
//                   order on the device (each chunk loads on its own)
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("pardata test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("pardata test: failed check \00")
  llvm.mlir.global internal constant @m_sb2("pardata scrub: second pass damaged copies \00")
  llvm.mlir.global internal constant @m_sw2("pardata scrub: second pass rewritten \00")
  llvm.mlir.global internal constant @m_sr2("pardata scrub: second pass result \00")
  llvm.mlir.global internal constant @m_sl2("pardata scrub: second pass lost \00")
  llvm.mlir.global internal constant @m_rd("store par read: chunks 32 serial_us \00")
  llvm.mlir.global internal constant @m_pf("store par prefetch: chunks 32 serial_us \00")
  llvm.mlir.global internal constant @m_pfs("store par prefetch scattered: chunks 32 serial_us \00")
  llvm.mlir.global internal constant @m_sc("store par scrub: extents \00")
  llvm.mlir.global internal constant @m_sc2(" serial_us \00")
  llvm.mlir.global internal constant @m_par(" par_us \00")
  llvm.mlir.global internal constant @m_sp(" speedup_x100 \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_prefetch(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @obj_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @cache_stat(i64) -> i64
  llvm.func @store_set_mirror(!llvm.ptr, i64) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_mount(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_scrub(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_read(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @ext_inline(!llvm.ptr) -> i1

  // ---- helpers -------------------------------------------------------------
  // The fresh store on the scratch disk (shards) in *out: 0 | 1 (no disk) |
  // err.
  func.func private @pr_open(%shards: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c1 : i64
    } else {
      %f = llvm.call @stt_fresh(%dev, %shards, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }
  func.func private @pr_skip() -> i64 {
    %why = llvm.mlir.addressof @m_none : !llvm.ptr
    %r = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %r : i64
  }
  func.func private @pr_report(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %code, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%m, %code) : (!llvm.ptr, i64) -> ()
    }
    return %code : i64
  }
  // Drops every chunk of the mount from the chunk cache (keys carry the
  // mount id in bits 52-63, store_api.mlir st_cache_key).
  func.func private @pr_drop(%st: !llvm.ptr) {
    %c52 = arith.constant 52 : i64
    %mask = arith.constant -4503599627370496 : i64
    %mid = layout.load %st, @store::@mount_id : !llvm.ptr -> i64
    %pre = arith.shli %mid, %c52 : i64
    %d = llvm.call @cache_drop_prefix(%mask, %pre) : (i64, i64) -> i64
    return
  }
  // Object of size bytes of content (seed, kind) on shard; its content in
  // *bufp (the caller frees it).
  func.func private @pr_mk(%st: !llvm.ptr, %shard: i64, %size: i64, %seed: i64, %kind: i64, %bufp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %shard, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.store %buf, %bufp : !llvm.ptr, !llvm.ptr
    return %id : i64
  }
  // True when [off, off + len) of object id (read with an empty cache)
  // equals exp[off, off + len).
  func.func private @pr_same(%st: !llvm.ptr, %id: i64, %off: i64, %len: i64, %exp: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    func.call @pr_drop(%st) : (!llvm.ptr) -> ()
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id, %off, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %okn = arith.cmpi eq, %rd, %len : i64
    %ep = llvm.getelementptr %exp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mc = llvm.call @memcmp(%buf, %ep, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %okm = arith.cmpi eq, %mc, %z32 : i32
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r = arith.andi %okn, %okm : i1
    return %r : i1
  }
  // Writes len bytes of content (seed, kind) at off into object id and
  // into its expected image exp.
  func.func private @pr_put(%st: !llvm.ptr, %id: i64, %off: i64, %len: i64, %seed: i64, %kind: i64, %exp: !llvm.ptr) -> i1 {
    %ep = llvm.getelementptr %exp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @stt_fill(%ep, %off, %len, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w = llvm.call @obj_write(%st, %id, %off, %ep, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %r = arith.cmpi eq, %w, %len : i64
    return %r : i1
  }
  func.func private @pr_line(%m: !llvm.ptr, %ts: i64, %tp: i64) {
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %nl = arith.constant 10 : i8
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %us = arith.divui %ts, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_par : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %up = arith.divui %tp, %c1000 : i64
    llvm.call @putu64(%up) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_sp : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %t100 = arith.muli %ts, %c100 : i64
    %tp1 = arith.maxui %tp, %c1 : i64
    %sp = arith.divui %t100, %tp1 : i64
    llvm.call @putu64(%sp) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // ---- par_read ------------------------------------------------------------
  func.func private @par_read_body(%st: !llvm.ptr) -> i64 {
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
    %c100 = arith.constant 100 : i64
    %z32 = arith.constant 0 : i32
    %size = arith.constant 1311497 : i64
    // Room for the sparse extension: size + 200000 + 300.
    %room = arith.constant 1511797 : i64
    %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %id = func.call @pr_mk(%st, %c1, %size, %c7, %c1, %bp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %b0 = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %exp = llvm.call @alloc_zeroed(%room) : (i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%exp, %b0, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%b0) : (!llvm.ptr) -> ()
    %idok = arith.cmpi sgt, %id, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %idok, %c2) : (i64, i1, i64) -> i64
    // Whole object and an unaligned range across 14 chunks.
    %a1 = func.call @pr_same(%st, %id, %c0, %size, %exp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %e1 = llvm.call @t_expect(%e0, %a1, %c3) : (i64, i1, i64) -> i64
    %o2 = arith.constant 70001 : i64
    %l2 = arith.constant 900007 : i64
    %a2 = func.call @pr_same(%st, %id, %o2, %l2, %exp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %e2 = llvm.call @t_expect(%e1, %a2, %c4) : (i64, i1, i64) -> i64
    // Small overwrites become delta records in chunks 3 and 9.
    %d1 = arith.constant 200100 : i64
    %d2 = arith.constant 590000 : i64
    %s1 = arith.constant 501 : i64
    %w1 = func.call @pr_put(%st, %id, %d1, %c100, %s1, %c0, %exp) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i1
    %w2 = func.call @pr_put(%st, %id, %d2, %c100, %s1, %c0, %exp) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i1
    %w12 = arith.andi %w1, %w2 : i1
    %e3 = llvm.call @t_expect(%e2, %w12, %c5) : (i64, i1, i64) -> i64
    %a3 = func.call @pr_same(%st, %id, %c0, %size, %exp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %e4 = llvm.call @t_expect(%e3, %a3, %c6) : (i64, i1, i64) -> i64
    // An object snapshot, then a full overwrite of chunks 0-5: the
    // snapshot reads the old bytes, the object the new ones.
    %snap = llvm.call @obj_snapshot(%st, %id) : (!llvm.ptr, i64) -> i64
    %snok = arith.cmpi sgt, %snap, %c0 : i64
    %e5 = llvm.call @t_expect(%e4, %snok, %c7) : (i64, i1, i64) -> i64
    %old = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %cp2 = llvm.call @memcpy(%old, %exp, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %six = arith.constant 393216 : i64
    %s2 = arith.constant 909 : i64
    %w3 = func.call @pr_put(%st, %id, %c0, %six, %s2, %c1, %exp) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i1
    %e6 = llvm.call @t_expect(%e5, %w3, %c8) : (i64, i1, i64) -> i64
    func.call @pr_drop(%st) : (!llvm.ptr) -> ()
    %sb = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %sr = llvm.call @obj_snapshot_read(%st, %snap, %c0, %sb, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %srn = arith.cmpi eq, %sr, %size : i64
    %smc = llvm.call @memcmp(%sb, %old, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %smok = arith.cmpi eq, %smc, %z32 : i32
    %sok = arith.andi %srn, %smok : i1
    %e7 = llvm.call @t_expect(%e6, %sok, %c9) : (i64, i1, i64) -> i64
    llvm.call @free(%sb) : (!llvm.ptr) -> ()
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %a4 = func.call @pr_same(%st, %id, %c0, %size, %exp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %e8 = llvm.call @t_expect(%e7, %a4, %c10) : (i64, i1, i64) -> i64
    // A write past the end leaves a hole of never-written chunks (zeros).
    %far = arith.constant 1511497 : i64
    %c300 = arith.constant 300 : i64
    %w4 = func.call @pr_put(%st, %id, %far, %c300, %s2, %c0, %exp) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i1
    %c11 = arith.constant 11 : i64
    %e9 = llvm.call @t_expect(%e8, %w4, %c11) : (i64, i1, i64) -> i64
    %hoff = arith.constant 1000000 : i64
    %hlen = arith.subi %room, %hoff : i64
    %a5 = func.call @pr_same(%st, %id, %hoff, %hlen, %exp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
    %c12 = arith.constant 12 : i64
    %e10 = llvm.call @t_expect(%e9, %a5, %c12) : (i64, i1, i64) -> i64
    llvm.call @free(%exp) : (!llvm.ptr) -> ()
    return %e10 : i64
  }
  func.func @test_store_par_read() -> i64 attributes {test.cases = "store", test.timeout_ms = 180000 : i64} {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pr_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %skip = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %skip -> (i64) {
      %s = func.call @pr_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %c0 = arith.constant 0 : i64
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %e = func.call @par_read_body(%st) : (!llvm.ptr) -> i64
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %o : i64
      }
      %rep = func.call @pr_report(%x) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- par_prefetch --------------------------------------------------------
  func.func private @par_prefetch_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c21 = arith.constant 21 : i64
    %c30 = arith.constant 30 : i64
    %size = arith.constant 1311497 : i64
    %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %id = func.call @pr_mk(%st, %c2, %size, %c5, %c1, %bp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %exp = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %idok = arith.cmpi sgt, %id, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %idok, %c2) : (i64, i1, i64) -> i64
    func.call @pr_drop(%st) : (!llvm.ptr) -> ()
    %n0 = llvm.call @cache_stat(%c2) : (i64) -> i64
    // Chunks 0..20 lie inside the size; 21..29 do not.
    %p = llvm.call @obj_prefetch(%st, %id, %c0, %c30) : (!llvm.ptr, i64, i64, i64) -> i64
    %pok = arith.cmpi eq, %p, %c21 : i64
    %e1 = llvm.call @t_expect(%e0, %pok, %c3) : (i64, i1, i64) -> i64
    %n1 = llvm.call @cache_stat(%c2) : (i64) -> i64
    %dn = arith.subi %n1, %n0 : i64
    %nok = arith.cmpi eq, %dn, %c21 : i64
    %e2 = llvm.call @t_expect(%e1, %nok, %c4) : (i64, i1, i64) -> i64
    %h0 = llvm.call @cache_stat(%c0) : (i64) -> i64
    // Read through the cache: every chunk hits.
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %rdok = arith.cmpi eq, %rd, %size : i64
    %ck = llvm.call @stt_check(%buf, %c0, %size, %c5, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ckok = arith.cmpi eq, %ck, %c0 : i64
    %rok = arith.andi %rdok, %ckok : i1
    %e3 = llvm.call @t_expect(%e2, %rok, %c5) : (i64, i1, i64) -> i64
    %h1 = llvm.call @cache_stat(%c0) : (i64) -> i64
    %dh = arith.subi %h1, %h0 : i64
    %hok = arith.cmpi uge, %dh, %c21 : i64
    %e4 = llvm.call @t_expect(%e3, %hok, %c6) : (i64, i1, i64) -> i64
    %past = llvm.call @obj_prefetch(%st, %id, %c30, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    %pastok = arith.cmpi eq, %past, %c0 : i64
    %e5 = llvm.call @t_expect(%e4, %pastok, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%exp) : (!llvm.ptr) -> ()
    return %e5 : i64
  }
  func.func @test_store_par_prefetch() -> i64 attributes {test.cases = "store", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pr_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %skip = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %skip -> (i64) {
      %s = func.call @pr_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %e = func.call @par_prefetch_body(%st) : (!llvm.ptr) -> i64
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %o : i64
      }
      %rep = func.call @pr_report(%x) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- par_read_bench ------------------------------------------------------
  // Best of 3 (ns) with an empty cache: mode 0 32 one-chunk reads, 1 one
  // 32-chunk read, 2 32 one-chunk prefetches, 3 one 32-chunk prefetch.
  func.func private @pr_time(%st: !llvm.ptr, %id: i64, %buf: !llvm.ptr, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %csz = arith.constant 65536 : i64
    %all = arith.constant 2097152 : i64
    %inf = arith.constant -1 : i64
    %best = scf.for %rep = %c0 to %c3 step %c1 iter_args(%b = %inf) -> (i64) : i64 {
      func.call @pr_drop(%st) : (!llvm.ptr) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %mi = arith.index_cast %mode : i64 to index
      scf.index_switch %mi
      case 0 {
        scf.for %c = %c0 to %c32 step %c1 : i64 {
          %off = arith.shli %c, %c16 : i64
          %dst = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x = llvm.call @obj_read(%st, %id, %off, %dst, %csz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        }
        scf.yield
      }
      case 1 {
        %x = llvm.call @obj_read(%st, %id, %c0, %buf, %all) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield
      }
      case 2 {
        scf.for %c = %c0 to %c32 step %c1 : i64 {
          %x = llvm.call @obj_prefetch(%st, %id, %c, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
        }
        scf.yield
      }
      default {
        %x = llvm.call @obj_prefetch(%st, %id, %c0, %c32) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %nb = arith.minui %b, %dt : i64
      scf.yield %nb : i64
    }
    return %best : i64
  }
  func.func private @par_bench_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %all = arith.constant 2097152 : i64
    %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %id = func.call @pr_mk(%st, %c0, %all, %c11, %c1, %bp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %exp = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %idok = arith.cmpi sgt, %id, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %idok, %c2) : (i64, i1, i64) -> i64
    %buf = llvm.call @alloc(%all) : (i64) -> !llvm.ptr
    %ts = func.call @pr_time(%st, %id, %buf, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ck0 = llvm.call @stt_check(%buf, %c0, %all, %c11, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %tp = func.call @pr_time(%st, %id, %buf, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ck1 = llvm.call @stt_check(%buf, %c0, %all, %c11, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %m1 = llvm.mlir.addressof @m_rd : !llvm.ptr
    func.call @pr_line(%m1, %ts, %tp) : (!llvm.ptr, i64, i64) -> ()
    %fs = func.call @pr_time(%st, %id, %buf, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %fp = func.call @pr_time(%st, %id, %buf, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m2 = llvm.mlir.addressof @m_pf : !llvm.ptr
    func.call @pr_line(%m2, %fs, %fp) : (!llvm.ptr, i64, i64) -> ()
    %ck = arith.ori %ck0, %ck1 : i64
    %ckok = arith.cmpi eq, %ck, %c0 : i64
    %e1 = llvm.call @t_expect(%e0, %ckok, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%exp) : (!llvm.ptr) -> ()
    return %e1 : i64
  }
  // An object whose chunks lie on the device in reverse order (chunk 0,
  // then chunks 31 .. 1, each written alone through the segment image), so
  // no two consecutive chunks form a run: obj_prefetch loads each chunk on
  // its own.  After a remount (nothing in a RAM image), 32 one-chunk
  // prefetches against one 32-chunk prefetch; the object reads back.
  // Codes 4-7.  The mount in *out may be replaced.
  func.func private @par_scatter_body(%out: !llvm.ptr, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %z32 = arith.constant 0 : i32
    %csz = arith.constant 65536 : i64
    %all = arith.constant 2097152 : i64
    %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %src = llvm.call @alloc(%all) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%src, %c0, %all, %c12, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st0, %c0, %src, %csz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %idok = arith.cmpi sgt, %id, %c0 : i64
    %e0 = llvm.call @t_expect(%acc, %idok, %c4) : (i64, i1, i64) -> i64
    %ew = scf.for %j = %c0 to %c31 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
      %c = arith.subi %c31, %j : i64
      %off = arith.shli %c, %c16 : i64
      %p = llvm.getelementptr %src[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.call @obj_write(%st0, %id, %off, %p, %csz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %wok = arith.cmpi eq, %w, %csz : i64
      %e2 = llvm.call @t_expect(%e, %wok, %c5) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %t = arith.constant true
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    %e1 = llvm.call @t_expect(%ew, %okm, %c6) : (i64, i1, i64) -> i64
    %r = scf.if %okm -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %buf = llvm.call @alloc(%all) : (i64) -> !llvm.ptr
      %fs = func.call @pr_time(%st, %id, %buf, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %fp = func.call @pr_time(%st, %id, %buf, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %m = llvm.mlir.addressof @m_pfs : !llvm.ptr
      func.call @pr_line(%m, %fs, %fp) : (!llvm.ptr, i64, i64) -> ()
      %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %all) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %cmp = llvm.call @memcmp(%buf, %src, %all) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %rdok = arith.cmpi eq, %rd, %all : i64
      %same = arith.cmpi eq, %cmp, %z32 : i32
      %ok = arith.andi %rdok, %same : i1
      %e2 = llvm.call @t_expect(%e1, %ok, %c7) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %e2 : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return %r : i64
  }
  func.func @test_store_par_read_bench() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pr_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %skip = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %skip -> (i64) {
      %s = func.call @pr_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %e0 = func.call @par_bench_body(%st) : (!llvm.ptr) -> i64
        %e = func.call @par_scatter_body(%out, %e0) : (!llvm.ptr, i64) -> i64
        %t = arith.constant true
        %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %o : i64
      }
      %rep = func.call @pr_report(%x) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- par_scrub -----------------------------------------------------------
  // Creates per objects of size bytes (seed base + index, incompressible)
  // on every shard of a mirrored store; ids[shard * per + j].
  func.func private @sc_build(%st: !llvm.ptr, %per: i64, %size: i64, %ids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %base = arith.constant 3000 : i64
    %m = llvm.call @store_set_mirror(%st, %c1) : (!llvm.ptr, i64) -> i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %e = scf.for %sh = %c0 to %c4 step %c1 iter_args(%err = %m) -> (i64) : i64 {
      %e2 = scf.for %j = %c0 to %per step %c1 iter_args(%err2 = %err) -> (i64) : i64 {
        %slot0 = arith.muli %sh, %per : i64
        %slot = arith.addi %slot0, %j : i64
        %seed = arith.addi %base, %slot : i64
        llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %id = llvm.call @obj_create(%st, %sh, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ip = llvm.getelementptr %ids[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %id, %ip : i64, !llvm.ptr
        %bad = arith.cmpi slt, %id, %c0 : i64
        %none = arith.cmpi eq, %err2, %c0 : i64
        %take = arith.andi %bad, %none : i1
        %e3 = arith.select %take, %id, %err2 : i64
        scf.yield %e3 : i64
      }
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %r = arith.minsi %e, %y : i64
    return %r : i64
  }
  // Device addresses of the primary and second copy of chunk 0 of oid.
  func.func private @sc_copies(%st: !llvm.ptr, %oid: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %sh = layout.load %st, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
    %ko = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %esz = layout.size @extent
    %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = llvm.call @bpt_get(%t, %oid, %c1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %base = layout.load %v, @chunk_val::@base : !llvm.ptr -> i64
    %e = llvm.call @st_ext_get(%sh, %base, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
    return %lba, %mir : i64, i64
  }
  // Flips byte 10 of the copy at device byte address a.
  func.func private @sc_damage(%dev: !llvm.ptr, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c4096 = arith.constant 4096 : i64
    %m = arith.constant -4096 : i64
    %ff = arith.constant -1 : i8
    %blk = arith.andi %a, %m : i64
    %in = arith.subi %a, %blk : i64
    %sec = arith.shrui %blk, %c9 : i64
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %r = llvm.call @blk_dev_rw(%dev, %c0, %sec, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %o = arith.addi %in, %c10 : i64
    %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %nb = arith.xori %b, %ff : i8
    llvm.store %nb, %p : i8, !llvm.ptr
    %w = llvm.call @blk_dev_rw(%dev, %c1, %sec, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %e = arith.minsi %r, %w : i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %x = arith.select %bad, %e, %c0 : i64
    return %x : i64
  }
  // The copies to damage: (object slot, which) with which 0 primary, 1
  // second copy, 2 both; slots in different scrub blocks and shards.
  llvm.mlir.global internal constant @sc_hits(dense<[5, 0, 230, 0, 330, 1, 610, 1, 150, 2]> : tensor<10xi64>) : !llvm.array<10 x i64>
  func.func private @par_scrub_body(%st0: !llvm.ptr, %out: !llvm.ptr) -> i64 {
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
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %per = arith.constant 160 : i64
    %nobj = arith.constant 640 : i64
    %lost = arith.constant 150 : i64
    %size = arith.constant 16384 : i64
    %idb = arith.muli %nobj, %c8 : i64
    %idv = llvm.call @alloc_zeroed(%idb) : (i64) -> !llvm.ptr
    %b = func.call @sc_build(%st0, %per, %size, %idv) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %b0ok = arith.cmpi eq, %b, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %b0ok, %c2) : (i64, i1, i64) -> i64
    // Damage the chosen copies with the store unmounted.
    %hits = llvm.mlir.addressof @sc_hits : !llvm.ptr
    %addrs = llvm.alloca %c10 x i64 : (i64) -> !llvm.ptr
    scf.for %h = %c0 to %c5 step %c1 : i64 {
      %h2 = arith.muli %h, %c2 : i64
      %sp = llvm.getelementptr %hits[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %slot = llvm.load %sp : !llvm.ptr -> i64
      %ip = llvm.getelementptr %idv[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %cp:2 = func.call @sc_copies(%st0, %id) : (!llvm.ptr, i64) -> (i64, i64)
      %ap = llvm.getelementptr %addrs[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cp#0, %ap : i64, !llvm.ptr
      %h21 = arith.addi %h2, %c1 : i64
      %aq = llvm.getelementptr %addrs[%h21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cp#1, %aq : i64, !llvm.ptr
    }
    %dev = layout.load %st0, @store::@dev : !llvm.ptr -> !llvm.ptr
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st0, %t) : (!llvm.ptr, i1) -> i64
    %de = scf.for %h = %c0 to %c5 step %c1 iter_args(%err = %u) -> (i64) : i64 {
      %h2 = arith.muli %h, %c2 : i64
      %h21 = arith.addi %h2, %c1 : i64
      %wp = llvm.getelementptr %hits[%h21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %which = llvm.load %wp : !llvm.ptr -> i64
      %ap = llvm.getelementptr %addrs[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pa = llvm.load %ap : !llvm.ptr -> i64
      %aq = llvm.getelementptr %addrs[%h21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ma = llvm.load %aq : !llvm.ptr -> i64
      %dp = arith.cmpi ne, %which, %c1 : i64
      %dm = arith.cmpi ne, %which, %c0 : i64
      %x = scf.if %dp -> (i64) {
        %y = func.call @sc_damage(%dev, %pa) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %z = scf.if %dm -> (i64) {
        %y = func.call @sc_damage(%dev, %ma) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %e1 = arith.minsi %err, %x : i64
      %e2 = arith.minsi %e1, %z : i64
      scf.yield %e2 : i64
    }
    %nul = llvm.mlir.zero : !llvm.ptr
    llvm.store %nul, %out : !llvm.ptr, !llvm.ptr
    %mnt = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %mok0 = arith.cmpi eq, %de, %c0 : i64
    %mok1 = arith.cmpi eq, %mnt, %c0 : i64
    %mok = arith.andi %mok0, %mok1 : i1
    %e1 = llvm.call @t_expect(%e0, %mok, %c3) : (i64, i1, i64) -> i64
    %st1 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %z1 = llvm.mlir.zero : !llvm.ptr
    %has1 = llvm.icmp "ne" %st1, %z1 : !llvm.ptr
    %mok2 = arith.andi %mok, %has1 : i1
    %r = scf.if %mok2 -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s22 = llvm.call @store_stat(%st, %c22) : (!llvm.ptr, i64) -> i64
      %s23 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
      %s24 = llvm.call @store_stat(%st, %c24) : (!llvm.ptr, i64) -> i64
      %s25 = llvm.call @store_stat(%st, %c25) : (!llvm.ptr, i64) -> i64
      %sc = llvm.call @store_scrub(%st) : (!llvm.ptr) -> i64
      %scok = arith.cmpi eq, %sc, %c0 : i64
      %e2 = llvm.call @t_expect(%e1, %scok, %c4) : (i64, i1, i64) -> i64
      %t22 = llvm.call @store_stat(%st, %c22) : (!llvm.ptr, i64) -> i64
      %t23 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
      %t24 = llvm.call @store_stat(%st, %c24) : (!llvm.ptr, i64) -> i64
      %t25 = llvm.call @store_stat(%st, %c25) : (!llvm.ptr, i64) -> i64
      %d22 = arith.subi %t22, %s22 : i64
      %d23 = arith.subi %t23, %s23 : i64
      %d24 = arith.subi %t24, %s24 : i64
      %d25 = arith.subi %t25, %s25 : i64
      // Every extent scrubbed (the tree nodes are not extents); 6 damaged
      // copies, 4 rewritten, 1 extent lost.
      %k22 = arith.cmpi uge, %d22, %nobj : i64
      %k23 = arith.cmpi eq, %d23, %c6 : i64
      %k24 = arith.cmpi eq, %d24, %c4 : i64
      %k25 = arith.cmpi eq, %d25, %c1 : i64
      %e3 = llvm.call @t_expect(%e2, %k22, %c5) : (i64, i1, i64) -> i64
      %e4 = llvm.call @t_expect(%e3, %k23, %c6) : (i64, i1, i64) -> i64
      %e5 = llvm.call @t_expect(%e4, %k24, %c7) : (i64, i1, i64) -> i64
      %e6 = llvm.call @t_expect(%e5, %k25, %c8) : (i64, i1, i64) -> i64
      // Every object but the lost one reads back.
      %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
      %base = arith.constant 3000 : i64
      %bad = scf.for %j = %c0 to %nobj step %c1 iter_args(%nb = %c0) -> (i64) : i64 {
        %skip = arith.cmpi eq, %j, %lost : i64
        %x = scf.if %skip -> (i64) {
          scf.yield %nb : i64
        } else {
          %ip = llvm.getelementptr %idv[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %id = llvm.load %ip : !llvm.ptr -> i64
          func.call @pr_drop(%st) : (!llvm.ptr) -> ()
          %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %seed = arith.addi %base, %j : i64
          %ck = llvm.call @stt_check(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %okr = arith.cmpi eq, %rd, %size : i64
          %okc = arith.cmpi eq, %ck, %c0 : i64
          %ok = arith.andi %okr, %okc : i1
          %one = arith.constant 1 : i64
          %nb1 = arith.addi %nb, %one : i64
          %y = arith.select %ok, %nb, %nb1 : i64
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %allok = arith.cmpi eq, %bad, %c0 : i64
      %e7 = llvm.call @t_expect(%e6, %allok, %c9) : (i64, i1, i64) -> i64
      // A second scrub finds only the lost extent: one more lost extent,
      // nothing rewritten, its two copies among the damaged copies counted
      // (the counter is shared with reads: background reads of the lost
      // extent, the cleaner's, count its copies too).
      %sc2 = llvm.call @store_scrub(%st) : (!llvm.ptr) -> i64
      %u23 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
      %u24 = llvm.call @store_stat(%st, %c24) : (!llvm.ptr, i64) -> i64
      %u25 = llvm.call @store_stat(%st, %c25) : (!llvm.ptr, i64) -> i64
      %f23 = arith.subi %u23, %t23 : i64
      %f24 = arith.subi %u24, %t24 : i64
      %f25 = arith.subi %u25, %t25 : i64
      %g1 = arith.cmpi uge, %f23, %c2 : i64
      %g2 = arith.cmpi eq, %f24, %c0 : i64
      %g3 = arith.cmpi eq, %sc2, %c0 : i64
      %g4 = arith.cmpi eq, %f25, %c1 : i64
      %g12 = arith.andi %g1, %g2 : i1
      %g34 = arith.andi %g3, %g4 : i1
      %g = arith.andi %g12, %g34 : i1
      %e8 = llvm.call @t_expect(%e7, %g, %c10) : (i64, i1, i64) -> i64
      scf.if %g {
      } else {
        %mb = llvm.mlir.addressof @m_sb2 : !llvm.ptr
        llvm.call @stt_say(%mb, %f23) : (!llvm.ptr, i64) -> ()
        %mw = llvm.mlir.addressof @m_sw2 : !llvm.ptr
        llvm.call @stt_say(%mw, %f24) : (!llvm.ptr, i64) -> ()
        %mr = llvm.mlir.addressof @m_sr2 : !llvm.ptr
        llvm.call @stt_say(%mr, %sc2) : (!llvm.ptr, i64) -> ()
        %ml = llvm.mlir.addressof @m_sl2 : !llvm.ptr
        llvm.call @stt_say(%ml, %f25) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %e8 : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @free(%idv) : (!llvm.ptr) -> ()
    return %r : i64
  }
  func.func @test_store_par_scrub() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pr_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %skip = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %skip -> (i64) {
      %s = func.call @pr_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %e = func.call @par_scrub_body(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %z = llvm.mlir.zero : !llvm.ptr
        %gone = llvm.icmp "eq" %st2, %z : !llvm.ptr
        scf.if %gone {
        } else {
          %t = arith.constant true
          %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
        }
        scf.yield %e : i64
      } else {
        scf.yield %o : i64
      }
      %rep = func.call @pr_report(%x) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }

  // ---- par_scrub_bench -----------------------------------------------------
  // Scan callback: appends the extent's {lba, mirror, stored, crc} (32
  // bytes) to the array of cx {vec, n} (room for every extent).
  func.func private @sb_take(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %inl = llvm.call @ext_inline(%v) : (!llvm.ptr) -> i1
    scf.if %inl {
    } else {
      %vp = llvm.getelementptr %cx[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %vec = llvm.load %vp : !llvm.ptr -> !llvm.ptr
      %np = llvm.getelementptr %cx[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %np : !llvm.ptr -> i64
      %o = arith.muli %n, %c4 : i64
      %lba = layout.load %v, @extent::@lba : !llvm.ptr -> i64
      %mir = layout.load %v, @extent::@mirror : !llvm.ptr -> i64
      %sl = layout.load %v, @extent::@sizes : !llvm.ptr -> i64
      %stored = arith.andi %sl, %m32 : i64
      %cc = layout.load %v, @extent::@codec : !llvm.ptr -> i64
      %want = arith.shrui %cc, %c32 : i64
      %p0 = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %lba, %p0 : i64, !llvm.ptr
      %p1 = llvm.getelementptr %p0[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %mir, %p1 : i64, !llvm.ptr
      %p2 = llvm.getelementptr %p0[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %stored, %p2 : i64, !llvm.ptr
      %p3 = llvm.getelementptr %p0[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %want, %p3 : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np : i64, !llvm.ptr
    }
    return %c0 : i64
  }
  // The serial reference scrub (no repairs): every shard's extents, both
  // copies read and CRC-checked in turn.  Copies that failed.
  func.func private @sb_serial(%st: !llvm.ptr, %vec: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %z32 = arith.constant 0 : i32
    %cmax = arith.constant -1 : i64
    %ns = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
    %cx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %fp = work.fn_addr @sb_take
    %bad = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %ke = layout.constant @TREE_EXT
      %t = layout.addr %sh, @shard::@trees[%ke] : !llvm.ptr
      llvm.store %vec, %cx : !llvm.ptr, !llvm.ptr
      %np = llvm.getelementptr %cx[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %np : i64, !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %sc = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %n = llvm.load %np : !llvm.ptr -> i64
      %b = scf.for %j = %c0 to %n step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %o = arith.muli %j, %c4 : i64
        %p0 = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p2 = llvm.getelementptr %p0[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %stored = llvm.load %p2 : !llvm.ptr -> i64
        %p3 = llvm.getelementptr %p0[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %want = llvm.load %p3 : !llvm.ptr -> i64
        %a2 = scf.for %w = %c0 to %c2 step %c1 iter_args(%a1 = %a) -> (i64) : i64 {
          %pw = llvm.getelementptr %p0[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %addr = llvm.load %pw : !llvm.ptr -> i64
          %has = arith.cmpi ne, %addr, %c0 : i64
          %x = scf.if %has -> (i64) {
            %rd = llvm.call @st_read(%st, %addr, %buf, %stored, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
            %c = algo.crc crc32c %z32, %buf, %stored
            %c64 = arith.extui %c : i32 to i64
            %okc = arith.cmpi eq, %c64, %want : i64
            %okr = arith.cmpi eq, %rd, %c0 : i64
            %ok = arith.andi %okc, %okr : i1
            %one = arith.select %ok, %c0, %c1 : i64
            %y = arith.addi %a1, %one : i64
            scf.yield %y : i64
          } else {
            scf.yield %a1 : i64
          }
          scf.yield %x : i64
        }
        scf.yield %a2 : i64
      }
      scf.yield %b : i64
    }
    return %bad : i64
  }
  func.func private @par_scrub_bench_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %inf = arith.constant -1 : i64
    %per = arith.constant 160 : i64
    %nobj = arith.constant 640 : i64
    %size = arith.constant 16384 : i64
    %idb = arith.muli %nobj, %c8 : i64
    %idv = llvm.call @alloc_zeroed(%idb) : (i64) -> !llvm.ptr
    %b = func.call @sc_build(%st, %per, %size, %idv) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %b, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %bok, %c2) : (i64, i1, i64) -> i64
    // Room for every extent of a shard (objects, plus slack).
    %vb = arith.constant 65536 : i64
    %vec = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %chmax = layout.constant @CHUNK_MAX
    %buf = llvm.call @alloc(%chmax) : (i64) -> !llvm.ptr
    %ts:2 = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bt = %inf, %bb = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %x = func.call @sb_serial(%st, %vec, %buf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %nb = arith.minui %bt, %dt : i64
      %bx = arith.addi %bb, %x : i64
      scf.yield %nb, %bx : i64, i64
    }
    %s22 = llvm.call @store_stat(%st, %c22) : (!llvm.ptr, i64) -> i64
    %s23 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
    %tp:2 = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bt = %inf, %be = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %x = llvm.call @store_scrub(%st) : (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %nb = arith.minui %bt, %dt : i64
      %be2 = arith.minsi %be, %x : i64
      scf.yield %nb, %be2 : i64, i64
    }
    %t22 = llvm.call @store_stat(%st, %c22) : (!llvm.ptr, i64) -> i64
    %t23 = llvm.call @store_stat(%st, %c23) : (!llvm.ptr, i64) -> i64
    %d22 = arith.subi %t22, %s22 : i64
    %ext = arith.divui %d22, %c3 : i64
    %m = llvm.mlir.addressof @m_sc : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ext) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_sc2 : !llvm.ptr
    func.call @pr_line(%m2, %ts#0, %tp#0) : (!llvm.ptr, i64, i64) -> ()
    // Same verdicts: no damaged copy either way.
    %d23 = arith.subi %t23, %s23 : i64
    %clean0 = arith.cmpi eq, %ts#1, %c0 : i64
    %clean1 = arith.cmpi eq, %d23, %c0 : i64
    %clean2 = arith.cmpi eq, %tp#1, %c0 : i64
    %c01 = arith.andi %clean0, %clean1 : i1
    %clean = arith.andi %c01, %clean2 : i1
    %e1 = llvm.call @t_expect(%e0, %clean, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%vec) : (!llvm.ptr) -> ()
    llvm.call @free(%idv) : (!llvm.ptr) -> ()
    return %e1 : i64
  }
  func.func @test_store_par_scrub_bench() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pr_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %skip = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %skip -> (i64) {
      %s = func.call @pr_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %e = func.call @par_scrub_bench_body(%st) : (!llvm.ptr) -> i64
        %t = arith.constant true
        %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %o : i64
      }
      %rep = func.call @pr_report(%x) : (i64) -> i64
      scf.yield %rep : i64
    }
    return %r : i64
  }
}
