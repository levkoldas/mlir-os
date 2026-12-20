// Parallel background and scan paths of the store (spec §29.5) against the
// scratch disk "r0store" (tools/cases/store.sh); without it the tests
// skip.  Results equal the serial algorithm's; the benches print the time
// of each parallel operation (the serial reference is the same test built
// with the operation's grain at its whole range, which runs it in the
// caller: the cutoffs in guest/layout/store.mlir and tcol.mlir record both).
//
//   dict_par       4 shards of 40 compressible 64 KiB objects: the test
//                  takes the first @DICT_SAMPLES plain extents in shard
//                  order itself (one whole-tree scan per shard), decodes
//                  and packs their prefixes and trains with zdict_train;
//                  store_dict_train (per-shard batched scans, parallel
//                  decode into slots, packing by prefix sums) registers
//                  exactly those dictionary bytes
//   dict_par_bench on that store, median of 3 rounds: the test's serial
//                  sampling (one task: scans, decodes, packing),
//                  store_dict_sample (the same samples, parallel), the
//                  test's zdict_train, and store_dict_train (parallel
//                  sampling, the same zdict_train, the registration)
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("dictpar test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("dictpar test: failed check \00")
  llvm.mlir.global internal constant @m_dict("store dict par: extents 160 serial_sampling_us \00")
  llvm.mlir.global internal constant @m_dp(" par_sampling_us \00")
  llvm.mlir.global internal constant @m_dz(" zdict_us \00")
  llvm.mlir.global internal constant @m_dt(" train_us \00")
  llvm.func @alloc(i64) -> !llvm.ptr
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
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_dict_sample(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @store_dict_train(!llvm.ptr) -> i64
  llvm.func @st_dict_get(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @zdict_train(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @extent_load(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  // ---- helpers -------------------------------------------------------------
  // A fresh store of `shards` on the scratch disk in *out: 0 | 1 (no disk) |
  // err.
  func.func private @pm_open(%shards: i64, %out: !llvm.ptr) -> i64 {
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
  func.func private @pm_skip() -> i64 {
    %why = llvm.mlir.addressof @m_none : !llvm.ptr
    %r = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %r : i64
  }
  func.func private @pm_done(%st: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
    %bad = arith.cmpi ne, %code, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%m, %code) : (!llvm.ptr, i64) -> ()
    }
    return %code : i64
  }
  // Drops every chunk of the mount from the chunk cache.
  func.func private @pm_drop(%st: !llvm.ptr) {
    %c52 = arith.constant 52 : i64
    %mask = arith.constant -4503599627370496 : i64
    %mid = layout.load %st, @store::@mount_id : !llvm.ptr -> i64
    %pre = arith.shli %mid, %c52 : i64
    %d = llvm.call @cache_drop_prefix(%mask, %pre) : (i64, i64) -> i64
    return
  }
  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }
  // ---- dict ----------------------------------------------------------------
  // 40 compressible 64 KiB objects on each of the 4 shards.
  func.func private @dict_fill(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c40 = arith.constant 40 : i64
    %c64k = arith.constant 65536 : i64
    %buf = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
    %e = scf.for %s = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e2 = scf.for %i = %c0 to %c40 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %s40 = arith.muli %s, %c40 : i64
        %seed0 = arith.addi %s40, %i : i64
        %c1000 = arith.constant 1000 : i64
        %seed = arith.addi %seed0, %c1000 : i64
        llvm.call @stt_fill(%buf, %c0, %c64k, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %id = llvm.call @obj_create(%st, %s, %buf, %c64k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %id, %c0 : i64
        %a2 = arith.select %bad, %id, %a : i64
        scf.yield %a2 : i64
      }
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e : i64
  }
  // Whole-tree scan callback: {vec, n, cap} of (eid, descriptor) of plain
  // extents.
  func.func private @cb_plain(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %vec = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %cc = layout.load %v, @extent::@codec : !llvm.ptr -> i64
    %kd = layout.constant @EXT_DELTA
    %kp = layout.constant @EXT_PINNED
    %kdp = arith.ori %kd, %kp : i64
    %fl = arith.andi %cc, %kdp : i64
    %plain = arith.cmpi eq, %fl, %c0 : i64
    %room = arith.cmpi ult, %n, %cap : i64
    %take = arith.andi %plain, %room : i1
    scf.if %take {
      %esz = layout.size @victim_ext
      %o = arith.muli %n, %esz : i64
      %e = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eid = layout.load %k, @okey::@k0 : !llvm.ptr -> i64
      layout.store %eid, %e, @victim_ext::@eid : i64, !llvm.ptr
      %dd = layout.addr %e, @victim_ext::@desc : !llvm.ptr
      %dsz = layout.size @extent
      %m = llvm.call @memcpy(%dd, %v, %dsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np : i64, !llvm.ptr
    }
    %n2 = llvm.load %np : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n2, %cap : i64
    %r = arith.extui %full : i1 to i64
    return %r : i64
  }
  // The dictionary the serial algorithm trains (id 1) into dict: its
  // length; times[0] = ns of the sampling (scans, decodes, packing),
  // times[1] = ns of zdict_train.
  func.func private @dict_expect(%st: !llvm.ptr, %dict: !llvm.ptr, %times: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %cmax = arith.constant -1 : i64
    %ksm = layout.constant @DICT_SAMPLES
    %ksb = layout.constant @DICT_SAMPLE_BYTES
    %kcap = layout.constant @DICT_CAP
    %chmax = layout.constant @CHUNK_MAX
    %vsz = layout.size @victim_ext
    %vb = arith.muli %ksm, %vsz : i64
    %vec = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %shards = llvm.alloca %ksm x i64 : (i64) -> !llvm.ptr
    %cx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %vec, %cx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %np : i64, !llvm.ptr
    llvm.store %ksm, %cp : i64, !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %ns = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
    %fp = work.fn_addr @cb_plain
    %ke = layout.constant @TREE_EXT
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %b = llvm.load %np : !llvm.ptr -> i64
      %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %t = layout.addr %sh, @shard::@trees[%ke] : !llvm.ptr
      %more = arith.cmpi ult, %b, %ksm : i64
      scf.if %more {
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %x = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      }
      %a = llvm.load %np : !llvm.ptr -> i64
      scf.for %j = %b to %a step %c1 : i64 {
        %sp = func.call @at(%shards, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %i, %sp : i64, !llvm.ptr
      }
    }
    %n = llvm.load %np : !llvm.ptr -> i64
    %sb = arith.muli %ksm, %ksb : i64
    %samples = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %sizes = llvm.alloca %ksm x i64 : (i64) -> !llvm.ptr
    %chunk = llvm.call @alloc(%chmax) : (i64) -> !llvm.ptr
    %fill:2 = scf.for %j = %c0 to %n step %c1 iter_args(%k = %c0, %off = %c0) -> (i64, i64) : i64 {
      %o = arith.muli %j, %vsz : i64
      %e = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eid = layout.load %e, @victim_ext::@eid : !llvm.ptr -> i64
      %dd = layout.addr %e, @victim_ext::@desc : !llvm.ptr
      %sp = func.call @at(%shards, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %shard = llvm.load %sp : !llvm.ptr -> i64
      %l = llvm.call @extent_load(%st, %shard, %eid, %dd, %chunk) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %got = arith.cmpi sge, %l, %c8 : i64
      %res:2 = scf.if %got -> (i64, i64) {
        %take = arith.minui %l, %ksb : i64
        %dst = llvm.getelementptr %samples[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%dst, %chunk, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %zp = func.call @at(%sizes, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %take, %zp : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        %o1 = arith.addi %off, %take : i64
        scf.yield %k1, %o1 : i64, i64
      } else {
        scf.yield %k, %off : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dl = llvm.call @zdict_train(%samples, %sizes, %fill#0, %dict, %kcap, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %d01 = arith.subi %t1, %t0 : i64
    %d12 = arith.subi %t2, %t1 : i64
    llvm.store %d01, %times : i64, !llvm.ptr
    %tp1 = func.call @at(%times, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %d12, %tp1 : i64, !llvm.ptr
    llvm.call @free(%vec) : (!llvm.ptr) -> ()
    llvm.call @free(%samples) : (!llvm.ptr) -> ()
    llvm.call @free(%chunk) : (!llvm.ptr) -> ()
    return %dl : i64
  }
  func.func private @dict_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %f = func.call @dict_fill(%st) : (!llvm.ptr) -> i64
    %fok = arith.cmpi eq, %f, %c0 : i64
    %a1 = llvm.call @t_expect(%c0, %fok, %c2) : (i64, i1, i64) -> i64
    %kcap = layout.constant @DICT_CAP
    %want = llvm.call @alloc(%kcap) : (i64) -> !llvm.ptr
    %times = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %wl = func.call @dict_expect(%st, %want, %times) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %id = llvm.call @store_dict_train(%st) : (!llvm.ptr) -> i64
    %idok = arith.cmpi eq, %id, %c1 : i64
    %a2 = llvm.call @t_expect(%a1, %idok, %c3) : (i64, i1, i64) -> i64
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %lp : i64, !llvm.ptr
    %d = llvm.call @st_dict_get(%st, %c1, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %dl = llvm.load %lp : !llvm.ptr -> i64
    %has = llvm.icmp "ne" %d, %null : !llvm.ptr
    %wpos = arith.cmpi sgt, %wl, %c0 : i64
    %leq = arith.cmpi eq, %dl, %wl : i64
    %h1 = arith.andi %has, %wpos : i1
    %h2 = arith.andi %h1, %leq : i1
    %same = scf.if %h2 -> (i1) {
      %mc = llvm.call @memcmp(%d, %want, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %mc, %z32 : i32
      scf.yield %e : i1
    } else {
      %ff = arith.constant false
      scf.yield %ff : i1
    }
    %a3 = llvm.call @t_expect(%a2, %same, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    %r = func.call @pm_done(%st, %a3) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func @test_store_dict_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 240000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pm_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %none = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %none -> (i64) {
      %s = func.call @pm_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %y = func.call @dict_body(%st) : (!llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        %c9 = arith.constant 9 : i64
        scf.yield %c9 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @median3(%a: i64, %b: i64, %c: i64) -> i64 {
    %lo = arith.minui %a, %b : i64
    %hi = arith.maxui %a, %b : i64
    %m0 = arith.minui %hi, %c : i64
    %m = arith.maxui %lo, %m0 : i64
    return %m : i64
  }
  // One round: (serial sampling ns, zdict_train ns, store_dict_train ns,
  // its result, store_dict_sample ns).  Every timed step starts with the
  // store's chunks dropped from the cache.
  func.func private @dict_round(%st: !llvm.ptr, %dict: !llvm.ptr) -> (i64, i64, i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %times = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    func.call @pm_drop(%st) : (!llvm.ptr) -> ()
    %wl = func.call @dict_expect(%st, %dict, %times) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    func.call @pm_drop(%st) : (!llvm.ptr) -> ()
    %ksm = layout.constant @DICT_SAMPLES
    %ksb = layout.constant @DICT_SAMPLE_BYTES
    %sb = arith.muli %ksm, %ksb : i64
    %smp = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %szs = llvm.alloca %ksm x i64 : (i64) -> !llvm.ptr
    %s0 = llvm.call @monotonic_ns() : () -> i64
    %nk = llvm.call @store_dict_sample(%st, %smp, %szs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %s1 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @free(%smp) : (!llvm.ptr) -> ()
    %tsp = arith.subi %s1, %s0 : i64
    func.call @pm_drop(%st) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %id = llvm.call @store_dict_train(%st) : (!llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %ts = llvm.load %times : !llvm.ptr -> i64
    %tp1 = func.call @at(%times, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %tz = llvm.load %tp1 : !llvm.ptr -> i64
    %tt = arith.subi %t1, %t0 : i64
    return %ts, %tz, %tt, %id, %tsp : i64, i64, i64, i64, i64
  }
  func.func @test_store_dict_par_bench() -> i64 attributes {test.cases = "store", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1000 = arith.constant 1000 : i64
    %nl = arith.constant 10 : i8
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = func.call @pm_open(%c4, %out) : (i64, !llvm.ptr) -> i64
    %none = arith.cmpi eq, %o, %c1 : i64
    %r = scf.if %none -> (i64) {
      %s = func.call @pm_skip() : () -> i64
      scf.yield %s : i64
    } else {
      %ok = arith.cmpi eq, %o, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f = func.call @dict_fill(%st) : (!llvm.ptr) -> i64
        %kcap = layout.constant @DICT_CAP
        %dict = llvm.call @alloc(%kcap) : (i64) -> !llvm.ptr
        %a:5 = func.call @dict_round(%st, %dict) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64, i64)
        %b:5 = func.call @dict_round(%st, %dict) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64, i64)
        %c:5 = func.call @dict_round(%st, %dict) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64, i64)
        llvm.call @free(%dict) : (!llvm.ptr) -> ()
        %ms = func.call @median3(%a#0, %b#0, %c#0) : (i64, i64, i64) -> i64
        %mz = func.call @median3(%a#1, %b#1, %c#1) : (i64, i64, i64) -> i64
        %mt = func.call @median3(%a#2, %b#2, %c#2) : (i64, i64, i64) -> i64
        %mp = func.call @median3(%a#4, %b#4, %c#4) : (i64, i64, i64) -> i64
        %m = llvm.mlir.addressof @m_dict : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %us = arith.divui %ms, %c1000 : i64
        llvm.call @putu64(%us) : (i64) -> ()
        %mps = llvm.mlir.addressof @m_dp : !llvm.ptr
        llvm.call @puts(%mps) : (!llvm.ptr) -> ()
        %up = arith.divui %mp, %c1000 : i64
        llvm.call @putu64(%up) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_dz : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %uz = arith.divui %mz, %c1000 : i64
        llvm.call @putu64(%uz) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_dt : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        %ut = arith.divui %mt, %c1000 : i64
        llvm.call @putu64(%ut) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %okf = arith.cmpi eq, %f, %c0 : i64
        %o1 = arith.cmpi eq, %a#3, %c1 : i64
        %o2 = arith.cmpi eq, %b#3, %c2 : i64
        %o3 = arith.cmpi eq, %c#3, %c3 : i64
        %o12 = arith.andi %o1, %o2 : i1
        %o123 = arith.andi %o12, %o3 : i1
        %okb = arith.andi %okf, %o123 : i1
        %a1 = llvm.call @t_expect(%c0, %okb, %c2) : (i64, i1, i64) -> i64
        %y = func.call @pm_done(%st, %a1) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %c9 = arith.constant 9 : i64
        scf.yield %c9 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
}
