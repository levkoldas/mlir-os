// Write-path codec choice (guest/store/codec.mlir) on a fresh one-shard
// store of the r0store disk.
//
// test_store_codec_model:
//   slow device (store_set_codec_dev 10^6 ns per KiB): a 2 MiB
//     compressible object is compressed chunk by chunk: every option is
//     explored at least twice (store_stat 27-29 >= 2 each), no chunk is
//     stored raw by cost (30), fewer bytes are stored than written (8 vs
//     7), the encode CPU is accounted (32 > 0) and the device cost in use
//     is the fixed one (33);
//   fast device (1 ns per KiB): the next 2 MiB compressible object is
//     stored raw by the cost model without attempts except the scheduled
//     probes (30 grows by at least 30 of its 32 chunks, 31 by at most 2,
//     20 by as much as 30);
//   incompressible bytes: 1 MiB of random bytes is stored raw untried (20
//     grows by its 16 chunks) and leaves the model's counters (27-31)
//     alone;
//   `auto` (0) returns to the measured device cost (33 > 0, not the fixed
//     values); every object reads back exactly.
//
// test_store_codec_charge (CPU accounting, spec 5.1):
//   a writer working for its own job (sched_job_new / sched_job_switch)
//     creates a 4 MiB compressible object on a slow device: its 64 chunks
//     are prepared by parallel chunk tasks (store_stat 35 grows when more
//     than one CPU is online) and the job is billed at least the encode
//     CPU the store measured for the write (store_stat 32), helpers
//     included;
//   with cold age 0, a cleaner run by the test task (working for a second
//     job, at most two victim segments) recompresses raw-written extents in
//     segments holding deleted objects (2 MiB, then 8 pairs of 256 KiB
//     objects of which one is deleted): the volume's maintenance job
//     (store_stat 34) is billed more than the calling job, which only
//     waited.  Prints the write's and the cleaning's milliseconds, the
//     maintenance job's CPU milliseconds and the extents recompressed: on
//     the loaded verify host the cleaning took 110-195 s of which 11-15 s
//     CPU (the rest device waits, the same on opt without this branch), so
//     the watchdog allows 600 s.
//
// test_store_dict_similar (similarity grouping, spec §14.2 [D22]): with
//   dictionary 1 trained on data family A and the current dictionary 2 on
//   family B (A deleted meanwhile), dictionary 1 compresses new A data
//   smaller than dictionary 2, and the cleaner's cold recompression of new
//   A chunks picks dictionary 1 by sketch similarity (store_stat 36 grows);
//   the data reads back exactly.
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("codec test: failed check \00")
  llvm.mlir.global internal constant @m_chw("store codec charge: write ms \00")
  llvm.mlir.global internal constant @m_chc("store codec charge: clean ms \00")
  llvm.mlir.global internal constant @m_chp("store codec charge: maintenance cpu ms \00")
  llvm.mlir.global internal constant @m_chr("store codec charge: extents recompressed \00")
  llvm.func @monotonic_ns() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_set_codec_dev(!llvm.ptr, i64)
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @store_clean(!llvm.ptr, i64) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_set_cold_age(!llvm.ptr, i64)
  llvm.func @sched_job_new() -> !llvm.ptr
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_stat(!llvm.ptr, i64) -> i64
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @sched_online_count() -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @store_dict_train(!llvm.ptr) -> i64
  llvm.func @store_dict_current(!llvm.ptr) -> i64
  llvm.func @st_dict_get(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  // store_stat 20 and 27..33 into out[0..8).
  func.func private @snap(%st: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %first = arith.cmpi eq, %i, %c0 : i64
      %k1 = arith.addi %c26, %i : i64
      %k = arith.select %first, %c20, %k1 : i64
      %v = llvm.call @store_stat(%st, %k) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return
  }
  // b[i] - a[i].
  func.func private @delta(%a: !llvm.ptr, %b: !llvm.ptr, %i: i64) -> i64 {
    %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.load %pa : !llvm.ptr -> i64
    %y = llvm.load %pb : !llvm.ptr -> i64
    %d = arith.subi %y, %x : i64
    return %d : i64
  }
  // A new object of size bytes of content (seed, kind) on shard 0.
  func.func private @mk(%st: !llvm.ptr, %size: i64, %seed: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // True when object id reads back as size bytes of (seed, kind).
  func.func private @same(%st: !llvm.ptr, %id: i64, %size: i64, %seed: i64, %kind: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %n = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @stt_check(%buf, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.cmpi eq, %n, %size : i64
    %b = arith.cmpi eq, %ck, %c0 : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @test_store_codec_model() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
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
      %okf = arith.cmpi eq, %f, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %okf, %c1) : (i64, i1, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s0 = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      %s1 = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      %s2 = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      %s3 = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      %mib2 = arith.constant 2097152 : i64
      %mib1 = arith.constant 1048576 : i64
      %seedA = arith.constant 91 : i64
      %seedB = arith.constant 92 : i64
      %seedC = arith.constant 93 : i64
      // Slow device: compression always pays.
      %slow = arith.constant 1000000 : i64
      llvm.call @store_set_codec_dev(%st, %slow) : (!llvm.ptr, i64) -> ()
      func.call @snap(%st, %s0) : (!llvm.ptr, !llvm.ptr) -> ()
      %k7 = arith.constant 7 : i64
      %k8 = arith.constant 8 : i64
      %lg0 = llvm.call @store_stat(%st, %k7) : (!llvm.ptr, i64) -> i64
      %sb0 = llvm.call @store_stat(%st, %k8) : (!llvm.ptr, i64) -> i64
      %ida = func.call @mk(%st, %mib2, %seedA, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @snap(%st, %s1) : (!llvm.ptr, !llvm.ptr) -> ()
      %lg1 = llvm.call @store_stat(%st, %k7) : (!llvm.ptr, i64) -> i64
      %sb1 = llvm.call @store_stat(%st, %k8) : (!llvm.ptr, i64) -> i64
      %dl = arith.subi %lg1, %lg0 : i64
      %ds = arith.subi %sb1, %sb0 : i64
      %lz = func.call @delta(%s0, %s1, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %hc = func.call @delta(%s0, %s1, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %zs = func.call @delta(%s0, %s1, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %rc = func.call @delta(%s0, %s1, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %cpu = func.call @delta(%s0, %s1, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %d33p = llvm.getelementptr %s1[7] : (!llvm.ptr) -> !llvm.ptr, i64
      %d33 = llvm.load %d33p : !llvm.ptr -> i64
      %e1 = arith.cmpi sge, %lz, %c2 : i64
      %e2 = arith.cmpi sge, %hc, %c2 : i64
      %e3 = arith.cmpi sge, %zs, %c2 : i64
      %e4 = arith.cmpi eq, %rc, %c0 : i64
      %e5 = arith.cmpi ult, %ds, %dl : i64
      %e6 = arith.cmpi sgt, %cpu, %c0 : i64
      %e7 = arith.cmpi eq, %d33, %slow : i64
      %e12 = arith.andi %e1, %e2 : i1
      %e34 = arith.andi %e3, %e4 : i1
      %e56 = arith.andi %e5, %e6 : i1
      %e1234 = arith.andi %e12, %e34 : i1
      %e567 = arith.andi %e56, %e7 : i1
      %ea = arith.andi %e1234, %e567 : i1
      %a1 = llvm.call @t_expect(%a0, %ea, %c2) : (i64, i1, i64) -> i64
      // Fast device: raw by cost, except the probe schedule.
      llvm.call @store_set_codec_dev(%st, %c1) : (!llvm.ptr, i64) -> ()
      %idb = func.call @mk(%st, %mib2, %seedB, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @snap(%st, %s2) : (!llvm.ptr, !llvm.ptr) -> ()
      %raw = func.call @delta(%s1, %s2, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %pr = func.call @delta(%s1, %s2, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %sk = func.call @delta(%s1, %s2, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %c30 = arith.constant 30 : i64
      %f1 = arith.cmpi sge, %raw, %c30 : i64
      %f2 = arith.cmpi ule, %pr, %c2 : i64
      %f3 = arith.cmpi sge, %sk, %raw : i64
      %f12 = arith.andi %f1, %f2 : i1
      %fb = arith.andi %f12, %f3 : i1
      %a2 = llvm.call @t_expect(%a1, %fb, %c3) : (i64, i1, i64) -> i64
      // Incompressible bytes: raw untried, the model untouched.
      %idc = func.call @mk(%st, %mib1, %seedC, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @snap(%st, %s3) : (!llvm.ptr, !llvm.ptr) -> ()
      %sk2 = func.call @delta(%s2, %s3, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m1 = func.call @delta(%s2, %s3, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m2 = func.call @delta(%s2, %s3, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m3 = func.call @delta(%s2, %s3, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m4 = func.call @delta(%s2, %s3, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m5 = func.call @delta(%s2, %s3, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m12 = arith.ori %m1, %m2 : i64
      %m34 = arith.ori %m3, %m4 : i64
      %m125 = arith.ori %m12, %m5 : i64
      %mall = arith.ori %m125, %m34 : i64
      %c16 = arith.constant 16 : i64
      %g1 = arith.cmpi eq, %sk2, %c16 : i64
      %g2 = arith.cmpi eq, %mall, %c0 : i64
      %gc = arith.andi %g1, %g2 : i1
      %a3 = llvm.call @t_expect(%a2, %gc, %c4) : (i64, i1, i64) -> i64
      // Back to the measured device cost.
      llvm.call @store_set_codec_dev(%st, %c0) : (!llvm.ptr, i64) -> ()
      %k33 = arith.constant 33 : i64
      %meas = llvm.call @store_stat(%st, %k33) : (!llvm.ptr, i64) -> i64
      %h1 = arith.cmpi sgt, %meas, %c0 : i64
      %h2 = arith.cmpi ne, %meas, %slow : i64
      %h3 = arith.cmpi ne, %meas, %c1 : i64
      %h12 = arith.andi %h1, %h2 : i1
      %hm = arith.andi %h12, %h3 : i1
      %a4 = llvm.call @t_expect(%a3, %hm, %c5) : (i64, i1, i64) -> i64
      %ra = func.call @same(%st, %ida, %mib2, %seedA, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %rb = func.call @same(%st, %idb, %mib2, %seedB, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %rcc = func.call @same(%st, %idc, %mib1, %seedC, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %rab = arith.andi %ra, %rb : i1
      %rall = arith.andi %rab, %rcc : i1
      %a5 = llvm.call @t_expect(%a4, %rall, %c6) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a5, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a5) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a5 : i64
    }
    return %r : i64
  }
  func.func @test_store_codec_charge() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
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
      %okf = arith.cmpi eq, %f, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %okf, %c1) : (i64, i1, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %mib4 = arith.constant 4194304 : i64
      %mib2x = arith.constant 2097152 : i64
      %seedA = arith.constant 95 : i64
      %seedB = arith.constant 96 : i64
      // The writer's job pays for its compression.
      %slow = arith.constant 1000000 : i64
      llvm.call @store_set_codec_dev(%st, %slow) : (!llvm.ptr, i64) -> ()
      %j = llvm.call @sched_job_new() : () -> !llvm.ptr
      %prev = llvm.call @sched_job_switch(%j) : (!llvm.ptr) -> !llvm.ptr
      %c35 = arith.constant 35 : i64
      %e0 = llvm.call @store_stat(%st, %c32) : (!llvm.ptr, i64) -> i64
      %h0 = llvm.call @store_stat(%st, %c35) : (!llvm.ptr, i64) -> i64
      %tw0 = llvm.call @monotonic_ns() : () -> i64
      %ida = func.call @mk(%st, %mib4, %seedA, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %tw1 = llvm.call @monotonic_ns() : () -> i64
      %e1 = llvm.call @store_stat(%st, %c32) : (!llvm.ptr, i64) -> i64
      %h1 = llvm.call @store_stat(%st, %c35) : (!llvm.ptr, i64) -> i64
      %back = llvm.call @sched_job_switch(%prev) : (!llvm.ptr) -> !llvm.ptr
      %cpu = llvm.call @sched_job_stat(%j, %c0) : (!llvm.ptr, i64) -> i64
      %enc = arith.subi %e1, %e0 : i64
      %q1 = arith.cmpi sgt, %enc, %c0 : i64
      %q2 = arith.cmpi sge, %cpu, %enc : i64
      %online = llvm.call @sched_online_count() : () -> i64
      %multi = arith.cmpi ugt, %online, %c1 : i64
      %helped = arith.cmpi ugt, %h1, %h0 : i64
      %tq = arith.constant true
      %single = arith.xori %multi, %tq : i1
      %q3 = arith.ori %single, %helped : i1
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %q3 : i1
      %a1 = llvm.call @t_expect(%a0, %q, %c2) : (i64, i1, i64) -> i64
      // Cold recompression bills the maintenance job.
      // Raw-written data in segments with garbage (every other object
      // deleted), so the cleaner has victims to relocate and recompress.
      llvm.call @store_set_codec_dev(%st, %c1) : (!llvm.ptr, i64) -> ()
      %kib256 = arith.constant 262144 : i64
      %idb = func.call @mk(%st, %mib2x, %seedB, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %sk = arith.addi %seedB, %k : i64
        %keep = func.call @mk(%st, %kib256, %sk, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
        %c100 = arith.constant 100 : i64
        %sj = arith.addi %sk, %c100 : i64
        %junk = func.call @mk(%st, %kib256, %sj, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
        %d = llvm.call @obj_delete(%st, %junk) : (!llvm.ptr, i64) -> i64
      }
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      llvm.call @store_set_cold_age(%st, %c0) : (!llvm.ptr, i64) -> ()
      %j2 = llvm.call @sched_job_new() : () -> !llvm.ptr
      %prev2 = llvm.call @sched_job_switch(%j2) : (!llvm.ptr) -> !llvm.ptr
      %m0 = llvm.call @store_stat(%st, %c34) : (!llvm.ptr, i64) -> i64
      %rc0 = llvm.call @store_stat(%st, %c12) : (!llvm.ptr, i64) -> i64
      // Two victim segments suffice for every check below (and bound the
      // Zstandard level 19 recompression the pass does).
      %tc0 = llvm.call @monotonic_ns() : () -> i64
      %cl = llvm.call @store_clean(%st, %c2) : (!llvm.ptr, i64) -> i64
      %tc1 = llvm.call @monotonic_ns() : () -> i64
      %mil = arith.constant 1000000 : i64
      %twd = arith.subi %tw1, %tw0 : i64
      %twm = arith.divui %twd, %mil : i64
      %tcd = arith.subi %tc1, %tc0 : i64
      %tcm = arith.divui %tcd, %mil : i64
      %mw = llvm.mlir.addressof @m_chw : !llvm.ptr
      llvm.call @stt_say(%mw, %twm) : (!llvm.ptr, i64) -> ()
      %mc = llvm.mlir.addressof @m_chc : !llvm.ptr
      llvm.call @stt_say(%mc, %tcm) : (!llvm.ptr, i64) -> ()
      %mcpu0 = llvm.call @store_stat(%st, %c34) : (!llvm.ptr, i64) -> i64
      %mcpu = arith.subi %mcpu0, %m0 : i64
      %mcpum = arith.divui %mcpu, %mil : i64
      %mcp = llvm.mlir.addressof @m_chp : !llvm.ptr
      llvm.call @stt_say(%mcp, %mcpum) : (!llvm.ptr, i64) -> ()
      %rcx = llvm.call @store_stat(%st, %c12) : (!llvm.ptr, i64) -> i64
      %rcd = arith.subi %rcx, %rc0 : i64
      %mrc = llvm.mlir.addressof @m_chr : !llvm.ptr
      llvm.call @stt_say(%mrc, %rcd) : (!llvm.ptr, i64) -> ()
      %m1 = llvm.call @store_stat(%st, %c34) : (!llvm.ptr, i64) -> i64
      %rc1 = llvm.call @store_stat(%st, %c12) : (!llvm.ptr, i64) -> i64
      %back2 = llvm.call @sched_job_switch(%prev2) : (!llvm.ptr) -> !llvm.ptr
      %cpu2 = llvm.call @sched_job_stat(%j2, %c0) : (!llvm.ptr, i64) -> i64
      %dm = arith.subi %m1, %m0 : i64
      %w1 = arith.cmpi sgt, %rc1, %rc0 : i64
      %w2 = arith.cmpi slt, %cpu2, %dm : i64
      %w3 = arith.cmpi sgt, %cl, %c0 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w = arith.andi %w12, %w3 : i1
      %a2 = llvm.call @t_expect(%a1, %w, %c3) : (i64, i1, i64) -> i64
      %ra = func.call @same(%st, %ida, %mib4, %seedA, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %rb = func.call @same(%st, %idb, %mib2x, %seedB, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %rab = arith.andi %ra, %rb : i1
      %a3 = llvm.call @t_expect(%a2, %rab, %c4) : (i64, i1, i64) -> i64
      llvm.call @sched_job_put(%j) : (!llvm.ptr) -> ()
      llvm.call @sched_job_put(%j2) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a3, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a3) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a3 : i64
    }
    return %r : i64
  }
  // Family-f content: 80-byte sentences s_{f,k} (k < 24; letters from
  // mix64(f * 1000 + k)) in the order of a xorshift stream from seed.
  // Chunks of one family share whole sentences; families share none.
  func.func private @fam_fill(%p: !llvm.ptr, %n: i64, %fam: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c80 = arith.constant 80 : i64
    %c97 = arith.constant 97 : i64
    %c1000 = arith.constant 1000 : i64
    %fb = arith.muli %fam, %c1000 : i64
    %r:2 = scf.while (%i = %c0, %x = %seed) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      scf.condition(%more) %i, %x : i64, i64
    } do {
    ^bb0(%i: i64, %x: i64):
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %d = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %d : i64
      %k = arith.remui %x3, %c24 : i64
      %key = arith.addi %fb, %k : i64
      %end0 = arith.addi %i, %c80 : i64
      %end = arith.minui %end0, %n : i64
      scf.for %j = %i to %end step %c1 : i64 {
        %q = arith.subi %j, %i : i64
        %kq = arith.muli %key, %c80 : i64
        %w = arith.addi %kq, %q : i64
        %m = llvm.call @mix64(%w) : (i64) -> i64
        %l = arith.remui %m, %c26 : i64
        %ch = arith.addi %l, %c97 : i64
        %bp = llvm.getelementptr %p[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bt = arith.trunci %ch : i64 to i8
        llvm.store %bt, %bp : i8, !llvm.ptr
      }
      scf.yield %end, %x3 : i64, i64
    }
    return
  }
  // A new object of size bytes of family fam on shard 0.
  func.func private @mkf(%st: !llvm.ptr, %size: i64, %fam: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    func.call @fam_fill(%buf, %size, %fam, %seed) : (!llvm.ptr, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // Zstandard level 19 size of n bytes of family fam with dictionary id.
  func.func private @dict_size(%st: !llvm.ptr, %id: i64, %fam: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c19 = arith.constant 19 : i64
    %seed = arith.constant 777 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    func.call @fam_fill(%src, %n, %fam, %seed) : (!llvm.ptr, i64, i64, i64) -> ()
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %d = llvm.call @st_dict_get(%st, %id, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %dl = llvm.load %lp : !llvm.ptr -> i64
    %r = llvm.call @zstd_compress_dict(%dst, %n, %src, %n, %c19, %d, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_store_dict_similar() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c36 = arith.constant 36 : i64
    %c64 = arith.constant 64 : i64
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
      %okf = arith.cmpi eq, %f, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %okf, %c1) : (i64, i1, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %kib256 = arith.constant 262144 : i64
      %kib128 = arith.constant 131072 : i64
      %famA = arith.constant 1 : i64
      %famB = arith.constant 2 : i64
      // Dictionary 1 from family A, then (A deleted) dictionary 2 from B.
      %ids = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %sk = arith.addi %k, %c64 : i64
        %id = func.call @mkf(%st, %kib256, %famA, %sk) : (!llvm.ptr, i64, i64, i64) -> i64
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %id, %ip : i64, !llvm.ptr
      }
      %y0 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %d1 = llvm.call @store_dict_train(%st) : (!llvm.ptr) -> i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %x = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
      }
      %y1 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %sk = arith.addi %k, %c64 : i64
        %id = func.call @mkf(%st, %kib256, %famB, %sk) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      %y2 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %d2 = llvm.call @store_dict_train(%st) : (!llvm.ptr) -> i64
      %cur = llvm.call @store_dict_current(%st) : (!llvm.ptr) -> i64
      %g1 = arith.cmpi eq, %d1, %c1 : i64
      %g2 = arith.cmpi eq, %d2, %c2 : i64
      %g3 = arith.cmpi eq, %cur, %c2 : i64
      %g12 = arith.andi %g1, %g2 : i1
      %g = arith.andi %g12, %g3 : i1
      %a1 = llvm.call @t_expect(%a0, %g, %c2) : (i64, i1, i64) -> i64
      // Dictionary 1 suits family A better than the current one.
      %sa1 = func.call @dict_size(%st, %c1, %famA, %kib128) : (!llvm.ptr, i64, i64, i64) -> i64
      %sa2 = func.call @dict_size(%st, %c2, %famA, %kib128) : (!llvm.ptr, i64, i64, i64) -> i64
      %h0 = arith.cmpi sgt, %sa1, %c0 : i64
      %h1 = arith.cmpi slt, %sa1, %sa2 : i64
      %hh = arith.andi %h0, %h1 : i1
      %a2 = llvm.call @t_expect(%a1, %hh, %c3) : (i64, i1, i64) -> i64
      // New family-A objects in a segment with garbage (interleaved
      // objects deleted), cold at once: the cleaner's recompression picks
      // dictionary 1 for them by similarity.  The family data compresses
      // to a few KiB per object, so 36 incompressible 128 KiB filler
      // objects (4.5 MiB, the hot stream like the 128 KiB family objects)
      // fill the segment the family objects went to: it closes and the
      // sync seals it, the cleaner's only candidates; the fillers are
      // deleted with the family-B objects.
      %junk = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %sk = arith.addi %k, %c8 : i64
        %ia = func.call @mkf(%st, %kib128, %famA, %sk) : (!llvm.ptr, i64, i64, i64) -> i64
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ia, %ip : i64, !llvm.ptr
        %ij = func.call @mkf(%st, %kib128, %famB, %sk) : (!llvm.ptr, i64, i64, i64) -> i64
        %jp = llvm.getelementptr %junk[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ij, %jp : i64, !llvm.ptr
      }
      %nfill = arith.constant 36 : i64
      %fill = llvm.alloca %nfill x i64 : (i64) -> !llvm.ptr
      %fbuf = llvm.call @alloc(%kib128) : (i64) -> !llvm.ptr
      scf.for %k = %c0 to %nfill step %c1 : i64 {
        %fs = arith.constant 9000 : i64
        %sk = arith.addi %k, %fs : i64
        llvm.call @stt_fill(%fbuf, %c0, %kib128, %sk, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %fi = llvm.call @obj_create(%st, %c0, %fbuf, %kib128) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %fp = llvm.getelementptr %fill[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %fi, %fp : i64, !llvm.ptr
      }
      llvm.call @free(%fbuf) : (!llvm.ptr) -> ()
      %y2b = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %jp = llvm.getelementptr %junk[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ij = llvm.load %jp : !llvm.ptr -> i64
        %x = llvm.call @obj_delete(%st, %ij) : (!llvm.ptr, i64) -> i64
      }
      scf.for %k = %c0 to %nfill step %c1 : i64 {
        %fp = llvm.getelementptr %fill[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %fi = llvm.load %fp : !llvm.ptr -> i64
        %x = llvm.call @obj_delete(%st, %fi) : (!llvm.ptr, i64) -> i64
      }
      %y3 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      llvm.call @store_set_cold_age(%st, %c0) : (!llvm.ptr, i64) -> ()
      %p0 = llvm.call @store_stat(%st, %c36) : (!llvm.ptr, i64) -> i64
      %cl = llvm.call @store_clean(%st, %c64) : (!llvm.ptr, i64) -> i64
      %p1 = llvm.call @store_stat(%st, %c36) : (!llvm.ptr, i64) -> i64
      %picked = arith.cmpi sgt, %p1, %p0 : i64
      %a3 = llvm.call @t_expect(%a2, %picked, %c4) : (i64, i1, i64) -> i64
      %ok = scf.for %k = %c0 to %c8 step %c1 iter_args(%acc = %t) -> (i1) : i64 {
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ia = llvm.load %ip : !llvm.ptr -> i64
        %sk = arith.addi %k, %c8 : i64
        %buf = llvm.call @alloc(%kib128) : (i64) -> !llvm.ptr
        %want = llvm.call @alloc(%kib128) : (i64) -> !llvm.ptr
        func.call @fam_fill(%want, %kib128, %famA, %sk) : (!llvm.ptr, i64, i64, i64) -> ()
        %n = llvm.call @obj_read(%st, %ia, %c0, %buf, %kib128) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %mc = llvm.call @memcmp(%buf, %want, %kib128) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        llvm.call @free(%want) : (!llvm.ptr) -> ()
        %z32 = arith.constant 0 : i32
        %e1 = arith.cmpi eq, %n, %kib128 : i64
        %e2 = arith.cmpi eq, %mc, %z32 : i32
        %e = arith.andi %e1, %e2 : i1
        %acc2 = arith.andi %acc, %e : i1
        scf.yield %acc2 : i1
      }
      %a4 = llvm.call @t_expect(%a3, %ok, %c5) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a4, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a4) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }
}
