// Store parallel paths and lock-free hot paths of the second pass (spec
// §13.7): correctness against the written data and invariants, plus the
// timings of those paths.  Against the scratch disk "r0store"
// (tools/verify.sh case store); without it the tests skip.
//
//   store_runs_par   an 8 MiB contiguous object read with an empty cache
//                    equals its bytes through run reads (two or more);
//                    prints the whole read (runs served in parallel)
//                    against eight 1 MiB reads one after another (one run
//                    each: the serial order), best of 3 each
//   store_txn_par    one transaction writing 8 objects on 4 shards (2 each,
//                    256 KiB of compressible data): every object reads the
//                    new bytes afterwards, and the two-phase commit took at
//                    most 3 FLUSH requests (one group commit of the four
//                    PREPARED records, then the decision); prints its time
//                    and FLUSH count
//   store_pcoll_par  one task per CPU (at least 4) puts 3000 keys of its own
//                    range into one partitioned collection, splitting it
//                    on demand: after pcoll_flush every key maps to its
//                    value; prints puts per ms
//   store_clone_seg  obj_clone_to of a 64-chunk durable object to another
//                    shard takes fewer segment-lock acquisitions than it
//                    has chunks (durability checks read @seg::@written
//                    without the lock) and the clone reads back
//   store_node_unlocked  400 objects on one shard, remounted (every B+tree
//                    node cold): reader tasks read them all while a probe
//                    task times shard-lock acquisitions; the node reads
//                    happen with the lock dropped (store_stat 84 > 0) and
//                    every object reads back; prints the probe's longest
//                    and mean wait
//   store_clean_unlocked  half of 24 objects on 2 shards overwritten, the
//                    volume remounted cold, store_clean: segments cleaned,
//                    summary nodes read without the shard lock (stat 84
//                    grows), reference counts consistent (stt_refcheck) and
//                    every object reads back; prints the pass time (4
//                    segments: 131 / 190 / 30 ms in 3 boots pinned under
//                    SCHED_RR)
//   store_paged_meta  300 objects on one shard, each linked under a name in
//                    the root directory, the volume remounted cold: the
//                    read-only lookup sections (store_log.mlir st_paged)
//                    answer exactly: obj_next walks every object in id
//                    order, obj_class finds each one, view_lookup returns
//                    each name's object, view_list delivers every name;
//                    the cold walk read nodes with the shard lock dropped
//                    (stat 84 grows); prints those reads per phase
//   store_write_cold  400 objects of 4 KiB on one shard, the volume
//                    remounted cold (the mount timed: its five trees are
//                    walked as one parallel loop): two writer tasks
//                    overwrite 100 objects each with new bytes while two
//                    reader tasks read the other 200 and a probe task
//                    times shard-lock acquisitions; every object holds its
//                    expected bytes afterwards; prints the mount time, the
//                    probe's longest and mean wait, the writers' and
//                    readers' times and the node reads done with the lock
//                    dropped (store_stat 84)
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("par2 test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("par2 test: failed check \00")
  llvm.mlir.global internal constant @m_runs("store runs: bytes 8388608 run_reads \00")
  llvm.mlir.global internal constant @m_ser(" serial_us \00")
  llvm.mlir.global internal constant @m_par(" par_us \00")
  llvm.mlir.global internal constant @m_sp(" speedup_x100 \00")
  llvm.mlir.global internal constant @m_txn("store txn: writes 8 participants 4 us \00")
  llvm.mlir.global internal constant @m_fl(" flushes \00")
  llvm.mlir.global internal constant @m_pc("store pcoll: tasks \00")
  llvm.mlir.global internal constant @m_pms(" puts_per_ms \00")
  llvm.mlir.global internal constant @m_cl("store clone_to: chunks 64 seg lock acquisitions \00")
  llvm.mlir.global internal constant @m_nu("store node faults: unlocked reads \00")
  llvm.mlir.global internal constant @m_wmax(" lock wait max_us \00")
  llvm.mlir.global internal constant @m_wavg(" mean_ns \00")
  llvm.mlir.global internal constant @m_rus(" readers_us \00")
  llvm.mlir.global internal constant @m_cn("store clean cold: segments \00")
  llvm.mlir.global internal constant @m_us(" us \00")
  llvm.mlir.global internal constant @m_pg("store paged: unlocked reads walk \00")
  llvm.mlir.global internal constant @m_pgl(" lookups \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_wc("store cold writes: writers 2 readers 2 lock wait max_us \00")
  llvm.mlir.global internal constant @m_wus(" writers_us \00")
  llvm.mlir.global internal constant @m_unl(" unlocked_reads \00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_yield()
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_mount(!llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_mnt("store cold writes: mount us \00")
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_clean(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_clone_to(!llvm.ptr, i64, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @pcoll_put(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @pcoll_flush(!llvm.ptr, i64) -> i64
  llvm.func @pcoll_get(!llvm.ptr, i64, i64) -> i64
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @obj_next(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_class(!llvm.ptr, i64) -> i64
  llvm.func @view_link(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @view_lookup(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_list(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64

  // ---- harness ---------------------------------------------------------------
  // Formats r0store with `shards` shards and runs body kind on it (the
  // volume unmounted afterwards); skips without the disk.  Failures print
  // their code.
  func.func private @with_store(%shards: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %shards, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        %ki = arith.index_cast %kind : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %v = func.call @runs_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %v = func.call @txn_body(%st, %dev) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 2 {
          %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %v = func.call @pcoll_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 3 {
          %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %v = func.call @clone_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 4 {
          %v = func.call @fault_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 5 {
          %v = func.call @clean_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 6 {
          %v = func.call @paged_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @wcold_body(%out) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        %stf = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %live = llvm.icmp "ne" %stf, %z : !llvm.ptr
        scf.if %live {
          %t = arith.constant true
          %u = llvm.call @store_unmount(%stf, %t) : (!llvm.ptr, i1) -> i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %f : i64
      }
      %bad = arith.cmpi ne, %r2, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%m, %r2) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  func.func private @drop(%st: !llvm.ptr) {
    %c52 = arith.constant 52 : i64
    %mask = arith.constant -4503599627370496 : i64
    %mid = layout.load %st, @store::@mount_id : !llvm.ptr -> i64
    %pre = arith.shli %mid, %c52 : i64
    %d = llvm.call @cache_drop_prefix(%mask, %pre) : (i64, i64) -> i64
    return
  }
  func.func private @say2(%a: !llvm.ptr, %x: i64, %b: !llvm.ptr, %y: i64) {
    llvm.call @puts(%a) : (!llvm.ptr) -> ()
    llvm.call @putu64(%x) : (i64) -> ()
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @putu64(%y) : (i64) -> ()
    return
  }
  func.func private @nl() {
    %m = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }
  // Reads object id whole (size bytes, empty cache) and compares with
  // content (seed, kind): 0 | first mismatch + 1 | read error.
  func.func private @check_obj(%st: !llvm.ptr, %id: i64, %size: i64, %seed: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %n = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %n, %size : i64
    %r = scf.if %full -> (i64) {
      %b = llvm.call @stt_check(%buf, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %b : i64
    } else {
      %neg = arith.cmpi slt, %n, %c0 : i64
      %one = arith.constant 1 : i64
      %e = arith.select %neg, %n, %one : i64
      scf.yield %e : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // ---- runs --------------------------------------------------------------------
  func.func private @runs_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c67 = arith.constant 67 : i64
    %mib = arith.constant 1048576 : i64
    %size = arith.constant 8388608 : i64
    %seed = arith.constant 7 : i64
    %max = arith.constant 9223372036854775807 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    func.call @drop(%st) : (!llvm.ptr) -> ()
    %r0 = llvm.call @store_stat(%st, %c67) : (!llvm.ptr, i64) -> i64
    %ok0 = arith.cmpi sgt, %id, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %chk = func.call @check_obj(%st, %id, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r1 = llvm.call @store_stat(%st, %c67) : (!llvm.ptr, i64) -> i64
    %okc = arith.cmpi eq, %chk, %c0 : i64
    %e1 = llvm.call @t_expect(%e0, %okc, %c2) : (i64, i1, i64) -> i64
    %runs = arith.subi %r1, %r0 : i64
    %okr = arith.cmpi uge, %runs, %c2 : i64
    %e2 = llvm.call @t_expect(%e1, %okr, %c3) : (i64, i1, i64) -> i64
    // Whole read (parallel runs) against 1 MiB reads in turn, best of 3.
    %tp = scf.for %k = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      func.call @drop(%st) : (!llvm.ptr) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %n = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b2 = arith.minsi %b, %d : i64
      scf.yield %b2 : i64
    }
    %ts = scf.for %k = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      func.call @drop(%st) : (!llvm.ptr) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.for %j = %c0 to %c8 step %c1 : i64 {
        %off = arith.muli %j, %mib : i64
        %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = llvm.call @obj_read(%st, %id, %off, %p, %mib) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b2 = arith.minsi %b, %d : i64
      scf.yield %b2 : i64
    }
    %m0 = llvm.mlir.addressof @m_runs : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_ser : !llvm.ptr
    %us = arith.divui %ts, %c1000 : i64
    func.call @say2(%m0, %runs, %m1, %us) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %m2 = llvm.mlir.addressof @m_par : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_sp : !llvm.ptr
    %up = arith.divui %tp, %c1000 : i64
    %t100 = arith.muli %ts, %c100 : i64
    %tp1 = arith.maxui %tp, %c1 : i64
    %spd = arith.divui %t100, %tp1 : i64
    func.call @say2(%m2, %up, %m3, %spd) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @nl() : () -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  // ---- transaction -----------------------------------------------------------
  func.func private @flushes(%dev: !llvm.ptr) -> i64 {
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %a = llvm.call @blk_stat(%dev, %c11) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
    %r = arith.addi %a, %b : i64
    return %r : i64
  }
  func.func private @txn_body(%st: !llvm.ptr, %dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %size = arith.constant 262144 : i64
    %base = arith.constant 500 : i64
    %nbase = arith.constant 900 : i64
    %ids = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ec = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %sh = arith.remui %i, %c4 : i64
      %seed = arith.addi %base, %i : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st, %sh, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %t = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
    %ew = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %ec) -> (i64) : i64 {
      %seed = arith.addi %nbase, %i : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %w = llvm.call @txn_write(%t, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %f0 = func.call @flushes(%dev) : (!llvm.ptr) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %cm = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %f1 = func.call @flushes(%dev) : (!llvm.ptr) -> i64
    %okc = arith.cmpi eq, %cm, %c0 : i64
    %e3 = llvm.call @t_expect(%ew, %okc, %c3) : (i64, i1, i64) -> i64
    %fl = arith.subi %f1, %f0 : i64
    %okf = arith.cmpi ule, %fl, %c3 : i64
    %c5 = arith.constant 5 : i64
    %e4 = llvm.call @t_expect(%e3, %okf, %c5) : (i64, i1, i64) -> i64
    %er = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %e4) -> (i64) : i64 {
      %seed = arith.addi %nbase, %i : i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      func.call @drop(%st) : (!llvm.ptr) -> ()
      %b = func.call @check_obj(%st, %id, %size, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %b, %c0 : i64
      %c6 = arith.constant 6 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c6) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %m0 = llvm.mlir.addressof @m_txn : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_fl : !llvm.ptr
    %d = arith.subi %t1, %t0 : i64
    %us = arith.divui %d, %c1000 : i64
    func.call @say2(%m0, %us, %m1, %fl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @nl() : () -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %er : i64
  }

  // ---- partitioned collection ----------------------------------------------------
  // Worker context: {store, first key, keys, error}.
  func.func private @pc_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %coll = arith.constant 77 : i64
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k0 = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %p2 : !llvm.ptr -> i64
    %e = scf.for %j = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %k = arith.addi %k0, %j : i64
      %v = arith.addi %k, %c1 : i64
      %r = llvm.call @pcoll_put(%st, %coll, %k, %v) : (!llvm.ptr, i64, i64, i64) -> i64
      %none = arith.cmpi eq, %err, %c0 : i64
      %bad = arith.cmpi slt, %r, %c0 : i64
      %take = arith.andi %none, %bad : i1
      %e2 = arith.select %take, %r, %err : i64
      scf.yield %e2 : i64
    }
    %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %e, %p3 : i64, !llvm.ptr
    return %c0 : i64
  }
  func.func private @pcoll_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1000 = arith.constant 1000 : i64
    %per = arith.constant 3000 : i64
    %span = arith.constant 1000000 : i64
    %coll = arith.constant 77 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %nw = arith.maxui %cpus, %c4 : i64
    %cxb = arith.muli %nw, %c4 : i64
    %cxs = llvm.alloca %cxb x i64 : (i64) -> !llvm.ptr
    %tasks = llvm.alloca %nw x !llvm.ptr : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %w = %c0 to %nw step %c1 : i64 {
      %o = arith.muli %w, %c4 : i64
      %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %st, %cx : !llvm.ptr, !llvm.ptr
      %k0 = arith.muli %w, %span : i64
      %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %k0, %p1 : i64, !llvm.ptr
      %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %per, %p2 : i64, !llvm.ptr
      %t = work.spawn @pc_worker(%cx) batch
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %ej = scf.for %w = %c0 to %nw step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %x = work.join %t
      %o = arith.muli %w, %c4 : i64
      %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %we = llvm.load %p3 : !llvm.ptr -> i64
      %ok = arith.cmpi eq, %we, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %f = llvm.call @pcoll_flush(%st, %coll) : (!llvm.ptr, i64) -> i64
    %okf = arith.cmpi sge, %f, %c0 : i64
    %e1 = llvm.call @t_expect(%ej, %okf, %c2) : (i64, i1, i64) -> i64
    %eg = scf.for %w = %c0 to %nw step %c1 iter_args(%e = %e1) -> (i64) : i64 {
      %k0 = arith.muli %w, %span : i64
      %e2 = scf.for %j = %c0 to %per step %c1 iter_args(%ee = %e) -> (i64) : i64 {
        %k = arith.addi %k0, %j : i64
        %v = llvm.call @pcoll_get(%st, %coll, %k) : (!llvm.ptr, i64, i64) -> i64
        %want = arith.addi %k, %c1 : i64
        %ok = arith.cmpi eq, %v, %want : i64
        %e3 = llvm.call @t_expect(%ee, %ok, %c3) : (i64, i1, i64) -> i64
        scf.yield %e3 : i64
      }
      scf.yield %e2 : i64
    }
    %tot = arith.muli %nw, %per : i64
    %d = arith.subi %t1, %t0 : i64
    %ms0 = arith.divui %d, %c1000 : i64
    %ms1 = arith.divui %ms0, %c1000 : i64
    %ms = arith.maxui %ms1, %c1 : i64
    %rate = arith.divui %tot, %ms : i64
    %m0 = llvm.mlir.addressof @m_pc : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_pms : !llvm.ptr
    func.call @say2(%m0, %nw, %m1, %rate) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @nl() : () -> ()
    return %eg : i64
  }

  // ---- clone to another shard -------------------------------------------------
  func.func private @clone_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %c83 = arith.constant 83 : i64
    %size = arith.constant 4194304 : i64
    %seed = arith.constant 41 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %l0 = llvm.call @store_stat(%st, %c83) : (!llvm.ptr, i64) -> i64
    %cl = llvm.call @obj_clone_to(%st, %id, %c1) : (!llvm.ptr, i64, i64) -> i64
    %l1 = llvm.call @store_stat(%st, %c83) : (!llvm.ptr, i64) -> i64
    %okc = arith.cmpi sgt, %cl, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %okc, %c1) : (i64, i1, i64) -> i64
    %locks = arith.subi %l1, %l0 : i64
    %few = arith.cmpi ult, %locks, %c64 : i64
    %e1 = llvm.call @t_expect(%e0, %few, %c2) : (i64, i1, i64) -> i64
    func.call @drop(%st) : (!llvm.ptr) -> ()
    %b = func.call @check_obj(%st, %cl, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %okb = arith.cmpi eq, %b, %c0 : i64
    %e2 = llvm.call @t_expect(%e1, %okb, %c3) : (i64, i1, i64) -> i64
    %m0 = llvm.mlir.addressof @m_cl : !llvm.ptr
    llvm.call @stt_say(%m0, %locks) : (!llvm.ptr, i64) -> ()
    return %e2 : i64
  }

  // ---- node faults outside the shard lock -------------------------------------
  // Reader context: {store, ids, first, count, error, done flag ptr}.
  func.func private @fr_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %size = arith.constant 4096 : i64
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %ids = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %first = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %p3 : !llvm.ptr -> i64
    %e = scf.for %j = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %i = arith.addi %first, %j : i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %seed = arith.addi %i, %c1 : i64
      %b = func.call @check_obj(%st, %id, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %none = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %none, %b, %err : i64
      scf.yield %e2 : i64
    }
    %p4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %e, %p4 : i64, !llvm.ptr
    return %c0 : i64
  }
  // Probe: times shard-lock acquisitions until *done; {max ns, sum ns,
  // count} into out.
  func.func private @probe(%sh: !llvm.ptr, %done: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:3 = scf.while (%mx = %c0, %sum = %c0, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %d = llvm.load %done atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %d, %c0 : i64
      scf.condition(%go) %mx, %sum, %k : i64, i64, i64
    } do {
    ^bb0(%mx0: i64, %s0: i64, %k0: i64):
      %t0 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %w = arith.subi %t1, %t0 : i64
      %mx1 = arith.maxui %mx0, %w : i64
      %s1 = arith.addi %s0, %w : i64
      %k1 = arith.addi %k0, %c1 : i64
      llvm.call @sched_yield() : () -> ()
      scf.yield %mx1, %s1, %k1 : i64, i64, i64
    }
    llvm.store %r#0, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#1, %o1 : i64, !llvm.ptr
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#2, %o2 : i64, !llvm.ptr
    return
  }
  func.func private @fault_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c84 = arith.constant 84 : i64
    %c1000 = arith.constant 1000 : i64
    %nobj = arith.constant 400 : i64
    %size = arith.constant 4096 : i64
    %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %ids = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ec = scf.for %i = %c0 to %nobj step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %seed = arith.addi %i, %c1 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st0, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    // Remount: every tree is loaded lazily again (store/bptree.mlir).
    %t = arith.constant true
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    %e1 = llvm.call @t_expect(%ec, %okm, %c2) : (i64, i1, i64) -> i64
    %r = scf.if %okm -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %u0 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %nr = arith.constant 4 : i64
      %per = arith.divui %nobj, %nr : i64
      %cxb = arith.muli %nr, %c6 : i64
      %cxs = llvm.alloca %cxb x i64 : (i64) -> !llvm.ptr
      %tasks = llvm.alloca %nr x !llvm.ptr : (i64) -> !llvm.ptr
      %done = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %done : i64, !llvm.ptr
      %res = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.for %w = %c0 to %nr step %c1 : i64 {
        %o = arith.muli %w, %c6 : i64
        %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %st, %cx : !llvm.ptr, !llvm.ptr
        %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
        llvm.store %ids, %p1 : !llvm.ptr, !llvm.ptr
        %first = arith.muli %w, %per : i64
        %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %first, %p2 : i64, !llvm.ptr
        %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %per, %p3 : i64, !llvm.ptr
        %tk = work.spawn @fr_worker(%cx) batch
        %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
      }
      %pa = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %sh, %pa : !llvm.ptr, !llvm.ptr
      %pa1 = llvm.getelementptr %pa[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %done, %pa1 : !llvm.ptr, !llvm.ptr
      %pa2 = llvm.getelementptr %pa[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %res, %pa2 : !llvm.ptr, !llvm.ptr
      %pr = work.spawn @probe_task(%pa) interactive
      %ej = scf.for %w = %c0 to %nr step %c1 iter_args(%e = %e1) -> (i64) : i64 {
        %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %tk = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %x = work.join %tk
        %o = arith.muli %w, %c6 : i64
        %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
        %we = llvm.load %p4 : !llvm.ptr -> i64
        %ok = arith.cmpi eq, %we, %c0 : i64
        %e2 = llvm.call @t_expect(%e, %ok, %c3) : (i64, i1, i64) -> i64
        scf.yield %e2 : i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.store %c1, %done atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %xp = work.join %pr
      %u1 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %un = arith.subi %u1, %u0 : i64
      %oku = arith.cmpi sgt, %un, %c0 : i64
      %e3 = llvm.call @t_expect(%ej, %oku, %c4) : (i64, i1, i64) -> i64
      %mx = llvm.load %res : !llvm.ptr -> i64
      %q1 = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %sum = llvm.load %q1 : !llvm.ptr -> i64
      %q2 = llvm.getelementptr %res[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %cnt = llvm.load %q2 : !llvm.ptr -> i64
      %cnt1 = arith.maxui %cnt, %c1 : i64
      %avg = arith.divui %sum, %cnt1 : i64
      %mxu = arith.divui %mx, %c1000 : i64
      %m0 = llvm.mlir.addressof @m_nu : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_wmax : !llvm.ptr
      func.call @say2(%m0, %un, %m1, %mxu) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %m2 = llvm.mlir.addressof @m_wavg : !llvm.ptr
      %m3 = llvm.mlir.addressof @m_rus : !llvm.ptr
      %d = arith.subi %t1, %t0 : i64
      %dus = arith.divui %d, %c1000 : i64
      func.call @say2(%m2, %avg, %m3, %dus) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      scf.yield %e3 : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // The probe's task: arg = {shard, done flag, result}.
  func.func private @probe_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %sh = llvm.load %a : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %done = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
    %p2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %res = llvm.load %p2 : !llvm.ptr -> !llvm.ptr
    func.call @probe(%sh, %done, %res) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  }

  // ---- cleaner on a cold volume -----------------------------------------------
  func.func private @clean_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c84 = arith.constant 84 : i64
    %c1000 = arith.constant 1000 : i64
    %nobj = arith.constant 24 : i64
    %size = arith.constant 262144 : i64
    %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %ids = llvm.alloca %nobj x i64 : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ec = scf.for %i = %c0 to %nobj step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %sh = arith.remui %i, %c2 : i64
      %seed = arith.addi %i, %c1 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st0, %sh, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %y0 = llvm.call @store_sync(%st0) : (!llvm.ptr) -> i64
    // Overwrite every other object: their old extents become garbage.
    %ew = scf.for %i = %c0 to %nobj step %c2 iter_args(%e = %ec) -> (i64) : i64 {
      %seed = arith.addi %i, %c1000 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %w = llvm.call @obj_write(%st0, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %w, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %t = arith.constant true
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    %e1 = llvm.call @t_expect(%ew, %okm, %c3) : (i64, i1, i64) -> i64
    %r = scf.if %okm -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %u0 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %cl = llvm.call @store_clean(%st, %c4) : (!llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %u1 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %okc = arith.cmpi sgt, %cl, %c0 : i64
      %e2 = llvm.call @t_expect(%e1, %okc, %c4) : (i64, i1, i64) -> i64
      %un = arith.subi %u1, %u0 : i64
      %oku = arith.cmpi sgt, %un, %c0 : i64
      %e3 = llvm.call @t_expect(%e2, %oku, %c5) : (i64, i1, i64) -> i64
      %nout = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %rc = llvm.call @stt_refcheck(%st, %nout) : (!llvm.ptr, !llvm.ptr) -> i64
      %okr = arith.cmpi eq, %rc, %c0 : i64
      %c6 = arith.constant 6 : i64
      %e4 = llvm.call @t_expect(%e3, %okr, %c6) : (i64, i1, i64) -> i64
      %eb = scf.for %i = %c0 to %nobj step %c1 iter_args(%e = %e4) -> (i64) : i64 {
        %odd = arith.remui %i, %c2 : i64
        %over = arith.cmpi eq, %odd, %c0 : i64
        %s1 = arith.addi %i, %c1 : i64
        %s2 = arith.addi %i, %c1000 : i64
        %seed = arith.select %over, %s2, %s1 : i64
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %b = func.call @check_obj(%st, %id, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %b, %c0 : i64
        %c7 = arith.constant 7 : i64
        %e5 = llvm.call @t_expect(%e, %ok, %c7) : (i64, i1, i64) -> i64
        scf.yield %e5 : i64
      }
      %m0 = llvm.mlir.addressof @m_cn : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_us : !llvm.ptr
      %d = arith.subi %t1, %t0 : i64
      %us = arith.divui %d, %c1000 : i64
      func.call @say2(%m0, %cl, %m1, %us) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      %m2 = llvm.mlir.addressof @m_nu : !llvm.ptr
      llvm.call @stt_say(%m2, %un) : (!llvm.ptr, i64) -> ()
      scf.yield %eb : i64
    } else {
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  func.func @test_store_runs_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 4 : i64
    %k = arith.constant 0 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_txn_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 4 : i64
    %k = arith.constant 1 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_pcoll_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 4 : i64
    %k = arith.constant 2 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_clone_seg() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 2 : i64
    %k = arith.constant 3 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_node_unlocked() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 1 : i64
    %k = arith.constant 4 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_clean_unlocked() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 2 : i64
    %k = arith.constant 5 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_paged_meta() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 1 : i64
    %k = arith.constant 6 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_write_cold() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %n = arith.constant 1 : i64
    %k = arith.constant 7 : i64
    %r = func.call @with_store(%n, %k) : (i64, i64) -> i64
    return %r : i64
  }

  // ---- writers on a cold volume ------------------------------------------------
  // Worker context: {store, ids, first, count, error, ns}; writers give
  // object i the bytes of seed i + 5000, readers check seed i + 1.
  func.func private @wc_writer(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5000 = arith.constant 5000 : i64
    %size = arith.constant 4096 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %ids = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %first = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %p3 : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %e = scf.for %j = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %i = arith.addi %first, %j : i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %seed = arith.addi %i, %c5000 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %w = llvm.call @obj_write(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %size : i64
      %neg = arith.cmpi slt, %w, %c0 : i64
      %short = arith.select %ok, %c0, %c1 : i64
      %code = arith.select %neg, %w, %short : i64
      %none = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %none, %code, %err : i64
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %p4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %e, %p4 : i64, !llvm.ptr
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %p5 = llvm.getelementptr %cx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dt, %p5 : i64, !llvm.ptr
    return %c0 : i64
  }
  func.func private @wc_reader(%cx: !llvm.ptr) -> i64 {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = func.call @fr_worker(%cx) : (!llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %p5 = llvm.getelementptr %cx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dt, %p5 : i64, !llvm.ptr
    return %r : i64
  }
  func.func private @wcold_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c84 = arith.constant 84 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c5000 = arith.constant 5000 : i64
    %nobj = arith.constant 400 : i64
    %size = arith.constant 4096 : i64
    %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %ids = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %ec = scf.for %i = %c0 to %nobj step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %seed = arith.addi %i, %c1 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st0, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %e2 = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %t = arith.constant true
    // The remount with its mount timed (one shard: its five trees walked
    // as one parallel loop, store_sb.mlir mount_shard).
    %dev0 = layout.load %st0, @store::@dev : !llvm.ptr -> !llvm.ptr
    %um = llvm.call @store_unmount(%st0, %t) : (!llvm.ptr, i1) -> i64
    %umok = arith.cmpi eq, %um, %c0 : i64
    %mt0 = llvm.call @monotonic_ns() : () -> i64
    %rm = scf.if %umok -> (i64) {
      %mm = llvm.call @store_mount(%dev0, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %mm : i64
    } else {
      scf.yield %um : i64
    }
    %mt1 = llvm.call @monotonic_ns() : () -> i64
    %mdt = arith.subi %mt1, %mt0 : i64
    %mus = arith.divui %mdt, %c1000 : i64
    %mmsg = llvm.mlir.addressof @m_mnt : !llvm.ptr
    llvm.call @puts(%mmsg) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mus) : (i64) -> ()
    func.call @nl() : () -> ()
    %okm = arith.cmpi eq, %rm, %c0 : i64
    %e1 = llvm.call @t_expect(%ec, %okm, %c2) : (i64, i1, i64) -> i64
    %r = scf.if %okm -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %u0 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      // Workers 0, 1 write objects [0, 200), 2, 3 read [200, 400).
      %nw = arith.constant 4 : i64
      %cxb = arith.muli %nw, %c6 : i64
      %cxs = llvm.alloca %cxb x i64 : (i64) -> !llvm.ptr
      %tasks = llvm.alloca %nw x !llvm.ptr : (i64) -> !llvm.ptr
      %done = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %done : i64, !llvm.ptr
      %res = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %pa = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %sh, %pa : !llvm.ptr, !llvm.ptr
      %pa1 = llvm.getelementptr %pa[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %done, %pa1 : !llvm.ptr, !llvm.ptr
      %pa2 = llvm.getelementptr %pa[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %res, %pa2 : !llvm.ptr, !llvm.ptr
      %pr = work.spawn @probe_task(%pa) interactive
      scf.for %w = %c0 to %nw step %c1 : i64 {
        %o = arith.muli %w, %c6 : i64
        %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %st, %cx : !llvm.ptr, !llvm.ptr
        %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
        llvm.store %ids, %p1 : !llvm.ptr, !llvm.ptr
        %first = arith.muli %w, %c100 : i64
        %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %first, %p2 : i64, !llvm.ptr
        %p3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %c100, %p3 : i64, !llvm.ptr
        %isw = arith.cmpi ult, %w, %c2 : i64
        %tk = scf.if %isw -> (!llvm.ptr) {
          %x = work.spawn @wc_writer(%cx) batch
          scf.yield %x : !llvm.ptr
        } else {
          %x = work.spawn @wc_reader(%cx) batch
          scf.yield %x : !llvm.ptr
        }
        %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
      }
      // (error, longest writer ns, longest reader ns)
      %j:3 = scf.for %w = %c0 to %nw step %c1 iter_args(%e = %e1, %wm = %c0, %rmx = %c0) -> (i64, i64, i64) : i64 {
        %tp = llvm.getelementptr %tasks[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %tk = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %x = work.join %tk
        %o = arith.muli %w, %c6 : i64
        %cx = llvm.getelementptr %cxs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
        %we = llvm.load %p4 : !llvm.ptr -> i64
        %p5 = llvm.getelementptr %cx[5] : (!llvm.ptr) -> !llvm.ptr, i64
        %ns = llvm.load %p5 : !llvm.ptr -> i64
        %ok = arith.cmpi eq, %we, %c0 : i64
        %e2 = llvm.call @t_expect(%e, %ok, %c3) : (i64, i1, i64) -> i64
        %isw = arith.cmpi ult, %w, %c2 : i64
        %wm1 = arith.maxui %wm, %ns : i64
        %rm1 = arith.maxui %rmx, %ns : i64
        %wm2 = arith.select %isw, %wm1, %wm : i64
        %rm2 = arith.select %isw, %rmx, %rm1 : i64
        scf.yield %e2, %wm2, %rm2 : i64, i64, i64
      }
      llvm.store %c1, %done atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %xp = work.join %pr
      %u1 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %un = arith.subi %u1, %u0 : i64
      // The written objects hold their new bytes.
      %c200 = arith.constant 200 : i64
      %ev = scf.for %i = %c0 to %c200 step %c1 iter_args(%e = %j#0) -> (i64) : i64 {
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %seed = arith.addi %i, %c5000 : i64
        %b = func.call @check_obj(%st, %id, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %b, %c0 : i64
        %e2 = llvm.call @t_expect(%e, %ok, %c4) : (i64, i1, i64) -> i64
        scf.yield %e2 : i64
      }
      %mx = llvm.load %res : !llvm.ptr -> i64
      %q1 = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %sum = llvm.load %q1 : !llvm.ptr -> i64
      %q2 = llvm.getelementptr %res[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %cnt = llvm.load %q2 : !llvm.ptr -> i64
      %cnt1 = arith.maxui %cnt, %c1 : i64
      %avg = arith.divui %sum, %cnt1 : i64
      %mxu = arith.divui %mx, %c1000 : i64
      %wus = arith.divui %j#1, %c1000 : i64
      %rus = arith.divui %j#2, %c1000 : i64
      %m0 = llvm.mlir.addressof @m_wc : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_wavg : !llvm.ptr
      func.call @say2(%m0, %mxu, %m1, %avg) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %m2 = llvm.mlir.addressof @m_wus : !llvm.ptr
      %m3 = llvm.mlir.addressof @m_rus : !llvm.ptr
      func.call @say2(%m2, %wus, %m3, %rus) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %m4 = llvm.mlir.addressof @m_unl : !llvm.ptr
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @putu64(%un) : (i64) -> ()
      func.call @nl() : () -> ()
      scf.yield %ev : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // ---- read-only lookup sections on a cold volume -----------------------------
  // Name i: "p" and three decimal digits.
  func.func private @pname(%buf: !llvm.ptr, %i: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %p = arith.constant 112 : i8
    llvm.store %p, %buf : i8, !llvm.ptr
    %d2 = arith.divui %i, %c100 : i64
    %r2 = arith.remui %i, %c100 : i64
    %d1 = arith.divui %r2, %c10 : i64
    %d0 = arith.remui %r2, %c10 : i64
    %a2 = arith.addi %d2, %c48 : i64
    %a1 = arith.addi %d1, %c48 : i64
    %a0 = arith.addi %d0, %c48 : i64
    %b2 = arith.trunci %a2 : i64 to i8
    %b1 = arith.trunci %a1 : i64 to i8
    %b0 = arith.trunci %a0 : i64 to i8
    %q1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b2, %q1 : i8, !llvm.ptr
    %q2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b1, %q2 : i8, !llvm.ptr
    %q3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b0, %q3 : i8, !llvm.ptr
    return
  }
  // view_list callback: counts the entries named "p..." (cx: i64).
  func.func private @count_p(%cx: !llvm.ptr, %oid: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ch = llvm.load %name : !llvm.ptr -> i8
    %p = arith.constant 112 : i8
    %isp = arith.cmpi eq, %ch, %p : i8
    %len4 = arith.cmpi eq, %n, %c4 : i64
    %m = arith.andi %isp, %len4 : i1
    scf.if %m {
      %v = llvm.load %cx : !llvm.ptr -> i64
      %v1 = arith.addi %v, %c1 : i64
      llvm.store %v1, %cx : i64, !llvm.ptr
    }
    return %c0 : i64
  }
  func.func private @paged_body(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c84 = arith.constant 84 : i64
    %nobj = arith.constant 300 : i64
    %size = arith.constant 4096 : i64
    %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %ids = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %nm = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ec = scf.for %i = %c0 to %nobj step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %seed = arith.addi %i, %c1 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st0, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %e1 = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      func.call @pname(%nm, %i) : (!llvm.ptr, i64) -> ()
      %lk = llvm.call @view_link(%st0, %c0, %nm, %c4, %id) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %lok = arith.cmpi eq, %lk, %c0 : i64
      %e2 = llvm.call @t_expect(%e1, %lok, %c2) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %t = arith.constant true
    %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    %e3 = llvm.call @t_expect(%ec, %okm, %c3) : (i64, i1, i64) -> i64
    %r = scf.if %okm -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %u0 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      // obj_next from 0: the created ids appear in order (other live
      // objects, e.g. directories, may sit between them).
      %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %w:3 = scf.while (%from = %c0, %k = %c0, %go = %t) : (i64, i64, i1) -> (i64, i64, i1) {
        scf.condition(%go) %from, %k, %go : i64, i64, i1
      } do {
      ^bb0(%f: i64, %k0: i64, %g: i1):
        %x = llvm.call @obj_next(%st, %f, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %more = arith.cmpi eq, %x, %c0 : i64
        %id = llvm.load %idp : !llvm.ptr -> i64
        %inr = arith.cmpi ult, %k0, %nobj : i64
        %kc = arith.select %inr, %k0, %c0 : i64
        %ip = llvm.getelementptr %ids[%kc] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %want = llvm.load %ip : !llvm.ptr -> i64
        %hit0 = arith.cmpi eq, %id, %want : i64
        %hit1 = arith.andi %hit0, %inr : i1
        %hit = arith.andi %hit1, %more : i1
        %hk = arith.extui %hit : i1 to i64
        %k1 = arith.addi %k0, %hk : i64
        %nf = arith.addi %id, %c1 : i64
        scf.yield %nf, %k1, %more : i64, i64, i1
      }
      %walked = arith.cmpi eq, %w#1, %nobj : i64
      %e4 = llvm.call @t_expect(%e3, %walked, %c4) : (i64, i1, i64) -> i64
      %u1 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %uw = arith.subi %u1, %u0 : i64
      %cold = arith.cmpi sgt, %uw, %c0 : i64
      %e5 = llvm.call @t_expect(%e4, %cold, %c5) : (i64, i1, i64) -> i64
      // obj_class and view_lookup of every object.
      %e6 = scf.for %i = %c0 to %nobj step %c1 iter_args(%e = %e5) -> (i64) : i64 {
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %cl = llvm.call @obj_class(%st, %id) : (!llvm.ptr, i64) -> i64
        %clok = arith.cmpi sge, %cl, %c0 : i64
        %ea = llvm.call @t_expect(%e, %clok, %c6) : (i64, i1, i64) -> i64
        func.call @pname(%nm, %i) : (!llvm.ptr, i64) -> ()
        %lo = llvm.call @view_lookup(%st, %c0, %nm, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %loo = arith.cmpi eq, %lo, %id : i64
        %eb = llvm.call @t_expect(%ea, %loo, %c7) : (i64, i1, i64) -> i64
        scf.yield %eb : i64
      }
      %u2 = llvm.call @store_stat(%st, %c84) : (!llvm.ptr, i64) -> i64
      %ul = arith.subi %u2, %u1 : i64
      %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %cnt : i64, !llvm.ptr
      %fp = work.fn_addr @count_p
      %lv = llvm.call @view_list(%st, %c0, %fp, %cnt) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %np = llvm.load %cnt : !llvm.ptr -> i64
      %all = arith.cmpi eq, %np, %nobj : i64
      %c8 = arith.constant 8 : i64
      %e7 = llvm.call @t_expect(%e6, %all, %c8) : (i64, i1, i64) -> i64
      %m0 = llvm.mlir.addressof @m_pg : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_pgl : !llvm.ptr
      func.call @say2(%m0, %uw, %m1, %ul) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @nl() : () -> ()
      scf.yield %e7 : i64
    } else {
      scf.yield %e3 : i64
    }
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
