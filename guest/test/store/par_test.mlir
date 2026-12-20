// Store concurrency tests and measurements against the scratch disk with
// serial "r0store" (tools/cases/store.sh; without it the tests skip).
//
//   shard_lock     one worker per CPU (at least 4) takes shard 0's lock
//                  and, nested inside it, shard 1's 100000 times,
//                  incrementing a plain counter under each: both counters
//                  come out exact and both locks end free
//   shard_lock_bench  the same contended loop (one lock, one counter) with
//                  the test-and-set spin_lock and with the shard lock (ns
//                  per lock/unlock pair of each); then a holder keeps the
//                  lock for 2 ms of device-like waiting (asleep under the
//                  shard lock, polling under the spinlock, as a node read
//                  did) while a second task acquires it: the CPU time that
//                  waiter burns with each lock (the waiter blocks on a
//                  wait object until the lock is held); the contended
//                  loops must leave the shard lock's owner word zero
//   rd_epoch       reader tasks repeatedly enter the reader epoch, load a
//                  published record, check its magic twice with a pause in
//                  between and leave; a writer replaces the record, waits
//                  for a grace period (st_rd_sync) and poisons the old one:
//                  no reader ever sees the poison
//   rd_epoch_bench one task per CPU doing enter/exit pairs with the per-CPU
//                  counters against the former design (both counts on one
//                  shared line), ns per pair of each
//   segacct        one task per CPU creates, overwrites and deletes objects
//                  on its own shard (appends, frees and summary entries from
//                  every CPU at once, none under the segment lock), then a
//                  sync: after draining the dirty queue every segment sits
//                  in exactly the victim bin a from-scratch rebuild files it
//                  in; prints segment lock acquisitions per extent written
//                  and the workload time with 1 task and with all tasks
//   sync_group     every shard dirty, store_sync: the group commit issues
//                  at most 4 FLUSH requests (2 for all shards' ranges and
//                  records, 2 for the checkpoint; one commit per shard took
//                  2 per shard), prints them and the sync time; every
//                  object is intact after a remount
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store par test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_qlb("store shard lock bench: tasks \00")
  llvm.mlir.global internal constant @m_spin(" spin_lock ns/op \00")
  llvm.mlir.global internal constant @m_qlock(" shard lock ns/op \00")
  llvm.mlir.global internal constant @m_burn("store shard lock bench: waiter cpu us behind a 2 ms holder: spin_lock \00")
  llvm.mlir.global internal constant @m_burn2(" shard lock \00")
  llvm.mlir.global internal constant @m_rdb("store rd_epoch bench: tasks \00")
  llvm.mlir.global internal constant @m_shared(" shared-line ns/pair \00")
  llvm.mlir.global internal constant @m_pcpu(" per-cpu ns/pair \00")
  llvm.mlir.global internal constant @m_syncs("store rd_epoch: grace periods \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_left("store shard lock: owner words left \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_seg("store segacct: seg lock acquisitions \00")
  llvm.mlir.global internal constant @m_ext(" extents written \00")
  llvm.mlir.global internal constant @m_flush("store sync_group: shards \00")
  llvm.mlir.global internal constant @m_fl(" flush requests \00")
  llvm.mlir.global internal constant @m_sus(" sync us \00")
  llvm.mlir.global internal constant @m_t1(" one-task us \00")
  llvm.mlir.global internal constant @m_tn(" all-tasks us \00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_yield()
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_rd_sync(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_task_runtime(!llvm.ptr) -> i64
  llvm.func @st_seg_lock(!llvm.ptr)
  llvm.func @st_seg_unlock(!llvm.ptr)
  llvm.func @st_seg_drain(!llvm.ptr)
  llvm.func @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_segacct_rebuild(!llvm.ptr)
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64

  // Formats r0store with `shards` shards and runs body(st) -> code; the
  // volume is unmounted afterwards.  Skips without the disk.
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
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %ki = arith.index_cast %kind : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @qlock_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @qlock_bench_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 2 {
          %v = func.call @rd_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 3 {
          %v = func.call @rd_bench_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 4 {
          %v = func.call @seg_body(%st) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @sync_body(%st, %dev, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        %stf = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %zf = llvm.mlir.zero : !llvm.ptr
        %live = llvm.icmp "ne" %stf, %zf : !llvm.ptr
        scf.if %live {
          %t = arith.constant true
          %u = llvm.call @store_unmount(%stf, %t) : (!llvm.ptr, i1) -> i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func private @workers() -> i64 {
    %c4 = arith.constant 4 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %n = arith.maxui %cpus, %c4 : i64
    return %n : i64
  }
  func.func private @shard(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    return %sh : !llvm.ptr
  }

  // Runs n workers of `kind` (0 lock, 1 reader epoch) over the contexts;
  // returns the first nonzero worker result and the elapsed ns.
  func.func private @run(%cxs: !llvm.ptr, %n: i64, %kind: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %tb = arith.muli %n, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %islock = arith.cmpi eq, %kind, %c0 : i64
    %c9 = arith.constant 9 : i64
    %isobj = arith.cmpi eq, %kind, %c9 : i64
    scf.for %w = %c0 to %n step %c1 : i64 {
      %cx = llvm.getelementptr %cxs[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
      %t = scf.if %islock -> (!llvm.ptr) {
        %x = work.spawn @lock_worker(%cx) io
        scf.yield %x : !llvm.ptr
      } else {
        %y = scf.if %isobj -> (!llvm.ptr) {
          %x = work.spawn @obj_worker(%cx) io
          scf.yield %x : !llvm.ptr
        } else {
          %x = work.spawn @rd_worker(%cx) io
          scf.yield %x : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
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

  // mode 0: shard locks (sh0, and sh1 nested when set) around increments of
  // shared[0] (and shared[1]); mode 1: spin_lock on the word at shared[2].
  func.func private @lock_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sh0 = layout.load %cx, @stp_worker::@sh0 : !llvm.ptr -> !llvm.ptr
    %sh1 = layout.load %cx, @stp_worker::@sh1 : !llvm.ptr -> !llvm.ptr
    %sp = layout.load %cx, @stp_worker::@shared : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @stp_worker::@iters : !llvm.ptr -> i64
    %mode = layout.load %cx, @stp_worker::@mode : !llvm.ptr -> i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %spin = arith.cmpi eq, %mode, %c1 : i64
    %nest = llvm.icmp "ne" %sh1, %z : !llvm.ptr
    %hm = arith.cmpi uge, %mode, %c2 : i64
    %p0 = llvm.getelementptr %sp[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %sp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pw = llvm.getelementptr %sp[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    scf.if %hm {
      func.call @hold_or_wait(%sh0, %sp, %mode) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
    scf.for %i = %c0 to %n step %c1 : i64 {
      scf.if %spin {
        llvm.call @spin_lock(%pw) : (!llvm.ptr) -> ()
        %v = llvm.load %p0 : !llvm.ptr -> i64
        %v1 = arith.addi %v, %c1 : i64
        llvm.store %v1, %p0 : i64, !llvm.ptr
        llvm.call @spin_unlock(%pw) : (!llvm.ptr) -> ()
      } else {
        llvm.call @st_lock(%sh0) : (!llvm.ptr) -> ()
        %v = llvm.load %p0 : !llvm.ptr -> i64
        %v1 = arith.addi %v, %c1 : i64
        llvm.store %v1, %p0 : i64, !llvm.ptr
        scf.if %nest {
          llvm.call @st_lock(%sh1) : (!llvm.ptr) -> ()
          %u = llvm.load %p1 : !llvm.ptr -> i64
          %u1 = arith.addi %u, %c1 : i64
          llvm.store %u1, %p1 : i64, !llvm.ptr
          llvm.call @st_unlock(%sh1) : (!llvm.ptr) -> ()
        }
        llvm.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
      }
    }
    }
    return %c0 : i64
  }

  // Modes 2/3: hold the shard lock asleep / the spinlock polling for 2 ms,
  // signalling the wait object at shared[8..11] once it is held; modes
  // 4/5: block on that object, then take the shard lock / the spinlock and
  // store the CPU ns this task spent (sched_task_runtime) into shared[4].
  func.func private @hold_or_wait(%sh: !llvm.ptr, %sp: !llvm.ptr, %mode: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %hold = arith.constant 2000000 : i64
    %pw = llvm.getelementptr %sp[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %c8 = arith.constant 8 : i64
    %held = llvm.getelementptr %sp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %out = llvm.getelementptr %sp[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %mi = arith.index_cast %mode : i64 to index
    scf.index_switch %mi
    case 2 {
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      work.wake %held, %c1
      %x = llvm.call @sleep_ns(%hold) : (i64) -> i1
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield
    }
    case 3 {
      llvm.call @spin_lock(%pw) : (!llvm.ptr) -> ()
      work.wake %held, %c1
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %hold : i64
      scf.while : () -> () {
        %t = llvm.call @monotonic_ns() : () -> i64
        %more = arith.cmpi ult, %t, %end : i64
        scf.condition(%more)
      } do {
        native.pause
        scf.yield
      }
      llvm.call @spin_unlock(%pw) : (!llvm.ptr) -> ()
      scf.yield
    }
    default {
      %v = work.wait %held
      %me = llvm.call @sched_current() : () -> !llvm.ptr
      %r0 = llvm.call @sched_task_runtime(%me) : (!llvm.ptr) -> i64
      %ismutex = arith.cmpi eq, %mode, %c4 : i64
      scf.if %ismutex {
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      } else {
        llvm.call @spin_lock(%pw) : (!llvm.ptr) -> ()
        llvm.call @spin_unlock(%pw) : (!llvm.ptr) -> ()
      }
      %r1 = llvm.call @sched_task_runtime(%me) : (!llvm.ptr) -> i64
      %d = arith.subi %r1, %r0 : i64
      llvm.store %d, %out : i64, !llvm.ptr
      scf.yield
    }
    return
  }

  // CPU ns a waiter spent acquiring behind a 2 ms holder: holder mode h,
  // waiter mode h + 2.
  func.func private @burn(%st: !llvm.ptr, %sh: !llvm.ptr, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c128 = arith.constant 128 : i64
    %shared = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
    %cxs = func.call @contexts(%st, %c2, %sh, %z, %shared, %c0, %h) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %c1 = arith.constant 1 : i64
    %w = llvm.getelementptr %cxs[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
    %wm = arith.addi %h, %c2 : i64
    layout.store %wm, %w, @stp_worker::@mode : i64, !llvm.ptr
    %r:2 = func.call @run(%cxs, %c2, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %op = llvm.getelementptr %shared[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %op : !llvm.ptr -> i64
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%shared) : (!llvm.ptr) -> ()
    return %v : i64
  }

  func.func private @contexts(%st: !llvm.ptr, %n: i64, %sh0: !llvm.ptr, %sh1: !llvm.ptr, %shared: !llvm.ptr, %iters: i64, %mode: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cxsz = layout.size @stp_worker
    %b = arith.muli %n, %cxsz : i64
    %cxs = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    scf.for %w = %c0 to %n step %c1 : i64 {
      %cx = llvm.getelementptr %cxs[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
      layout.store %st, %cx, @stp_worker::@store : !llvm.ptr, !llvm.ptr
      layout.store %sh0, %cx, @stp_worker::@sh0 : !llvm.ptr, !llvm.ptr
      layout.store %sh1, %cx, @stp_worker::@sh1 : !llvm.ptr, !llvm.ptr
      layout.store %shared, %cx, @stp_worker::@shared : !llvm.ptr, !llvm.ptr
      layout.store %iters, %cx, @stp_worker::@iters : i64, !llvm.ptr
      layout.store %mode, %cx, @stp_worker::@mode : i64, !llvm.ptr
    }
    return %cxs : !llvm.ptr
  }

  func.func private @qlock_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %k = arith.constant 100000 : i64
    %n = func.call @workers() : () -> i64
    %sh0 = func.call @shard(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %sh1 = func.call @shard(%st, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %shared = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %cxs = func.call @contexts(%st, %n, %sh0, %sh1, %shared, %k, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %r:2 = func.call @run(%cxs, %n, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %want = arith.muli %n, %k : i64
    %p1 = llvm.getelementptr %shared[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %a = llvm.load %shared : !llvm.ptr -> i64
    %b = llvm.load %p1 : !llvm.ptr -> i64
    %oka = arith.cmpi eq, %a, %want : i64
    %okb = arith.cmpi eq, %b, %want : i64
    %e0 = arith.cmpi eq, %r#0, %c0 : i64
    %x0 = llvm.call @t_expect(%c0, %e0, %c1) : (i64, i1, i64) -> i64
    %x1 = llvm.call @t_expect(%x0, %oka, %c2) : (i64, i1, i64) -> i64
    %x2 = llvm.call @t_expect(%x1, %okb, %c3) : (i64, i1, i64) -> i64
    // Both mutexes are free again (no owner, no waiters).
    %o0 = layout.addr %sh0, @shard::@lock : !llvm.ptr
    %o1 = layout.addr %sh1, @shard::@lock : !llvm.ptr
    %w0 = layout.load %o0, @mutex::@owner : !llvm.ptr -> !llvm.ptr
    %w1 = layout.load %o1, @mutex::@owner : !llvm.ptr -> !llvm.ptr
    %zp = llvm.mlir.zero : !llvm.ptr
    %f0 = llvm.icmp "eq" %w0, %zp : !llvm.ptr
    %f1 = llvm.icmp "eq" %w1, %zp : !llvm.ptr
    %free = arith.andi %f0, %f1 : i1
    scf.if %free {
    } else {
      // The owner words left behind (task | flag bits).
      %ml = llvm.mlir.addressof @m_left : !llvm.ptr
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      %i0 = llvm.ptrtoint %w0 : !llvm.ptr to i64
      llvm.call @putu64(%i0) : (i64) -> ()
      %ms = llvm.mlir.addressof @m_sp : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      %i1 = llvm.ptrtoint %w1 : !llvm.ptr to i64
      llvm.call @putu64(%i1) : (i64) -> ()
      %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    }
    %c4 = arith.constant 4 : i64
    %x3 = llvm.call @t_expect(%x2, %free, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%shared) : (!llvm.ptr) -> ()
    return %x3 : i64
  }

  func.func private @qlock_bench_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %k = arith.constant 200000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = func.call @workers() : () -> i64
    %sh0 = func.call @shard(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %shared = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %cs = func.call @contexts(%st, %n, %sh0, %z, %shared, %k, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %rs:2 = func.call @run(%cs, %n, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %a = llvm.load %shared : !llvm.ptr -> i64
    llvm.store %c0, %shared : i64, !llvm.ptr
    %cq = func.call @contexts(%st, %n, %sh0, %z, %shared, %k, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %rq:2 = func.call @run(%cq, %n, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %b = llvm.load %shared : !llvm.ptr -> i64
    %ops = arith.muli %n, %k : i64
    %ns = arith.divui %rs#1, %ops : i64
    %nq = arith.divui %rq#1, %ops : i64
    %m0 = llvm.mlir.addressof @m_qlb : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_spin : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ns) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_qlock : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nq) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %oka = arith.cmpi eq, %a, %ops : i64
    %okb = arith.cmpi eq, %b, %ops : i64
    %x0 = llvm.call @t_expect(%c0, %oka, %c1) : (i64, i1, i64) -> i64
    %x1 = llvm.call @t_expect(%x0, %okb, %c2) : (i64, i1, i64) -> i64
    // The contended loops leave the shard lock unowned with no flag set.
    %lk = layout.addr %sh0, @shard::@lock : !llvm.ptr
    %lw = layout.load %lk, @mutex::@owner : !llvm.ptr -> !llvm.ptr
    %lwi = llvm.ptrtoint %lw : !llvm.ptr to i64
    %lfree = arith.cmpi eq, %lwi, %c0 : i64
    scf.if %lfree {
    } else {
      %ml = llvm.mlir.addressof @m_left : !llvm.ptr
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      llvm.call @putu64(%lwi) : (i64) -> ()
      %mnl = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
    }
    %c6 = arith.constant 6 : i64
    %x1b = llvm.call @t_expect(%x1, %lfree, %c6) : (i64, i1, i64) -> i64
    %c3h = arith.constant 3 : i64
    %c1000 = arith.constant 1000 : i64
    %bs = func.call @burn(%st, %sh0, %c3h) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bm = func.call @burn(%st, %sh0, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %m3 = llvm.mlir.addressof @m_burn : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %bsu = arith.divui %bs, %c1000 : i64
    llvm.call @putu64(%bsu) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_burn2 : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    %bmu = arith.divui %bm, %c1000 : i64
    llvm.call @putu64(%bmu) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    // Parked, not spinning: the waiter burns well under half the hold.
    %half = arith.constant 1000000 : i64
    %parked = arith.cmpi ult, %bm, %half : i64
    %c5 = arith.constant 5 : i64
    %x2 = llvm.call @t_expect(%x1b, %parked, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%cs) : (!llvm.ptr) -> ()
    llvm.call @free(%cq) : (!llvm.ptr) -> ()
    llvm.call @free(%shared) : (!llvm.ptr) -> ()
    return %x2 : i64
  }

  // Reader-epoch workers.  shared: [0] published record, [1] readers'
  // error count, [2] stop flag, [3..4] the shared-line reference counters
  // (bench mode 2), [5] epoch word of that reference.  Records: [0] magic.
  // mode 0: checking reader until stop; mode 1: writer, `iters` grace
  // periods; mode 2: reference enter/exit on the shared line; mode 3:
  // st_rd_enter/exit pairs.
  func.func private @rd_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %magic = arith.constant 6004234345560363859 : i64
    %poison = arith.constant -2401053088876216593 : i64
    %st = layout.load %cx, @stp_worker::@store : !llvm.ptr -> !llvm.ptr
    %sp = layout.load %cx, @stp_worker::@shared : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @stp_worker::@iters : !llvm.ptr -> i64
    %mode = layout.load %cx, @stp_worker::@mode : !llvm.ptr -> i64
    %pub = llvm.getelementptr %sp[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %errs = llvm.getelementptr %sp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %stop = llvm.getelementptr %sp[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %mi = arith.index_cast %mode : i64 to index
    scf.index_switch %mi
    case 0 {
      scf.while : () -> () {
        %s = llvm.load %stop atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %go = arith.cmpi eq, %s, %c0 : i64
        scf.condition(%go)
      } do {
        %ix = llvm.call @st_rd_enter(%st) : (!llvm.ptr) -> i64
        %p = llvm.load %pub atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %v1 = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.for %j = %c0 to %c64 step %c1 : i64 {
          native.pause
        }
        %v2 = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.call @st_rd_exit(%st, %ix) : (!llvm.ptr, i64) -> ()
        %b1 = arith.cmpi ne, %v1, %magic : i64
        %b2 = arith.cmpi ne, %v2, %magic : i64
        %bad = arith.ori %b1, %b2 : i1
        scf.if %bad {
          %o = llvm.atomicrmw add %errs, %c1 seq_cst : !llvm.ptr, i64
        }
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
      scf.yield
    }
    case 1 {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %q = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
        llvm.store %magic, %q atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        %old = llvm.atomicrmw xchg %pub, %q acq_rel : !llvm.ptr, !llvm.ptr
        llvm.call @st_rd_sync(%st) : (!llvm.ptr) -> ()
        llvm.store %poison, %old atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.call @free(%old) : (!llvm.ptr) -> ()
      }
      llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield
    }
    case 2 {
      %ep = llvm.getelementptr %sp[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %e = llvm.load %ep atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %ei = arith.andi %e, %c1 : i64
        %slot = arith.addi %ei, %c3 : i64
        %cp = llvm.getelementptr %sp[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o = llvm.atomicrmw add %cp, %c1 seq_cst : !llvm.ptr, i64
        %e2 = llvm.load %ep atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %o2 = llvm.atomicrmw add %cp, %cm1 seq_cst : !llvm.ptr, i64
      }
      scf.yield
    }
    default {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %ix = llvm.call @st_rd_enter(%st) : (!llvm.ptr) -> i64
        llvm.call @st_rd_exit(%st, %ix) : (!llvm.ptr, i64) -> ()
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func private @rd_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %syncs = arith.constant 300 : i64
    %magic = arith.constant 6004234345560363859 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = func.call @workers() : () -> i64
    %shared = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %q = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    llvm.store %magic, %q : i64, !llvm.ptr
    llvm.store %q, %shared : !llvm.ptr, !llvm.ptr
    // Workers 0 .. n-2 read, worker n-1 writes.
    %cxs = func.call @contexts(%st, %n, %z, %z, %shared, %syncs, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %last = arith.subi %n, %c1 : i64
    %wcx = llvm.getelementptr %cxs[%last] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
    layout.store %c1, %wcx, @stp_worker::@mode : i64, !llvm.ptr
    %r:2 = func.call @run(%cxs, %n, %c1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ep = llvm.getelementptr %shared[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %errs = llvm.load %ep : !llvm.ptr -> i64
    %m = llvm.mlir.addressof @m_syncs : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%syncs) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %ok0 = arith.cmpi eq, %r#0, %c0 : i64
    %ok1 = arith.cmpi eq, %errs, %c0 : i64
    %x0 = llvm.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %x1 = llvm.call @t_expect(%x0, %ok1, %c2) : (i64, i1, i64) -> i64
    %fin = llvm.load %shared : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%fin) : (!llvm.ptr) -> ()
    llvm.call @free(%cxs) : (!llvm.ptr) -> ()
    llvm.call @free(%shared) : (!llvm.ptr) -> ()
    return %x1 : i64
  }

  func.func private @rd_bench_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %k = arith.constant 500000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = func.call @workers() : () -> i64
    %shared = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %ca = func.call @contexts(%st, %n, %z, %z, %shared, %k, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %ra:2 = func.call @run(%ca, %n, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %cb = func.call @contexts(%st, %n, %z, %z, %shared, %k, %c3) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %rb:2 = func.call @run(%cb, %n, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ops = arith.muli %n, %k : i64
    %na = arith.divui %ra#1, %ops : i64
    %nb = arith.divui %rb#1, %ops : i64
    %m0 = llvm.mlir.addressof @m_rdb : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_shared : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%na) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_pcpu : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nb) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @free(%ca) : (!llvm.ptr) -> ()
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    llvm.call @free(%shared) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Object churn on shard @mode of the store: `iters` rounds of create (8
  // KiB), overwrite of its first 2 KiB, and deletion of every other one.
  func.func private @obj_worker(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c2k = arith.constant 2048 : i64
    %c8k = arith.constant 8192 : i64
    %st = layout.load %cx, @stp_worker::@store : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @stp_worker::@iters : !llvm.ptr -> i64
    %shard = layout.load %cx, @stp_worker::@mode : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %seed0 = arith.muli %shard, %n : i64
      %seed = arith.addi %seed0, %i : i64
      llvm.call @stt_fill(%buf, %c0, %c8k, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st, %shard, %buf, %c8k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %e2 = scf.if %ok -> (i64) {
        %s2 = arith.addi %seed, %c1 : i64
        llvm.call @stt_fill(%buf, %c0, %c2k, %s2, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %w = llvm.call @obj_write(%st, %id, %c0, %buf, %c2k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %odd = arith.andi %i, %c1 : i64
        %del = arith.cmpi ne, %odd, %c0 : i64
        %d = scf.if %del -> (i64) {
          %x = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %wbad = arith.cmpi slt, %w, %c0 : i64
        %dbad = arith.cmpi slt, %d, %c0 : i64
        %bad = arith.ori %wbad, %dbad : i1
        %ex = arith.select %bad, %c2, %c0 : i64
        scf.yield %ex : i64
      } else {
        scf.yield %c1 : i64
      }
      %none = arith.cmpi eq, %err, %c0 : i64
      %e3 = arith.select %none, %e2, %err : i64
      scf.yield %e3 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e : i64
  }

  // Victim-bin words of every segment (after draining the dirty queue).
  func.func private @bins(%st: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %ns = layout.load %st, @store::@nsegs : !llvm.ptr -> i64
    %b = arith.muli %ns, %c8 : i64
    %v = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    llvm.call @st_seg_lock(%st) : (!llvm.ptr) -> ()
    llvm.call @st_seg_drain(%st) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %e = llvm.call @st_seg_ent(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = layout.load %e, @seg::@bin : !llvm.ptr -> i64
      %bin = arith.andi %w, %c255 : i64
      %p = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %bin, %p : i64, !llvm.ptr
    }
    llvm.call @st_seg_unlock(%st) : (!llvm.ptr) -> ()
    return %v : !llvm.ptr
  }

  func.func private @seg_body(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c83 = arith.constant 83 : i64
    %c1000 = arith.constant 1000 : i64
    %k = arith.constant 96 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = func.call @workers() : () -> i64
    %nsh = layout.load %st, @store::@nshards : !llvm.ptr -> i64
    // One task alone, then every task at once; worker w uses shard w mod
    // shards (@mode).
    %c1x = func.call @contexts(%st, %c1, %z, %z, %z, %k, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %r1:2 = func.call @run(%c1x, %c1, %c9) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %l0 = llvm.call @store_stat(%st, %c83) : (!llvm.ptr, i64) -> i64
    %x0 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
    %cnx = func.call @contexts(%st, %n, %z, %z, %z, %k, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    scf.for %w = %c0 to %n step %c1 : i64 {
      %cx = llvm.getelementptr %cnx[%w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<64 x i8>
      %sh = arith.remui %w, %nsh : i64
      layout.store %sh, %cx, @stp_worker::@mode : i64, !llvm.ptr
    }
    %rn:2 = func.call @run(%cnx, %n, %c9) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %l1 = llvm.call @store_stat(%st, %c83) : (!llvm.ptr, i64) -> i64
    %x1 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
    %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %before = func.call @bins(%st) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @st_seg_lock(%st) : (!llvm.ptr) -> ()
    llvm.call @st_segacct_rebuild(%st) : (!llvm.ptr) -> ()
    llvm.call @st_seg_unlock(%st) : (!llvm.ptr) -> ()
    %after = func.call @bins(%st) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @store::@nsegs : !llvm.ptr -> i64
    %diff = scf.for %i = %c0 to %ns step %c1 iter_args(%d = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.getelementptr %after[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %b = llvm.load %q : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %a, %b : i64
      %one = arith.extui %ne : i1 to i64
      %d2 = arith.addi %d, %one : i64
      scf.yield %d2 : i64
    }
    %locks = arith.subi %l1, %l0 : i64
    %exts = arith.subi %x1, %x0 : i64
    %m0 = llvm.mlir.addressof @m_seg : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%locks) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_ext : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%exts) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_t1 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %u1 = arith.divui %r1#1, %c1000 : i64
    llvm.call @putu64(%u1) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_tn : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %un = arith.divui %rn#1, %c1000 : i64
    llvm.call @putu64(%un) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %r1#0, %c0 : i64
    %okn = arith.cmpi eq, %rn#0, %c0 : i64
    %oks = arith.cmpi eq, %sy, %c0 : i64
    %okd = arith.cmpi eq, %diff, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e1 = llvm.call @t_expect(%e0, %okn, %c2) : (i64, i1, i64) -> i64
    %e2 = llvm.call @t_expect(%e1, %oks, %c3) : (i64, i1, i64) -> i64
    %e3 = llvm.call @t_expect(%e2, %okd, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%before) : (!llvm.ptr) -> ()
    llvm.call @free(%after) : (!llvm.ptr) -> ()
    llvm.call @free(%c1x) : (!llvm.ptr) -> ()
    llvm.call @free(%cnx) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func private @flushes(%dev: !llvm.ptr) -> i64 {
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %a = llvm.call @blk_stat(%dev, %c11) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
    %r = arith.addi %a, %b : i64
    return %r : i64
  }
  func.func private @sync_body(%st: !llvm.ptr, %dev: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %size = arith.constant 20000 : i64
    %nsh = layout.load %st, @store::@nshards : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %idb = arith.muli %nsh, %c8 : i64
    %ids = llvm.call @alloc(%idb) : (i64) -> !llvm.ptr
    %e0 = scf.for %i = %c0 to %nsh step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %seed = arith.addi %i, %c5 : i64
      llvm.call @stt_fill(%buf, %c0, %size, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id = llvm.call @obj_create(%st, %i, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %ok = arith.cmpi sgt, %id, %c0 : i64
      %x = llvm.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    %f0 = func.call @flushes(%dev) : (!llvm.ptr) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %f1 = func.call @flushes(%dev) : (!llvm.ptr) -> i64
    %nf = arith.subi %f1, %f0 : i64
    %us = arith.subi %t1, %t0 : i64
    %usd = arith.divui %us, %c1000 : i64
    %m0 = llvm.mlir.addressof @m_flush : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nsh) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_fl : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nf) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_sus : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%usd) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %syok = arith.cmpi eq, %sy, %c0 : i64
    %e1 = llvm.call @t_expect(%e0, %syok, %c2) : (i64, i1, i64) -> i64
    %few = arith.cmpi ule, %nf, %c4 : i64
    %e2 = llvm.call @t_expect(%e1, %few, %c3) : (i64, i1, i64) -> i64
    // Simulated power loss right after the sync: everything is there.
    %f = arith.constant false
    %m = llvm.call @stt_remount(%st, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %mok = arith.cmpi eq, %m, %c0 : i64
    %e3 = llvm.call @t_expect(%e2, %mok, %c4) : (i64, i1, i64) -> i64
    %r = scf.if %mok -> (i64) {
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %e4 = scf.for %i = %c0 to %nsh step %c1 iter_args(%e = %e3) -> (i64) : i64 {
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %n = llvm.call @obj_read(%st2, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %seed = arith.addi %i, %c5 : i64
        %bad = llvm.call @stt_check(%buf, %c0, %size, %seed, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %okn = arith.cmpi eq, %n, %size : i64
        %okb = arith.cmpi eq, %bad, %c0 : i64
        %ok = arith.andi %okn, %okb : i1
        %c6 = arith.constant 6 : i64
        %x = llvm.call @t_expect(%e, %ok, %c6) : (i64, i1, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %e4 : i64
    } else {
      // The old volume is gone either way; nothing left to unmount.
      %z = llvm.mlir.zero : !llvm.ptr
      llvm.store %z, %out : !llvm.ptr, !llvm.ptr
      scf.yield %e3 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_store_sync_group() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c4 = arith.constant 4 : i64
    %k = arith.constant 5 : i64
    %r = func.call @with_store(%c4, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_segacct() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 300000 : i64} {
    %c4 = arith.constant 4 : i64
    %k = arith.constant 4 : i64
    %r = func.call @with_store(%c4, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_shard_lock() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c2 = arith.constant 2 : i64
    %k = arith.constant 0 : i64
    %r = func.call @with_store(%c2, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_shard_lock_bench() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c1 = arith.constant 1 : i64
    %r = func.call @with_store(%c1, %c1) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_rd_epoch() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c1 = arith.constant 1 : i64
    %k = arith.constant 2 : i64
    %r = func.call @with_store(%c1, %k) : (i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_rd_epoch_bench() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c1 = arith.constant 1 : i64
    %k = arith.constant 3 : i64
    %r = func.call @with_store(%c1, %k) : (i64, i64) -> i64
    return %r : i64
  }
}
