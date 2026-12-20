// Per-CPU request queue harness for the virtio driver tests (scsi, fs,
// crypto): runs one piece of work from every CPU and checks that the
// driver spread it over its queue set (io/vqset.mlir).
//
// There is no CPU-pinning API; like test_blk_mq, the harness spawns
// T = max(2 * CPUs, 4) batch tasks on this CPU's work-stealing deque, and
// each first spins for 3 ms so that idle CPUs steal the waiting ones.  A
// task records its CPU, then runs fn(arg, k) (k = task index), which
// returns how many of its requests failed.  Completions per queue are
// vq_stat counter 3 before and after the run.
//
//   t_mq_run(name, set, fn, arg) -> 0 | failed check   prints
//       "<name> mq: queues N cpus C queues used U" and checks: 1 every
//       request succeeded, 2 the tasks ran on more than one CPU when there
//       are several, 3 some queue completed requests, 4 more than one queue
//       did when the set has several and the tasks ran on several CPUs.
//       O(T + N) besides the work.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_mq(" mq: queues \00")
  llvm.mlir.global internal constant @m_cpus(" cpus \00")
  llvm.mlir.global internal constant @m_used(" queues used \00")
  llvm.mlir.global internal constant @m_fail(" mq: failed check \00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  func.func private @vqset_count(!llvm.ptr) -> i64
  func.func private @vqset_vq(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @mq_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %spin = arith.constant 3000000 : i64
    %run = layout.load %a, @mq_task::@run : !llvm.ptr -> !llvm.ptr
    %k = layout.load %a, @mq_task::@k : !llvm.ptr -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %until = arith.addi %t0, %spin : i64
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %until : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    %cpu = llvm.call @cpu_id() : () -> i64
    %cb = arith.minui %cpu, %c63 : i64
    %bit = arith.shli %c1, %cb : i64
    %mp = layout.addr %run, @mq_run::@mask : !llvm.ptr
    %o = llvm.atomicrmw _or %mp, %bit acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %fn = layout.load %run, @mq_run::@fn : !llvm.ptr -> !llvm.ptr
    %arg = layout.load %run, @mq_run::@arg : !llvm.ptr -> !llvm.ptr
    %f = llvm.call %fn(%arg, %k) : !llvm.ptr, (!llvm.ptr, i64) -> i64
    %fp = layout.addr %run, @mq_run::@failures : !llvm.ptr
    %o2 = llvm.atomicrmw add %fp, %f acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return %c0 : i64
  }

  func.func private @popcount(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %n = scf.for %i = %c0 to %c64 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %s = arith.shrui %x, %i : i64
      %b = arith.andi %s, %c1 : i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    return %n : i64
  }

  func.func @t_mq_run(%name: !llvm.ptr, %set: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %gc : !llvm.ptr -> i64
    %nt0 = arith.muli %cpus, %c2 : i64
    %nt = arith.maxui %nt0, %c4 : i64
    %nq = func.call @vqset_count(%set) : (!llvm.ptr) -> i64
    %runsz = layout.size @mq_run
    %tasksz = layout.size @mq_task
    %run = llvm.call @alloc_zeroed(%runsz) : (i64) -> !llvm.ptr
    layout.store %fn, %run, @mq_run::@fn : !llvm.ptr, !llvm.ptr
    layout.store %arg, %run, @mq_run::@arg : !llvm.ptr, !llvm.ptr
    // Completions per queue before the run.
    %qb = arith.muli %nq, %c8 : i64
    %before = llvm.call @alloc_zeroed(%qb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %vq = func.call @vqset_vq(%set, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.call @vq_stat(%vq, %c3) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    %ab = arith.muli %nt, %tasksz : i64
    %args = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
    %tb = arith.muli %nt, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %unspawned = scf.for %k = %c0 to %nt step %c1 iter_args(%u = %c0) -> (i64) : i64 {
      %off = arith.muli %k, %tasksz : i64
      %ap = llvm.getelementptr %args[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %run, %ap, @mq_task::@run : !llvm.ptr, !llvm.ptr
      layout.store %k, %ap, @mq_task::@k : i64, !llvm.ptr
      %t = work.spawn @mq_task(%ap) batch
      %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      %none = llvm.icmp "eq" %t, %null : !llvm.ptr
      %x = arith.extui %none : i1 to i64
      %u1 = arith.addi %u, %x : i64
      scf.yield %u1 : i64
    }
    scf.for %k = %c0 to %nt step %c1 : i64 {
      %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %t, %null : !llvm.ptr
      scf.if %some {
        %j = work.join %t
      }
    }
    %fails = layout.load %run, @mq_run::@failures atomic acquire : !llvm.ptr -> i64
    %mask = layout.load %run, @mq_run::@mask atomic acquire : !llvm.ptr -> i64
    %ncpu = func.call @popcount(%mask) : (i64) -> i64
    %used = scf.for %i = %c0 to %nq step %c1 iter_args(%u = %c0) -> (i64) : i64 {
      %vq = func.call @vqset_vq(%set, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.call @vq_stat(%vq, %c3) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b = llvm.load %p : !llvm.ptr -> i64
      %more = arith.cmpi ugt, %v, %b : i64
      %x = arith.extui %more : i1 to i64
      %u1 = arith.addi %u, %x : i64
      scf.yield %u1 : i64
    }
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %m = llvm.mlir.addressof @m_mq : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nq) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cpus : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ncpu) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_used : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @putu64(%used) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %bad = arith.addi %fails, %unspawned : i64
    %k1 = arith.cmpi eq, %bad, %c0 : i64
    %a1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %multicpu = arith.cmpi ugt, %cpus, %c1 : i64
    %spread = arith.cmpi ugt, %ncpu, %c1 : i64
    %k2 = arith.select %multicpu, %spread, %true : i1
    %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
    %k3 = arith.cmpi uge, %used, %c1 : i64
    %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
    %multiq = arith.cmpi ugt, %nq, %c1 : i64
    %need = arith.andi %multiq, %spread : i1
    %qspread = arith.cmpi ugt, %used, %c1 : i64
    %k4 = arith.select %need, %qspread, %true : i1
    %a4 = func.call @t_expect(%a3, %k4, %c4) : (i64, i1, i64) -> i64
    %failed = arith.cmpi ne, %a4, %c0 : i64
    scf.if %failed {
      llvm.call @puts(%name) : (!llvm.ptr) -> ()
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @puts(%mf) : (!llvm.ptr) -> ()
      llvm.call @putu64(%a4) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    llvm.call @free(%args) : (!llvm.ptr) -> ()
    llvm.call @free(%before) : (!llvm.ptr) -> ()
    llvm.call @free(%run) : (!llvm.ptr) -> ()
    return %a4 : i64
  }
}
