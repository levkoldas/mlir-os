// Scheduler tests.
//
// test_sched_fairness: EEVDF per queue plus balancing across CPUs, judged
// on the time the host left the guest (test/sched/hoststeal.mlir).
// Phase 1: 8 batch tasks spin until the CPUs have been busy for 2 s x
// min(CPUs, 8) of task-clock time in all (2 s of wall time without host
// steal; at most 16 s while the host takes most of it); their CPU times
// must be within max(5% of the largest, 10 ms: 2 x (batch slice + tick),
// EEVDF's lag bound per queue) plus the CPUs' host-loss spread divided by
// the tasks per CPU (8 / CPUs, at least 1): a CPU the host ran less (KVM
// steal time) or that served more interrupts gives each of its k tasks
// less, by 1/k of its extra loss, whatever the scheduler does.  Phase 1 is
// judged only when the busy time was reached within the 16 s: a host that
// left the guest less starved some spinners' CPUs and not others, which
// no allowance can tell from unfairness (phase 2 still judges).  Phase 2:
// two batch tasks pinned to each CPU spin until every CPU has been busy for
// 400 ms (at most 8 s of wall time); a pair shares one vCPU and so its
// host loss, so its CPU times must be within max(5%, 10 ms) of each other
// however busy the host is.  Prints "sched: fairness min <ns> max <ns>
// spread bp <bp> host spread <ns> busy <ns> wall <ns>" and "sched:
// fairness pairs worst <ns> of <ns> bp <bp> wall <ns>" (the pair with the
// largest difference past its tolerance, else the largest).  Codes: 1
// phase 1, 2 phase 2, 3 a task could not be spawned.
// test_sched_wake_latency: 200 wake-ups of a blocked task, each after it
// has slept 200 us (its CPU idle); p99 of wake-to-run must be < 100 us,
// less the host steal time (KVM steal time) the waker's and the woken
// task's vCPUs accrued during that wake-up (the larger of the two: while
// the host runs either one not, the wake-up cannot complete).
// test_sched_tasks: a blocked batch task appears in the registry snapshot
// (sched_tasks) with its id, class and state; after it is joined it is
// gone and sched_task_count drops by one.
// test_sched_deadline: a deadline task (1 ms per 4 ms) gets its budget
// while 2 x CPUs batch tasks saturate every CPU for 400 ms: at least 80% of
// 25% of the time its CPU had left after host steal and interrupts over
// that window (with no host steal 80 ms of 100).  A CBS reservation is
// per period of monotonic time and charged in task-clock time, so a
// period in which the host ran the vCPU for a < 4 ms still gives min(a,
// 1 ms) >= a / 4.  Prints "sched: deadline got <ns> want <ns> host <ns>
// cpu <a> -> <b>" (host: the larger loss of the CPU it started and ended
// on).
// test_sched_detach: 64 detached batch tasks run and leave the registry
// without a join; a task detached after it exited is released at once.
// test_sched_detach_irq: 256 tasks, each detached by a timer callback
// (interrupt context) 0-75 us after its spawn, around its exit on another
// CPU: sched_detach never blocks there (a detach that met a task inside
// its exit path used to block on the join object and panic in schedule),
// and every task runs once and leaves the registry.
// test_rq_bench: the compact-array run queue against the treap (spec
// 26.2).  For n = 1, 2, 3, 4, 6 and 8 batch tasks on a private queue, 20000
// rounds of pick, charge (each task its own 0.1 to 0.15 ms) and requeue run
// once on a normal queue (the array) and once on a queue marked tree_only;
// prints "rqbench: n <n> array <ns> treap <ns>" per round and checks that
// both chose the same task in every round (equal checksums).
// test_sched_lag_place, test_sched_cbs_rules: see at the tests.
// test_sched_wake_preempt: wake-up preemption.  On the last CPU two pinned
// batch spinners keep its tick running (a queued task) and a pinned
// interactive waiter blocks 50 times; a driver pinned to CPU 0 wakes it
// every 2 ms with the wake time, each time once the waiter has blocked.
// The waiter is eligible with an earlier virtual deadline than the
// spinners, so the wake-up sends the reschedule
// IPI (sched/eevdf.mlir sched_wake_preempts) and it runs within
// microseconds instead of at the busy CPU's next tick (up to 1 ms, half
// that on average).  The median wake-to-run, less the host steal of the
// waiter's CPU from its block to its run and of the driver's CPU over the
// wake-up, must be at most 200 us.  Prints "sched: wake preempt median
// <us> us max <us> us".  Skips on one CPU.
// test_sched_current_moving: 8 batch tasks call sched_current() for 1 s
// while being preempted and moved between CPUs (short sleeps in between);
// every call must return the calling task (the code is the number of
// wrong answers).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @spin_until(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @lat(dense<0> : tensor<200xi64>) {alignment = 8 : i64} : !llvm.array<200 x i64>
  // Every vCPU's steal time at the last wake-up, and the waker's CPU.
  llvm.mlir.global internal @wsteal(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @wcpu(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @cpu_id() -> i64
  llvm.mlir.global internal @objs(dense<0> : tensor<800xi64>) {alignment = 8 : i64} : !llvm.array<800 x i64>
  llvm.mlir.global internal @detached_runs(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @irq_detaches(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @check_until(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @self_slots(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @current_fn(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_fair0("sched: fairness min \00")
  llvm.mlir.global internal constant @m_fair1(" max \00")
  llvm.mlir.global internal constant @m_fair2(" spread bp \00")
  llvm.mlir.global internal constant @m_fair3(" host spread \00")
  llvm.mlir.global internal constant @m_fair4(" busy \00")
  llvm.mlir.global internal constant @m_fair5(" wall \00")
  llvm.mlir.global internal constant @m_pair0("sched: fairness pairs worst \00")
  llvm.mlir.global internal constant @m_pair1(" of \00")
  llvm.mlir.global internal constant @m_dl0("sched: deadline got \00")
  llvm.mlir.global internal constant @m_dl1(" want \00")
  llvm.mlir.global internal constant @m_dl2(" host \00")
  llvm.mlir.global internal constant @m_dl3(" cpu \00")
  llvm.mlir.global internal constant @m_dl4(" -> \00")
  // test_sched_fairness: stop request of its spinners; every CPU's host
  // loss at the start (test/sched/hoststeal.mlir t_snap).
  llvm.mlir.global internal @fair_stop(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @fair_lost(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  // test_sched_deadline: the deadline task's CPU at start and end and its
  // host loss over the window (the larger of the two CPUs').
  llvm.mlir.global internal @dl_cpu0(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dl_cpu1(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dl_lost(0 : i64) {alignment = 8 : i64} : i64
  // test_sched_wake_preempt: 50 wait objects, wake-to-run times, host
  // steal per wake-up, the spinners' stop flag.
  llvm.mlir.global internal @wp_objs(dense<0> : tensor<200xi64>) {alignment = 8 : i64} : !llvm.array<200 x i64>
  llvm.mlir.global internal @wp_lat(dense<0> : tensor<50xi64>) {alignment = 8 : i64} : !llvm.array<50 x i64>
  llvm.mlir.global internal @wp_steal(dense<0> : tensor<50xi64>) {alignment = 8 : i64} : !llvm.array<50 x i64>
  llvm.mlir.global internal @wp_stop(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @wp_task() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal constant @m_wp("sched: wake preempt median \00")
  llvm.mlir.global internal constant @m_wp_max(" us max \00")
  llvm.mlir.global internal constant @m_wp_us(" us\0A\00")
  llvm.mlir.global internal constant @m_wp_one("one CPU\00")
  func.func private @t_skip(!llvm.ptr) -> i64
  llvm.func @t_steal_ns(i64) -> i64
  llvm.func @sched_lag_in(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sched_lag_out(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sched_place_v(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sched_avg_v(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sched_eq_remove(!llvm.ptr, !llvm.ptr)
  llvm.func @sched_dl_wake_rule(!llvm.ptr)
  llvm.func @sched_dl_replenish(!llvm.ptr)
  llvm.func @t_snap(!llvm.ptr, i1)
  llvm.func @t_since(!llvm.ptr, i64, i1) -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_task_runtime(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @sched_enqueue(!llvm.ptr, !llvm.ptr)
  llvm.func @sched_pick_next(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_set_deadline(!llvm.ptr)
  llvm.func @sched_set_deadline_if_spent(!llvm.ptr)
  llvm.mlir.global internal constant @m_rq0("rqbench: n \00")
  llvm.mlir.global internal constant @m_rq1(" array \00")
  llvm.mlir.global internal constant @m_rq2(" treap \00")
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_spawn_deadline(!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @t_runtime_ns(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_tasks(!llvm.ptr, i64) -> i64
  llvm.func @sched_task_count() -> i64
  llvm.func @sched_task_id(!llvm.ptr) -> i64
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @sched_yield()
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1

  // Spins until @spin_until; returns own CPU time.
  func.func private @spinner(%unused: !llvm.ptr) -> i64 {
    %g = llvm.mlir.addressof @spin_until : !llvm.ptr
    %end = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    %me = llvm.call @sched_current() : () -> !llvm.ptr
    %rt = llvm.call @t_runtime_ns(%me) : (!llvm.ptr) -> i64
    return %rt : i64
  }

  // test_sched_fairness spinner: spins until @fair_stop; returns its own
  // CPU time.
  func.func private @fair_spinner(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @fair_stop : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %more = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    %me = llvm.call @sched_current() : () -> !llvm.ptr
    %rt = llvm.call @sched_task_runtime(%me) : (!llvm.ptr) -> i64
    return %rt : i64
  }

  // Task-clock busy time of `cpu` (sched_cpu_stat key 9).
  func.func private @busy_of(%cpu: i64) -> i64 {
    %c9 = arith.constant 9 : i64
    %b = llvm.call @sched_cpu_stat(%cpu, %c9) : (i64, i64) -> i64
    return %b : i64
  }

  // Every CPU's busy time into buf.
  func.func private @busy_snap(%buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %b = func.call @busy_of(%c) : (i64) -> i64
      %p = llvm.getelementptr %buf[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %b, %p : i64, !llvm.ptr
    }
    return
  }

  // (sum, minimum) over the CPUs of the busy time since buf.
  func.func private @busy_since(%buf: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %big = arith.constant 9223372036854775807 : i64
    %r:2 = scf.for %c = %c0 to %n step %c1 iter_args(%s = %c0, %m = %big) -> (i64, i64) : i64 {
      %b = func.call @busy_of(%c) : (i64) -> i64
      %p = llvm.getelementptr %buf[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b0 = llvm.load %p : !llvm.ptr -> i64
      %d = arith.subi %b, %b0 : i64
      %s1 = arith.addi %s, %d : i64
      %m1 = arith.minsi %m, %d : i64
      scf.yield %s1, %m1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Sleeps in 5 ms steps until the CPUs' busy time since buf reaches
  // `sum` in total and `each` on every CPU, or `cap` ns of wall time
  // passed since t0; returns the total busy time then.
  func.func private @await_busy(%buf: !llvm.ptr, %n: i64, %sum: i64, %each: i64, %t0: i64, %cap: i64) -> i64 {
    %ms5 = arith.constant 5000000 : i64
    %c0 = arith.constant 0 : i64
    %r = scf.while (%got = %c0) : (i64) -> i64 {
      %b:2 = func.call @busy_since(%buf, %n) : (!llvm.ptr, i64) -> (i64, i64)
      %now = llvm.call @monotonic_ns() : () -> i64
      %w = arith.subi %now, %t0 : i64
      %short0 = arith.cmpi slt, %b#0, %sum : i64
      %short1 = arith.cmpi slt, %b#1, %each : i64
      %short = arith.ori %short0, %short1 : i1
      %left = arith.cmpi slt, %w, %cap : i64
      %go = arith.andi %short, %left : i1
      scf.condition(%go) %b#0 : i64
    } do {
    ^bb0(%x: i64):
      %s = llvm.call @sleep_ns(%ms5) : (i64) -> i1
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Basis points of d against m (m at least 1).
  func.func private @bp(%d: i64, %m: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c10000 = arith.constant 10000 : i64
    %d1 = arith.muli %d, %c10000 : i64
    %m1 = arith.maxsi %m, %c1 : i64
    %r = arith.divsi %d1, %m1 : i64
    return %r : i64
  }

  // The tolerance of two CPU times whose larger is hi: max(5%, 10 ms).
  func.func private @fair_tol(%hi: i64) -> i64 {
    %c20 = arith.constant 20 : i64
    %quantum = arith.constant 10000000 : i64
    %pct = arith.divsi %hi, %c20 : i64
    %t = arith.maxsi %pct, %quantum : i64
    return %t : i64
  }

  // Phase 1 (header): (min, max, host spread / tasks per CPU, busy, wall),
  // or min -1 when a spinner could not be spawned.
  func.func private @fair_global(%n: i64) -> (i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %batch = arith.constant 2 : i32
    %stop = llvm.mlir.addressof @fair_stop : !llvm.ptr
    %lost = llvm.mlir.addressof @fair_lost : !llvm.ptr
    %busy0 = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %tasks = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %c0, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @busy_snap(%busy0, %n) : (!llvm.ptr, i64) -> ()
    llvm.call @t_snap(%lost, %true) : (!llvm.ptr, i1) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %fp = work.fn_addr @fair_spinner
    %spawned = scf.for %i = %c0 to %c8 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %t = llvm.call @sched_spawn(%fp, %z, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %s : !llvm.ptr, !llvm.ptr
      %got = llvm.icmp "ne" %t, %z : !llvm.ptr
      %ok1 = arith.andi %ok, %got : i1
      scf.yield %ok1 : i1
    }
    // 2 s x min(CPUs, 8) of busy time, at most 16 s of wall time.
    %two = arith.constant 2000000000 : i64
    %k = arith.minui %n, %c8 : i64
    %want = arith.muli %two, %k : i64
    %cap = arith.constant 16000000000 : i64
    %busy = func.call @await_busy(%busy0, %n, %want, %c0, %t0, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // The CPUs' host losses over the run, read while every CPU still runs
    // a spinner (so each vCPU's steal is current).
    %big = arith.constant 9223372036854775807 : i64
    %ls:2 = scf.for %c = %c0 to %n step %c1 iter_args(%lo = %big, %hi = %c0) -> (i64, i64) : i64 {
      %l = llvm.call @t_since(%lost, %c, %true) : (!llvm.ptr, i64, i1) -> i64
      %lo1 = arith.minsi %lo, %l : i64
      %hi1 = arith.maxsi %hi, %l : i64
      scf.yield %lo1, %hi1 : i64, i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %wall = arith.subi %t1, %t0 : i64
    llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%lo = %big, %hi = %c0) -> (i64, i64) : i64 {
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %got = llvm.icmp "ne" %t, %z : !llvm.ptr
      %rt = scf.if %got -> (i64) {
        %v = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %lo1 = arith.minsi %lo, %rt : i64
      %hi1 = arith.maxsi %hi, %rt : i64
      scf.yield %lo1, %hi1 : i64, i64
    }
    // Tasks per CPU: 8 / CPUs, at least 1.
    %per0 = arith.divui %c8, %n : i64
    %per = arith.maxui %per0, %c1 : i64
    %hs = arith.subi %ls#1, %ls#0 : i64
    %host = arith.divui %hs, %per : i64
    %lo = arith.select %spawned, %r#0, %neg : i64
    return %lo, %r#1, %host, %busy, %wall : i64, i64, i64, i64, i64
  }

  // Phase 2 (header): (worst pair's difference, its larger time, whether
  // every pair was within its tolerance, wall), the worst pair being the
  // one furthest past (or closest to) its tolerance; difference -1 when a
  // spinner could not be spawned.
  func.func private @fair_pairs(%n: i64) -> (i64, i64, i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %batch = arith.constant 2 : i32
    %stop = llvm.mlir.addressof @fair_stop : !llvm.ptr
    %busy0 = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %n2 = arith.muli %n, %c2 : i64
    %tasks = llvm.alloca %n2 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %c0, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @busy_snap(%busy0, %n) : (!llvm.ptr, i64) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %fp = work.fn_addr @fair_spinner
    %spawned = scf.for %i = %c0 to %n2 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %cpu = arith.divui %i, %c2 : i64
      %t = llvm.call @sched_spawn_on(%fp, %z, %batch, %cpu) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %s : !llvm.ptr, !llvm.ptr
      %got = llvm.icmp "ne" %t, %z : !llvm.ptr
      %ok1 = arith.andi %ok, %got : i1
      scf.yield %ok1 : i1
    }
    %each = arith.constant 400000000 : i64
    %cap = arith.constant 8000000000 : i64
    %busy = func.call @await_busy(%busy0, %n, %c0, %each, %t0, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %wall = arith.subi %t1, %t0 : i64
    llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // Worst pair by excess over its tolerance (difference - tolerance).
    %low = arith.constant -9223372036854775807 : i64
    %r:4 = scf.for %c = %c0 to %n step %c1 iter_args(%wd = %c0, %wh = %c0, %wx = %low, %all = %true) -> (i64, i64, i64, i1) : i64 {
      %i0 = arith.muli %c, %c2 : i64
      %i1 = arith.addi %i0, %c1 : i64
      %s0 = llvm.getelementptr %tasks[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %s1 = llvm.getelementptr %tasks[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %ta = llvm.load %s0 : !llvm.ptr -> !llvm.ptr
      %tb = llvm.load %s1 : !llvm.ptr -> !llvm.ptr
      %ga = llvm.icmp "ne" %ta, %z : !llvm.ptr
      %gb = llvm.icmp "ne" %tb, %z : !llvm.ptr
      %a = scf.if %ga -> (i64) {
        %v = llvm.call @sched_join(%ta) : (!llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %b = scf.if %gb -> (i64) {
        %v = llvm.call @sched_join(%tb) : (!llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %hi = arith.maxsi %a, %b : i64
      %lo = arith.minsi %a, %b : i64
      %d = arith.subi %hi, %lo : i64
      %tol = func.call @fair_tol(%hi) : (i64) -> i64
      %x = arith.subi %d, %tol : i64
      %ok = arith.cmpi sle, %x, %c0 : i64
      %worse = arith.cmpi sgt, %x, %wx : i64
      %wd1 = arith.select %worse, %d, %wd : i64
      %wh1 = arith.select %worse, %hi, %wh : i64
      %wx1 = arith.select %worse, %x, %wx : i64
      %all1 = arith.andi %all, %ok : i1
      scf.yield %wd1, %wh1, %wx1, %all1 : i64, i64, i64, i1
    }
    %wd = arith.select %spawned, %r#0, %neg : i64
    return %wd, %r#1, %r#3, %wall : i64, i64, i1, i64
  }

  func.func @test_sched_fairness() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %neg = arith.constant -1 : i64
    %nl = arith.constant 10 : i8
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n0 = llvm.load %cg : !llvm.ptr -> i64
    %mx = arith.constant 64 : i64
    %n = arith.minui %n0, %mx : i64
    %g:5 = func.call @fair_global(%n) : (i64) -> (i64, i64, i64, i64, i64)
    %c8f = arith.constant 8 : i64
    %d = arith.subi %g#1, %g#0 : i64
    %m0 = llvm.mlir.addressof @m_fair0 : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_fair1 : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_fair2 : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_fair3 : !llvm.ptr
    %m4 = llvm.mlir.addressof @m_fair4 : !llvm.ptr
    %m5 = llvm.mlir.addressof @m_fair5 : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%g#0) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%g#1) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %sbp = func.call @bp(%d, %g#1) : (i64, i64) -> i64
    llvm.call @putu64(%sbp) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%g#2) : (i64) -> ()
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%g#3) : (i64) -> ()
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    llvm.call @putu64(%g#4) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %tol1 = func.call @fair_tol(%g#1) : (i64) -> i64
    %allow = arith.addi %tol1, %g#2 : i64
    %within = arith.cmpi sle, %d, %allow : i64
    // Judged only when the CPUs did the phase's busy time before its wall
    // limit: a host that left them less ran some spinners' CPUs and not
    // others, which no per-task allowance can tell from unfairness (the
    // pinned pairs still judge the weights then).
    %s2 = arith.constant 2000000000 : i64
    %n8 = arith.minui %n, %c8f : i64
    %target = arith.muli %s2, %n8 : i64
    %short = arith.cmpi ult, %g#3, %target : i64
    %fair1 = arith.ori %within, %short : i1
    %spawned1 = arith.cmpi ne, %g#0, %neg : i64
    %p:4 = func.call @fair_pairs(%n) : (i64) -> (i64, i64, i1, i64)
    %q0 = llvm.mlir.addressof @m_pair0 : !llvm.ptr
    %q1 = llvm.mlir.addressof @m_pair1 : !llvm.ptr
    llvm.call @puts(%q0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%p#0) : (i64) -> ()
    llvm.call @puts(%q1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%p#1) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %pbp = func.call @bp(%p#0, %p#1) : (i64, i64) -> i64
    llvm.call @putu64(%pbp) : (i64) -> ()
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    llvm.call @putu64(%p#3) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %spawned2 = arith.cmpi ne, %p#0, %neg : i64
    %spawned = arith.andi %spawned1, %spawned2 : i1
    %e1 = func.call @t_expect(%c0, %spawned, %c3) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %fair1, %c1) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %p#2, %c2) : (i64, i1, i64) -> i64
    return %e3 : i64
  }

  // Steal time `cpu`'s vCPU accrued since the last wake-up's snapshot
  // (0 without KVM steal time).
  func.func private @stolen_since(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @wsteal : !llvm.ptr
    %p = llvm.getelementptr %g[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %s0 = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s1 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %known = arith.cmpi sge, %s0, %c0 : i64
    %d0 = arith.subi %s1, %s0 : i64
    %d1 = arith.maxsi %d0, %c0 : i64
    %d = arith.select %known, %d1, %c0 : i64
    return %d : i64
  }

  // Waiter: block on objs[i] (value = wake timestamp), record latency.
  func.func private @waiter(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c200 = arith.constant 200 : i64
    %og = llvm.mlir.addressof @objs : !llvm.ptr
    %lg = llvm.mlir.addressof @lat : !llvm.ptr
    scf.for %i = %c0 to %c200 step %c1 : i64 {
      %oi = arith.muli %i, %c4 : i64
      %o = llvm.getelementptr %og[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t0 = llvm.call @wait_block(%o) : (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d0 = arith.subi %t1, %t0 : i64
      // Steal of this vCPU and the waker's since the wake-up (header).
      %me = llvm.call @cpu_id() : () -> i64
      %wcg = llvm.mlir.addressof @wcpu : !llvm.ptr
      %wc = llvm.load %wcg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %sme = func.call @stolen_since(%me) : (i64) -> i64
      %swc = func.call @stolen_since(%wc) : (i64) -> i64
      %st = arith.maxsi %sme, %swc : i64
      %d = arith.subi %d0, %st : i64
      %lp = llvm.getelementptr %lg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %lp : i64, !llvm.ptr
    }
    return %c0 : i64
  }

  func.func @test_sched_wake_latency() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c200 = arith.constant 200 : i64
    %og = llvm.mlir.addressof @objs : !llvm.ptr
    scf.for %i = %c0 to %c200 step %c1 : i64 {
      %oi = arith.muli %i, %c4 : i64
      %o = llvm.getelementptr %og[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
    }
    %fp = work.fn_addr @waiter
    %z = llvm.mlir.zero : !llvm.ptr
    %interactive = arith.constant 0 : i32
    %t = llvm.call @sched_spawn(%fp, %z, %interactive) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %gap = arith.constant 200000 : i64
    scf.for %i = %c0 to %c200 step %c1 : i64 {
      %s = llvm.call @sleep_ns(%gap) : (i64) -> i1
      %oi = arith.muli %i, %c4 : i64
      %o = llvm.getelementptr %og[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      // Snapshot every vCPU's steal time and the waker's CPU.
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %nc0 = llvm.load %cg : !llvm.ptr -> i64
      %c64 = arith.constant 64 : i64
      %nc = arith.minui %nc0, %c64 : i64
      %wsg = llvm.mlir.addressof @wsteal : !llvm.ptr
      scf.for %c = %c0 to %nc step %c1 : i64 {
        %sv = llvm.call @kvm_steal_ns(%c) : (i64) -> i64
        %sp = llvm.getelementptr %wsg[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %sv, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %mc = llvm.call @cpu_id() : () -> i64
      %wcg = llvm.mlir.addressof @wcpu : !llvm.ptr
      llvm.store %mc, %wcg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      llvm.call @wait_wake(%o, %now) : (!llvm.ptr, i64) -> ()
    }
    %j = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    // p99 of 200 samples: at most 2 may reach 100 us.
    %lg = llvm.mlir.addressof @lat : !llvm.ptr
    %limit = arith.constant 100000 : i64
    %slow = scf.for %i = %c0 to %c200 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %lg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %over = arith.cmpi sge, %l, %limit : i64
      %n1 = arith.addi %n, %c1 : i64
      %nn = arith.select %over, %n1, %n : i64
      scf.yield %nn : i64
    }
    %c2 = arith.constant 2 : i64
    %ok = arith.cmpi sle, %slow, %c2 : i64
    %res = arith.select %ok, %c0, %slow : i64
    return %res : i64
  }

  // test_sched_deadline's deadline task: spins until @spin_until, records
  // the CPU it started and ended on and the larger host loss of the two
  // since @fair_lost's snapshot; returns its CPU time.
  func.func private @dl_spinner(%unused: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %c0p = llvm.mlir.addressof @dl_cpu0 : !llvm.ptr
    %c1p = llvm.mlir.addressof @dl_cpu1 : !llvm.ptr
    %lp = llvm.mlir.addressof @dl_lost : !llvm.ptr
    %snap = llvm.mlir.addressof @fair_lost : !llvm.ptr
    %a = llvm.call @cpu_id() : () -> i64
    llvm.store %a, %c0p : i64, !llvm.ptr
    %rt = func.call @spinner(%unused) : (!llvm.ptr) -> i64
    %b = llvm.call @cpu_id() : () -> i64
    llvm.store %b, %c1p : i64, !llvm.ptr
    %la = llvm.call @t_since(%snap, %a, %true) : (!llvm.ptr, i64, i1) -> i64
    %lb = llvm.call @t_since(%snap, %b, %true) : (!llvm.ptr, i64, i1) -> i64
    %l = arith.maxsi %la, %lb : i64
    llvm.store %l, %lp : i64, !llvm.ptr
    return %rt : i64
  }

  func.func @test_sched_deadline() -> i64 attributes {test.exclusive} {
    %true = arith.constant true
    %n = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %n : !llvm.ptr -> i64
    %g = llvm.mlir.addressof @spin_until : !llvm.ptr
    %snap = llvm.mlir.addressof @fair_lost : !llvm.ptr
    llvm.call @t_snap(%snap, %true) : (!llvm.ptr, i1) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %dur = arith.constant 400000000 : i64
    %end = arith.addi %now, %dur : i64
    llvm.store %end, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %fp = work.fn_addr @spinner
    %fd = work.fn_addr @dl_spinner
    %z = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %k = arith.muli %cpus, %c2 : i64
    %tasks = llvm.alloca %k x !llvm.ptr : (i64) -> !llvm.ptr
    %batch = arith.constant 2 : i32
    scf.for %i = %c0 to %k step %c1 : i64 {
      %t = llvm.call @sched_spawn(%fp, %z, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %s : !llvm.ptr, !llvm.ptr
    }
    %q = arith.constant 1000000 : i64
    %p = arith.constant 4000000 : i64
    %dt = llvm.call @sched_spawn_deadline(%fd, %z, %q, %p) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    scf.for %i = %c0 to %k step %c1 : i64 {
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    }
    %got = llvm.call @sched_join(%dt) : (!llvm.ptr) -> i64
    // 25% of the time its CPU had over the window, of which 80%: with no
    // host loss 80 ms of the 100 ms reserved over 400 ms.
    %lp = llvm.mlir.addressof @dl_lost : !llvm.ptr
    %lost = llvm.load %lp : !llvm.ptr -> i64
    %avail0 = arith.subi %dur, %lost : i64
    %avail = arith.maxsi %avail0, %c0 : i64
    %want = arith.divsi %avail, %c5 : i64
    %ok = arith.cmpi sge, %got, %want : i64
    %m0 = llvm.mlir.addressof @m_dl0 : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_dl1 : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_dl2 : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_dl3 : !llvm.ptr
    %m4 = llvm.mlir.addressof @m_dl4 : !llvm.ptr
    %ca = llvm.mlir.addressof @dl_cpu0 : !llvm.ptr
    %cb = llvm.mlir.addressof @dl_cpu1 : !llvm.ptr
    %va = llvm.load %ca : !llvm.ptr -> i64
    %vb = llvm.load %cb : !llvm.ptr -> i64
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%got) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%want) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%lost) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%va) : (i64) -> ()
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%vb) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %res = arith.select %ok, %c0, %c1 : i64
    return %res : i64
  }

  func.func private @blocker(%w: !llvm.ptr) -> i64 {
    %v = llvm.call @wait_block(%w) : (!llvm.ptr) -> i64
    return %v : i64
  }

  // Record of task `id` in a snapshot of n records: (found, class, state).
  func.func private @find_task(%buf: !llvm.ptr, %n: i64, %id: i64) -> (i1, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %f = arith.constant false
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%found = %f, %cls = %cm1, %st = %cm1) -> (i1, i64, i64) : i64 {
      %isz = layout.size @task_info
      %o = arith.muli %i, %isz : i64
      %rec = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rid = layout.load %rec, @task_info::@id : !llvm.ptr -> i64
      %rc = layout.load %rec, @task_info::@class : !llvm.ptr -> i64
      %rs = layout.load %rec, @task_info::@state : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %rid, %id : i64
      %f2 = arith.ori %found, %hit : i1
      %c2 = arith.select %hit, %rc, %cls : i64
      %s2 = arith.select %hit, %rs, %st : i64
      scf.yield %f2, %c2, %s2 : i1, i64, i64
    }
    return %r#0, %r#1, %r#2 : i1, i64, i64
  }

  func.func @test_sched_tasks() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %max = arith.constant 1024 : i64
    %c48 = arith.constant 48 : i64
    %ms5 = arith.constant 5000000 : i64
    %w = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %bfp = work.fn_addr @blocker
    %batch = arith.constant 2 : i32
    %t = llvm.call @sched_spawn(%bfp, %w, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %id = llvm.call @sched_task_id(%t) : (!llvm.ptr) -> i64
    %s = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %bytes = arith.muli %max, %c48 : i64
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %n1 = llvm.call @sched_tasks(%buf, %max) : (!llvm.ptr, i64) -> i64
    %cnt1 = llvm.call @sched_task_count() : () -> i64
    %f1:3 = func.call @find_task(%buf, %n1, %id) : (!llvm.ptr, i64, i64) -> (i1, i64, i64)
    %okc = arith.cmpi eq, %f1#1, %c2 : i64
    %oks = arith.cmpi eq, %f1#2, %c2 : i64
    %idpos = arith.cmpi sgt, %id, %c0 : i64
    llvm.call @wait_wake(%w, %c7) : (!llvm.ptr, i64) -> ()
    %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    %okr = arith.cmpi eq, %r, %c7 : i64
    %n2 = llvm.call @sched_tasks(%buf, %max) : (!llvm.ptr, i64) -> i64
    %cnt2 = llvm.call @sched_task_count() : () -> i64
    %f2:3 = func.call @find_task(%buf, %n2, %id) : (!llvm.ptr, i64, i64) -> (i1, i64, i64)
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %t1 = arith.constant true
    %gone = arith.xori %f2#0, %t1 : i1
    %cntm = arith.subi %cnt1, %c1 : i64
    %okcnt = arith.cmpi eq, %cnt2, %cntm : i64
    %v0 = arith.select %okcnt, %c0, %c5 : i64
    %v1 = arith.select %gone, %v0, %c4 : i64
    %v2 = arith.select %okr, %v1, %c3 : i64
    %ok1 = arith.andi %okc, %oks : i1
    %ok2 = arith.andi %ok1, %idpos : i1
    %v3 = arith.select %ok2, %v2, %c2 : i64
    %v4 = arith.select %f1#0, %v3, %c1 : i64
    return %v4 : i64
  }

  func.func private @detached_body(%unused: !llvm.ptr) -> i64 {
    %g = llvm.mlir.addressof @detached_runs : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    return %c1 : i64
  }

  // Polls (1 ms steps, at most 2 s) until sched_task_count() <= want.
  func.func private @await_count(%want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 1000000 : i64
    %limit = arith.constant 2000 : i64
    %k = scf.while (%i = %c0) : (i64) -> i64 {
      %n = llvm.call @sched_task_count() : () -> i64
      %over = arith.cmpi ugt, %n, %want : i64
      %left = arith.cmpi ult, %i, %limit : i64
      %go = arith.andi %over, %left : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %n = llvm.call @sched_task_count() : () -> i64
    %ok = arith.cmpi ule, %n, %want : i64
    return %ok : i1
  }

  func.func @test_sched_detach() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %g = llvm.mlir.addressof @detached_runs : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %base = llvm.call @sched_task_count() : () -> i64
    %fp = work.fn_addr @detached_body
    %z = llvm.mlir.zero : !llvm.ptr
    %batch = arith.constant 2 : i32
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %t = llvm.call @sched_spawn(%fp, %z, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    }
    %ok1 = func.call @await_count(%base) : (i64) -> i1
    // Detach after exit: the task has run (counter) and switched out.
    %t = llvm.call @sched_spawn(%fp, %z, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %c2000 = arith.constant 2000 : i64
    %w = scf.while (%i = %c0) : (i64) -> i64 {
      %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %short = arith.cmpi ult, %n, %c65 : i64
      %left = arith.cmpi ult, %i, %c2000 : i64
      %go = arith.andi %short, %left : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %s5 = arith.constant 5000000 : i64
    %sl = llvm.call @sleep_ns(%s5) : (i64) -> i1
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    %n2 = llvm.call @sched_task_count() : () -> i64
    %ok2 = arith.cmpi ule, %n2, %base : i64
    %runs = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok3 = arith.cmpi eq, %runs, %c65 : i64
    // Codes: 1 detached tasks stayed registered, 2 late detach not
    // released at once, 3 wrong run count.
    %e3 = arith.select %ok3, %c0, %c3 : i64
    %e2 = arith.select %ok2, %e3, %c2 : i64
    %e1 = arith.select %ok1, %e2, %c1 : i64
    return %e1 : i64
  }

  // ---- detach from interrupt context -----------------------------------
  func.func private @detach_cb(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    llvm.call @sched_detach(%ctx) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @irq_detaches : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    return
  }
  func.func @test_sched_detach_irq() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %n = arith.constant 256 : i64
    %step = arith.constant 5000 : i64
    %limit = arith.constant 100000000 : i64
    %g = llvm.mlir.addressof @detached_runs : !llvm.ptr
    %gd = llvm.mlir.addressof @irq_detaches : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %gd atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %base = llvm.call @sched_task_count() : () -> i64
    %fp = work.fn_addr @detached_body
    %cb = work.fn_addr @detach_cb
    %z = llvm.mlir.zero : !llvm.ptr
    %batch = arith.constant 2 : i32
    %tsz = layout.size @timer
    %tm = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Each task is detached by a timer callback 0-75 us after its spawn,
    // around the time it exits on another CPU.
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %t = llvm.call @sched_spawn(%fp, %z, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      llvm.call @timer_init(%tm, %cb, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %k = arith.remui %i, %c16 : i64
      %d = arith.muli %k, %step : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %at = arith.addi %now, %d : i64
      %armed = llvm.call @timer_add(%tm, %at) : (!llvm.ptr, i64) -> i1
      %want = arith.addi %i, %c1 : i64
      %end = arith.addi %now, %limit : i64
      %t1 = arith.constant true
      %fired = scf.while (%go = %armed) : (i1) -> i1 {
        %v = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %done = arith.cmpi uge, %v, %want : i64
        %tnow = llvm.call @monotonic_ns() : () -> i64
        %late = arith.cmpi uge, %tnow, %end : i64
        %stop = arith.ori %done, %late : i1
        %nstop = arith.xori %stop, %t1 : i1
        %more = arith.andi %go, %nstop : i1
        %res = arith.andi %go, %done : i1
        scf.condition(%more) %res : i1
      } do {
      ^bb0(%x: i1):
        native.pause
        scf.yield %t1 : i1
      }
      %miss = arith.xori %fired, %t1 : i1
      %m1 = arith.extui %miss : i1 to i64
      %b1 = arith.addi %b, %m1 : i64
      scf.yield %b1 : i64
    }
    %ok1 = arith.cmpi eq, %bad, %c0 : i64
    %ok2 = func.call @await_count(%base) : (i64) -> i1
    %runs = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok3 = arith.cmpi eq, %runs, %n : i64
    // Codes: 1 a detaching callback did not run, 2 detached tasks stayed
    // registered, 3 wrong run count.
    %e3 = arith.select %ok3, %c0, %c3 : i64
    %e2 = arith.select %ok2, %e3, %c2 : i64
    %e1 = arith.select %ok1, %e2, %c1 : i64
    return %e1 : i64
  }

  // Runs the pick/charge/requeue stream with n of the tasks at ts (512 B
  // each) on a fresh queue (tree_only as given); returns (ns per round,
  // checksum of the picks).
  func.func private @rq_run(%ts: !llvm.ptr, %n: i64, %tree: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c31 = arith.constant 31 : i64
    %c1024 = arith.constant 1024 : i64
    %rounds = arith.constant 20000 : i64
    %base = arith.constant 100000 : i64
    %spread = arith.constant 50000 : i64
    %k7919 = arith.constant 7919 : i64
    %tsz = layout.size @task
    %rsz = layout.size @rq
    %rq = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    layout.store %tree, %rq, @rq::@tree_only : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %tsz : i64
      %t = llvm.getelementptr %ts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %c2, %t, @task::@class : i64, !llvm.ptr
      layout.store %c1024, %t, @task::@weight : i64, !llvm.ptr
      layout.store %c1024, %t, @task::@base_weight : i64, !llvm.ptr
      layout.store %c0, %t, @task::@donated : i64, !llvm.ptr
      %v0 = arith.muli %i, %c1024 : i64
      layout.store %v0, %t, @task::@vruntime : i64, !llvm.ptr
      llvm.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
      llvm.call @sched_enqueue(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %sum = scf.for %r = %c0 to %rounds step %c1 iter_args(%h = %c0) -> (i64) : i64 {
      %t = llvm.call @sched_pick_next(%rq) : (!llvm.ptr) -> !llvm.ptr
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %bi = llvm.ptrtoint %ts : !llvm.ptr to i64
      %off = arith.subi %ti, %bi : i64
      %idx = arith.divui %off, %tsz : i64
      %m = arith.muli %idx, %k7919 : i64
      %j = arith.remui %m, %spread : i64
      %d = arith.addi %base, %j : i64
      %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
      %v1 = arith.addi %v, %d : i64
      layout.store %v1, %t, @task::@vruntime : i64, !llvm.ptr
      llvm.call @sched_set_deadline_if_spent(%t) : (!llvm.ptr) -> ()
      llvm.call @sched_enqueue(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %h1 = arith.muli %h, %c31 : i64
      %h2 = arith.addi %h1, %idx : i64
      scf.yield %h2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %wall = arith.subi %t1, %t0 : i64
    %ns = arith.divui %wall, %rounds : i64
    llvm.call @free(%rq) : (!llvm.ptr) -> ()
    return %ns, %sum : i64, i64
  }

  func.func @test_rq_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %nl = arith.constant 10 : i8
    %tsz = layout.size @task
    %all = arith.muli %tsz, %c8 : i64
    %ts = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %sizes = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %p1 = llvm.getelementptr %sizes[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %sizes[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %sizes[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %sizes[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %sizes[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c1, %sizes : i64, !llvm.ptr
    llvm.store %c2, %p1 : i64, !llvm.ptr
    llvm.store %c3, %p2 : i64, !llvm.ptr
    llvm.store %c4, %p3 : i64, !llvm.ptr
    llvm.store %c6, %p4 : i64, !llvm.ptr
    llvm.store %c8, %p5 : i64, !llvm.ptr
    %bad = scf.for %k = %c0 to %c6 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %sizes[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %sp : !llvm.ptr -> i64
      %a:2 = func.call @rq_run(%ts, %n, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %t:2 = func.call @rq_run(%ts, %n, %c1) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %m0 = llvm.mlir.addressof @m_rq0 : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%n) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_rq1 : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%a#0) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_rq2 : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%t#0) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      %same = arith.cmpi eq, %a#1, %t#1 : i64
      %one = arith.extui %same : i1 to i64
      %diff = arith.subi %c1, %one : i64
      %b1 = arith.addi %b, %diff : i64
      scf.yield %b1 : i64
    }
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %r = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // A checker: waits for its handle in *slot, then until @check_until
  // compares sched_current() with it in bursts of 16384 calls (about
  // 100 us), each followed by a 100 us sleep.  With 8 checkers on 4 CPUs
  // the wake-ups preempt running checkers while other CPUs go idle and
  // steal queued ones, so checkers are preempted mid-call and resume on
  // other CPUs throughout.  Returns the number of wrong answers.
  func.func private @self_checker(%slot: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %burst = arith.constant 16384 : i64
    %nap = arith.constant 100000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %self = scf.while : () -> !llvm.ptr {
      %h = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %h, %z : !llvm.ptr
      scf.condition(%none) %h : !llvm.ptr
    } do {
    ^bb0(%h: !llvm.ptr):
      llvm.call @sched_yield() : () -> ()
      scf.yield
    }
    %g = llvm.mlir.addressof @check_until : !llvm.ptr
    %end = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %bad = scf.while (%b = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more) %b : i64
    } do {
    ^bb0(%b: i64):
      %b1 = scf.for %i = %c0 to %burst step %c1 iter_args(%acc = %b) -> (i64) : i64 {
        // Through a volatile function pointer, so every iteration runs
        // sched_current itself (inlined, its loads would be hoisted out of
        // the loop and the window between them hit once per burst).
        %fpp = llvm.mlir.addressof @current_fn : !llvm.ptr
        %cf = llvm.load volatile %fpp : !llvm.ptr -> !llvm.ptr
        %cur = llvm.call %cf() : !llvm.ptr, () -> !llvm.ptr
        %wrong = llvm.icmp "ne" %cur, %self : !llvm.ptr
        %w = arith.extui %wrong : i1 to i64
        %acc1 = arith.addi %acc, %w : i64
        scf.yield %acc1 : i64
      }
      %s = llvm.call @sleep_ns(%nap) : (i64) -> i1
      scf.yield %b1 : i64
    }
    return %bad : i64
  }

  func.func @test_sched_current_moving() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %slots = llvm.mlir.addressof @self_slots : !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %p = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %z, %p atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    }
    %now = llvm.call @monotonic_ns() : () -> i64
    %span = arith.constant 1000000000 : i64
    %end = arith.addi %now, %span : i64
    %g = llvm.mlir.addressof @check_until : !llvm.ptr
    llvm.store %end, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %cfn = work.fn_addr @sched_current
    %cfp = llvm.mlir.addressof @current_fn : !llvm.ptr
    llvm.store %cfn, %cfp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @self_checker
    %batch = arith.constant 2 : i32
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %p = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.call @sched_spawn(%fp, %p, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      llvm.store %t, %p atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    }
    %bad = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
      %acc1 = arith.addi %acc, %r : i64
      scf.yield %acc1 : i64
    }
    // The code is the number of wrong answers.
    return %bad : i64
  }

  //===-- lag placement, CBS rules, wake-up preemption --------------------===//

  // A batch-class task record t of weight w at vruntime v, outside any
  // queue.
  func.func private @lag_task(%t: !llvm.ptr, %v: i64, %w: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    layout.store %c2, %t, @task::@class : i64, !llvm.ptr
    layout.store %w, %t, @task::@weight : i64, !llvm.ptr
    layout.store %w, %t, @task::@base_weight : i64, !llvm.ptr
    layout.store %c0, %t, @task::@donated : i64, !llvm.ptr
    layout.store %v, %t, @task::@vruntime : i64, !llvm.ptr
    llvm.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
    return
  }

  // |a - b| <= 2 (the floor of V and the placement's division).
  func.func private @near2(%a: i64, %b: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %d = arith.subi %a, %b : i64
    %c0 = arith.constant 0 : i64
    %nd = arith.subi %c0, %d : i64
    %ad = arith.maxsi %d, %nd : i64
    %r = arith.cmpi sle, %ad, %c2 : i64
    return %r : i1
  }

  // test_sched_lag_place: lag is preserved across queues (sched/eevdf.mlir
  // Lag, Linux 6.6 place_entity).  Private queue S holds A, B, C (weight
  // 1024, vruntime 0, 3 ms, 1 ms), queue D holds D1 (1024, 10 ms) and D2
  // (2048, 12 ms).  C moves from S to D as a steal moves it (lag on S,
  // removed, placed on D): its lag on D afterwards equals its lag on S
  // (-1/3 ms, a credit); placing at V + lag instead leaves 3/4 of it
  // (code 1).  A task F on no queue 2 ms ahead of D's average carries the
  // debt W (v - V) / (W + w) (code 2) and placing it with that debt puts
  // it back at its vruntime (code 3), where its lag on D is that debt
  // (code 4).  Within 2 ns (the floor of V, the placement's division).
  func.func @test_sched_lag_place() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %w1 = arith.constant 1024 : i64
    %w2 = arith.constant 2048 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms2 = arith.constant 2000000 : i64
    %ms3 = arith.constant 3000000 : i64
    %ms10 = arith.constant 10000000 : i64
    %ms12 = arith.constant 12000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @rq
    %tsz = layout.size @task
    %s = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %d = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %all = arith.muli %tsz, %c6 : i64
    %ts = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %o1 = arith.muli %tsz, %c1 : i64
    %o2 = arith.muli %tsz, %c2 : i64
    %o3 = arith.muli %tsz, %c3 : i64
    %o4 = arith.muli %tsz, %c4 : i64
    %c5 = arith.constant 5 : i64
    %o5 = arith.muli %tsz, %c5 : i64
    %ta = llvm.getelementptr %ts[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tb = llvm.getelementptr %ts[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tc = llvm.getelementptr %ts[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %td1 = llvm.getelementptr %ts[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %td2 = llvm.getelementptr %ts[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tf = llvm.getelementptr %ts[%o5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @lag_task(%ta, %c0, %w1) : (!llvm.ptr, i64, i64) -> ()
    func.call @lag_task(%tb, %ms3, %w1) : (!llvm.ptr, i64, i64) -> ()
    func.call @lag_task(%tc, %ms1, %w1) : (!llvm.ptr, i64, i64) -> ()
    func.call @lag_task(%td1, %ms10, %w1) : (!llvm.ptr, i64, i64) -> ()
    func.call @lag_task(%td2, %ms12, %w2) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @sched_enqueue(%s, %ta) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sched_enqueue(%s, %tb) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sched_enqueue(%s, %tc) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sched_enqueue(%d, %td1) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sched_enqueue(%d, %td2) : (!llvm.ptr, !llvm.ptr) -> ()
    // C: S -> D.
    %lag = llvm.call @sched_lag_in(%s, %z, %tc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @sched_eq_remove(%s, %tc) : (!llvm.ptr, !llvm.ptr) -> ()
    %vc = llvm.call @sched_place_v(%d, %z, %tc, %lag) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %vc, %tc, @task::@vruntime : i64, !llvm.ptr
    llvm.call @sched_set_deadline(%tc) : (!llvm.ptr) -> ()
    llvm.call @sched_enqueue(%d, %tc) : (!llvm.ptr, !llvm.ptr) -> ()
    %lag2 = llvm.call @sched_lag_in(%d, %z, %tc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %third = arith.constant -333333 : i64
    %e1a = func.call @near2(%lag, %third) : (i64, i64) -> i1
    %e1b = func.call @near2(%lag2, %lag) : (i64, i64) -> i1
    %ok1 = arith.andi %e1a, %e1b : i1
    // F: 2 ms ahead of D's average, on no queue.
    %vd = llvm.call @sched_avg_v(%d, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    %vf0 = arith.addi %vd, %ms2 : i64
    func.call @lag_task(%tf, %vf0, %w1) : (!llvm.ptr, i64, i64) -> ()
    %debt = llvm.call @sched_lag_out(%d, %z, %tf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    // D holds 1024 + 2048 + 1024: W (v - V) / (W + w) = 4096 * 2 ms / 5120.
    %want = arith.constant 1600000 : i64
    %ok2 = func.call @near2(%debt, %want) : (i64, i64) -> i1
    %vf = llvm.call @sched_place_v(%d, %z, %tf, %debt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ok3 = func.call @near2(%vf, %vf0) : (i64, i64) -> i1
    layout.store %vf, %tf, @task::@vruntime : i64, !llvm.ptr
    llvm.call @sched_set_deadline(%tf) : (!llvm.ptr) -> ()
    llvm.call @sched_enqueue(%d, %tf) : (!llvm.ptr, !llvm.ptr) -> ()
    %lagf = llvm.call @sched_lag_in(%d, %z, %tf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ok4 = func.call @near2(%lagf, %debt) : (i64, i64) -> i1
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    return %e4 : i64
  }

  // test_sched_cbs_rules: the constant-bandwidth server's rules
  // (sched/eevdf.mlir) on a deadline task record of 1 ms per 4 ms.  Wake-up
  // with 1 ms left 2 ms before its deadline (1/2 > 1/4: overflow) restarts
  // the server: deadline now + 4 ms, budget 1 ms (code 1); with 0.5 ms
  // left 3.9 ms before it, it keeps both (code 2).  A replenishment pays
  // an overrun back: budget -0.3 ms -> 0.7 ms and the deadline one period
  // on (code 3), -1.2 ms -> 0.8 ms and two periods on (code 4); one whose
  // new deadline is already past restarts the server (code 5).
  func.func @test_sched_cbs_rules() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %q = arith.constant 1000000 : i64
    %p = arith.constant 4000000 : i64
    %tsz = layout.size @task
    %t = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
    layout.store %c3, %t, @task::@class : i64, !llvm.ptr
    layout.store %q, %t, @task::@runtime : i64, !llvm.ptr
    layout.store %p, %t, @task::@period : i64, !llvm.ptr
    // 1: overflow on wake-up.
    %n1 = llvm.call @monotonic_ns() : () -> i64
    %ms2 = arith.constant 2000000 : i64
    %d1 = arith.addi %n1, %ms2 : i64
    layout.store %d1, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %q, %t, @task::@budget : i64, !llvm.ptr
    llvm.call @sched_dl_wake_rule(%t) : (!llvm.ptr) -> ()
    %d1b = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %b1 = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %n1p = arith.addi %n1, %p : i64
    %r1a = arith.cmpi sge, %d1b, %n1p : i64
    %r1b = arith.cmpi eq, %b1, %q : i64
    %ok1 = arith.andi %r1a, %r1b : i1
    // 2: within its bandwidth.
    %n2 = llvm.call @monotonic_ns() : () -> i64
    %l2 = arith.constant 3900000 : i64
    %half = arith.constant 500000 : i64
    %d2 = arith.addi %n2, %l2 : i64
    layout.store %d2, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %half, %t, @task::@budget : i64, !llvm.ptr
    llvm.call @sched_dl_wake_rule(%t) : (!llvm.ptr) -> ()
    %d2b = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %b2 = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %r2a = arith.cmpi eq, %d2b, %d2 : i64
    %r2b = arith.cmpi eq, %b2, %half : i64
    %ok2 = arith.andi %r2a, %r2b : i1
    // 3: an overrun of 0.3 ms.
    %n3 = llvm.call @monotonic_ns() : () -> i64
    %ms1 = arith.constant 1000000 : i64
    %d3 = arith.addi %n3, %ms1 : i64
    %o3 = arith.constant -300000 : i64
    layout.store %d3, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %o3, %t, @task::@budget : i64, !llvm.ptr
    llvm.call @sched_dl_replenish(%t) : (!llvm.ptr) -> ()
    %d3b = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %b3 = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %d3w = arith.addi %d3, %p : i64
    %b3w = arith.constant 700000 : i64
    %r3a = arith.cmpi eq, %d3b, %d3w : i64
    %r3b = arith.cmpi eq, %b3, %b3w : i64
    %ok3 = arith.andi %r3a, %r3b : i1
    // 4: an overrun of 1.2 ms.
    %n4 = llvm.call @monotonic_ns() : () -> i64
    %d4 = arith.addi %n4, %ms1 : i64
    %o4 = arith.constant -1200000 : i64
    layout.store %d4, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %o4, %t, @task::@budget : i64, !llvm.ptr
    llvm.call @sched_dl_replenish(%t) : (!llvm.ptr) -> ()
    %d4b = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %b4 = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %p2 = arith.muli %p, %c2 : i64
    %d4w = arith.addi %d4, %p2 : i64
    %b4w = arith.constant 800000 : i64
    %r4a = arith.cmpi eq, %d4b, %d4w : i64
    %r4b = arith.cmpi eq, %b4, %b4w : i64
    %ok4 = arith.andi %r4a, %r4b : i1
    // 5: lagging past the new deadline.
    %n5 = llvm.call @monotonic_ns() : () -> i64
    %ms10 = arith.constant 10000000 : i64
    %d5 = arith.subi %n5, %ms10 : i64
    %o5 = arith.constant -100000 : i64
    layout.store %d5, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %o5, %t, @task::@budget : i64, !llvm.ptr
    llvm.call @sched_dl_replenish(%t) : (!llvm.ptr) -> ()
    %d5b = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %b5 = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %n5p = arith.addi %n5, %p : i64
    %r5a = arith.cmpi sge, %d5b, %n5p : i64
    %r5b = arith.cmpi eq, %b5, %q : i64
    %ok5 = arith.andi %r5a, %r5b : i1
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    return %e5 : i64
  }

  // test_sched_wake_preempt (header above the module): wake-up preemption
  // of a busy CPU whose tick runs.
  func.func private @wp_spinner(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @wp_stop : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %more = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  // Blocks on @wp_objs[i] 50 times; records the wake-to-run time (the
  // object's value is the wake time) and this CPU's host steal from the
  // block to the run.
  func.func private @wp_waiter(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 50 : i64
    %og = llvm.mlir.addressof @wp_objs : !llvm.ptr
    %lg = llvm.mlir.addressof @wp_lat : !llvm.ptr
    %sg = llvm.mlir.addressof @wp_steal : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %oi = arith.muli %i, %c4 : i64
      %o = llvm.getelementptr %og[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %me0 = llvm.call @cpu_id() : () -> i64
      %s0 = llvm.call @t_steal_ns(%me0) : (i64) -> i64
      %t0 = llvm.call @wait_block(%o) : (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %me = llvm.call @cpu_id() : () -> i64
      %s1 = llvm.call @t_steal_ns(%me) : (i64) -> i64
      %d = arith.subi %t1, %t0 : i64
      %st = arith.subi %s1, %s0 : i64
      %lp = llvm.getelementptr %lg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sp = llvm.getelementptr %sg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %lp : i64, !llvm.ptr
      %old = llvm.atomicrmw add %sp, %st acq_rel : !llvm.ptr, i64
    }
    return %c0 : i64
  }

  // On CPU 0: wakes the waiter every 2 ms, adding its own CPU's host
  // steal over each wake-up to @wp_steal.
  func.func private @wp_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 50 : i64
    %gap = arith.constant 2000000 : i64
    %og = llvm.mlir.addressof @wp_objs : !llvm.ptr
    %sg = llvm.mlir.addressof @wp_steal : !llvm.ptr
    %wg = llvm.mlir.addressof @wp_task : !llvm.ptr
    %wt = llvm.load %wg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %c2 = arith.constant 2 : i64
    %us50 = arith.constant 50000 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = llvm.call @sleep_ns(%gap) : (i64) -> i1
      // A wake-up only once the waiter has blocked (state 2): a waiter the
      // host held up past the 2 ms would otherwise find its object already
      // signalled and report the time since that wake-up.
      scf.while : () -> () {
        %st = layout.load %wt, @task::@state atomic acquire : !llvm.ptr -> i64
        %up = arith.cmpi ne, %st, %c2 : i64
        scf.condition(%up)
      } do {
        %q = llvm.call @sleep_ns(%us50) : (i64) -> i1
        scf.yield
      }
      %oi = arith.muli %i, %c4 : i64
      %o = llvm.getelementptr %og[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %me = llvm.call @cpu_id() : () -> i64
      %s0 = llvm.call @t_steal_ns(%me) : (i64) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      llvm.call @wait_wake(%o, %now) : (!llvm.ptr, i64) -> ()
      %s1 = llvm.call @t_steal_ns(%me) : (i64) -> i64
      %st = arith.subi %s1, %s0 : i64
      %sp = llvm.getelementptr %sg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o2 = llvm.atomicrmw add %sp, %st acq_rel : !llvm.ptr, i64
    }
    return %c0 : i64
  }

  func.func @test_sched_wake_preempt() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 50 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %few = arith.cmpi ult, %ncpu, %c2 : i64
    cf.cond_br %few, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @m_wp_one : !llvm.ptr
    %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
    return %sk : i64
  ^run:
    %last = arith.subi %ncpu, %c1 : i64
    %og = llvm.mlir.addressof @wp_objs : !llvm.ptr
    %sg = llvm.mlir.addressof @wp_steal : !llvm.ptr
    %stop = llvm.mlir.addressof @wp_stop : !llvm.ptr
    llvm.store %c0, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %oi = arith.muli %i, %c4 : i64
      %o = llvm.getelementptr %og[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
      %sp = llvm.getelementptr %sg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %sp : i64, !llvm.ptr
    }
    %batch = arith.constant 2 : i32
    %interactive = arith.constant 0 : i32
    %fs = work.fn_addr @wp_spinner
    %fw = work.fn_addr @wp_waiter
    %fd = work.fn_addr @wp_driver
    %s1 = llvm.call @sched_spawn_on(%fs, %z, %batch, %last) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %s2 = llvm.call @sched_spawn_on(%fs, %z, %batch, %last) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %w = llvm.call @sched_spawn_on(%fw, %z, %interactive, %last) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %wg = llvm.mlir.addressof @wp_task : !llvm.ptr
    llvm.store %w, %wg atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %d = llvm.call @sched_spawn_on(%fd, %z, %interactive, %c0) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %rd = llvm.call @sched_join(%d) : (!llvm.ptr) -> i64
    %rw = llvm.call @sched_join(%w) : (!llvm.ptr) -> i64
    llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %r1 = llvm.call @sched_join(%s1) : (!llvm.ptr) -> i64
    %r2 = llvm.call @sched_join(%s2) : (!llvm.ptr) -> i64
    // Net wake-to-run times, then their median and maximum.
    %lg = llvm.mlir.addressof @wp_lat : !llvm.ptr
    %mx = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %lg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sp = llvm.getelementptr %sg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %s = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %net0 = arith.subi %l, %s : i64
      %net = arith.maxsi %net0, %c0 : i64
      llvm.store %net, %lp : i64, !llvm.ptr
      %a1 = arith.maxsi %a, %net : i64
      scf.yield %a1 : i64
    }
    %half = arith.divui %n, %c2 : i64
    %med = func.call @sel_kth(%lg, %n, %half) : (!llvm.ptr, i64, i64) -> i64
    %k1000 = arith.constant 1000 : i64
    %m0 = llvm.mlir.addressof @m_wp : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_wp_max : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_wp_us : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %mu = arith.divui %med, %k1000 : i64
    llvm.call @putu64(%mu) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    %xu = arith.divui %mx, %k1000 : i64
    llvm.call @putu64(%xu) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %lim = arith.constant 200000 : i64
    %fast = arith.cmpi sle, %med, %lim : i64
    %e = func.call @t_expect(%c0, %fast, %c1) : (i64, i1, i64) -> i64
    return %e : i64
  }

  // The k-th smallest (from 0) of the n i64 at a; sorts a in place
  // (insertion sort, the 50 values here).
  func.func private @sel_kth(%a: !llvm.ptr, %n: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c1 to %n step %c1 : i64 {
      %ip = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %ip : !llvm.ptr -> i64
      %j = scf.while (%j = %i) : (i64) -> i64 {
        %pos = arith.cmpi ugt, %j, %c0 : i64
        %shift = scf.if %pos -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %a[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pv = llvm.load %pp : !llvm.ptr -> i64
          %gt = arith.cmpi sgt, %pv, %v : i64
          scf.yield %gt : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%shift) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm = arith.subi %j, %c1 : i64
        %pp = llvm.getelementptr %a[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pv = llvm.load %pp : !llvm.ptr -> i64
        %dp = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pv, %dp : i64, !llvm.ptr
        scf.yield %jm : i64
      }
      %dp = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %dp : i64, !llvm.ptr
    }
    %kp = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r = llvm.load %kp : !llvm.ptr -> i64
    return %r : i64
  }
}
