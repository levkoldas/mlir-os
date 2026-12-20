// Work distribution tests (sched/distribute.mlir).
//
// test_sched_steal_batch: a task on CPU 0 spawns 32 batch tasks of 2 ms
// each (help-first: onto CPU 0's deque) and joins them; the thieves must
// average at least 1.5 items per steal (steal-half), where one item per
// steal is the single-item protocol.  A failure prints "steal_batch:
// steals <n> items <n> spawn <ns> ns steal <ns> ns" (the spawn loop's
// duration and CPU 0's host steal time over it, KVM steal time).  A
// failed round whose spawn loop lost at least a tenth of its time to host
// steal does not count (CPU 0 descheduled mid-loop hands the thieves the
// deque a few items at a time, whatever the protocol): up to five rounds
// until one counts; five that do not count fail with the last round's
// code.
// test_sched_steal_fails: a 5 ms sleep idles CPUs whose searches find no
// work, so the failed-steal counters (sched_cpu_stat key 5) summed over
// every CPU grow; key 10 (one past the last, 9 busy ns) is -EINVAL.
// test_sched_wake_idle_core: an interactive task that last ran on a CPU
// kept busy by three pinned batch spinners started after it blocked is
// woken (by a task on that CPU) once that CPU's queue delay is at least
// the shared-cache migration cost, so the wake rule's precondition holds
// however little time the host gave that CPU to build the delay up; it
// must wake on another CPU (idle CPUs of the same cache exist).  Retried
// up to five times when the task did not start on the busy CPU (an idle
// CPU may steal it first).
// test_sched_dl_bypass: a deadline task D (2 ms per 100 ms) and a deadline
// hog H (45 ms per 50 ms, whose deadline is therefore always earlier than
// D's) start on the same CPU; D sleeps 2 ms ten times.  Each wake-up behind
// H takes an idle CPU at once, so D wakes at most 10 ms late; queued
// behind H it would wait for H's budget (up to 45 ms).  Lateness excludes
// the host steal time (KVM steal time) the CPU D slept on and the CPU it
// woke on accrued over the sleep: a vCPU the host does not run wakes no
// task (measured: every failure under host load 45-75 was late by its
// CPU's steal time less about 1 ms, with D's budget unspent and no
// replenishment).  A failure prints
// "dl_bypass: late <ns> cpu <a> -> <b> steal <ns> <ns> budget <ns> -> <ns>
// deadline +<ns>" for the worst wake-up (its raw lateness): the CPU D slept on and the one
// it woke on, the host steal time (KVM steal time) each accrued over that
// sleep, D's CBS budget before the sleep and after the wake-up and how far
// its deadline moved (a replenishment), telling host delay from a spent
// budget.
// test_sched_membw_spread (two nodes of two cores with two threads): four
// batch tasks spawned on one CPU stream 4 MiB memsets for 400 ms each,
// reporting the bytes (sched_membw_note); each must have measured itself
// heavy (>= MEMBW_HEAVY) and the four must end on both nodes.  Stealing
// alone keeps them in the spawning CPU's node (its idle CPUs are nearest).
// test_sched_node_counts: every per-node idle count lies between 0 and the
// node's CPUs in the idle loop, every searching count within 0 .. CPUs and
// every stealable count (key 3) within 0 .. the node's CPUs (a sample
// where all hold, at most 50 tries), a bad node or key is -EINVAL.
// test_sched_steal_nodes (two NUMA nodes): a driver on the last CPU D
// keeps every other CPU busy with a pinned spinner, then leaves four lazy
// children on its deque: D's node counts one stealable deque and the
// other nodes none (code 2).  Releasing the spinner of a CPU T in another
// node makes T search: it must steal within 200 ms of T's running time
// (4: T's host steal time, KVM steal time, extends the window) without
// probing a deque that is empty (sched_cpu_stat 6 unchanged at the first steal, 8:
// the guided search visits listed deques only).  After the children are
// joined and D idled, D's node counts no stealable deque within 20 ms
// (16).
// test_sched_near_home: an I/O task spawned near the last CPU (soft
// affinity, sched_spawn_near) wakes from six 3 ms sleeps; with that CPU
// idle it runs there after at least five of them (the waker's CPU never
// keeps it, unlike an unpinned I/O task published on the waker's deque).
// test_sched_near_lend (exclusive: the other CPUs idle): the same with a
// pinned batch spinner occupying the last CPU until the sleeper is done:
// at least one wake-up runs on another CPU. Both skip below two CPUs.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @cpu_id() -> i64
  llvm.func @sched_yield()
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  // The latest wake-up of D: late, cpu a, cpu b, steal a, steal b, budget
  // before, budget after, deadline moved.
  llvm.mlir.global internal @dl_why(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @m_dlw("dl_bypass: late \00 cpu \00 -> \00 steal \00 \00 budget \00 -> \00 deadline +\00\0A\00")
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @sched_spawn_deadline(!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @sched_node_stat(i64, i64) -> i64
  llvm.func @sched_membw_note(i64)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.mlir.global internal constant @m_two("needs 2 CPUs\00")
  llvm.mlir.global internal @dl_stop(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @dl_d(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dl_h(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_one_cpu("one CPU\00")
  llvm.mlir.global internal constant @m_sb("steal_batch: steals \00")
  llvm.mlir.global internal constant @m_sb_i(" items \00")
  llvm.mlir.global internal constant @m_sb_s(" spawn \00")
  llvm.mlir.global internal constant @m_sb_st(" ns steal \00")
  llvm.mlir.global internal constant @m_sb_ns(" ns\0A\00")
  llvm.mlir.global internal constant @m_one_node("one NUMA node\00")
  // test_sched_steal_nodes: per-CPU stop requests and started marks.
  llvm.mlir.global internal @sn_stop(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @sn_up(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>

  func.func private @spin_ns(%ns: i64) {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ns : i64
    scf.while : () -> () {
      %n = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %n, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  func.func private @sum_stat(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %v = llvm.call @sched_cpu_stat(%i, %key) : (i64, i64) -> i64
      %a1 = arith.addi %a, %v : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  func.func private @work2ms(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms2 = arith.constant 2000000 : i64
    func.call @spin_ns(%ms2) : (i64) -> ()
    return %c0 : i64
  }

  func.func private @batch_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s0 = func.call @sum_stat(%c3) : (i64) -> i64
    %k0 = func.call @sum_stat(%c4) : (i64) -> i64
    %ts = llvm.alloca %c32 x !llvm.ptr : (i64) -> !llvm.ptr
    %me = llvm.call @cpu_id() : () -> i64
    %ss0 = llvm.call @kvm_steal_ns(%me) : (i64) -> i64
    %sp0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %t = work.spawn @work2ms(%z) batch
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    %sp1 = llvm.call @monotonic_ns() : () -> i64
    %ss1 = llvm.call @kvm_steal_ns(%me) : (i64) -> i64
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %t, %z : !llvm.ptr
      scf.if %none {
      } else {
        %r = work.join %t
      }
    }
    %s1 = func.call @sum_stat(%c3) : (i64) -> i64
    %k1 = func.call @sum_stat(%c4) : (i64) -> i64
    %steals = arith.subi %s1, %s0 : i64
    %items = arith.subi %k1, %k0 : i64
    %some = arith.cmpi sgt, %steals, %c0 : i64
    %acc0 = func.call @t_expect(%c0, %some, %c1) : (i64, i1, i64) -> i64
    // items / steals >= 1.5
    %i2 = arith.muli %items, %c2 : i64
    %s3 = arith.muli %steals, %c3 : i64
    %coarse = arith.cmpi sge, %i2, %s3 : i64
    %acc1 = func.call @t_expect(%acc0, %coarse, %c2) : (i64, i1, i64) -> i64
    %good = arith.cmpi eq, %acc1, %c0 : i64
    // Voided: a failure with at least a tenth of the spawn loop stolen.
    %spd = arith.subi %sp1, %sp0 : i64
    %std = arith.subi %ss1, %ss0 : i64
    %c10 = arith.constant 10 : i64
    %st10 = arith.muli %std, %c10 : i64
    %known = arith.cmpi sge, %ss0, %c0 : i64
    %stolen0 = arith.cmpi sge, %st10, %spd : i64
    %stolen = arith.andi %known, %stolen0 : i1
    %true = arith.constant true
    %bad = arith.xori %good, %true : i1
    %void = arith.andi %bad, %stolen : i1
    %c256 = arith.constant 256 : i64
    %vb = arith.select %void, %c256, %c0 : i64
    %ret = arith.ori %acc1, %vb : i64
    scf.if %good {
    } else {
      %m0 = llvm.mlir.addressof @m_sb : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%steals) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_sb_i : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%items) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_sb_s : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      %sp = arith.subi %sp1, %sp0 : i64
      llvm.call @putu64(%sp) : (i64) -> ()
      %m3 = llvm.mlir.addressof @m_sb_st : !llvm.ptr
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      %sd = arith.subi %ss1, %ss0 : i64
      llvm.call @putu64(%sd) : (i64) -> ()
      %m4 = llvm.mlir.addressof @m_sb_ns : !llvm.ptr
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    }
    return %ret : i64
  }

  // Rounds of batch_driver (its result | 256 when voided by host steal)
  // until one counts, at most five.
  func.func @test_sched_steal_batch() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %res:2 = scf.while (%k = %c0, %last = %c256) : (i64, i64) -> (i64, i64) {
      %void = arith.cmpi uge, %last, %c256 : i64
      %more = arith.cmpi ult, %k, %c5 : i64
      %go = arith.andi %void, %more : i1
      scf.condition(%go) %k, %last : i64, i64
    } do {
    ^bb0(%k: i64, %last: i64):
      %t = work.spawn @batch_driver(%z) interactive on %c0
      %r = work.join %t
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %r : i64, i64
    }
    %code = arith.andi %res#1, %c255 : i64
    return %code : i64
  }

  func.func @test_sched_steal_fails() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %ms5 = arith.constant 5000000 : i64
    %before = func.call @sum_stat(%c5) : (i64) -> i64
    %s = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %after = func.call @sum_stat(%c5) : (i64) -> i64
    %grew = arith.cmpi sgt, %after, %before : i64
    %r1 = func.call @t_expect(%c0, %grew, %c1) : (i64, i1, i64) -> i64
    %c10 = arith.constant 10 : i64
    %v = llvm.call @sched_cpu_stat(%c0, %c10) : (i64, i64) -> i64
    %einval = arith.constant -22 : i64
    %bad = arith.cmpi eq, %v, %einval : i64
    %r2 = func.call @t_expect(%r1, %bad, %c2) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  // Spins until the i64 at `stop` is non-zero.
  func.func private @spinner(%stop: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    scf.while : () -> () {
      %v = llvm.load %stop atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%run)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  // Blocks on the wait object `obj`; returns (cpu before) * 256 + cpu
  // after the wake-up.
  func.func private @sleeper(%obj: !llvm.ptr) -> i64 {
    %c256 = arith.constant 256 : i64
    %a = llvm.call @cpu_id() : () -> i64
    %v = llvm.call @wait_block(%obj) : (!llvm.ptr) -> i64
    %b = llvm.call @cpu_id() : () -> i64
    %ah = arith.muli %a, %c256 : i64
    %r = arith.addi %ah, %b : i64
    return %r : i64
  }

  // On the last CPU: the interactive sleeper (queued here: interactive
  // tasks start on the spawning CPU) blocks, three pinned spinners keep
  // this CPU busy, and once this CPU's queue delay (sched_cpu_stat 2) is
  // at least the shared-cache migration cost (2 MIG_BASE_NS: the wake
  // rule, sched/distribute.mlir sched_select_cpu) this task wakes the
  // sleeper.  The wake-up then decides on a CPU whose delay is known to
  // exceed the cost, however little time the host gave this one to build
  // it up (picks happen at slice ends of task-clock time).  Returns the
  // sleeper's result, + 65536 when the delay stayed below the cost for 2 s
  // of wall time.
  func.func private @wake_round(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cpu = llvm.call @cpu_id() : () -> i64
    %ts = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    %obj = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.call @wait_init(%obj) : (!llvm.ptr) -> ()
    %stop = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // The sleeper first runs here (the yield hands it this CPU before an
    // idle one could take it from the queue) and blocks.
    %w = work.spawn @sleeper(%obj) interactive
    llvm.call @sched_yield() : () -> ()
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %t = work.spawn @spinner(%stop) batch on %cpu
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    %base = layout.constant @MIG_BASE_NS
    %cost = arith.shli %base, %c1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %s2 = arith.constant 2000000000 : i64
    %until = arith.addi %t0, %s2 : i64
    %ms1 = arith.constant 1000000 : i64
    // Sleeper blocked (state 2) and the delay up, or 2 s passed.
    %ready = scf.while : () -> i1 {
      %st = layout.load %w, @task::@state atomic acquire : !llvm.ptr -> i64
      %blocked = arith.cmpi eq, %st, %c2 : i64
      %q = llvm.call @sched_cpu_stat(%cpu, %c2) : (i64, i64) -> i64
      %high = arith.cmpi sge, %q, %cost : i64
      %ok = arith.andi %blocked, %high : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %out = arith.cmpi sge, %now, %until : i64
      %fin = arith.ori %ok, %out : i1
      %true = arith.constant true
      %go = arith.xori %fin, %true : i1
      scf.condition(%go) %ok : i1
    } do {
    ^bb0(%ok: i1):
      %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
      scf.yield
    }
    llvm.call @wait_wake(%obj, %c1) : (!llvm.ptr, i64) -> ()
    %r0 = work.join %w
    llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %x = work.join %t
    }
    %void = arith.constant 65536 : i64
    %rv = arith.addi %r0, %void : i64
    %r = arith.select %ready, %r0, %rv : i64
    return %r : i64
  }

  func.func @test_sched_wake_idle_core() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c256 = arith.constant 256 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // 0 moved, 1 stayed on the busy CPU, 2 never started there.
    %res:2 = scf.while (%k = %c0, %v = %c2) : (i64, i64) -> (i64, i64) {
      %left = arith.cmpi slt, %k, %c5 : i64
      %again = arith.cmpi eq, %v, %c2 : i64
      %go = arith.andi %left, %again : i1
      scf.condition(%go) %k, %v : i64, i64
    } do {
    ^bb0(%k: i64, %v: i64):
      %t = work.spawn @wake_round(%z) interactive on %last
      %r0 = work.join %t
      %c65536 = arith.constant 65536 : i64
      %void = arith.cmpi uge, %r0, %c65536 : i64
      %r = arith.remui %r0, %c65536 : i64
      %before = arith.divui %r, %c256 : i64
      %after = arith.remui %r, %c256 : i64
      %there = arith.cmpi eq, %before, %last : i64
      %stayed = arith.cmpi eq, %after, %last : i64
      %sv = arith.select %stayed, %c1, %c0 : i64
      %result = arith.select %there, %sv, %c2 : i64
      %timeout = arith.constant 3 : i64
      %nv = arith.select %void, %timeout, %result : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %nv : i64, i64
    }
    %moved = arith.cmpi eq, %res#1, %c0 : i64
    %acc = func.call @t_expect(%c0, %moved, %res#1) : (i64, i1, i64) -> i64
    return %acc : i64
  }

  // Deadline hog: spins until @dl_stop.
  func.func private @dl_hog(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @dl_stop : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%run)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  func.func private @dl_note(%w: !llvm.ptr, %a: i64, %b: i64, %c: i64, %d: i64, %e: i64, %f: i64, %g: i64, %h: i64) {
    %p1 = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %w[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %w[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %w[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %w[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %p6 = llvm.getelementptr %w[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %p7 = llvm.getelementptr %w[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %a, %w : i64, !llvm.ptr
    llvm.store %b, %p1 : i64, !llvm.ptr
    llvm.store %c, %p2 : i64, !llvm.ptr
    llvm.store %d, %p3 : i64, !llvm.ptr
    llvm.store %e, %p4 : i64, !llvm.ptr
    llvm.store %f, %p5 : i64, !llvm.ptr
    llvm.store %g, %p6 : i64, !llvm.ptr
    llvm.store %h, %p7 : i64, !llvm.ptr
    return
  }

  // Prints @dl_why (see the header).
  func.func private @dl_report() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %w = llvm.mlir.addressof @dl_why : !llvm.ptr
    %m = llvm.mlir.addressof @m_dlw : !llvm.ptr
    // Label offsets in @m_dlw before each value, then the newline.
    %offs = llvm.mlir.constant(dense<[0, 17, 23, 28, 36, 38, 47, 52]> : tensor<8xi64>) : !llvm.array<8 x i64>
    %ob = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    llvm.store %offs, %ob : !llvm.array<8 x i64>, !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %op = llvm.getelementptr %ob[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %op : !llvm.ptr -> i64
      %lp = llvm.getelementptr %m[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @puts(%lp) : (!llvm.ptr) -> ()
      %vp = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %vp : !llvm.ptr -> i64
      %neg = arith.cmpi slt, %v, %c0 : i64
      scf.if %neg {
        %minus = arith.constant 45 : i8
        llvm.call @putc(%minus) : (i8) -> ()
      }
      %mag0 = arith.subi %c0, %v : i64
      %mag = arith.select %neg, %mag0, %v : i64
      llvm.call @putu64(%mag) : (i64) -> ()
    }
    %c64 = arith.constant 64 : i64
    %nl = llvm.getelementptr %m[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Deadline task D: 10 sleeps of 2 ms after 10 ms; returns the largest
  // wake-up lateness less host steal time (details of that wake-up, with
  // its raw lateness, in @dl_why).
  func.func private @dl_sleeper(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %ms2 = arith.constant 2000000 : i64
    %ms10 = arith.constant 10000000 : i64
    %s0 = llvm.call @sleep_ns(%ms10) : (i64) -> i1
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %why = llvm.mlir.addressof @dl_why : !llvm.ptr
    %ncg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %ncg : !llvm.ptr -> i64
    %st0 = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
    %worst = scf.for %i = %c0 to %c10 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
      %ca = llvm.call @cpu_id() : () -> i64
      %b0 = layout.load %self, @task::@budget : !llvm.ptr -> i64
      %dl0 = layout.load %self, @task::@deadline : !llvm.ptr -> i64
      scf.for %c = %c0 to %ncpu step %c1 : i64 {
        %v = llvm.call @kvm_steal_ns(%c) : (i64) -> i64
        %p = llvm.getelementptr %st0[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %p : i64, !llvm.ptr
      }
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %s = llvm.call @sleep_ns(%ms2) : (i64) -> i1
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %cb = llvm.call @cpu_id() : () -> i64
      %sa1 = llvm.call @kvm_steal_ns(%ca) : (i64) -> i64
      %sb1 = llvm.call @kvm_steal_ns(%cb) : (i64) -> i64
      %b1 = layout.load %self, @task::@budget : !llvm.ptr -> i64
      %dl1 = layout.load %self, @task::@deadline : !llvm.ptr -> i64
      %d = arith.subi %t1, %t0 : i64
      %raw = arith.subi %d, %ms2 : i64
      %pa = llvm.getelementptr %st0[%ca] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sa0 = llvm.load %pa : !llvm.ptr -> i64
      %pb = llvm.getelementptr %st0[%cb] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %sb0 = llvm.load %pb : !llvm.ptr -> i64
      %da0 = arith.subi %sa1, %sa0 : i64
      %db0 = arith.subi %sb1, %sb0 : i64
      // Without KVM steal time kvm_steal_ns is negative: no deduction.
      %da = arith.maxsi %da0, %c0 : i64
      %db1 = arith.maxsi %db0, %c0 : i64
      %one = arith.cmpi eq, %ca, %cb : i64
      %db = arith.select %one, %c0, %db1 : i64
      %stolen = arith.addi %da, %db : i64
      %late = arith.subi %raw, %stolen : i64
      %more = arith.cmpi sgt, %late, %w : i64
      scf.if %more {
        %dd = arith.subi %dl1, %dl0 : i64
        func.call @dl_note(%why, %raw, %ca, %cb, %da, %db, %b0, %b1, %dd) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
      %w1 = arith.maxsi %w, %late : i64
      scf.yield %w1 : i64
    }
    return %worst : i64
  }

  // Pinned starter: D, then H, both on this CPU.
  func.func private @dl_start(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %drt = arith.constant 2000000 : i64
    %dper = arith.constant 100000000 : i64
    %hrt = arith.constant 45000000 : i64
    %hper = arith.constant 50000000 : i64
    %fd = work.fn_addr @dl_sleeper
    %fh = work.fn_addr @dl_hog
    %d = llvm.call @sched_spawn_deadline(%fd, %z, %drt, %dper) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %h = llvm.call @sched_spawn_deadline(%fh, %z, %hrt, %hper) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %di = llvm.ptrtoint %d : !llvm.ptr to i64
    %hi = llvm.ptrtoint %h : !llvm.ptr to i64
    %gd = llvm.mlir.addressof @dl_d : !llvm.ptr
    %gh = llvm.mlir.addressof @dl_h : !llvm.ptr
    llvm.store %di, %gd : i64, !llvm.ptr
    llvm.store %hi, %gh : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @test_sched_dl_bypass() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %limit = arith.constant 10000000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %one = arith.cmpi ult, %n, %c2 : i64
    cf.cond_br %one, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @m_two : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    return %sk : i64
  ^run:
    %g = llvm.mlir.addressof @dl_stop : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %me = llvm.call @cpu_id() : () -> i64
    %me1 = arith.addi %me, %c1 : i64
    %x = arith.remui %me1, %n : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fs = work.fn_addr @dl_start
    %ci = arith.constant 0 : i32
    %st = llvm.call @sched_spawn_on(%fs, %z, %ci, %x) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %r0 = llvm.call @sched_join(%st) : (!llvm.ptr) -> i64
    %gd = llvm.mlir.addressof @dl_d : !llvm.ptr
    %gh = llvm.mlir.addressof @dl_h : !llvm.ptr
    %di = llvm.load %gd : !llvm.ptr -> i64
    %hi = llvm.load %gh : !llvm.ptr -> i64
    %d = llvm.inttoptr %di : i64 to !llvm.ptr
    %h = llvm.inttoptr %hi : i64 to !llvm.ptr
    %worst = llvm.call @sched_join(%d) : (!llvm.ptr) -> i64
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %r1 = llvm.call @sched_join(%h) : (!llvm.ptr) -> i64
    %ok = arith.cmpi slt, %worst, %limit : i64
    scf.if %ok {
    } else {
      func.call @dl_report() : () -> ()
    }
    %ms = arith.constant 1000000 : i64
    %wms = arith.divsi %worst, %ms : i64
    %code = arith.addi %wms, %c1 : i64
    %acc = func.call @t_expect(%c0, %ok, %code) : (i64, i1, i64) -> i64
    return %acc : i64
  }

  func.func @test_sched_node_counts() -> i64 attributes {test.cases = "numa,smt"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c50 = arith.constant 50 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %ms1 = arith.constant 1000000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %nodes = layout.constant @MAX_NODES
    %false0 = arith.constant false
    // Sample until every node's idle count matches its idle CPUs.
    %agree:2 = scf.while (%k = %c0, %ok = %false0) : (i64, i1) -> (i64, i1) {
      %left = arith.cmpi slt, %k, %c50 : i64
      %nok = arith.xori %ok, %true : i1
      %go = arith.andi %left, %nok : i1
      scf.condition(%go) %k, %ok : i64, i1
    } do {
    ^bb0(%k: i64, %ok: i1):
      %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
      %all = scf.for %node = %c0 to %nodes step %c1 iter_args(%a = %true) -> (i1) : i64 {
        %want = scf.for %c = %c0 to %n step %c1 iter_args(%w = %c0) -> (i64) : i64 {
          %np = work.percpu_ref_of %c, @percpu::@node
          %cn = llvm.load %np : !llvm.ptr -> i64
          %ip = work.percpu_ref_of %c, @percpu::@idle
          %iv = llvm.load %ip atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %here = arith.cmpi eq, %cn, %node : i64
          %idle = arith.cmpi ne, %iv, %c0 : i64
          %both = arith.andi %here, %idle : i1
          %b = arith.extui %both : i1 to i64
          %w1 = arith.addi %w, %b : i64
          scf.yield %w1 : i64
        }
        %cpus = scf.for %c = %c0 to %n step %c1 iter_args(%w = %c0) -> (i64) : i64 {
          %np = work.percpu_ref_of %c, @percpu::@node
          %cn = llvm.load %np : !llvm.ptr -> i64
          %here = arith.cmpi eq, %cn, %node : i64
          %b = arith.extui %here : i1 to i64
          %w1 = arith.addi %w, %b : i64
          scf.yield %w1 : i64
        }
        %got = llvm.call @sched_node_stat(%node, %c1) : (i64, i64) -> i64
        %srch = llvm.call @sched_node_stat(%node, %c0) : (i64, i64) -> i64
        %stl = llvm.call @sched_node_stat(%node, %c3) : (i64, i64) -> i64
        %wa = arith.cmpi sge, %stl, %c0 : i64
        %wb = arith.cmpi sle, %stl, %cpus : i64
        %wok = arith.andi %wa, %wb : i1
        // Idle CPUs counted are idle-loop CPUs of the node (a searching one
        // has the flag but is not counted).
        %g0 = arith.cmpi sge, %got, %c0 : i64
        %g1 = arith.cmpi sle, %got, %want : i64
        %eq = arith.andi %g0, %g1 : i1
        %s0 = arith.cmpi sge, %srch, %c0 : i64
        %s1 = arith.cmpi sle, %srch, %n : i64
        %sok = arith.andi %s0, %s1 : i1
        %e0 = arith.andi %eq, %sok : i1
        %e = arith.andi %e0, %wok : i1
        %a1 = arith.andi %a, %e : i1
        scf.yield %a1 : i1
      }
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %all : i64, i1
    }
    %acc0 = func.call @t_expect(%c0, %agree#1, %c1) : (i64, i1, i64) -> i64
    %einval = arith.constant -22 : i64
    %b1 = llvm.call @sched_node_stat(%nodes, %c0) : (i64, i64) -> i64
    %c4k = arith.constant 4 : i64
    %b2 = llvm.call @sched_node_stat(%c0, %c4k) : (i64, i64) -> i64
    %e1 = arith.cmpi eq, %b1, %einval : i64
    %e2 = arith.cmpi eq, %b2, %einval : i64
    %bad = arith.andi %e1, %e2 : i1
    %acc1 = func.call @t_expect(%acc0, %bad, %c3) : (i64, i1, i64) -> i64
    return %acc1 : i64
  }

  // Streams 4 MiB memsets for 400 ms; returns node << 32 | its rate.
  func.func private @streamer(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %mb4 = arith.constant 4194304 : i64
    %ms400 = arith.constant 400000000 : i64
    %buf = llvm.call @alloc(%mb4) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ms400 : i64
    scf.while (%i = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%k: i64):
      %b = arith.trunci %k : i64 to i8
      %m = llvm.call @memset(%buf, %b, %mb4) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      llvm.call @sched_membw_note(%mb4) : (i64) -> ()
      %k1 = arith.addi %k, %mb4 : i64
      scf.yield %k1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %rate = layout.load %self, @task::@membw atomic monotonic : !llvm.ptr -> i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %np = work.percpu_ref_of %cpu, @percpu::@node
    %node = llvm.load %np : !llvm.ptr -> i64
    %nh = arith.shli %node, %c32 : i64
    %r = arith.ori %nh, %rate : i64
    return %r : i64
  }

  func.func @test_sched_membw_spread() -> i64 attributes {test.cases = "smt"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %mask = arith.constant 4294967295 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %t = work.spawn @streamer(%z) batch
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    %heavy = layout.constant @MEMBW_HEAVY
    %res:3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%n0 = %c0, %n1 = %c0, %slow = %c0) -> (i64, i64, i64) : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %node = arith.shrui %r, %c32 : i64
      %rate = arith.andi %r, %mask : i64
      %on0 = arith.cmpi eq, %node, %c0 : i64
      %a0 = arith.extui %on0 : i1 to i64
      %b1 = arith.subi %c1, %a0 : i64
      %low = arith.cmpi slt, %rate, %heavy : i64
      %l = arith.extui %low : i1 to i64
      %m0 = arith.addi %n0, %a0 : i64
      %m1 = arith.addi %n1, %b1 : i64
      %s1 = arith.addi %slow, %l : i64
      scf.yield %m0, %m1, %s1 : i64, i64, i64
    }
    %allheavy = arith.cmpi eq, %res#2, %c0 : i64
    %e1 = func.call @t_expect(%c0, %allheavy, %c1) : (i64, i1, i64) -> i64
    %some0 = arith.cmpi sgt, %res#0, %c0 : i64
    %some1 = arith.cmpi sgt, %res#1, %c0 : i64
    %both = arith.andi %some0, %some1 : i1
    %e2 = func.call @t_expect(%e1, %both, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }

  //===-- soft affinity ---------------------------------------------------===//

  // Six wake-ups from 3 ms sleeps; rec[i] = the CPU after wake-up i.
  func.func private @near_sleeper(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %ms3 = arith.constant 3000000 : i64
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %s = llvm.call @sleep_ns(%ms3) : (i64) -> i1
      %cpu = llvm.call @cpu_id() : () -> i64
      %p = llvm.getelementptr %rec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cpu, %p : i64, !llvm.ptr
    }
    return %c0 : i64
  }

  func.func private @near_spinner(%arg: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %size = layout.size @wait
    %stop = llvm.getelementptr %arg[%size] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @wait_wake(%arg, %c1) : (!llvm.ptr, i64) -> ()
    %r = func.call @spinner(%stop) : (!llvm.ptr) -> i64
    return %r : i64
  }

  // Wake-ups of near_sleeper (preferring `last`) that ran on `last`.
  func.func private @near_round(%last: i64, %busy: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rec = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %size = layout.size @wait
    %c8 = arith.constant 8 : i64
    %bytes = arith.addi %size, %c8 : i64
    %arg = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %stop = llvm.getelementptr %arg[%size] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sp = scf.if %busy -> (!llvm.ptr) {
      llvm.call @wait_init(%arg) : (!llvm.ptr) -> ()
      llvm.store %c0, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %t = work.spawn @near_spinner(%arg) batch on %last
      %ready = llvm.call @wait_block(%arg) : (!llvm.ptr) -> i64
      scf.yield %t : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %t = work.spawn @near_sleeper(%rec) io near %last
    %r = work.join %t
    scf.if %busy {
      llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %x = work.join %sp
    }
    %home = scf.for %i = %c0 to %c6 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %rec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cpu = llvm.load %p : !llvm.ptr -> i64
      %there = arith.cmpi eq, %cpu, %last : i64
      %b = arith.extui %there : i1 to i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    return %home : i64
  }

  func.func @test_sched_near_home() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %few = arith.cmpi ult, %n, %c2 : i64
    %r = scf.if %few -> (i64) {
      %m = llvm.mlir.addressof @m_one_cpu : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %last = arith.subi %n, %c1 : i64
      %false = arith.constant false
      %home = func.call @near_round(%last, %false) : (i64, i1) -> i64
      %ok = arith.cmpi uge, %home, %c5 : i64
      %a = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  func.func @test_sched_near_lend() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %few = arith.cmpi ult, %n, %c2 : i64
    %r = scf.if %few -> (i64) {
      %m = llvm.mlir.addressof @m_one_cpu : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %last = arith.subi %n, %c1 : i64
      %true = arith.constant true
      %home = func.call @near_round(%last, %true) : (i64, i1) -> i64
      %lent = arith.cmpi ult, %home, %c6 : i64
      %a = func.call @t_expect(%c0, %lent, %c1) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  func.func private @sn_slot(%g: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %g[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @sn_node(%cpu: i64) -> i64 {
    %np = work.percpu_ref_of %cpu, @percpu::@node
    %v = llvm.load %np : !llvm.ptr -> i64
    return %v : i64
  }

  // A pinned spinner: marks itself started, spins until its stop request
  // (at most 2 s).
  func.func private @sn_hold(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s2 = arith.constant 2000000000 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %ug = llvm.mlir.addressof @sn_up : !llvm.ptr
    %up = func.call @sn_slot(%ug, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %c1, %up atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %sg = llvm.mlir.addressof @sn_stop : !llvm.ptr
    %stop = func.call @sn_slot(%sg, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %s2 : i64
    scf.while : () -> () {
      %v = llvm.load %stop atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %go0 = arith.cmpi eq, %v, %c0 : i64
      %go1 = arith.cmpi slt, %now, %end : i64
      %go = arith.andi %go0, %go1 : i1
      scf.condition(%go)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  // Up to `tries` checks, 1 ms apart (spinning, or sleeping with `nap`),
  // that node `nd` lists `want` stealable deques and every other node none.
  func.func private @sn_await(%nd: i64, %want: i64, %tries: i64, %nap: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ms1 = arith.constant 1000000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %nodes = layout.constant @MAX_NODES
    %r:2 = scf.while (%k = %c0, %ok = %false) : (i64, i1) -> (i64, i1) {
      %left = arith.cmpi slt, %k, %tries : i64
      %nok = arith.xori %ok, %true : i1
      %go = arith.andi %left, %nok : i1
      scf.condition(%go) %k, %ok : i64, i1
    } do {
    ^bb0(%k: i64, %ok: i1):
      %all = scf.for %node = %c0 to %nodes step %c1 iter_args(%a = %true) -> (i1) : i64 {
        %v = llvm.call @sched_node_stat(%node, %c3) : (i64, i64) -> i64
        %mine = arith.cmpi eq, %node, %nd : i64
        %exp = arith.select %mine, %want, %c0 : i64
        %eq = arith.cmpi eq, %v, %exp : i64
        %a1 = arith.andi %a, %eq : i1
        scf.yield %a1 : i1
      }
      %again = arith.xori %all, %true : i1
      scf.if %again {
        scf.if %nap {
          %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
        } else {
          func.call @spin_ns(%ms1) : (i64) -> ()
        }
      }
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %all : i64, i1
    }
    return %r#1 : i1
  }

  // Runs on the last CPU D; see test_sched_steal_nodes in the header.
  func.func private @sn_driver(%thief_p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ms3 = arith.constant 3000000 : i64
    %ms200 = arith.constant 200000000 : i64
    %s1 = arith.constant 1000000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.ptrtoint %thief_p : !llvm.ptr to i64
    %d = llvm.call @cpu_id() : () -> i64
    %nd = func.call @sn_node(%d) : (i64) -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %ug = llvm.mlir.addressof @sn_up : !llvm.ptr
    %sg = llvm.mlir.addressof @sn_stop : !llvm.ptr
    // A pinned spinner on every other CPU.
    %hs = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %c = %c0 to %n step %c1 : i64 {
      %up = func.call @sn_slot(%ug, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c0, %up atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %st = func.call @sn_slot(%sg, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c0, %st atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %other = arith.cmpi ne, %c, %d : i64
      %h = scf.if %other -> (!llvm.ptr) {
        %x = work.spawn @sn_hold(%z) batch on %c
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      %hp = llvm.getelementptr %hs[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %upby = arith.addi %t0, %s1 : i64
    scf.while : () -> () {
      %all = scf.for %c = %c0 to %n step %c1 iter_args(%a = %true) -> (i1) : i64 {
        %up = func.call @sn_slot(%ug, %c) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %up atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %isd = arith.cmpi eq, %c, %d : i64
        %on = arith.cmpi ne, %v, %c0 : i64
        %okc = arith.ori %isd, %on : i1
        %a1 = arith.andi %a, %okc : i1
        scf.yield %a1 : i1
      }
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %upby : i64
      %wait = arith.xori %all, %true : i1
      %go = arith.andi %wait, %early : i1
      scf.condition(%go)
    } do {
      native.pause
      scf.yield
    }
    %steals0 = llvm.call @sched_cpu_stat(%t, %c3) : (i64, i64) -> i64
    %empty0 = llvm.call @sched_cpu_stat(%t, %c6) : (i64, i64) -> i64
    // Four lazy children on D's deque: nobody is idle to take them.
    %ks = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %k = work.spawn @work2ms(%z) batch
      %kp = llvm.getelementptr %ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %k, %kp : !llvm.ptr, !llvm.ptr
    }
    %listed = func.call @sn_await(%nd, %c1, %c10, %false) : (i64, i64, i64, i1) -> i1
    %acc0 = func.call @t_expect(%c0, %listed, %c2) : (i64, i1, i64) -> i64
    // T searches: across nodes, straight to D's listed deque.
    %tst = func.call @sn_slot(%sg, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %c1, %tst atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %by = arith.addi %t1, %ms200 : i64
    %ts0 = llvm.call @kvm_steal_ns(%t) : (i64) -> i64
    %tsk = arith.cmpi sge, %ts0, %c0 : i64
    %stole = scf.while : () -> i1 {
      %s = llvm.call @sched_cpu_stat(%t, %c3) : (i64, i64) -> i64
      %got = arith.cmpi sgt, %s, %steals0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      // While the host does not run T's vCPU, T cannot steal.
      %ts1 = llvm.call @kvm_steal_ns(%t) : (i64) -> i64
      %tsd0 = arith.subi %ts1, %ts0 : i64
      %tsd1 = arith.maxsi %tsd0, %c0 : i64
      %tsd = arith.select %tsk, %tsd1, %c0 : i64
      %byt = arith.addi %by, %tsd : i64
      %early = arith.cmpi slt, %now, %byt : i64
      %nog = arith.xori %got, %true : i1
      %go = arith.andi %nog, %early : i1
      scf.condition(%go) %got : i1
    } do {
    ^bb0(%x: i1):
      native.pause
      scf.yield
    }
    %empty1 = llvm.call @sched_cpu_stat(%t, %c6) : (i64, i64) -> i64
    %acc1 = func.call @t_expect(%acc0, %stole, %c4) : (i64, i1, i64) -> i64
    %clean = arith.cmpi eq, %empty1, %empty0 : i64
    %acc2 = func.call @t_expect(%acc1, %clean, %c8) : (i64, i1, i64) -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %st = func.call @sn_slot(%sg, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c1, %st atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %kp = llvm.getelementptr %ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %k = llvm.load %kp : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %k, %z : !llvm.ptr
      scf.if %none {
      } else {
        %r = work.join %k
      }
    }
    scf.for %c = %c0 to %n step %c1 : i64 {
      %hp = llvm.getelementptr %hs[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %h, %z : !llvm.ptr
      scf.if %none {
      } else {
        %r = work.join %h
      }
    }
    // D idles (its search settles its deque), then counts no listing.
    %sl = llvm.call @sleep_ns(%ms3) : (i64) -> i1
    %gone = func.call @sn_await(%nd, %c0, %c20, %true) : (i64, i64, i64, i1) -> i1
    %acc3 = func.call @t_expect(%acc2, %gone, %c16) : (i64, i1, i64) -> i64
    return %acc3 : i64
  }

  func.func @test_sched_steal_nodes() -> i64 attributes {test.cases = "numa"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %d = arith.subi %n, %c1 : i64
    %nd = func.call @sn_node(%d) : (i64) -> i64
    // T: the first CPU outside D's node.
    %t = scf.for %c = %c0 to %n step %c1 iter_args(%f = %neg) -> (i64) : i64 {
      %cn = func.call @sn_node(%c) : (i64) -> i64
      %away = arith.cmpi ne, %cn, %nd : i64
      %none = arith.cmpi eq, %f, %neg : i64
      %take = arith.andi %away, %none : i1
      %f1 = arith.select %take, %c, %f : i64
      scf.yield %f1 : i64
    }
    %alone = arith.cmpi eq, %t, %neg : i64
    %r = scf.if %alone -> (i64) {
      %m = llvm.mlir.addressof @m_one_node : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %tp = llvm.inttoptr %t : i64 to !llvm.ptr
      %h = work.spawn @sn_driver(%tp) interactive on %d
      %v = work.join %h
      scf.yield %v : i64
    }
    return %r : i64
  }
}
