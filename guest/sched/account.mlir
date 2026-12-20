// Per-CPU time accounting (spec 5.1, 20.2, 20.5, 32.2): the task clock,
// interrupt time, host steal time and the coarse cached time.
//
// Task clock.  Tasks are charged (sched/eevdf.mlir sched_charge) from
// intervals of a per-CPU task clock instead of monotonic time:
//   task_clock = monotonic - irq_ns - steal_ns
// the clock that Linux keeps as rq->clock_task (kernel/sched/core.c
// update_rq_clock_task, IRQ_TIME_ACCOUNTING and PARAVIRT_TIME_ACCOUNTING).
// - Interrupt time: every external interrupt (core/idt.mlir r0_irq) calls
//   sched_irq_enter before its handlers and sched_irq_leave after them; the
//   time in between, less the steal time that fell inside it, is added to
//   @percpu::@irq_ns, the CPU's infrastructure bucket.  While a handler
//   runs (irq_depth > 0) the task clock stays frozen at its entry value, so
//   the tick charges the interrupted task up to the interrupt and nothing
//   of a device handler's work reaches it (an interrupt from flow A no
//   longer makes task B look as if it consumed A's packet processing).
// - Steal time: the KVM steal-time record (MSR_KVM_STEAL_TIME,
//   Documentation/virt/kvm/x86/msr.rst) counts the nanoseconds the host
//   kept this vCPU runnable but not running.  Each reading adds the
//   increase since the previous one to @percpu::@steal_ns, so a task is not
//   charged for time the host took from its vCPU; deadlines and timeouts
//   still run on monotonic time.
// The clock is kept non-decreasing (@rq::@clock_task): the host's steal
// clock and the guest's pvclock are separate sources.
//
// CPU utilisation: idle and busy time (Linux /proc/stat idle and the
// busy columns, kernel/sched/cputime.c; the NO_HZ idle accounting of
// kernel/time/tick-sched.c tick_nohz_start_idle / tick_nohz_stop_idle /
// get_cpu_idle_time_us).  A CPU's task-clock time since it entered the
// scheduler (sched_idle) splits exactly into idle time (its idle task
// current: searching for work, polling or halted) and busy time (any
// other task current; an offline CPU halts in its idle task, so its time
// is idle, sched/hotplug.mlir).  Linux samples busy time with the tick
// and keeps exact idle time from timestamps at idle entry and exit; with a
// tickless scheduler the cheapest exact method is the second alone: only
// the two idle transitions of schedule_from (sched/task.mlir) touch it,
// one load and one store each (sched_acct_idle), and switches between
// tasks cost nothing.  One word per CPU (@rq::@idle_mark) holds A << 2 |
// 2 while busy (A the idle nanoseconds so far) and (S - A) << 2 | 3 while
// idle since task clock S (bit 1 marks the CPU as started, so the word
// is 0 only before sched_idle), so both transitions are the same
// subtraction (entering: S - A, leaving: now - (S - A) = the new A) and
// a reader on any CPU gets a consistent pair from the word and a
// task-clock peek: idle = bit 0 ? clock - word >> 2 : word >> 2, busy =
// clock - base - idle (the interval in progress included, as
// get_cpu_idle_time_us adds it), the word read again after the peek and
// the reading retried when a transition came between (the seqcount of
// get_cpu_idle_time_us; else a reading would count an idle interval
// begun before the peek as busy).
// The clock is the CPU's task clock as clock_task_peek reads it, so
// interrupt and steal time (keys 0 and 1) are in neither: busy + idle +
// interrupt + steal grows exactly as monotonic time does.
//
// Coarse time (spec 20.2, 26.5 "owner-local cached time").  Every task
// clock reading and every interrupt entry and exit stores the monotonic
// time it read in @percpu::@coarse_ns; clock_coarse_ns() returns it with
// one gs-relative load.  It is exact as of the last scheduler event on this
// CPU, so it serves code that runs right after one (interrupt handlers,
// the timer wheel, queue-delay stamps of the scheduler); a running task
// with a stopped tick (sched/idle.mlir) sees it age, and reads the clock
// itself.
//
// Task CPU time (Linux task_sched_runtime, kernel/sched/core.c).  A task's
// @task::@sum_exec grows only when it is charged: at a tick, a switch or a
// job switch.  A task running alone on a CPU whose tick is stopped
// (sched/idle.mlir) is charged nothing until it leaves the CPU, so
// sched_task_runtime adds the interval in progress.  Under the run-queue
// lock of the CPU the task runs on, a task reading itself is charged up to
// now; a task running on another CPU gets the time from its exec_start to
// that CPU's task clock as read from here (clock_task_peek: monotonic less
// the CPU's interrupt and steal time, including the steal it has not
// folded in yet; the frozen @rq::@clock_task while it is inside an
// interrupt).  The remote reading is a sample and changes nothing: the
// owning CPU's own charge stays exact.
//
// Intact intervals (for timing code that picks between implementations by
// measuring them, media/iir.mlir's planner).  A cycle count taken around
// some work measures that work only if nothing else ran in between and the
// host CPU underneath stayed the same: a context switch or an interrupt
// adds other code's time, and a host preemption or migration of the vCPU
// adds steal time or moves the rest of the work to another host core,
// which on a hybrid host may be of another kind (performance or
// efficiency core, the costs of the work changing by up to 2x).
// sched_run_mark records the calling CPU's id, its context-switch count
// (@rq::@switches), its interrupt-entry count (@percpu::@isr_entries) and
// its vCPU's host scheduling epoch (core/clock.mlir kvm_vcpu_epoch: KVM
// advances it every time it loads the vCPU onto a host CPU);
// sched_run_intact reads them again, and the interval was intact when all
// four are unchanged.  A migration of the caller to another guest CPU and
// back counts as a switch on the first one.  Without KVM steal time the
// epoch is -1, and host preemptions go undetected.
//
// Cost: two clock reads and one seqlocked 8-byte steal read per interrupt,
// one of each per task clock reading, a load and a store per switch into
// or out of the idle task (none per other switch); O(1) everywhere (a
// runtime reading takes one run-queue lock, again while the task migrates
// under it; a run mark or intact check four loads with interrupts
// disabled; an idle / busy reading two loads around a task clock peek).
//
//   clock_coarse_ns() -> ns
//   sched_task_clock() -> ns        interrupts disabled
//   sched_irq_enter(), sched_irq_leave()   r0_irq only
//   sched_task_runtime(t) -> ns     CPU time of task t including its
//       running interval; t must stay allocated meanwhile (registry lock,
//       or before its join)
//   sched_cpu_stat(cpu, key) -> value | -EINVAL   0 interrupt ns, 1 steal
//       ns (including steal the CPU has not folded in yet; -EOPNOTSUPP
//       without KVM steal time), 2 queue-delay EWMA ns,
//       3 steals, 4 items stolen, 5 failed steals (idle searches that
//       found no work), 6 empty probes (listed deques a node-guided search
//       found empty; sched/distribute.mlir), 7 continuation frames
//       allocated (sched/continuation.mlir), 8 idle ns, 9 busy ns (both
//       since the CPU entered the scheduler, task-clock time: see CPU
//       utilisation above; 0 before)
//   sched_acct_start(rq, now)       sched_idle: the CPU enters the
//       scheduler, idle, at task clock now
//   sched_acct_idle(rq, now, idle)  schedule_from, rq lock held: the CPU
//       switches into (idle true) or out of its idle task at task clock now
//   sched_run_mark(m)               m: an @run_mark (guest/layout/task.mlir)
//   sched_run_intact(m) -> i1       the caller ran on since sched_run_mark(m)
//       without a context switch, an interrupt or a host reschedule of its
//       vCPU, on the same CPU
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @kvm_vcpu_epoch(i64) -> i64
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_charge(!llvm.ptr, i64)

  func.func @clock_coarse_ns() -> i64 {
    %p = work.percpu_ref @percpu::@coarse_ns
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Adds the host steal time since this CPU's previous reading to
  // @percpu::@steal_ns and returns the increase.  The first reading only
  // sets the base: the record counts from the vCPU's creation.
  // @rq::@steal_seen holds the last reading + 1, so 0 means none yet even
  // when the record still reads 0 (a base of 0 would treat the next
  // reading as the first one again and drop its steal).
  func.func private @steal_update(%cpu: i64, %rq: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %raw0 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    // Without the facility (-1) nothing is ever stolen.
    %raw = arith.maxsi %raw0, %c0 : i64
    %seen = layout.load %rq, @rq::@steal_seen : !llvm.ptr -> i64
    %first = arith.cmpi eq, %seen, %c0 : i64
    %raw1 = arith.addi %raw, %c1 : i64
    %d0 = arith.subi %raw1, %seen : i64
    %d1 = arith.maxsi %d0, %c0 : i64
    %d = arith.select %first, %c0, %d1 : i64
    layout.store %raw1, %rq, @rq::@steal_seen : i64, !llvm.ptr
    %sp = work.percpu_ref @percpu::@steal_ns
    %s = llvm.load %sp : !llvm.ptr -> i64
    %s1 = arith.addi %s, %d : i64
    llvm.store %s1, %sp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return %d : i64
  }

  // This CPU's task clock (see the header); frozen inside an interrupt.
  // Interrupts disabled.
  func.func @sched_task_clock() -> i64 {
    %c0 = arith.constant 0 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %dp = work.percpu_ref @percpu::@irq_depth
    %depth = llvm.load %dp : !llvm.ptr -> i64
    %inirq = arith.cmpi ne, %depth, %c0 : i64
    %r = scf.if %inirq -> (i64) {
      %v = layout.load %rq, @rq::@clock_task : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      %v = func.call @task_clock_now(%cpu, %rq) : (i64, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @task_clock_now(%cpu: i64, %rq: !llvm.ptr) -> i64 {
    %mono = llvm.call @monotonic_ns() : () -> i64
    %cp = work.percpu_ref @percpu::@coarse_ns
    llvm.store %mono, %cp : i64, !llvm.ptr
    %ds = func.call @steal_update(%cpu, %rq) : (i64, !llvm.ptr) -> i64
    %ip = work.percpu_ref @percpu::@irq_ns
    %irq = llvm.load %ip : !llvm.ptr -> i64
    %sp = work.percpu_ref @percpu::@steal_ns
    %st = llvm.load %sp : !llvm.ptr -> i64
    %t0 = arith.subi %mono, %irq : i64
    %t1 = arith.subi %t0, %st : i64
    %last = layout.load %rq, @rq::@clock_task : !llvm.ptr -> i64
    %t = arith.maxsi %t1, %last : i64
    layout.store %t, %rq, @rq::@clock_task : i64, !llvm.ptr
    return %t : i64
  }

  // Interrupt entry (depth still 0): ends the interrupted interval.
  func.func @sched_irq_enter() {
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %t = func.call @task_clock_now(%cpu, %rq) : (i64, !llvm.ptr) -> i64
    %cp = work.percpu_ref @percpu::@coarse_ns
    %mono = llvm.load %cp : !llvm.ptr -> i64
    %sp = work.percpu_ref @percpu::@irq_start
    llvm.store %mono, %sp : i64, !llvm.ptr
    return
  }

  // Interrupt exit (depth back at 0): the handler time, without the steal
  // time inside it, goes to the CPU's interrupt bucket.
  func.func @sched_irq_leave() {
    %c0 = arith.constant 0 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %mono = llvm.call @monotonic_ns() : () -> i64
    %cp = work.percpu_ref @percpu::@coarse_ns
    llvm.store %mono, %cp : i64, !llvm.ptr
    %ds = func.call @steal_update(%cpu, %rq) : (i64, !llvm.ptr) -> i64
    %sp = work.percpu_ref @percpu::@irq_start
    %start = llvm.load %sp : !llvm.ptr -> i64
    %d0 = arith.subi %mono, %start : i64
    %d1 = arith.subi %d0, %ds : i64
    %d = arith.maxsi %d1, %c0 : i64
    %ip = work.percpu_ref @percpu::@irq_ns
    %irq = llvm.load %ip : !llvm.ptr -> i64
    %irq1 = arith.addi %irq, %d : i64
    llvm.store %irq1, %ip atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Steal of `cpu` since its last reading (steal_update), not yet in
  // @percpu::@steal_ns.  Changes nothing.
  func.func private @steal_pending(%cpu: i64, %rq: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %raw0 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %raw = arith.maxsi %raw0, %c0 : i64
    %seen = layout.load %rq, @rq::@steal_seen atomic monotonic : !llvm.ptr -> i64
    %first = arith.cmpi eq, %seen, %c0 : i64
    %raw1 = arith.addi %raw, %c1 : i64
    %p0 = arith.subi %raw1, %seen : i64
    %p1 = arith.maxsi %p0, %c0 : i64
    %pend = arith.select %first, %c0, %p1 : i64
    return %pend : i64
  }

  // `cpu`'s task clock as read from another CPU (see the header): the
  // frozen value while `cpu` is inside an interrupt.  Changes nothing.
  func.func private @clock_task_peek(%cpu: i64, %rq: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %blk = work.percpu_ref_of %cpu, @percpu::@self
    %depth = layout.load %blk, @percpu::@irq_depth atomic monotonic : !llvm.ptr -> i64
    %last = layout.load %rq, @rq::@clock_task atomic monotonic : !llvm.ptr -> i64
    %inirq = arith.cmpi ne, %depth, %c0 : i64
    %r = scf.if %inirq -> (i64) {
      scf.yield %last : i64
    } else {
      %mono = llvm.call @monotonic_ns() : () -> i64
      %irq = layout.load %blk, @percpu::@irq_ns atomic monotonic : !llvm.ptr -> i64
      %st = layout.load %blk, @percpu::@steal_ns atomic monotonic : !llvm.ptr -> i64
      %pend = func.call @steal_pending(%cpu, %rq) : (i64, !llvm.ptr) -> i64
      %t0 = arith.subi %mono, %irq : i64
      %t1 = arith.subi %t0, %st : i64
      %t2 = arith.subi %t1, %pend : i64
      %t = arith.maxsi %t2, %last : i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  func.func @sched_task_runtime(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %fl = native.irq_save
    %me = llvm.call @cpu_id() : () -> i64
    %cpup = layout.addr %t, @task::@cpu : !llvm.ptr
    %cpu0 = llvm.load %cpup atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    // Lock the run queue of the CPU t last ran on, again when t moved
    // before the lock was taken (@task::@cpu changes under the lock of the
    // CPU t starts running on); the loop exits holding the lock.
    %cpu = scf.while (%c = %cpu0) : (i64) -> i64 {
      %q = func.call @sched_rq(%c) : (i64) -> !llvm.ptr
      llvm.call @ticket_lock(%q) : (!llvm.ptr) -> ()
      %c1 = llvm.load %cpup atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %c1, %c : i64
      scf.if %moved {
        llvm.call @ticket_unlock(%q) : (!llvm.ptr) -> ()
      }
      scf.condition(%moved) %c1 : i64
    } do {
    ^bb0(%n: i64):
      scf.yield %n : i64
    }
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
    %runs = llvm.icmp "eq" %cur, %t : !llvm.ptr
    %local = arith.cmpi eq, %cpu, %me : i64
    %self = arith.andi %runs, %local : i1
    scf.if %self {
      %now = func.call @sched_task_clock() : () -> i64
      func.call @sched_charge(%t, %now) : (!llvm.ptr, i64) -> ()
    }
    %sum = layout.load %t, @task::@sum_exec : !llvm.ptr -> i64
    %far = arith.xori %local, %true : i1
    %peek = arith.andi %runs, %far : i1
    %extra = scf.if %peek -> (i64) {
      %clk = func.call @clock_task_peek(%cpu, %rq) : (i64, !llvm.ptr) -> i64
      %start = layout.load %t, @task::@exec_start : !llvm.ptr -> i64
      %d0 = arith.subi %clk, %start : i64
      %d = arith.maxsi %d0, %c0 : i64
      scf.yield %d : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    %r = arith.addi %sum, %extra : i64
    return %r : i64
  }

  //===-- CPU utilisation (see the header) ---------------------------------===//

  // The idle mark of value v (A busy, S - A idle; see the header).
  func.func private @idle_mark_of(%v: i64, %idle: i1) -> i64 {
    %c2 = arith.constant 2 : i64
    %s = arith.shli %v, %c2 : i64
    %st = arith.ori %s, %c2 : i64
    %bit = arith.extui %idle : i1 to i64
    %m = arith.ori %st, %bit : i64
    return %m : i64
  }

  func.func @sched_acct_start(%rq: !llvm.ptr, %now: i64) {
    %true = arith.constant true
    layout.store %now, %rq, @rq::@clock_base : i64, !llvm.ptr
    %m = func.call @idle_mark_of(%now, %true) : (i64, i1) -> i64
    layout.store %m, %rq, @rq::@idle_mark atomic release : i64, !llvm.ptr
    return
  }

  func.func @sched_acct_idle(%rq: !llvm.ptr, %now: i64, %idle: i1) {
    %c2 = arith.constant 2 : i64
    %m = layout.load %rq, @rq::@idle_mark : !llvm.ptr -> i64
    %v = arith.shrsi %m, %c2 : i64
    %d = arith.subi %now, %v : i64
    %n = func.call @idle_mark_of(%d, %idle) : (i64, i1) -> i64
    layout.store %n, %rq, @rq::@idle_mark atomic release : i64, !llvm.ptr
    return
  }

  // `cpu`'s idle and busy nanoseconds (0, 0 before it entered the
  // scheduler): the mark, the clock peek, the mark again, retried while
  // a transition came between.
  func.func private @cpu_time(%cpu: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %r:2 = scf.while (%again = %c1) : (i64) -> (i64, i64) {
      %m = layout.load %rq, @rq::@idle_mark atomic acquire : !llvm.ptr -> i64
      %started = arith.cmpi ne, %m, %c0 : i64
      %t:3 = scf.if %started -> (i64, i64, i1) {
        %base = layout.load %rq, @rq::@clock_base : !llvm.ptr -> i64
        %clk = func.call @clock_task_peek(%cpu, %rq) : (i64, !llvm.ptr) -> i64
        llvm.fence acquire
        %m2 = layout.load %rq, @rq::@idle_mark atomic monotonic : !llvm.ptr -> i64
        %moved = arith.cmpi ne, %m2, %m : i64
        %v = arith.shrsi %m, %c2 : i64
        %bit = arith.andi %m, %c1 : i64
        %isidle = arith.cmpi ne, %bit, %c0 : i64
        %run = arith.subi %clk, %v : i64
        %idle0 = arith.select %isidle, %run, %v : i64
        %idle = arith.maxsi %idle0, %c0 : i64
        %tot = arith.subi %clk, %base : i64
        %busy0 = arith.subi %tot, %idle : i64
        %busy = arith.maxsi %busy0, %c0 : i64
        scf.yield %idle, %busy, %moved : i64, i64, i1
      } else {
        %f = arith.constant false
        scf.yield %c0, %c0, %f : i64, i64, i1
      }
      scf.condition(%t#2) %t#0, %t#1 : i64, i64
    } do {
    ^bb0(%i: i64, %b: i64):
      scf.yield %c1 : i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @sched_cpu_stat(%cpu: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %okc = arith.cmpi ult, %cpu, %n : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %okk = arith.cmpi ule, %key, %c9 : i64
    %ok = arith.andi %okc, %okk : i1
    %time = arith.cmpi ugt, %key, %c7 : i64
    %okt = arith.andi %ok, %time : i1
    %true = arith.constant true
    %count = arith.xori %time, %true : i1
    %okcount = arith.andi %ok, %count : i1
    %rt = scf.if %okt -> (i64) {
      %t:2 = func.call @cpu_time(%cpu) : (i64) -> (i64, i64)
      %c8 = arith.constant 8 : i64
      %isidle = arith.cmpi eq, %key, %c8 : i64
      %v = arith.select %isidle, %t#0, %t#1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    %r = scf.if %okcount -> (i64) {
      %blk = work.percpu_ref_of %cpu, @percpu::@self
      %irq = layout.load %blk, @percpu::@irq_ns atomic monotonic : !llvm.ptr -> i64
      %st0 = layout.load %blk, @percpu::@steal_ns atomic monotonic : !llvm.ptr -> i64
      %raw = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %nost = arith.cmpi slt, %raw, %c0 : i64
      %eopnotsupp = arith.constant -95 : i64
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      // With the steal the CPU has not folded in yet, as the task clock
      // peek subtracts it.
      %pend = func.call @steal_pending(%cpu, %rq) : (i64, !llvm.ptr) -> i64
      %st = arith.addi %st0, %pend : i64
      %stv = arith.select %nost, %eopnotsupp, %st : i64
      %qd = layout.load %rq, @rq::@qdelay atomic monotonic : !llvm.ptr -> i64
      %sn = layout.load %rq, @rq::@steals atomic monotonic : !llvm.ptr -> i64
      %sk = layout.load %rq, @rq::@stolen atomic monotonic : !llvm.ptr -> i64
      %sf = layout.load %rq, @rq::@steal_fails atomic monotonic : !llvm.ptr -> i64
      %se = layout.load %rq, @rq::@steal_empty atomic monotonic : !llvm.ptr -> i64
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %is0 = arith.cmpi eq, %key, %c0 : i64
      %is1 = arith.cmpi eq, %key, %c1 : i64
      %is2 = arith.cmpi eq, %key, %c2 : i64
      %is3 = arith.cmpi eq, %key, %c3 : i64
      %is4 = arith.cmpi eq, %key, %c4 : i64
      %fr = layout.load %blk, @percpu::@frames atomic monotonic : !llvm.ptr -> i64
      %c5 = arith.constant 5 : i64
      %is5 = arith.cmpi eq, %key, %c5 : i64
      %c6 = arith.constant 6 : i64
      %is6 = arith.cmpi eq, %key, %c6 : i64
      %v6 = arith.select %is6, %se, %fr : i64
      %v5 = arith.select %is5, %sf, %v6 : i64
      %v4 = arith.select %is4, %sk, %v5 : i64
      %v3 = arith.select %is3, %sn, %v4 : i64
      %v2 = arith.select %is2, %qd, %v3 : i64
      %v1 = arith.select %is1, %stv, %v2 : i64
      %v0 = arith.select %is0, %irq, %v1 : i64
      scf.yield %v0 : i64
    } else {
      scf.yield %rt : i64
    }
    return %r : i64
  }

  // The calling CPU's id, context switches, interrupt entries and host
  // scheduling epoch, read together with interrupts disabled.
  func.func private @run_counters() -> (i64, i64, i64, i64) {
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %swp = layout.addr %rq, @rq::@switches : !llvm.ptr
    %sw = llvm.load %swp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %ip = work.percpu_ref @percpu::@isr_entries
    %irqs = llvm.load %ip : !llvm.ptr -> i64
    %ep = llvm.call @kvm_vcpu_epoch(%cpu) : (i64) -> i64
    native.irq_restore %fl
    return %cpu, %sw, %irqs, %ep : i64, i64, i64, i64
  }

  func.func @sched_run_mark(%m: !llvm.ptr) {
    %c:4 = func.call @run_counters() : () -> (i64, i64, i64, i64)
    layout.store %c#0, %m, @run_mark::@cpu : i64, !llvm.ptr
    layout.store %c#1, %m, @run_mark::@switches : i64, !llvm.ptr
    layout.store %c#2, %m, @run_mark::@irqs : i64, !llvm.ptr
    layout.store %c#3, %m, @run_mark::@epoch : i64, !llvm.ptr
    return
  }

  func.func @sched_run_intact(%m: !llvm.ptr) -> i1 {
    %c:4 = func.call @run_counters() : () -> (i64, i64, i64, i64)
    %cpu = layout.load %m, @run_mark::@cpu : !llvm.ptr -> i64
    %sw = layout.load %m, @run_mark::@switches : !llvm.ptr -> i64
    %irqs = layout.load %m, @run_mark::@irqs : !llvm.ptr -> i64
    %ep = layout.load %m, @run_mark::@epoch : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %c#0, %cpu : i64
    %e1 = arith.cmpi eq, %c#1, %sw : i64
    %e2 = arith.cmpi eq, %c#2, %irqs : i64
    %e3 = arith.cmpi eq, %c#3, %ep : i64
    %a0 = arith.andi %e0, %e1 : i1
    %a1 = arith.andi %e2, %e3 : i1
    %r = arith.andi %a0, %a1 : i1
    return %r : i1
  }
}
