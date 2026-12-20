// RCU, quiescent-state based (spec 4.5; McKenney & Slingwine 1998, QSBR
// variant).  Readers bracket a read-side section with rcu_read_lock and
// rcu_read_unlock, which only disable preemption (per-CPU
// @percpu::@preempt_count), and must not block inside it; every context
// switch, idle loop pass and idle tick is a quiescent state.
// synchronize_rcu waits until every other online CPU has passed one.
// call_rcu queues a callback on its CPU's own list (@rcu_qs::@cbs, a
// Treiber stack pushed with interrupts disabled, so callers on different
// CPUs never share a line or a lock).
//
// Callbacks are processed per CPU, as Linux Tree RCU does (per-CPU
// rcu_segcblist, callbacks invoked on their CPU by RCU_SOFTIRQ/rcuc; one
// grace-period kthread): every CPU has a batch-class callback task pinned
// to it (rcu_cpu_task, record @rcu_cpu).  call_rcu wakes it only when it
// pushes onto an empty list.  The task detaches its CPU's list as one
// batch, takes the grace-period snapshot that batch needs (rcu_seq_snap:
// (seq + 3) & ~1 of the sequencer's counter, which is odd while a grace
// period runs, so the batch waits for a grace period that starts after
// it was detached), requests it from the single sequencer task
// (rcu_gp_task, record @rcu_gp: an atomic maximum of the requests and a
// wake-up only when the maximum rose) and blocks; the sequencer runs
// grace periods back to back while requests are ahead of its counter, and
// after each one wakes the CPUs whose batch it completed, which invoke
// their callbacks themselves.  So call_rcu never touches a shared line,
// one grace period serves the batches of every CPU, and a callback runs
// (and frees into the slab magazines) on the CPU that queued it, where
// its object's cache lines usually still are; formerly one worker woke a
// shared wait object on every call_rcu and ran all callbacks on its own
// CPU.  O(1) per call_rcu, O(callbacks) per batch on its CPU, O(CPUs) per
// grace period for the sequencer.  A task of an offlined CPU is unpinned
// and moved (sched/hotplug.mlir) and still serves that CPU's list.
// Stalled-participant-safe reclamation for pools that must keep
// recycling while a reader is descheduled is sync/hazard.mlir.
//
// Tickless CPUs (sched/idle.mlir).  A halted idle CPU takes no tick, so it
// is in an extended quiescent state (EQS), tracked like Linux's dynticks
// counter: @rcu_qs::@dyntick is odd while the CPU is halted
// (rcu_idle_enter/rcu_idle_exit around the halt) and an interrupt taken
// there makes it even for the handler (rcu_irq_enter returns whether it
// did, rcu_irq_exit restores it; per interrupt frame, so an interrupt that
// switches to a task leaves the counter even until the idle task resumes).
// All updates are sequentially consistent.  synchronize_rcu snapshots both
// counters of every CPU: a CPU whose snapshot is odd is quiescent, any
// other one once either counter changed.  A busy CPU with its tick stopped
// reports only at its next switch, so every millisecond of waiting on one
// sends it a reschedule kick (sched_kick: flag plus IPI), whose interrupt
// exit switches and reports unless it is inside a read-side section.
//
// Stall report (Linux's RCU CPU stall warning, kernel/rcu/tree_stall.h,
// with a 1 s timeout instead of 21 s: grace periods here end within
// milliseconds).  Once synchronize_rcu has waited RCU_STALL_NS for one
// CPU, not counting the KVM steal time that CPU's vCPU accrued meanwhile
// (the host not running it is no stall of the guest's), it prints, once
// per grace period and CPU,
//   rcu: stall on cpu <c> <ms> ms, steal <ms> ms, preempt <n>, task <fn>
// the CPU, how long it held the grace period, the KVM steal time its vCPU
// accrued meanwhile ("?" without KVM steal time: time the host did not run
// it, during which it cannot report), its preemption count (non-zero: a
// read-side or preemption-disabled section) and the entry function of the
// task it runs (read under its run-queue lock; "idle" for the idle task).
// A CPU's callback task whose batch has waited RCU_STALL_NS for its grace
// period (its wait has that deadline), less the most KVM steal time any CPU
// accrued since the batch was detached (kvm_steal_snap at the detach,
// kvm_steal_max_since: a grace period waits on every CPU), prints, every
// RCU_STALL_NS until the batch runs,
//   rcu: callbacks on cpu <c> wait <ms> ms for <need>: seq <s> req <r>,
//   sequencer state <st> on cpu <cpu>
// telling a lost request (req < need), a sequencer that does not run or
// whose grace period does not end (seq < need <= req; its task state, 0
// runnable, 2 blocked) and a lost wake-up of this task (seq >= need).
// A CPU's callback list that its callback task has not claimed for
// RCU_STALL_NS (stamped @rcu_qs::@queued_at, with that CPU's steal time in
// @queued_steal, by the push onto the empty list; the steal the CPU
// accrued since does not count) is reported by the sequencer, which waits
// with that deadline while any list or batch is pending (and, idle, is
// woken by a push onto an empty list: @rcu_gp::@idle, a store->load pair
// with the push):
//   rcu: callbacks on cpu <c> unclaimed <ms> ms: task state <st> on cpu
//   <tc> wake <signalled>, rq count <n> running <fn>
// the callback task's state (0 runnable, 2 blocked) and CPU, whether its
// wait object is signalled (signalled and blocked: a lost wake-up;
// runnable: it is queued but not run), and that CPU's run-queue length
// and current task.  O(CPUs) per sequencer pass.
module {
  llvm.mlir.global internal @qs(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  // Grace-period sequencer (@rcu_gp) and the per-CPU callback records
  // (MAX_CPUS @rcu_cpu).
  llvm.mlir.global internal @gp(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @cpus(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  // MAX_CPUS x MAX_CPUS steal snapshots (cb_steal_of).
  llvm.mlir.global internal @cb_steal(dense<0> : tensor<4096xi64>) {alignment = 64 : i64} : !llvm.array<4096 x i64>
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @cpu_id() -> i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_yield()
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_kick(i64)
  llvm.func @sched_may_block() -> i1
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_unstolen_ns(!llvm.ptr, i64) -> i64
  llvm.func @ksym_lookup(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sched_rq(i64) -> !llvm.ptr
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.mlir.global internal constant @msg_oom("rcu: no memory for a callback\00")
  llvm.mlir.global internal constant @msg_notask("rcu: no callback task for cpu\00")
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.mlir.global internal constant @m_stall("rcu: stall on cpu \00")
  llvm.mlir.global internal constant @m_stall_ms(" \00")
  llvm.mlir.global internal constant @m_stall_steal(" ms, steal \00")
  llvm.mlir.global internal constant @m_stall_pc(" ms, preempt \00")
  llvm.mlir.global internal constant @m_stall_task(", task \00")
  llvm.mlir.global internal constant @m_stall_idle("idle\00")
  llvm.mlir.global internal constant @m_stall_unknown("?\00")
  llvm.mlir.global internal constant @m_stall_nl("\0A\00")
  llvm.mlir.global internal constant @m_cbs("rcu: callbacks on cpu \00")
  llvm.mlir.global internal constant @m_cbs_wait(" wait \00")
  llvm.mlir.global internal constant @m_cbs_for(" ms for \00")
  llvm.mlir.global internal constant @m_cbs_seq(": seq \00")
  llvm.mlir.global internal constant @m_cbs_req(" req \00")
  llvm.mlir.global internal constant @m_cbs_state(", sequencer state \00")
  llvm.mlir.global internal constant @m_cbs_on(" on cpu \00")
  llvm.mlir.global internal constant @m_unc(" unclaimed \00")
  llvm.mlir.global internal constant @m_unc_st(" ms: task state \00")
  llvm.mlir.global internal constant @m_unc_wake(" wake \00")
  llvm.mlir.global internal constant @m_unc_rq(", rq count \00")
  llvm.mlir.global internal constant @m_unc_run(" running \00")
  llvm.func @wait_signalled(!llvm.ptr) -> i1

  // @rcu_qs per CPU.
  func.func private @qs_slot(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @qs : !llvm.ptr
    %sz = layout.size @rcu_qs
    %o = arith.muli %cpu, %sz : i64
    %b = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p = layout.addr %b, @rcu_qs::@count : !llvm.ptr
    return %p : !llvm.ptr
  }

  // @rcu_qs record of `cpu`.
  func.func private @qs_rec(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @qs : !llvm.ptr
    %sz = layout.size @rcu_qs
    %o = arith.muli %cpu, %sz : i64
    %b = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %b : !llvm.ptr
  }

  func.func private @dyntick_bump() {
    %c1 = arith.constant 1 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %r = func.call @qs_rec(%cpu) : (i64) -> !llvm.ptr
    %p = layout.addr %r, @rcu_qs::@dyntick : !llvm.ptr
    %o = llvm.atomicrmw add %p, %c1 seq_cst : !llvm.ptr, i64
    return
  }

  // Idle loop, interrupts disabled: about to halt / halted no more.
  func.func @rcu_idle_enter() {
    func.call @dyntick_bump() : () -> ()
    return
  }
  func.func @rcu_idle_exit() {
    func.call @dyntick_bump() : () -> ()
    return
  }

  // Interrupt entry: leaves an EQS (true) if the CPU was halted in one.
  func.func @rcu_irq_enter() -> i1 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %r = func.call @qs_rec(%cpu) : (i64) -> !llvm.ptr
    %d = layout.load %r, @rcu_qs::@dyntick atomic monotonic : !llvm.ptr -> i64
    %o = arith.andi %d, %c1 : i64
    %eqs = arith.cmpi ne, %o, %c0 : i64
    scf.if %eqs {
      func.call @dyntick_bump() : () -> ()
    }
    return %eqs : i1
  }
  func.func @rcu_irq_exit(%eqs: i1) {
    scf.if %eqs {
      func.call @dyntick_bump() : () -> ()
    }
    return
  }

  func.func @rcu_read_lock() {
    llvm.call @preempt_disable() : () -> ()
    return
  }

  func.func @rcu_read_unlock() {
    llvm.call @preempt_enable() : () -> ()
    return
  }

  func.func @rcu_quiescent(%cpu: i64) {
    %p = func.call @qs_slot(%cpu) : (i64) -> !llvm.ptr
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %p, %c1 release : !llvm.ptr, i64
    return
  }

  // Waits for a full grace period.  Must be called from a task.
  func.func @synchronize_rcu() {
    %me = llvm.call @cpu_id() : () -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kick = arith.constant 1000000 : i64
    %ncpu = layout.constant @MAX_CPUS
    %cnt = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
    %dyn = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
    llvm.fence seq_cst
    scf.for %i = %c0 to %n step %c1 : i64 {
      %r = func.call @qs_rec(%i) : (i64) -> !llvm.ptr
      %v = layout.load %r, @rcu_qs::@count atomic acquire : !llvm.ptr -> i64
      %d = layout.load %r, @rcu_qs::@dyntick atomic seq_cst : !llvm.ptr -> i64
      %vp = llvm.getelementptr %cnt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %vp : i64, !llvm.ptr
      %dp = llvm.getelementptr %dyn[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %dp : i64, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %self = arith.cmpi eq, %i, %me : i64
      %vp = llvm.getelementptr %cnt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %vp : !llvm.ptr -> i64
      %dp = llvm.getelementptr %dyn[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ds = llvm.load %dp : !llvm.ptr -> i64
      %odd = arith.andi %ds, %c1 : i64
      %ineqs = arith.cmpi ne, %odd, %c0 : i64
      %skip = arith.ori %self, %ineqs : i1
      scf.if %skip {
      } else {
        %r = func.call @qs_rec(%i) : (i64) -> !llvm.ptr
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %st0 = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
        %false = arith.constant false
        %end:2 = scf.while (%last = %t0, %told = %false) : (i64, i1) -> (i64, i1) {
          %v = layout.load %r, @rcu_qs::@count atomic acquire : !llvm.ptr -> i64
          %d = layout.load %r, @rcu_qs::@dyntick atomic seq_cst : !llvm.ptr -> i64
          %samec = arith.cmpi eq, %v, %s : i64
          %samed = arith.cmpi eq, %d, %ds : i64
          %same = arith.andi %samec, %samed : i1
          scf.condition(%same) %last, %told : i64, i1
        } do {
        ^bb0(%l: i64, %tl: i1):
          %now = llvm.call @monotonic_ns() : () -> i64
          %age = arith.subi %now, %l : i64
          %due = arith.cmpi sge, %age, %kick : i64
          scf.if %due {
            llvm.call @sched_kick(%i) : (i64) -> ()
          }
          %l1 = arith.select %due, %now, %l : i64
          %held = arith.subi %now, %t0 : i64
          %lim = layout.constant @RCU_STALL_NS
          %long0 = arith.cmpi sge, %held, %lim : i64
          %true = arith.constant true
          %fresh = arith.xori %tl, %true : i1
          %ask = arith.andi %long0, %fresh : i1
          // Time the host did not run that CPU's vCPU is no stall of it:
          // its steal since the wait began comes off (KVM steal time).
          %tell = scf.if %ask -> (i1) {
            %st1 = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
            %known = arith.cmpi sge, %st0, %c0 : i64
            %dst = arith.subi %st1, %st0 : i64
            %dpos = arith.maxsi %dst, %c0 : i64
            %steal = arith.select %known, %dpos, %c0 : i64
            %ran = arith.subi %held, %steal : i64
            %long = arith.cmpi sge, %ran, %lim : i64
            scf.yield %long : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.if %tell {
            func.call @stall_report(%i, %held, %st0) : (i64, i64, i64) -> ()
          }
          %tl1 = arith.ori %tl, %tell : i1
          llvm.call @sched_yield() : () -> ()
          scf.yield %l1, %tl1 : i64, i1
        }
      }
    }
    return
  }

  // The stall report of `cpu` (header), held `held` ns; st0 its steal
  // time when the wait began.
  func.func private @stall_report(%cpu: i64, %held: i64, %st0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 1000000 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st1 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %known = arith.cmpi sge, %st0, %c0 : i64
    %dst = arith.subi %st1, %st0 : i64
    %dms = arith.divui %dst, %ms : i64
    %steal = arith.select %known, %dms, %neg : i64
    %pcp = work.percpu_ref_of %cpu, @percpu::@preempt_count
    %pc = llvm.load %pcp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %fl = native.irq_save
    %rq = llvm.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
    %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
    %idle = layout.load %rq, @rq::@idle : !llvm.ptr -> !llvm.ptr
    %isidle = llvm.icmp "eq" %cur, %idle : !llvm.ptr
    %none = llvm.icmp "eq" %cur, %z : !llvm.ptr
    %nofn = arith.ori %isidle, %none : i1
    %fn = scf.if %nofn -> (i64) {
      scf.yield %c0 : i64
    } else {
      %f = layout.load %cur, @task::@fn : !llvm.ptr -> !llvm.ptr
      %fi = llvm.ptrtoint %f : !llvm.ptr to i64
      scf.yield %fi : i64
    }
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sym = llvm.call @ksym_lookup(%fn, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %nosym = llvm.icmp "eq" %sym, %z : !llvm.ptr
    %mi = llvm.mlir.addressof @m_stall_idle : !llvm.ptr
    %mu = llvm.mlir.addressof @m_stall_unknown : !llvm.ptr
    %anon = arith.select %isidle, %mi, %mu : !llvm.ptr
    %name = arith.select %nosym, %anon, %sym : !llvm.ptr
    %m0 = llvm.mlir.addressof @m_stall : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%cpu) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_stall_ms : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    %hms = arith.divui %held, %ms : i64
    llvm.call @putu64(%hms) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_stall_steal : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    scf.if %known {
      llvm.call @putu64(%steal) : (i64) -> ()
    } else {
      %minus = llvm.mlir.addressof @m_stall_unknown : !llvm.ptr
      llvm.call @puts(%minus) : (!llvm.ptr) -> ()
    }
    %m3 = llvm.mlir.addressof @m_stall_pc : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pc) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_stall_task : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %m5 = llvm.mlir.addressof @m_stall_nl : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    return
  }

  // Runs fn(arg) after a grace period.  Callback node: @rcu_cb, pushed on
  // this CPU's list.  Without memory for the node a caller that may block
  // waits the grace period itself; one that may not is out of options.
  func.func @call_rcu(%fn: !llvm.ptr, %arg: !llvm.ptr) {
    %nsz = layout.size @rcu_cb
    %node = llvm.call @alloc(%nsz) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %node, %z : !llvm.ptr
    scf.if %oom {
      %can = llvm.call @sched_may_block() : () -> i1
      scf.if %can {
        func.call @synchronize_rcu() : () -> ()
        llvm.call %fn(%arg) : !llvm.ptr, (!llvm.ptr) -> ()
      } else {
        %m = llvm.mlir.addressof @msg_oom : !llvm.ptr
        %c0p = arith.constant 0 : i64
        llvm.call @r0_panic(%m, %c0p) : (!llvm.ptr, i64) -> ()
      }
    } else {
      layout.store %fn, %node, @rcu_cb::@fn : !llvm.ptr, !llvm.ptr
      layout.store %arg, %node, @rcu_cb::@arg : !llvm.ptr, !llvm.ptr
      %fl = native.irq_save
      %cpu = llvm.call @cpu_id() : () -> i64
      %r = func.call @qs_rec(%cpu) : (i64) -> !llvm.ptr
      %hp = layout.addr %r, @rcu_qs::@cbs : !llvm.ptr
      %true = arith.constant true
      %h0 = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %last = scf.while (%h = %h0) : (!llvm.ptr) -> !llvm.ptr {
        layout.store %h, %node, @rcu_cb::@next : !llvm.ptr, !llvm.ptr
        %pair = llvm.cmpxchg %hp, %h, %node release monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %cur = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
        %again = arith.xori %ok, %true : i1
        scf.condition(%again) %cur : !llvm.ptr
      } do {
      ^bb0(%seen: !llvm.ptr):
        scf.yield %seen : !llvm.ptr
      }
      // The CPU's task needs a wake-up only for the first callback of an
      // empty list (later ones find it awake or with a batch pending).
      %z0 = llvm.mlir.zero : !llvm.ptr
      %first = llvm.icmp "eq" %last, %z0 : !llvm.ptr
      scf.if %first {
        %qs = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
        layout.store %qs, %r, @rcu_qs::@queued_steal atomic monotonic : i64, !llvm.ptr
        %qt = llvm.call @monotonic_ns() : () -> i64
        layout.store %qt, %r, @rcu_qs::@queued_at atomic monotonic : i64, !llvm.ptr
        %rc = func.call @cpu_rec(%cpu) : (i64) -> !llvm.ptr
        %w = layout.addr %rc, @rcu_cpu::@wake : !llvm.ptr
        %c0 = arith.constant 0 : i64
        work.wake %w, %c0
        // An idle sequencer watches no list: wake it (header).
        llvm.fence seq_cst
        %g = llvm.mlir.addressof @gp : !llvm.ptr
        %gi = layout.load %g, @rcu_gp::@idle atomic seq_cst : !llvm.ptr -> i64
        %gidle = arith.cmpi ne, %gi, %c0 : i64
        scf.if %gidle {
          %gw = layout.addr %g, @rcu_gp::@wake : !llvm.ptr
          work.wake %gw, %c0
        }
      }
      native.irq_restore %fl
    }
    return
  }

  // Every CPU's steal time when `cpu`'s pending batch was detached
  // (kvm_steal_snap: MAX_CPUS words per CPU).
  func.func private @cb_steal_of(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @cb_steal : !llvm.ptr
    %n = layout.constant @MAX_CPUS
    %o = arith.muli %cpu, %n : i64
    %b = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %b : !llvm.ptr
  }

  // @rcu_cpu record of `cpu`.
  func.func private @cpu_rec(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @cpus : !llvm.ptr
    %sz = layout.size @rcu_cpu
    %o = arith.muli %cpu, %sz : i64
    %b = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %b : !llvm.ptr
  }

  // The sequence number at which a grace period that starts after now has
  // ended (Linux rcu_seq_snap).
  func.func private @seq_snap() -> i64 {
    %c3 = arith.constant 3 : i64
    %m = arith.constant -2 : i64
    %g = llvm.mlir.addressof @gp : !llvm.ptr
    llvm.fence seq_cst
    %s = layout.load %g, @rcu_gp::@seq atomic seq_cst : !llvm.ptr -> i64
    %a = arith.addi %s, %c3 : i64
    %r = arith.andi %a, %m : i64
    return %r : i64
  }

  // Asks the sequencer for grace periods up to `snap`: an atomic maximum,
  // and a wake-up only when it rose.
  func.func private @gp_request(%snap: i64) {
    %g = llvm.mlir.addressof @gp : !llvm.ptr
    %rp = layout.addr %g, @rcu_gp::@req : !llvm.ptr
    %true = arith.constant true
    %r0 = llvm.load %rp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %raised = scf.while (%cur = %r0) : (i64) -> i1 {
      %below = arith.cmpi slt, %cur, %snap : i64
      %res:2 = scf.if %below -> (i1, i64) {
        %pair = llvm.cmpxchg %rp, %cur, %snap seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
        %seen = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %again = arith.xori %ok, %true : i1
        scf.yield %again, %seen : i1, i64
      } else {
        %f = arith.constant false
        scf.yield %f, %cur : i1, i64
      }
      // Loop while the CAS lost; the result is whether this call raised it.
      %done = arith.xori %res#0, %true : i1
      %won = arith.andi %below, %done : i1
      scf.condition(%res#0) %won : i1
    } do {
    ^bb0(%w: i1):
      %cur2 = llvm.load %rp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %cur2 : i64
    }
    scf.if %raised {
      %w = layout.addr %g, @rcu_gp::@wake : !llvm.ptr
      %c0 = arith.constant 0 : i64
      work.wake %w, %c0
    }
    return
  }

  // Runs and frees the callbacks of `list`.
  func.func private @invoke(%list: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %e = scf.while (%n = %list) : (!llvm.ptr) -> !llvm.ptr {
      %ni = llvm.ptrtoint %n : !llvm.ptr to i64
      %more = arith.cmpi ne, %ni, %c0 : i64
      scf.condition(%more) %n : !llvm.ptr
    } do {
    ^bb0(%n: !llvm.ptr):
      %fn = layout.load %n, @rcu_cb::@fn : !llvm.ptr -> !llvm.ptr
      %arg = layout.load %n, @rcu_cb::@arg : !llvm.ptr -> !llvm.ptr
      %next = layout.load %n, @rcu_cb::@next : !llvm.ptr -> !llvm.ptr
      llvm.call %fn(%arg) : !llvm.ptr, (!llvm.ptr) -> ()
      llvm.call @free(%n) : (!llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  // The callback task of the CPU whose index `arg` carries (pinned there).
  // Reset, check, wait: a wake-up after the checks leaves the object
  // signalled, so none is lost.
  func.func private @rcu_cpu_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cpu = llvm.ptrtoint %arg : !llvm.ptr to i64
    %rc = func.call @cpu_rec(%cpu) : (i64) -> !llvm.ptr
    %w = layout.addr %rc, @rcu_cpu::@wake : !llvm.ptr
    %q = func.call @qs_rec(%cpu) : (i64) -> !llvm.ptr
    %hp = layout.addr %q, @rcu_qs::@cbs : !llvm.ptr
    %g = llvm.mlir.addressof @gp : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %need = layout.load %rc, @rcu_cpu::@need atomic seq_cst : !llvm.ptr -> i64
      %seq = layout.load %g, @rcu_gp::@seq atomic seq_cst : !llvm.ptr -> i64
      %waiting = arith.cmpi ne, %need, %c0 : i64
      %reached = arith.cmpi sge, %seq, %need : i64
      %ripe = arith.andi %waiting, %reached : i1
      scf.if %ripe {
        %list = layout.load %rc, @rcu_cpu::@pending : !llvm.ptr -> !llvm.ptr
        layout.store %z, %rc, @rcu_cpu::@pending : !llvm.ptr, !llvm.ptr
        layout.store %c0, %rc, @rcu_cpu::@need atomic seq_cst : i64, !llvm.ptr
        func.call @invoke(%list) : (!llvm.ptr) -> ()
      }
      %need2 = layout.load %rc, @rcu_cpu::@need atomic seq_cst : !llvm.ptr -> i64
      %free = arith.cmpi eq, %need2, %c0 : i64
      scf.if %free {
        %l = llvm.atomicrmw xchg %hp, %z acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %some = llvm.icmp "ne" %l, %z : !llvm.ptr
        scf.if %some {
          layout.store %l, %rc, @rcu_cpu::@pending : !llvm.ptr, !llvm.ptr
          %snap0 = func.call @cb_steal_of(%cpu) : (i64) -> !llvm.ptr
          llvm.call @kvm_steal_snap(%snap0) : (!llvm.ptr) -> ()
          %since = llvm.call @monotonic_ns() : () -> i64
          layout.store %since, %rc, @rcu_cpu::@since : i64, !llvm.ptr
          %snap = func.call @seq_snap() : () -> i64
          layout.store %snap, %rc, @rcu_cpu::@need atomic seq_cst : i64, !llvm.ptr
          func.call @gp_request(%snap) : (i64) -> ()
        }
      }
      // A pending batch waits with the stall deadline (header), unless its
      // grace period already ended: the sequencer wakes the CPUs whose
      // @need it reads after storing @seq, and this task stored @need
      // before reading @seq (both sequentially consistent, a store->load
      // pair), so a grace period that ended before the sequencer could
      // see @need is seen here instead of waiting for a wake-up nobody
      // sends.
      %need3 = layout.load %rc, @rcu_cpu::@need atomic seq_cst : !llvm.ptr -> i64
      %seq3 = layout.load %g, @rcu_gp::@seq atomic seq_cst : !llvm.ptr -> i64
      %has3 = arith.cmpi ne, %need3, %c0 : i64
      %unripe = arith.cmpi slt, %seq3, %need3 : i64
      %pend = arith.andi %has3, %unripe : i1
      scf.if %pend {
        %now = llvm.call @monotonic_ns() : () -> i64
        %lim = layout.constant @RCU_STALL_NS
        %dl = arith.addi %now, %lim : i64
        %v, %late = work.await %w until %dl
        scf.if %late {
          // The batch's wait less the most steal time any CPU accrued
          // meanwhile (its grace period waits on every CPU).
          %sn = llvm.call @monotonic_ns() : () -> i64
          %si = layout.load %rc, @rcu_cpu::@since : !llvm.ptr -> i64
          %waited = arith.subi %sn, %si : i64
          %snap1 = func.call @cb_steal_of(%cpu) : (i64) -> !llvm.ptr
          %ran = llvm.call @kvm_unstolen_ns(%snap1, %waited) : (!llvm.ptr, i64) -> i64
          %long = arith.cmpi sge, %ran, %lim : i64
          scf.if %long {
            func.call @cb_stall_report(%cpu, %rc) : (i64, !llvm.ptr) -> ()
          }
        }
      } else {
        scf.if %has3 {
        } else {
          %r = work.wait %w
        }
      }
      %t = arith.constant true
      scf.condition(%t)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // The callback stall report of `cpu` (header), its batch still pending.
  func.func private @cb_stall_report(%cpu: i64, %rc: !llvm.ptr) {
    %ms = arith.constant 1000000 : i64
    %g = llvm.mlir.addressof @gp : !llvm.ptr
    %need = layout.load %rc, @rcu_cpu::@need atomic seq_cst : !llvm.ptr -> i64
    %since = layout.load %rc, @rcu_cpu::@since : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %age0 = arith.subi %now, %since : i64
    %age = arith.divui %age0, %ms : i64
    %seq = layout.load %g, @rcu_gp::@seq atomic seq_cst : !llvm.ptr -> i64
    %req = layout.load %g, @rcu_gp::@req atomic seq_cst : !llvm.ptr -> i64
    %t = layout.load %g, @rcu_gp::@task : !llvm.ptr -> !llvm.ptr
    %st = layout.load %t, @task::@state atomic monotonic : !llvm.ptr -> i64
    %tc = layout.load %t, @task::@cpu atomic monotonic : !llvm.ptr -> i64
    %m0 = llvm.mlir.addressof @m_cbs : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%cpu) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_cbs_wait : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%age) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_cbs_for : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%need) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_cbs_seq : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%seq) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_cbs_req : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%req) : (i64) -> ()
    %m5 = llvm.mlir.addressof @m_cbs_state : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    llvm.call @putu64(%st) : (i64) -> ()
    %m6 = llvm.mlir.addressof @m_cbs_on : !llvm.ptr
    llvm.call @puts(%m6) : (!llvm.ptr) -> ()
    llvm.call @putu64(%tc) : (i64) -> ()
    %m7 = llvm.mlir.addressof @m_stall_nl : !llvm.ptr
    llvm.call @puts(%m7) : (!llvm.ptr) -> ()
    return
  }

  // The grace-period sequencer: runs grace periods while a request is
  // ahead of the counter (rcu_seq_start / rcu_seq_end around
  // synchronize_rcu), then wakes every CPU task whose batch is complete.
  func.func private @rcu_gp_task(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @gp : !llvm.ptr
    %w = layout.addr %g, @rcu_gp::@wake : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      scf.while : () -> () {
        %req = layout.load %g, @rcu_gp::@req atomic seq_cst : !llvm.ptr -> i64
        %seq = layout.load %g, @rcu_gp::@seq atomic seq_cst : !llvm.ptr -> i64
        %ahead = arith.cmpi sgt, %req, %seq : i64
        scf.condition(%ahead)
      } do {
        %s0 = layout.load %g, @rcu_gp::@seq atomic seq_cst : !llvm.ptr -> i64
        %s1 = arith.addi %s0, %c1 : i64
        layout.store %s1, %g, @rcu_gp::@seq atomic seq_cst : i64, !llvm.ptr
        func.call @synchronize_rcu() : () -> ()
        %s2 = arith.addi %s1, %c1 : i64
        layout.store %s2, %g, @rcu_gp::@seq atomic seq_cst : i64, !llvm.ptr
        %n = llvm.load %cg : !llvm.ptr -> i64
        scf.for %i = %c0 to %n step %c1 : i64 {
          %rc = func.call @cpu_rec(%i) : (i64) -> !llvm.ptr
          %need = layout.load %rc, @rcu_cpu::@need atomic seq_cst : !llvm.ptr -> i64
          %waiting = arith.cmpi ne, %need, %c0 : i64
          %done = arith.cmpi sle, %need, %s2 : i64
          %wake = arith.andi %waiting, %done : i1
          scf.if %wake {
            %cw = layout.addr %rc, @rcu_cpu::@wake : !llvm.ptr
            work.wake %cw, %c0
          }
        }
        scf.yield
      }
      // Watch the lists while any is pending, else wait idle (header).
      %busy = func.call @any_pending() : () -> i1
      scf.if %busy {
        %now = llvm.call @monotonic_ns() : () -> i64
        %lim = layout.constant @RCU_STALL_NS
        %dl = arith.addi %now, %lim : i64
        %v, %late = work.await %w until %dl
        scf.if %late {
          func.call @unclaimed_report() : () -> ()
        }
      } else {
        %one = arith.constant 1 : i64
        layout.store %one, %g, @rcu_gp::@idle atomic seq_cst : i64, !llvm.ptr
        llvm.fence seq_cst
        %again = func.call @any_pending() : () -> i1
        scf.if %again {
        } else {
          %r = work.wait %w
        }
        layout.store %c0, %g, @rcu_gp::@idle atomic seq_cst : i64, !llvm.ptr
      }
      %t = arith.constant true
      scf.condition(%t)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // Some CPU has callbacks on its list or a batch awaiting its grace period.
  func.func private @any_pending() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %any = scf.for %i = %c0 to %n step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %q = func.call @qs_rec(%i) : (i64) -> !llvm.ptr
      %h = layout.load %q, @rcu_qs::@cbs atomic seq_cst : !llvm.ptr -> !llvm.ptr
      %rc = func.call @cpu_rec(%i) : (i64) -> !llvm.ptr
      %need = layout.load %rc, @rcu_cpu::@need atomic seq_cst : !llvm.ptr -> i64
      %hl = llvm.icmp "ne" %h, %z : !llvm.ptr
      %nb = arith.cmpi ne, %need, %c0 : i64
      %p = arith.ori %hl, %nb : i1
      %a1 = arith.ori %a, %p : i1
      scf.yield %a1 : i1
    }
    return %any : i1
  }

  // Reports every CPU whose list its callback task has left unclaimed for
  // RCU_STALL_NS (header).
  func.func private @unclaimed_report() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 1000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lim = layout.constant @RCU_STALL_NS
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = func.call @qs_rec(%i) : (i64) -> !llvm.ptr
      %h = layout.load %q, @rcu_qs::@cbs atomic seq_cst : !llvm.ptr -> !llvm.ptr
      %qa = layout.load %q, @rcu_qs::@queued_at atomic monotonic : !llvm.ptr -> i64
      %age0 = arith.subi %now, %qa : i64
      %has = llvm.icmp "ne" %h, %z : !llvm.ptr
      %old0 = arith.cmpi sge, %age0, %lim : i64
      %ask = arith.andi %has, %old0 : i1
      // Less the steal time of the CPU whose task should claim the list.
      %tell = scf.if %ask -> (i1) {
        %qs0 = layout.load %q, @rcu_qs::@queued_steal atomic monotonic : !llvm.ptr -> i64
        %qs1 = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
        %k0 = arith.cmpi sge, %qs0, %c0 : i64
        %k1 = arith.cmpi sge, %qs1, %c0 : i64
        %known = arith.andi %k0, %k1 : i1
        %dq = arith.subi %qs1, %qs0 : i64
        %dqp = arith.maxsi %dq, %c0 : i64
        %stl = arith.select %known, %dqp, %c0 : i64
        %ran = arith.subi %age0, %stl : i64
        %old = arith.cmpi sge, %ran, %lim : i64
        scf.yield %old : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %tell {
        %rc = func.call @cpu_rec(%i) : (i64) -> !llvm.ptr
        %t = layout.load %rc, @rcu_cpu::@task : !llvm.ptr -> !llvm.ptr
        %st = layout.load %t, @task::@state atomic monotonic : !llvm.ptr -> i64
        %tc = layout.load %t, @task::@cpu atomic monotonic : !llvm.ptr -> i64
        %w = layout.addr %rc, @rcu_cpu::@wake : !llvm.ptr
        %sig = llvm.call @wait_signalled(%w) : (!llvm.ptr) -> i1
        %sig64 = arith.extui %sig : i1 to i64
        %fl = native.irq_save
        %rq = llvm.call @sched_rq(%i) : (i64) -> !llvm.ptr
        llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
        %cnt = layout.load %rq, @rq::@count : !llvm.ptr -> i64
        %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
        %idl = layout.load %rq, @rq::@idle : !llvm.ptr -> !llvm.ptr
        %isidle = llvm.icmp "eq" %cur, %idl : !llvm.ptr
        %none = llvm.icmp "eq" %cur, %z : !llvm.ptr
        %nofn = arith.ori %isidle, %none : i1
        %fn = scf.if %nofn -> (i64) {
          scf.yield %c0 : i64
        } else {
          %f = layout.load %cur, @task::@fn : !llvm.ptr -> !llvm.ptr
          %fi = llvm.ptrtoint %f : !llvm.ptr to i64
          scf.yield %fi : i64
        }
        llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
        native.irq_restore %fl
        %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %sym = llvm.call @ksym_lookup(%fn, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
        %nosym = llvm.icmp "eq" %sym, %z : !llvm.ptr
        %mi = llvm.mlir.addressof @m_stall_idle : !llvm.ptr
        %mu = llvm.mlir.addressof @m_stall_unknown : !llvm.ptr
        %anon = arith.select %isidle, %mi, %mu : !llvm.ptr
        %name = arith.select %nosym, %anon, %sym : !llvm.ptr
        %age = arith.divui %age0, %ms : i64
        %m0 = llvm.mlir.addressof @m_cbs : !llvm.ptr
        llvm.call @puts(%m0) : (!llvm.ptr) -> ()
        llvm.call @putu64(%i) : (i64) -> ()
        %m1 = llvm.mlir.addressof @m_unc : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        llvm.call @putu64(%age) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_unc_st : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        llvm.call @putu64(%st) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_cbs_on : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        llvm.call @putu64(%tc) : (i64) -> ()
        %m4 = llvm.mlir.addressof @m_unc_wake : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        llvm.call @putu64(%sig64) : (i64) -> ()
        %m5 = llvm.mlir.addressof @m_unc_rq : !llvm.ptr
        llvm.call @puts(%m5) : (!llvm.ptr) -> ()
        llvm.call @putu64(%cnt) : (i64) -> ()
        %m6 = llvm.mlir.addressof @m_unc_run : !llvm.ptr
        llvm.call @puts(%m6) : (!llvm.ptr) -> ()
        llvm.call @puts(%name) : (!llvm.ptr) -> ()
        %m7 = llvm.mlir.addressof @m_stall_nl : !llvm.ptr
        llvm.call @puts(%m7) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Starts the sequencer and one callback task pinned to each CPU
  // (permanent batch tasks; never joined).
  func.func @rcu_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @gp : !llvm.ptr
    %w = layout.addr %g, @rcu_gp::@wake : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %rc = func.call @cpu_rec(%i) : (i64) -> !llvm.ptr
      %cw = layout.addr %rc, @rcu_cpu::@wake : !llvm.ptr
      llvm.call @wait_init(%cw) : (!llvm.ptr) -> ()
    }
    // cpu_init has started every AP, but an AP marks itself online only
    // once it enters its idle loop, and sched_spawn_on returns null for a
    // CPU not yet online: wait for each (at most RCU_STALL_NS in all), or
    // a CPU whose callback task was never created would hold its
    // callbacks forever.
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %lim = layout.constant @RCU_STALL_NS
    %dl = arith.addi %t0, %lim : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      scf.while : () -> () {
        %on = llvm.call @sched_cpu_online(%i) : (i64) -> i1
        %now = llvm.call @monotonic_ns() : () -> i64
        %early = arith.cmpi slt, %now, %dl : i64
        %t = arith.constant true
        %off = arith.xori %on, %t : i1
        %go = arith.andi %off, %early : i1
        scf.condition(%go)
      } do {
        native.pause
        scf.yield
      }
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = work.spawn @rcu_cpu_task(%a) batch on %i
      %z0 = llvm.mlir.zero : !llvm.ptr
      %lost = llvm.icmp "eq" %t, %z0 : !llvm.ptr
      scf.if %lost {
        %m = llvm.mlir.addressof @msg_notask : !llvm.ptr
        llvm.call @r0_panic(%m, %i) : (!llvm.ptr, i64) -> ()
      }
      %rc2 = func.call @cpu_rec(%i) : (i64) -> !llvm.ptr
      layout.store %t, %rc2, @rcu_cpu::@task : !llvm.ptr, !llvm.ptr
    }
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @rcu_gp_task(%z) batch
    layout.store %t, %g, @rcu_gp::@task : !llvm.ptr, !llvm.ptr
    return
  }
}
