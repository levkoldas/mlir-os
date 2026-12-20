// Scheduler, tasks and context switching (sched/task.mlir): schedule(),
// wake-up, spawn, join/detach, exit, stacks and the per-task scratch arena.
// The run-queue policy is sched/eevdf.mlir, the cross-CPU layer
// sched/distribute.mlir, the task registry sched/registry.mlir and the idle
// loop and tick sched/idle.mlir.
//
// Scheduler (spec 4, 5): stackful tasks on per-CPU run queues, with
// per-CPU work-stealing deques distributing new and woken work.
//
// Fork/join.  Spawning is help-first (Guo, Barik, Raman & Sarkar, IPDPS
// 2009): a stackful task cannot hand its continuation to a thief, so the
// child is published and the parent continues.  The join applies Cilk-5's
// work-first principle (Frigo, Leiserson & Randall, PLDI 1998: move
// overhead off the work path onto the steal path) from the other side:
// when the child is still the newest item of the joiner's deque (not
// stolen), sched_join takes it back and switches to it directly (handoff)
// - no run-queue insertion, wait-object registration, wake-up or IPI - and
// the child's exit puts the joiner back on that CPU's queue.  The child
// keeps its own 64 KiB stack: running it on the joiner's stack would add
// the child's depth to the joiner's.  A stolen child makes the joiner
// block; its CPU then helps by stealing (leapfrog first).  Only the joined
// child is run, never other deque items: a task may block on work its
// parent does after the join, so helping with arbitrary items could
// deadlock.  Costs: spawn O(1) amortized, unstolen join O(1) plus two
// register-only context switches, a steal O(1) per victim probed (a lost
// CAS is retried up to 16 times) and a search probes each other CPU at
// most once, admission O(log n) per item.
//
// Preemption.  A 1 ms tick per CPU charges the running task and requests a
// reschedule when its slice is spent; it runs only while the CPU has
// something to preempt for (sched/idle.mlir Tickless).  The interrupt path
// switches tasks on return when the interrupted code had interrupts
// enabled and holds no spinlock (per-CPU @percpu::@preempt_count).
// Wake-ups of tasks on an idle or tick-stopped CPU send the reschedule
// IPI, and so does a wake-up or placement on a busy CPU when the task
// should preempt the one running there (wake-up preemption,
// sched/eevdf.mlir sched_wake_preempts); otherwise a busy CPU sees the
// request at its next tick.
//
// Every task has a 64 KiB stack in the kernel-stack region (mm/paging.mlir
// kstack_alloc: an unmapped guard page below it turns an overflow into a
// "stack overflow" panic), allocated at spawn so that running out of
// memory fails the spawn.  Free stacks sit in a per-CPU magazine of
// STACK_CACHE (16) and a still-mapped pool of 64 per NUMA node behind it
// (stacks pooled by the node of their memory, refills from the CPU's own
// node); misses refill and overflows spill STACK_BATCH (8) at a time
// (stack_get), and a cache or a pool unused for a tick goes back through
// kstack_free.
//
// Affinity.  sched_spawn_on(fn, arg, class, cpu) pins a task to one CPU
// (@task::@pin = cpu + 1): it is queued on that CPU's run queue at spawn
// and at every wake-up, whatever its class, and never enters a deque, so no
// thief can take it; the run-queue steal and the tick's balance pull skip a
// pinned treap root, and a pinned joiner never joins by handoff (the
// handoff child's exit would requeue it on the child's CPU).  A pinned
// task thus costs exactly what an interactive one does: O(log n) placement
// on the target queue plus a reschedule IPI when that CPU is idle.
// sched_spawn_near(fn, arg, class, cpu) only prefers the CPU (@task::@pin =
// -(cpu + 1)), the soft affinity of high-rate queue owners (spec 5.4): the
// task is placed on that CPU's run queue at spawn and at every wake-up
// (never on a waker's deque, whatever its class) exactly like a pinned
// one, but the run-queue steal and the balance pull may take it while it
// waits there, so a busy preferred CPU lends the work to idle capacity,
// and its next wake-up brings it home.  An offline preferred CPU sends it
// to the fallback CPU (sched_place) and keeps the preference.
//
// Task: @task (guest/layout/task.mlir, 832 B).
// Every spawned task is released exactly once: by sched_join, or, after
// sched_detach, when it exits.  Detach state: 0 joinable, 1 detached,
// 2 exited.  The exit path swaps in 2 before it touches the join object:
// a task already detached is freed there and then; otherwise the exit
// signals the join object as its last access, and a later sched_detach
// (seeing 2) spins on the join object's lock until that signal is set
// before it frees the task (it never blocks: detach runs in interrupt
// handlers too).
//
// on_cpu stays set from a task's switch-out until the next task on that
// CPU has saved its registers, so no other CPU switches to it early; a
// woken task is published only once it is clear.
// States: 0 runnable, 1 running, 2 blocked, 3 dead, 4 joining by handoff
// (its CPU runs the joined child; only the child's exit resumes it).
// A wake-up that finish_switch performs (a joiner woken by its child's
// exit) is honoured before the next task runs on: schedule() repeats while
// need_resched is set.
//
// Scratch arena.  sched_scratch() -> arena | null (no memory) is the
// calling task's region arena (mm/arena.mlir), created on first use with
// 16 KiB chunks and destroyed when the task's function returns.  Callers
// in task context take an arena_mark, allocate, and arena_release before
// they return (TLS handshake flights, HTTP/3 request headers), so the
// arena never holds more than the deepest live scope.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @kstack_alloc_batch(i64, !llvm.ptr, i64) -> i64
  llvm.func @trace_switch(!llvm.ptr, !llvm.ptr)
  llvm.func @trace_wake(!llvm.ptr, i1)
  llvm.func @kstack_free(!llvm.ptr)
  llvm.func @kstack_node(!llvm.ptr) -> i64
  llvm.func @slab_zalloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_urgency(!llvm.ptr) -> i64
  llvm.func @sched_donate(!llvm.ptr, i64)
  llvm.func @il_init(!llvm.ptr)
  llvm.func @sched_job_get(!llvm.ptr)
  llvm.func @work_group_done(!llvm.ptr)
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @clock_coarse_ns() -> i64
  llvm.func @sched_task_clock() -> i64
  llvm.func @lapic_ipi(i32, i32)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @wait_signalled(!llvm.ptr) -> i1
  llvm.func @arena_new(i64) -> !llvm.ptr
  llvm.func @arena_destroy(!llvm.ptr)
  llvm.func @deque_take_if(!llvm.ptr, i64) -> i1
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @rcu_quiescent(i64)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @serial_task_done()
  func.func private @sched_lag_in(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @sched_lag_out(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @sched_place_v(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @sched_wake_preempts(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @sched_set_deadline(!llvm.ptr)
  func.func private @sched_enqueue(!llvm.ptr, !llvm.ptr)
  func.func private @sched_own(!llvm.ptr, !llvm.ptr)
  func.func private @sched_pick_next(!llvm.ptr) -> !llvm.ptr
  func.func private @sched_charge(!llvm.ptr, i64)
  func.func private @sched_acct_idle(!llvm.ptr, i64, i1)
  func.func private @sched_admit_local(i64, !llvm.ptr)
  func.func private @sched_admit_all_local(i64)
  func.func private @sched_yield_deadline(!llvm.ptr)
  func.func private @sched_dq(i64) -> !llvm.ptr
  func.func private @sched_publish(i64, i1, i1)
  func.func private @sched_stop_search(!llvm.ptr) -> i1
  func.func private @sched_kick_idle()
  func.func private @sched_out_of_budget(!llvm.ptr) -> i1
  func.func private @sched_throttle(!llvm.ptr, !llvm.ptr)
  func.func private @sched_replenish_fire(!llvm.ptr)
  func.func private @sched_set_deadline_if_spent(!llvm.ptr)
  func.func private @sched_dl_wake_rule(!llvm.ptr)
  func.func private @sched_reg_add(!llvm.ptr)
  func.func private @sched_reg_remove(!llvm.ptr)
  func.func private @sched_tick_restart(i64)
  func.func private @sched_note_delay(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @sched_fallback_cpu(i64) -> i64
  func.func private @sched_select_cpu(i64) -> i64
  func.func private @sched_claim_idle(i64) -> i64
  llvm.func @sched_membw_switch(!llvm.ptr, i1)

  llvm.mlir.global internal @rqs(dense<0> : tensor<2560xi64>) {alignment = 64 : i64} : !llvm.array<2560 x i64>
  // Free stacks per CPU (@stack_cache).
  llvm.mlir.global internal @stacks(dense<0> : tensor<1152xi64>) {alignment = 64 : i64} : !llvm.array<1152 x i64>
  // @stack_pool per NUMA node (MAX_NODES x 536 bytes).
  llvm.mlir.global internal @spool(dense<0> : tensor<536xi64>) {alignment = 64 : i64} : !llvm.array<536 x i64>
  llvm.mlir.global internal constant @msg_irqsched("schedule() in interrupt context, depth")
  llvm.mlir.global internal constant @msg_badcpu("sched_spawn_on: no such cpu\00")
  llvm.mlir.global internal constant @msg_badhome("sched_spawn_near: no such cpu\00")
  llvm.mlir.global internal constant @msg_unpin("hotplug: unpinned task \00")

  //===-- field access ------------------------------------------------------===//

  func.func @sched_rq(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @rqs : !llvm.ptr
    %sz = layout.size @rq
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @sched_need_resched_ptr() -> !llvm.ptr {
    %p = work.percpu_ref @percpu::@need_resched
    return %p : !llvm.ptr
  }

  // Completes a switch on this CPU: the task switched away from has its
  // registers saved now, so it may run elsewhere; a dead one releases its
  // stack and wakes its joiner (who frees the task).
  func.func private @finish_switch(%rq: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %pp = layout.addr %rq, @rq::@prev : !llvm.ptr
    %prev = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %pn.z = llvm.mlir.zero : !llvm.ptr
    %pn = llvm.icmp "eq" %prev, %pn.z : !llvm.ptr
    scf.if %pn {
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      llvm.store %z, %pp : !llvm.ptr, !llvm.ptr
      %st = layout.load %prev, @task::@state : !llvm.ptr -> i64
      %oc = layout.addr %prev, @task::@on_cpu : !llvm.ptr
      llvm.store %c0, %oc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // A bandwidth push (schedule_from): its registers are saved now.
      %mt = layout.load %prev, @task::@mig_to : !llvm.ptr -> i64
      %marked = arith.cmpi ne, %mt, %c0 : i64
      %runnable = arith.cmpi eq, %st, %c0 : i64
      %push = arith.andi %marked, %runnable : i1
      scf.if %push {
        %c1p = arith.constant 1 : i64
        %dst = arith.subi %mt, %c1p : i64
        layout.store %c0, %prev, @task::@mig_to : i64, !llvm.ptr
        %tk = arith.constant true
        func.call @sched_place(%prev, %dst, %tk) : (!llvm.ptr, i64, i1) -> ()
      }
      %dead = arith.cmpi eq, %st, %c3 : i64
      scf.if %dead {
        %stack = layout.load %prev, @task::@stack : !llvm.ptr -> !llvm.ptr
        func.call @stack_put(%stack) : (!llvm.ptr) -> ()
        %c1 = arith.constant 1 : i64
        %c2 = arith.constant 2 : i64
        %jsp = layout.addr %prev, @task::@detach : !llvm.ptr
        %js = llvm.atomicrmw xchg %jsp, %c2 acq_rel : !llvm.ptr, i64
        %detached = arith.cmpi eq, %js, %c1 : i64
        scf.if %detached {
          func.call @release(%prev) : (!llvm.ptr) -> ()
        } else {
          // Last access: the joiner (or a later detach) frees the task
          // once it sees the signal.
          %r = layout.load %prev, @task::@result : !llvm.ptr -> i64
          %jw = layout.addr %prev, @task::@join : !llvm.ptr
          llvm.call @wait_wake(%jw, %r) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  // Switches to the next runnable task.  Interrupts must be disabled; they
  // are still disabled when the caller resumes.  `prev` keeps its state:
  // running (requeued), blocked (sleeps) or dead (reaped later).
  func.func @schedule() {
    // A task switch from inside an interrupt handler (e.g. a timer callback
    // that blocks) would leave the handler half-run on this CPU.
    %dp = work.percpu_ref @percpu::@irq_depth
    %depth = llvm.load %dp : !llvm.ptr -> i64
    %z0 = arith.constant 0 : i64
    %inirq = arith.cmpi ne, %depth, %z0 : i64
    scf.if %inirq {
      %m = llvm.mlir.addressof @msg_irqsched : !llvm.ptr
      llvm.call @r0_panic(%m, %depth) : (!llvm.ptr, i64) -> ()
    }
    // Before this CPU enters sched_idle there is no current task: the boot
    // context keeps running until it becomes the idle task.
    %cur = func.call @sched_current() : () -> !llvm.ptr
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %cur, %none.z : !llvm.ptr
    scf.if %none {
    } else {
      // Again while finishing the switch asked for one: the previous task's
      // exit may have woken its joiner onto this CPU's deque.
      %c0 = arith.constant 0 : i64
      scf.while : () -> () {
        func.call @schedule_from() : () -> ()
        %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
        %nr = llvm.load %nrp : !llvm.ptr -> i64
        %again = arith.cmpi ne, %nr, %c0 : i64
        scf.condition(%again)
      } do {
        scf.yield
      }
    }
    return
  }

  // finish_switch from a path that resumes outside schedule(): honour a
  // reschedule it requested before running on.
  func.func private @resched_pending() {
    %c0 = arith.constant 0 : i64
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    %nr = llvm.load %nrp : !llvm.ptr -> i64
    %want = arith.cmpi ne, %nr, %c0 : i64
    scf.if %want {
      func.call @schedule() : () -> ()
    }
    return
  }

  func.func private @schedule_from() {
    %true = arith.constant true
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    func.call @sched_admit_local(%cpu, %rq) : (i64, !llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
    %nr = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    llvm.store %c0, %nr : i64, !llvm.ptr
    llvm.call @rcu_quiescent(%cpu) : (i64) -> ()
    %prevp = layout.addr %rq, @rq::@current : !llvm.ptr
    %prev = llvm.load %prevp : !llvm.ptr -> !llvm.ptr
    %idlep = layout.addr %rq, @rq::@idle : !llvm.ptr
    %idle = llvm.load %idlep : !llvm.ptr -> !llvm.ptr
    %now = llvm.call @sched_task_clock() : () -> i64
    %isidle = llvm.icmp "eq" %prev, %idle : !llvm.ptr
    %st = layout.load %prev, @task::@state : !llvm.ptr -> i64
    scf.if %isidle {
    } else {
      func.call @sched_charge(%prev, %now) : (!llvm.ptr, i64) -> ()
      // prev leaves this CPU: a requeue below makes rq its owner again.
      %noown = llvm.mlir.zero : !llvm.ptr
      layout.store %noown, %prev, @task::@owner atomic release : !llvm.ptr, !llvm.ptr
      %running = arith.cmpi eq, %st, %c1 : i64
      %throttle = func.call @sched_out_of_budget(%prev) : (!llvm.ptr) -> i1
      %notthrottled = arith.xori %throttle, %true : i1
      %requeue = arith.andi %running, %notthrottled : i1
      %park = arith.andi %running, %throttle : i1
      // A bandwidth push (sched/membw.mlir) leaves it on no queue with its
      // lag; finish_switch places it on the claimed CPU.  Leaving any other
      // way drops the mark.
      %mt = layout.load %prev, @task::@mig_to : !llvm.ptr -> i64
      %marked = arith.cmpi ne, %mt, %c0 : i64
      %push = arith.andi %requeue, %marked : i1
      %notpush = arith.xori %push, %true : i1
      %stay = arith.andi %requeue, %notpush : i1
      scf.if %stay {
        func.call @sched_set_deadline_if_spent(%prev) : (!llvm.ptr) -> ()
        func.call @sched_enqueue(%rq, %prev) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.if %push {
        %zq = llvm.mlir.zero : !llvm.ptr
        %lag = func.call @sched_lag_out(%rq, %zq, %prev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %debt = arith.maxsi %lag, %c0 : i64
        layout.store %debt, %prev, @task::@vruntime : i64, !llvm.ptr
        layout.store %c0, %prev, @task::@state : i64, !llvm.ptr
      } else {
        layout.store %c0, %prev, @task::@mig_to : i64, !llvm.ptr
      }
      scf.if %park {
        func.call @sched_throttle(%rq, %prev) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      // A child its joiner ran by handoff gives the joiner back its turn.
      %dead = arith.cmpi eq, %st, %c3 : i64
      scf.if %dead {
        %j = layout.load %prev, @task::@joiner : !llvm.ptr -> !llvm.ptr
        %nj.z = llvm.mlir.zero : !llvm.ptr
        %nj = llvm.icmp "eq" %j, %nj.z : !llvm.ptr
        scf.if %nj {
        } else {
          func.call @resume_joiner(%rq, %cpu, %j) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        }
      }
    }
    %n0 = func.call @sched_pick_next(%rq) : (!llvm.ptr) -> !llvm.ptr
    %nn.z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %n0, %nn.z : !llvm.ptr
    %next = arith.select %nn, %idle, %n0 : !llvm.ptr
    func.call @sched_note_delay(%rq, %next, %idle) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %nidle = llvm.icmp "eq" %next, %idle : !llvm.ptr
    llvm.call @sched_membw_switch(%next, %nidle) : (!llvm.ptr, i1) -> ()
    layout.store %c1, %next, @task::@state : i64, !llvm.ptr
    layout.store %cpu, %next, @task::@cpu : i64, !llvm.ptr
    layout.store %now, %next, @task::@exec_start : i64, !llvm.ptr
    func.call @sched_own(%rq, %next) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.store %next, %prevp : !llvm.ptr, !llvm.ptr
    %idleflag = work.percpu_ref @percpu::@idle
    %ni = llvm.icmp "eq" %next, %idle : !llvm.ptr
    %iv = arith.extui %ni : i1 to i64
    llvm.store %iv, %idleflag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // Idle and busy time change hands only here (account.mlir).
    %flip = arith.xori %ni, %isidle : i1
    scf.if %flip {
      func.call @sched_acct_idle(%rq, %now, %ni) : (!llvm.ptr, i64, i1) -> ()
    }
    // Entering idle: keep the tick for the housekeeping ticks (idle.mlir).
    %busyprev = arith.xori %isidle, %true : i1
    %goidle = arith.andi %ni, %busyprev : i1
    scf.if %goidle {
      %hk = arith.constant 2 : i64
      layout.store %hk, %rq, @rq::@idle_ticks : i64, !llvm.ptr
    }
    // Leaving the idle task for work ends this CPU's search or idle state;
    // a last searcher leaving with listed work left passes the wake-up on
    // once the lock is dropped (idle.mlir sched_stop_search).
    %busy = arith.xori %ni, %true : i1
    %leave = arith.andi %isidle, %busy : i1
    %passon = scf.if %leave -> (i1) {
      %p = func.call @sched_stop_search(%rq) : (!llvm.ptr) -> i1
      scf.yield %p : i1
    } else {
      %nf = arith.constant false
      scf.yield %nf : i1
    }
    %same = llvm.icmp "eq" %next, %prev : !llvm.ptr
    scf.if %same {
    } else {
      %oc = layout.addr %prev, @task::@on_cpu : !llvm.ptr
      llvm.store %c1, %oc : i64, !llvm.ptr
      layout.store %prev, %rq, @rq::@prev : !llvm.ptr, !llvm.ptr
      func.call @count_switch(%rq) : (!llvm.ptr) -> ()
      llvm.call @trace_switch(%prev, %next) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    func.call @sched_tick_restart(%cpu) : (i64) -> ()
    scf.if %passon {
      func.call @sched_kick_idle() : () -> ()
    }
    scf.if %same {
    } else {
      native.context_switch %prev, %next
      // Running again as prev, possibly on another CPU.
      %rq2 = func.call @local_rq() : () -> !llvm.ptr
      func.call @finish_switch(%rq2) : (!llvm.ptr) -> ()
    }
    return
  }

  // Context switches are counted per CPU (@rq::@switches, under the rq lock).
  func.func private @count_switch(%rq: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %p = layout.addr %rq, @rq::@switches : !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Queues joiner j (state 4) on rq (lock held) when the child it ran by
  // handoff has exited on this CPU: placed like a wake-up, with the lag
  // debt it left with (sched/eevdf.mlir sched_place_v).
  func.func private @resume_joiner(%rq: !llvm.ptr, %cpu: i64, %j: !llvm.ptr) {
    func.call @sched_dl_wake_rule(%j) : (!llvm.ptr) -> ()
    %z = llvm.mlir.zero : !llvm.ptr
    %debt = layout.load %j, @task::@vruntime : !llvm.ptr -> i64
    %nv = func.call @sched_place_v(%rq, %z, %j, %debt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %nv, %j, @task::@vruntime : i64, !llvm.ptr
    func.call @sched_set_deadline(%j) : (!llvm.ptr) -> ()
    layout.store %cpu, %j, @task::@cpu : i64, !llvm.ptr
    func.call @sched_enqueue(%rq, %j) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  //===-- wake, spawn, exit ---------------------------------------------------===//

  // Deadline task t would wait on rq (lock held): the running task or the
  // head of the EDF list is a deadline task due no later than t.
  func.func private @dl_behind(%rq: !llvm.ptr, %t: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %d = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %hascur = llvm.icmp "ne" %cur, %z : !llvm.ptr
    %curt = llvm.icmp "ne" %cur, %t : !llvm.ptr
    %look = arith.andi %hascur, %curt : i1
    %b1 = scf.if %look -> (i1) {
      %cls = layout.load %cur, @task::@class : !llvm.ptr -> i64
      %isdl = arith.cmpi eq, %cls, %c3 : i64
      %cd = layout.load %cur, @task::@deadline : !llvm.ptr -> i64
      %first = arith.cmpi sle, %cd, %d : i64
      %b = arith.andi %isdl, %first : i1
      scf.yield %b : i1
    } else {
      scf.yield %f : i1
    }
    %ep = layout.addr %rq, @rq::@edf : !llvm.ptr
    %e = llvm.load %ep : !llvm.ptr -> !llvm.ptr
    %hase = llvm.icmp "ne" %e, %z : !llvm.ptr
    %b2 = scf.if %hase -> (i1) {
      %ed = layout.load %e, @task::@deadline : !llvm.ptr -> i64
      %first = arith.cmpi sle, %ed, %d : i64
      scf.yield %first : i1
    } else {
      scf.yield %f : i1
    }
    %r = arith.ori %b1, %b2 : i1
    return %r : i1
  }

  // Makes a blocked task runnable.  An I/O or batch task is published on
  // this CPU's deque carrying its lag debt on its old queue (sched/eevdf.mlir
  // sched_lag_out); any other task is queued on its last CPU, which is
  // kicked (with the reschedule IPI even while busy when the task should
  // preempt the one running there, sched_wake_preempts), except that an
  // unpinned interactive task whose last CPU is busy with a queue delay
  // above the cost of losing its cache moves to an idle CPU of that cache
  // (sched_select_cpu), carrying its lag debt, and a deadline task that
  // would wait behind deadline work due no later takes an idle CPU
  // (sched_claim_idle).  A deadline task's server follows the CBS wake-up
  // rule (sched_dl_wake_rule).
  func.func @sched_wake(%t: !llvm.ptr) {
    %true = arith.constant true
    func.call @wake(%t, %true) : (!llvm.ptr, i1) -> ()
    return
  }

  // sched/eevdf.mlir: the throttle timer of deadline task t replenished
  // its server (no wake-up rule: the replenishment set the new budget and
  // deadline, as Linux's ENQUEUE_REPLENISH skips update_dl_entity).
  func.func @sched_wake_replenished(%t: !llvm.ptr) {
    %false = arith.constant false
    func.call @wake(%t, %false) : (!llvm.ptr, i1) -> ()
    return
  }

  func.func private @wake(%t: !llvm.ptr, %rule: i1) {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %fl = native.irq_save
    %cpu = layout.load %t, @task::@cpu : !llvm.ptr -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
    %st = layout.load %t, @task::@state : !llvm.ptr -> i64
    %blocked0 = arith.cmpi eq, %st, %c2 : i64
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    // Still running on its CPU (about to enter schedule): just keep it.
    %iscur = llvm.icmp "eq" %cur, %t : !llvm.ptr
    %stay = arith.andi %blocked0, %iscur : i1
    scf.if %stay {
      layout.store %c1, %t, @task::@state : i64, !llvm.ptr
    }
    %notcur = arith.xori %iscur, %true : i1
    %blocked = arith.andi %blocked0, %notcur : i1
    llvm.call @trace_wake(%t, %blocked) : (!llvm.ptr, i1) -> ()
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %io = arith.cmpi eq, %cls, %c1 : i64
    %batch = arith.cmpi eq, %cls, %c2 : i64
    %spread = arith.ori %io, %batch : i1
    %pin = func.call @pinned(%t) : (!llvm.ptr) -> i1
    %free = arith.xori %pin, %true : i1
    // A preferred CPU (@pin < 0): queued there directly, like a pinned task.
    %pv = layout.load %t, @task::@pin : !llvm.ptr -> i64
    %soft = arith.cmpi slt, %pv, %c0 : i64
    %nsoft = arith.xori %soft, %true : i1
    %m1 = arith.constant -1 : i64
    %home = arith.subi %m1, %pv : i64
    %mobile0 = arith.andi %spread, %free : i1
    %mobile = arith.andi %mobile0, %nsoft : i1
    %viaq = arith.andi %blocked, %mobile : i1
    %fixed = arith.xori %mobile, %true : i1
    %direct0 = arith.andi %blocked, %fixed : i1
    %inter = arith.cmpi eq, %cls, %c0 : i64
    %movable0 = arith.andi %direct0, %free : i1
    %movable1 = arith.andi %movable0, %inter : i1
    %movable = arith.andi %movable1, %nsoft : i1
    // A deadline task due after the deadline work it would queue behind
    // takes an idle CPU at once (sched/idle.mlir Deadline bypass).
    %c3 = arith.constant 3 : i64
    %isdl = arith.cmpi eq, %cls, %c3 : i64
    %dlfree0 = arith.andi %movable0, %isdl : i1
    %dlfree = arith.andi %dlfree0, %nsoft : i1
    %bypass = scf.if %dlfree -> (i1) {
      %b = func.call @dl_behind(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.yield %b : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    // Its CPU went offline (sched/hotplug.mlir; the bit changes under this
    // lock): elsewhere, unpinned.
    %cpuon = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
    %target = scf.if %cpuon -> (i64) {
      %tg = scf.if %movable -> (i64) {
        %tc = func.call @sched_select_cpu(%cpu) : (i64) -> i64
        scf.yield %tc : i64
      } else {
        %td = scf.if %bypass -> (i64) {
          %ic = func.call @sched_claim_idle(%cpu) : (i64) -> i64
          %neg = arith.constant -1 : i64
          %none = arith.cmpi eq, %ic, %neg : i64
          %pick = arith.select %none, %cpu, %ic : i64
          scf.yield %pick : i64
        } else {
          %tn = arith.select %soft, %home, %cpu : i64
          scf.yield %tn : i64
        }
        scf.yield %td : i64
      }
      scf.yield %tg : i64
    } else {
      %fb = llvm.call @sched_fallback_cpu(%cpu) : (i64) -> i64
      %unpin = arith.andi %direct0, %pin : i1
      scf.if %unpin {
        layout.store %c0, %t, @task::@pin : i64, !llvm.ptr
      }
      %tf = arith.select %soft, %home, %fb : i64
      scf.yield %tf : i64
    }
    %away = arith.cmpi ne, %target, %cpu : i64
    %move = arith.andi %direct0, %away : i1
    %stays = arith.xori %away, %true : i1
    %direct = arith.andi %direct0, %stays : i1
    // No credit accumulates while sleeping: only a lag debt travels
    // (sched/eevdf.mlir Lag).
    %debt = scf.if %blocked -> (i64) {
      %lag = func.call @sched_lag_out(%rq, %cur, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %d = arith.maxsi %lag, %c0 : i64
      scf.yield %d : i64
    } else {
      scf.yield %c0 : i64
    }
    %dlrule0 = arith.ori %move, %direct : i1
    %dlrule = arith.andi %dlrule0, %rule : i1
    scf.if %dlrule {
      func.call @sched_dl_wake_rule(%t) : (!llvm.ptr) -> ()
    }
    %leaves = arith.ori %move, %viaq : i1
    scf.if %leaves {
      // Queued on the target below, or admitted from the deque.
      layout.store %debt, %t, @task::@vruntime : i64, !llvm.ptr
      layout.store %c0, %t, @task::@state : i64, !llvm.ptr
    }
    %urgent = scf.if %direct -> (i1) {
      // Back on its queue with its debt, which leaves a task its queue
      // did not move past where it was.
      %nv = func.call @sched_place_v(%rq, %cur, %t, %debt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      layout.store %nv, %t, @task::@vruntime : i64, !llvm.ptr
      func.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
      func.call @sched_enqueue(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = func.call @sched_wake_preempts(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.yield %u : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    scf.if %viaq {
      // A thief may run it at once: wait until its old CPU has saved its
      // registers (a few instructions; that CPU has interrupts disabled).
      %oc = layout.addr %t, @task::@on_cpu : !llvm.ptr
      scf.while : () -> () {
        %on = llvm.load %oc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %busy = arith.cmpi ne, %on, %c0 : i64
        scf.condition(%busy)
      } do {
        native.pause
        scf.yield
      }
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %no_offer = arith.constant false
      func.call @sched_publish(%ti, %true, %no_offer) : (i64, i1, i1) -> ()
    }
    // A task that only prefers its CPU and finds that CPU busy is lent to
    // idle capacity: the busy CPU is not asked to preempt for it; an idle
    // CPU is woken to search the run queues instead and takes it (the busy
    // CPU runs it at its next scheduling point if none does).
    %qd = arith.ori %direct, %move : i1
    %lend0 = arith.andi %soft, %qd : i1
    %lend = scf.if %lend0 -> (i1) {
      %rqt = func.call @sched_rq(%target) : (i64) -> !llvm.ptr
      %ctp = layout.addr %rqt, @rq::@current : !llvm.ptr
      %ct = llvm.load %ctp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %itp = layout.addr %rqt, @rq::@idle : !llvm.ptr
      %it = llvm.load %itp : !llvm.ptr -> !llvm.ptr
      %busy = llvm.icmp "ne" %ct, %it : !llvm.ptr
      scf.yield %busy : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %nolend = arith.xori %lend, %true : i1
    %kickd = arith.andi %direct, %nolend : i1
    scf.if %kickd {
      func.call @kick(%cpu, %urgent) : (i64, i1) -> ()
    }
    scf.if %lend {
      func.call @sched_kick_idle() : () -> ()
    }
    scf.if %move {
      %oc = layout.addr %t, @task::@on_cpu : !llvm.ptr
      scf.while : () -> () {
        %on = llvm.load %oc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %busy = arith.cmpi ne, %on, %c0 : i64
        scf.condition(%busy)
      } do {
        native.pause
        scf.yield
      }
      func.call @sched_place(%t, %target, %true) : (!llvm.ptr, i64, i1) -> ()
    }
    native.irq_restore %fl
    return
  }

  // Reschedule request for `cpu`: local flag (restarting a stopped tick),
  // or the flag plus an IPI (vector 0xF1) when `cpu` is idle or its tick is
  // stopped.  Interrupts are disabled throughout: a caller preempted
  // between reading its CPU id and setting the flag would set it on the
  // CPU it moved to, and `cpu` (claimed by sched_kick_idle, say) would
  // never be woken.
  func.func @sched_kick(%cpu: i64) {
    %f = arith.constant false
    func.call @kick(%cpu, %f) : (i64, i1) -> ()
    return
  }

  // sched_kick; `force`: the IPI also to a busy CPU whose tick runs, for
  // work that should preempt its current task now (wake-up preemption,
  // sched/eevdf.mlir sched_wake_preempts) rather than at its next tick.
  func.func private @kick(%cpu: i64, %force: i1) {
    %fl = native.irq_save
    %me = llvm.call @cpu_id() : () -> i64
    %local = arith.cmpi eq, %cpu, %me : i64
    %c1 = arith.constant 1 : i64
    scf.if %local {
      %nr = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
      llvm.store %c1, %nr : i64, !llvm.ptr
      func.call @sched_tick_restart(%me) : (i64) -> ()
    } else {
      %blk = work.percpu_ref_of %cpu, @percpu::@self
      layout.store %c1, %blk, @percpu::@need_resched atomic release : i64, !llvm.ptr
      // The caller's enqueue before the reads (see idle.mlir Tickless).
      llvm.fence seq_cst
      %idle = layout.load %blk, @percpu::@idle atomic acquire : !llvm.ptr -> i64
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      %ts = layout.load %rq, @rq::@tick_stopped atomic seq_cst : !llvm.ptr -> i64
      %c0 = arith.constant 0 : i64
      %isidle0 = arith.cmpi ne, %idle, %c0 : i64
      %stopped = arith.cmpi ne, %ts, %c0 : i64
      %isidle1 = arith.ori %isidle0, %stopped : i1
      %isidle = arith.ori %isidle1, %force : i1
      scf.if %isidle {
        %apic = llvm.call @cpu_apic_id(%cpu) : (i64) -> i64
        %a32 = arith.trunci %apic : i64 to i32
        %vec = arith.constant 241 : i32
        llvm.call @lapic_ipi(%a32, %vec) : (i32, i32) -> ()
      }
    }
    native.irq_restore %fl
    return
  }

  // Queues t, on no queue with its lag in @vruntime, on `dst`'s run queue
  // keeping that lag (sched/eevdf.mlir sched_place_v: lag-preserving EEVDF
  // migration); when `dst` is offline (sched/hotplug.mlir: the bit changes
  // under the queue's lock, after which the CPU drains its queue once) on
  // sched_fallback_cpu(dst) instead, unpinning a task pinned there.  Spawn,
  // admission, steals, wake-up moves and hotplug moves place tasks here:
  // @task::@cpu changes under the destination's lock and the enqueue makes
  // that queue t's owner (sched/urgency.mlir).  Kicks the CPU used when it
  // is another one, or when `kick`, with the IPI even while it is busy
  // when t should preempt its current task.  Interrupts disabled.
  // O(log n).
  func.func @sched_place(%t: !llvm.ptr, %dst0: i64, %kick: i1) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %fin:2 = scf.while (%dst = %dst0, %u0 = %false) : (i64, i1) -> (i64, i1) {
      %rq = func.call @sched_rq(%dst) : (i64) -> !llvm.ptr
      llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
      // With no other CPU online (the fallback is dst itself) it stays.
      %on = llvm.call @sched_cpu_online(%dst) : (i64) -> i1
      %fb = scf.if %on -> (i64) {
        scf.yield %dst : i64
      } else {
        %f = llvm.call @sched_fallback_cpu(%dst) : (i64) -> i64
        scf.yield %f : i64
      }
      %here = arith.cmpi eq, %fb, %dst : i64
      %urg = scf.if %here -> (i1) {
        %curp = layout.addr %rq, @rq::@current : !llvm.ptr
        %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
        %idlep = layout.addr %rq, @rq::@idle : !llvm.ptr
        %idle = llvm.load %idlep : !llvm.ptr -> !llvm.ptr
        %curidle = llvm.icmp "eq" %cur, %idle : !llvm.ptr
        %z = llvm.mlir.zero : !llvm.ptr
        %c = arith.select %curidle, %z, %cur : !llvm.ptr
        %lag = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
        %nv = func.call @sched_place_v(%rq, %c, %t, %lag) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        layout.store %nv, %t, @task::@vruntime : i64, !llvm.ptr
        func.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
        layout.store %dst, %t, @task::@cpu atomic monotonic : i64, !llvm.ptr
        func.call @sched_enqueue(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
        %u = func.call @sched_wake_preempts(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %u : i1
      } else {
        scf.yield %false : i1
      }
      llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
      %off = arith.xori %here, %true : i1
      scf.if %off {
        %pin = layout.load %t, @task::@pin : !llvm.ptr -> i64
        %pinned = arith.cmpi sgt, %pin, %c0 : i64
        scf.if %pinned {
          layout.store %c0, %t, @task::@pin : i64, !llvm.ptr
          %m = llvm.mlir.addressof @msg_unpin : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          %id = layout.load %t, @task::@id : !llvm.ptr -> i64
          llvm.call @putu64(%id) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
        }
      }
      scf.condition(%off) %fb, %urg : i64, i1
    } do {
    ^bb0(%d: i64, %u1: i1):
      scf.yield %d, %u1 : i64, i1
    }
    %me = llvm.call @cpu_id() : () -> i64
    %remote = arith.cmpi ne, %fin#0, %me : i64
    %k = arith.ori %kick, %remote : i1
    scf.if %k {
      func.call @kick(%fin#0, %fin#1) : (i64, i1) -> ()
    }
    return
  }

  // Entry of every task: run fn(arg), publish the result, exit.
  func.func private @task_entry(%t: !llvm.ptr) {
    %rq = func.call @local_rq() : () -> !llvm.ptr
    func.call @finish_switch(%rq) : (!llvm.ptr) -> ()
    func.call @resched_pending() : () -> ()
    native.sti
    %fn = layout.load %t, @task::@fn : !llvm.ptr -> !llvm.ptr
    %arg = layout.load %t, @task::@arg : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %fn(%arg) : !llvm.ptr, (!llvm.ptr) -> i64
    layout.store %r, %t, @task::@result : i64, !llvm.ptr
    // A fork/join group child (sched/group.mlir) reports its end; the
    // group may be gone right after, so this is its last use.
    %wg = layout.load %t, @task::@wgroup : !llvm.ptr -> !llvm.ptr
    %zg = llvm.mlir.zero : !llvm.ptr
    %ingroup = llvm.icmp "ne" %wg, %zg : !llvm.ptr
    scf.if %ingroup {
      llvm.call @work_group_done(%wg) : (!llvm.ptr) -> ()
    }
    %scr = layout.load %t, @task::@scratch : !llvm.ptr -> !llvm.ptr
    %noscr = llvm.mlir.zero : !llvm.ptr
    %hasscr = llvm.icmp "ne" %scr, %noscr : !llvm.ptr
    scf.if %hasscr {
      llvm.call @arena_destroy(%scr) : (!llvm.ptr) -> ()
    }
    // A console line the task left unfinished goes out (io/serial.mlir).
    llvm.call @serial_task_done() : () -> ()
    func.call @sched_exit(%t, %r) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @local_rq() -> !llvm.ptr {
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    return %rq : !llvm.ptr
  }

  // Marks t dead and leaves for good; the next task on this CPU releases
  // the stack and wakes the joiner (finish_switch).
  func.func private @sched_exit(%t: !llvm.ptr, %r: i64) {
    native.cli
    %c3 = arith.constant 3 : i64
    layout.store %c3, %t, @task::@state : i64, !llvm.ptr
    func.call @schedule() : () -> ()
    // A dead task is never resumed.
    llvm.unreachable
  }

  // Starts fn(arg) -> i64 as a task of `class` (0 interactive, 1 I/O,
  // 2 batch) from this CPU; null when memory runs out.  The handle must be
  // passed once to sched_join or sched_detach.
  func.func @sched_spawn(%fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32) -> !llvm.ptr {
    %t = func.call @make_task(%fn, %arg, %class) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %none.z : !llvm.ptr
    scf.if %none {
    } else {
      %lone = arith.constant false
      func.call @launch(%t, %class, %lone) : (!llvm.ptr, i32, i1) -> ()
    }
    return %t : !llvm.ptr
  }

  // Publishes a new unpinned task: I/O and batch on this CPU's deque as a
  // lazy child (bit 1, stamped in @task::@enq_at; sched/distribute.mlir;
  // `offer`: a group child, an idle CPU is woken for it at once), others
  // on its run queue.
  func.func private @launch(%t: !llvm.ptr, %class: i32, %offer: i1) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %io = arith.cmpi eq, %class, %c1 : i32
    %batch = arith.cmpi eq, %class, %c2 : i32
    %mobile = arith.ori %io, %batch : i1
    scf.if %mobile {
      %now = llvm.call @clock_coarse_ns() : () -> i64
      layout.store %now, %t, @task::@enq_at : i64, !llvm.ptr
      %ti0 = llvm.ptrtoint %t : !llvm.ptr to i64
      %lazy = arith.constant 2 : i64
      %ti = arith.ori %ti0, %lazy : i64
      %f = arith.constant false
      func.call @sched_publish(%ti, %f, %offer) : (i64, i1, i1) -> ()
    } else {
      %cpu = llvm.call @cpu_id() : () -> i64
      func.call @start(%t, %cpu) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Starts fn(arg) -> i64 as a task of `class` pinned to `cpu` (see
  // Affinity above); null when memory runs out or `cpu` is offline
  // (sched/hotplug.mlir).  Panics when `cpu` does not exist.  The handle is
  // joined or detached as for sched_spawn.
  func.func @sched_spawn_on(%fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32, %cpu: i64) -> !llvm.ptr {
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %bad = arith.cmpi uge, %cpu, %n : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_badcpu : !llvm.ptr
      llvm.call @r0_panic(%m, %cpu) : (!llvm.ptr, i64) -> ()
    }
    %on = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
    %z = llvm.mlir.zero : !llvm.ptr
    %t = scf.if %on -> (!llvm.ptr) {
      %s = func.call @spawn_pinned(%fn, %arg, %class, %cpu) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %t : !llvm.ptr
  }

  // Starts fn(arg) -> i64 as a task of `class` preferring `cpu` (see
  // Affinity above), queued there (on the fallback CPU when `cpu` is
  // offline); null when memory runs out.  Panics when `cpu` does not
  // exist.  The handle is joined or detached as for sched_spawn.
  func.func @sched_spawn_near(%fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32, %cpu: i64) -> !llvm.ptr {
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %bad = arith.cmpi uge, %cpu, %n : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_badhome : !llvm.ptr
      llvm.call @r0_panic(%m, %cpu) : (!llvm.ptr, i64) -> ()
    }
    %t = func.call @make_task(%fn, %arg, %class) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
    } else {
      %m1 = arith.constant -1 : i64
      %pref = arith.subi %m1, %cpu : i64
      layout.store %pref, %t, @task::@pin : i64, !llvm.ptr
      func.call @start(%t, %cpu) : (!llvm.ptr, i64) -> ()
    }
    return %t : !llvm.ptr
  }

  // sched/hotplug.mlir: the stopper of a CPU going offline, pinned there
  // whatever its online state.
  func.func @sched_spawn_stopper(%fn: !llvm.ptr, %arg: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i32
    %t = func.call @spawn_pinned(%fn, %arg, %c0, %cpu) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    return %t : !llvm.ptr
  }

  func.func private @spawn_pinned(%fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32, %cpu: i64) -> !llvm.ptr {
    %t = func.call @make_task(%fn, %arg, %class) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
    } else {
      %c1 = arith.constant 1 : i64
      %pin = arith.addi %cpu, %c1 : i64
      layout.store %pin, %t, @task::@pin : i64, !llvm.ptr
      func.call @start(%t, %cpu) : (!llvm.ptr, i64) -> ()
    }
    return %t : !llvm.ptr
  }

  // sched/group.mlir: a detached child of fork/join group g (it reports to
  // g when fn returns and is released at exit); null when memory runs out.
  // Placed like sched_spawn.
  func.func @sched_spawn_group(%fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32, %g: !llvm.ptr) -> !llvm.ptr {
    %t = func.call @make_task(%fn, %arg, %class) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
    } else {
      %c1 = arith.constant 1 : i64
      layout.store %g, %t, @task::@wgroup : !llvm.ptr, !llvm.ptr
      layout.store %c1, %t, @task::@detach : i64, !llvm.ptr
      %offer = arith.constant true
      func.call @launch(%t, %class, %offer) : (!llvm.ptr, i32, i1) -> ()
    }
    return %t : !llvm.ptr
  }

  // True when t is pinned to its CPU (a preferred CPU is not a pin).
  func.func private @pinned(%t: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %pin = layout.load %t, @task::@pin : !llvm.ptr -> i64
    %p = arith.cmpi sgt, %pin, %c0 : i64
    return %p : i1
  }

  //===-- stacks ---------------------------------------------------------------===//

  func.func private @stack_slots(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @stacks : !llvm.ptr
    %sz = layout.size @stack_cache
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // A 64 KiB stack from this CPU's cache (@stack_cache); on a miss the
  // cache is refilled with STACK_BATCH stacks at once, from the shared pool
  // (one lock hold) and then kstack_alloc_batch (one node-lock hold), as a
  // magazine layer refills from its depot (Bonwick and Adams, "Magazines
  // and Vmem", USENIX ATC 2001; Linux's per-CPU page lists likewise refill
  // pcp->batch pages per zone-lock hold, rmqueue_bulk).  A fork burst on
  // every CPU then takes the shared locks once per batch, not once per
  // task.  Null when out of memory.
  func.func private @stack_get() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %sc = func.call @stack_slots(%cpu) : (i64) -> !llvm.ptr
    %n = layout.load %sc, @stack_cache::@count : !llvm.ptr -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %s = scf.if %some -> (!llvm.ptr) {
      %n1 = arith.subi %n, %c1 : i64
      %v = layout.load %sc, @stack_cache::@stacks[%n1] : !llvm.ptr -> !llvm.ptr
      layout.store %n1, %sc, @stack_cache::@count : i64, !llvm.ptr
      layout.store %c1, %sc, @stack_cache::@used : i64, !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    }
    native.irq_restore %fl
    %miss.z = llvm.mlir.zero : !llvm.ptr
    %miss = llvm.icmp "eq" %s, %miss.z : !llvm.ptr
    %r = scf.if %miss -> (!llvm.ptr) {
      %bn = layout.constant @STACK_BATCH
      %buf = llvm.alloca %bn x !llvm.ptr : (i64) -> !llvm.ptr
      %snp = work.percpu_ref @percpu::@node
      %snode = llvm.load %snp : !llvm.ptr -> i64
      %k0 = func.call @pool_take_n(%snode, %buf, %bn) : (i64, !llvm.ptr, i64) -> i64
      %short = arith.subi %bn, %k0 : i64
      %rest = llvm.getelementptr %buf[%k0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %size = arith.constant 65536 : i64
      %k1 = llvm.call @kstack_alloc_batch(%size, %rest, %short) : (i64, !llvm.ptr, i64) -> i64
      %k = arith.addi %k0, %k1 : i64
      %got = arith.cmpi ne, %k, %c0 : i64
      %v = scf.if %got -> (!llvm.ptr) {
        // buf[0] is returned; the rest fill this CPU's cache (the task may
        // have moved meanwhile: whatever CPU it is on now), any excess
        // goes back to the pool.
        %first = llvm.load %buf : !llvm.ptr -> !llvm.ptr
        %rest1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
        %km1 = arith.subi %k, %c1 : i64
        %fl2 = native.irq_save
        %cpu2 = llvm.call @cpu_id() : () -> i64
        %sc2 = func.call @stack_slots(%cpu2) : (i64) -> !llvm.ptr
        %cap = layout.constant @STACK_CACHE
        %m = layout.load %sc2, @stack_cache::@count : !llvm.ptr -> i64
        %room = arith.subi %cap, %m : i64
        %put = arith.minui %room, %km1 : i64
        scf.for %i = %c0 to %put step %c1 : i64 {
          %sp = llvm.getelementptr %rest1[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %st = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %ix = arith.addi %m, %i : i64
          layout.store %st, %sc2, @stack_cache::@stacks[%ix] : !llvm.ptr, !llvm.ptr
        }
        %m1 = arith.addi %m, %put : i64
        layout.store %m1, %sc2, @stack_cache::@count : i64, !llvm.ptr
        layout.store %c1, %sc2, @stack_cache::@used : i64, !llvm.ptr
        native.irq_restore %fl2
        %over = arith.subi %km1, %put : i64
        %ob = llvm.getelementptr %rest1[%put] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        func.call @pool_put_n(%ob, %over) : (!llvm.ptr, i64) -> ()
        scf.yield %first : !llvm.ptr
      } else {
        %z = llvm.mlir.zero : !llvm.ptr
        scf.yield %z : !llvm.ptr
      }
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %s : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Into this CPU's cache; a full cache first spills STACK_BATCH stacks
  // (with this one) to the shared pool in one lock hold.
  func.func private @stack_put(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bn = layout.constant @STACK_BATCH
    %bn1 = arith.addi %bn, %c1 : i64
    %buf = llvm.alloca %bn1 x !llvm.ptr : (i64) -> !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %sc = func.call @stack_slots(%cpu) : (i64) -> !llvm.ptr
    %cap = layout.constant @STACK_CACHE
    %n = layout.load %sc, @stack_cache::@count : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %cap : i64
    %spill = scf.if %room -> (i64) {
      %ix = arith.addi %n, %c1 : i64
      layout.store %s, %sc, @stack_cache::@stacks[%n] : !llvm.ptr, !llvm.ptr
      layout.store %ix, %sc, @stack_cache::@count : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      // The newest STACK_BATCH stacks plus this one leave.
      %keep = arith.subi %n, %bn : i64
      scf.for %i = %c0 to %bn step %c1 : i64 {
        %ix = arith.addi %keep, %i : i64
        %v = layout.load %sc, @stack_cache::@stacks[%ix] : !llvm.ptr -> !llvm.ptr
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %v, %bp : !llvm.ptr, !llvm.ptr
      }
      %lp = llvm.getelementptr %buf[%bn] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %s, %lp : !llvm.ptr, !llvm.ptr
      layout.store %keep, %sc, @stack_cache::@count : i64, !llvm.ptr
      scf.yield %bn1 : i64
    }
    layout.store %c1, %sc, @stack_cache::@used : i64, !llvm.ptr
    native.irq_restore %fl
    func.call @pool_put_n(%buf, %spill) : (!llvm.ptr, i64) -> ()
    return
  }

  // The node pools (@stack_pool per NUMA node) behind the per-CPU caches:
  // a stack is pooled on the node of its memory (kstack_node) and a
  // CPU refills from its own node's pool, so a refill hands out local
  // stacks and CPUs of different nodes never share a pool lock.  Pooled
  // stacks stay mapped, so passing one between CPUs needs no TLB flush;
  // only stacks that leave a pool (full, unused for a tick, or a drain)
  // go through kstack_free and its flush generation.
  func.func private @pool_of(%node: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @spool : !llvm.ptr
    %sz = layout.size @stack_pool
    %o = arith.muli %node, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @pool_lock(%g: !llvm.ptr) -> i64 {
    %fl = native.irq_save
    %l = layout.addr %g, @stack_pool::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @pool_unlock(%g: !llvm.ptr, %fl: i64) {
    %l = layout.addr %g, @stack_pool::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Up to n stacks of `node`'s pool into out[]; returns how many.
  func.func private @pool_take_n(%node: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = func.call @pool_of(%node) : (i64) -> !llvm.ptr
    %fl = func.call @pool_lock(%g) : (!llvm.ptr) -> i64
    %have = layout.load %g, @stack_pool::@count : !llvm.ptr -> i64
    %k = arith.minui %have, %n : i64
    %left = arith.subi %have, %k : i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %ix = arith.addi %left, %i : i64
      %v = layout.load %g, @stack_pool::@stacks[%ix] : !llvm.ptr -> !llvm.ptr
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %v, %op : !llvm.ptr, !llvm.ptr
    }
    layout.store %left, %g, @stack_pool::@count atomic monotonic : i64, !llvm.ptr
    %any = arith.cmpi ne, %k, %c0 : i64
    scf.if %any {
      layout.store %c1, %g, @stack_pool::@used atomic monotonic : i64, !llvm.ptr
    }
    func.call @pool_unlock(%g, %fl) : (!llvm.ptr, i64) -> ()
    return %k : i64
  }

  // buf[0, n) into the pools of their memory's nodes, one lock hold per
  // node that has any; what does not fit goes back to the kernel-stack
  // allocator.  O(nodes x n).
  func.func private @pool_put_n(%buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %any = arith.cmpi ne, %n, %c0 : i64
    scf.if %any {
      %nodes = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %v = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %nd = llvm.call @kstack_node(%v) : (!llvm.ptr) -> i64
        %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %nd, %np : i64, !llvm.ptr
      }
      %nn = layout.constant @MAX_NODES
      scf.for %node = %c0 to %nn step %c1 : i64 {
        %g = func.call @pool_of(%node) : (i64) -> !llvm.ptr
        %fl = func.call @pool_lock(%g) : (!llvm.ptr) -> i64
        %cap = arith.constant 64 : i64
        scf.for %i = %c0 to %n step %c1 : i64 {
          %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %nd = llvm.load %np : !llvm.ptr -> i64
          %mine = arith.cmpi eq, %nd, %node : i64
          scf.if %mine {
            %have = layout.load %g, @stack_pool::@count : !llvm.ptr -> i64
            %room = arith.cmpi ult, %have, %cap : i64
            scf.if %room {
              %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %v = llvm.load %bp : !llvm.ptr -> !llvm.ptr
              layout.store %v, %g, @stack_pool::@stacks[%have] : !llvm.ptr, !llvm.ptr
              %h1 = arith.addi %have, %c1 : i64
              layout.store %h1, %g, @stack_pool::@count atomic monotonic : i64, !llvm.ptr
              layout.store %c1, %g, @stack_pool::@used atomic monotonic : i64, !llvm.ptr
              %done = arith.constant -1 : i64
              llvm.store %done, %np : i64, !llvm.ptr
            }
          }
        }
        func.call @pool_unlock(%g, %fl) : (!llvm.ptr, i64) -> ()
      }
      // Marked -1: pooled; the rest leave.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %nd = llvm.load %np : !llvm.ptr -> i64
        %neg = arith.constant -1 : i64
        %left = arith.cmpi ne, %nd, %neg : i64
        scf.if %left {
          %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %v = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          llvm.call @kstack_free(%v) : (!llvm.ptr) -> ()
        }
      }
    }
    return
  }

  // Every node pool's stacks back to the kernel-stack allocator when
  // `all`, else those of pools unused since the previous call.
  func.func private @pool_decay(%all: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nn = layout.constant @MAX_NODES
    scf.for %node = %c0 to %nn step %c1 : i64 {
      %g = func.call @pool_of(%node) : (i64) -> !llvm.ptr
      %n0 = layout.load %g, @stack_pool::@count atomic monotonic : !llvm.ptr -> i64
      %u0 = layout.load %g, @stack_pool::@used atomic monotonic : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %n0, %c0 : i64
      %quiet = arith.cmpi eq, %u0, %c0 : i64
      %skip0 = arith.andi %idle, %quiet : i1
      scf.if %skip0 {
      } else {
        %fl = func.call @pool_lock(%g) : (!llvm.ptr) -> i64
        %u = layout.load %g, @stack_pool::@used : !llvm.ptr -> i64
        %unused = arith.cmpi eq, %u, %c0 : i64
        %go = arith.ori %all, %unused : i1
        layout.store %c0, %g, @stack_pool::@used atomic monotonic : i64, !llvm.ptr
        scf.if %go {
          %n = layout.load %g, @stack_pool::@count : !llvm.ptr -> i64
          scf.for %i = %c0 to %n step %c1 : i64 {
            %v = layout.load %g, @stack_pool::@stacks[%i] : !llvm.ptr -> !llvm.ptr
            llvm.call @kstack_free(%v) : (!llvm.ptr) -> ()
          }
          layout.store %c0, %g, @stack_pool::@count atomic monotonic : i64, !llvm.ptr
        }
        func.call @pool_unlock(%g, %fl) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Tick: a cache untouched for a whole tick goes back to the kernel-stack
  // allocator, whose memory returns to the buddy allocator once every CPU
  // has flushed its TLB, so idle CPUs hold no stacks (heap_drain_all and
  // memory pressure see them).
  // CPU going offline (sched/hotplug.mlir) or a heap drain request
  // (heap_drain_tick, mm/heap.mlir): every cached stack back, and the
  // shared pool's.
  func.func @sched_stack_drain(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sc = func.call @stack_slots(%cpu) : (i64) -> !llvm.ptr
    %n = layout.load %sc, @stack_cache::@count : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = layout.load %sc, @stack_cache::@stacks[%i] : !llvm.ptr -> !llvm.ptr
      llvm.call @kstack_free(%v) : (!llvm.ptr) -> ()
    }
    layout.store %c0, %sc, @stack_cache::@count : i64, !llvm.ptr
    %t = arith.constant true
    func.call @pool_decay(%t) : (i1) -> ()
    return
  }

  func.func @sched_stack_decay(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sc = func.call @stack_slots(%cpu) : (i64) -> !llvm.ptr
    %used = layout.load %sc, @stack_cache::@used : !llvm.ptr -> i64
    layout.store %c0, %sc, @stack_cache::@used : i64, !llvm.ptr
    %idle = arith.cmpi eq, %used, %c0 : i64
    scf.if %idle {
      %n = layout.load %sc, @stack_cache::@count : !llvm.ptr -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %v = layout.load %sc, @stack_cache::@stacks[%i] : !llvm.ptr -> !llvm.ptr
        llvm.call @kstack_free(%v) : (!llvm.ptr) -> ()
      }
      layout.store %c0, %sc, @stack_cache::@count : i64, !llvm.ptr
    }
    %f = arith.constant false
    func.call @pool_decay(%f) : (i1) -> ()
    return
  }

  // A new task that has not been queued yet; null when out of memory.
  func.func private @make_task(%fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32) -> !llvm.ptr {
    %tcache = layout.constant @SLAB_TASK
    %t0 = llvm.call @slab_zalloc(%tcache) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %not.z = llvm.mlir.zero : !llvm.ptr
    %not = llvm.icmp "eq" %t0, %not.z : !llvm.ptr
    %stack = scf.if %not -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %s = func.call @stack_get() : () -> !llvm.ptr
      %nos.z = llvm.mlir.zero : !llvm.ptr
      %nos = llvm.icmp "eq" %s, %nos.z : !llvm.ptr
      scf.if %nos {
        llvm.call @free(%t0) : (!llvm.ptr) -> ()
      }
      scf.yield %s : !llvm.ptr
    }
    %nost.z = llvm.mlir.zero : !llvm.ptr
    %nost = llvm.icmp "eq" %stack, %nost.z : !llvm.ptr
    %r = scf.if %nost -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      func.call @init_task(%t0, %stack, %fn, %arg, %class) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> ()
      scf.yield %t0 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @init_task(%t: !llvm.ptr, %stack: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr, %class: i32) {
    %cls = arith.extui %class : i32 to i64
    layout.store %cls, %t, @task::@class : i64, !llvm.ptr
    // Weights: interactive 2048, I/O 1536, batch 1024.
    %c2048 = arith.constant 2048 : i64
    %c512 = arith.constant 512 : i64
    %dw = arith.muli %cls, %c512 : i64
    %w = arith.subi %c2048, %dw : i64
    %c1024 = arith.constant 1024 : i64
    %wc = arith.maxui %w, %c1024 : i64
    layout.store %wc, %t, @task::@weight : i64, !llvm.ptr
    layout.store %wc, %t, @task::@base_weight : i64, !llvm.ptr
    layout.store %stack, %t, @task::@stack : !llvm.ptr, !llvm.ptr
    %held = layout.addr %t, @task::@held : !llvm.ptr
    llvm.call @il_init(%held) : (!llvm.ptr) -> ()
    // A new task works for its spawner's job (sched/job.mlir).
    %parent = func.call @sched_current() : () -> !llvm.ptr
    %zp = llvm.mlir.zero : !llvm.ptr
    %hasp = llvm.icmp "ne" %parent, %zp : !llvm.ptr
    %job = scf.if %hasp -> (!llvm.ptr) {
      %j = layout.load %parent, @task::@group : !llvm.ptr -> !llvm.ptr
      scf.yield %j : !llvm.ptr
    } else {
      scf.yield %zp : !llvm.ptr
    }
    llvm.call @sched_job_get(%job) : (!llvm.ptr) -> ()
    layout.store %job, %t, @task::@group : !llvm.ptr, !llvm.ptr
    layout.store %fn, %t, @task::@fn : !llvm.ptr, !llvm.ptr
    layout.store %arg, %t, @task::@arg : !llvm.ptr, !llvm.ptr
    %jw = layout.addr %t, @task::@join : !llvm.ptr
    llvm.call @wait_init(%jw) : (!llvm.ptr) -> ()
    %top = llvm.getelementptr %stack[65536] : (!llvm.ptr) -> !llvm.ptr, i8
    %entry = work.fn_addr @task_entry
    %ti = llvm.ptrtoint %t : !llvm.ptr to i64
    native.context_init %t, %top, %entry, %ti
    %tm = layout.addr %t, @task::@throttle : !llvm.ptr
    %rfp = work.fn_addr @sched_replenish_fire
    llvm.call @timer_init(%tm, %rfp, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    layout.store %cpu, %t, @task::@cpu : i64, !llvm.ptr
    func.call @sched_reg_add(%t) : (!llvm.ptr) -> ()
    return
  }

  // Queues new task t (lag 0) on `cpu`'s run queue at its average
  // vruntime, or on an online CPU when `cpu` is offline (sched_place).  An
  // unpinned task also wakes an idle thief, which may take it.
  func.func private @start(%t: !llvm.ptr, %cpu: i64) {
    %true = arith.constant true
    %fl = native.irq_save
    func.call @sched_place(%t, %cpu, %true) : (!llvm.ptr, i64, i1) -> ()
    native.irq_restore %fl
    %pin = func.call @pinned(%t) : (!llvm.ptr) -> i1
    scf.if %pin {
    } else {
      func.call @sched_kick_idle() : () -> ()
    }
    return
  }

  // Deadline task: runtime budget per period (CBS), deadline now + period;
  // null when memory runs out or the reservation is not 0 < runtime <=
  // period.
  func.func @sched_spawn_deadline(%fn: !llvm.ptr, %arg: !llvm.ptr, %runtime: i64, %period: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i32
    %c0r = arith.constant 0 : i64
    %pos = arith.cmpi sgt, %runtime, %c0r : i64
    %fits = arith.cmpi sle, %runtime, %period : i64
    %valid = arith.andi %pos, %fits : i1
    %t = scf.if %valid -> (!llvm.ptr) {
      %m = func.call @make_task(%fn, %arg, %c3) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      scf.yield %m : !llvm.ptr
    } else {
      %zr = llvm.mlir.zero : !llvm.ptr
      scf.yield %zr : !llvm.ptr
    }
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %none.z : !llvm.ptr
    scf.if %none {
    } else {
      %now = llvm.call @monotonic_ns() : () -> i64
      %d = arith.addi %now, %period : i64
      layout.store %d, %t, @task::@deadline : i64, !llvm.ptr
      layout.store %runtime, %t, @task::@budget : i64, !llvm.ptr
      layout.store %runtime, %t, @task::@runtime : i64, !llvm.ptr
      layout.store %period, %t, @task::@period : i64, !llvm.ptr
      // Behind earlier deadline work here: an idle CPU at once
      // (sched/idle.mlir Deadline bypass).
      %fl = native.irq_save
      %me = llvm.call @cpu_id() : () -> i64
      %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
      llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
      %behind = func.call @dl_behind(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> i1
      llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
      %cpu = scf.if %behind -> (i64) {
        %ic = func.call @sched_claim_idle(%me) : (i64) -> i64
        %neg = arith.constant -1 : i64
        %none2 = arith.cmpi eq, %ic, %neg : i64
        %pick = arith.select %none2, %me, %ic : i64
        scf.yield %pick : i64
      } else {
        scf.yield %me : i64
      }
      native.irq_restore %fl
      func.call @start(%t, %cpu) : (!llvm.ptr, i64) -> ()
    }
    return %t : !llvm.ptr
  }

  // Waits for t to finish, frees it and returns its result.  If t is still
  // the newest item on this CPU's deque, the caller hands its CPU to t
  // (handoff); otherwise it blocks, and its CPU first searches where t was
  // admitted.
  func.func @sched_join(%t: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %jw = layout.addr %t, @task::@join : !llvm.ptr
    %done = llvm.call @wait_signalled(%jw) : (!llvm.ptr) -> i1
    scf.if %done {
    } else {
      %fl = native.irq_save
      %me = llvm.call @cpu_id() : () -> i64
      %self = func.call @sched_current() : () -> !llvm.ptr
      %stuck = func.call @pinned(%self) : (!llvm.ptr) -> i1
      %mine = scf.if %stuck -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %q = func.call @sched_dq(%me) : (i64) -> !llvm.ptr
        %ti = llvm.ptrtoint %t : !llvm.ptr to i64
        // A spawned child sits there lazy (bit 1), a woken one plain.
        %lzbit = arith.constant 2 : i64
        %tl = arith.ori %ti, %lzbit : i64
        %lz = llvm.call @deque_take_if(%q, %tl) : (!llvm.ptr, i64) -> i1
        %took = scf.if %lz -> (i1) {
          scf.yield %lz : i1
        } else {
          %pl = llvm.call @deque_take_if(%q, %ti) : (!llvm.ptr, i64) -> i1
          scf.yield %pl : i1
        }
        scf.yield %took : i1
      }
      // The join edge (sched/urgency.mlir), handoff or not.
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %tj = arith.ori %ti, %c1 : i64
      %edge = llvm.inttoptr %tj : i64 to !llvm.ptr
      func.call @set_blocked(%self, %edge) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.if %mine {
        func.call @handoff(%t) : (!llvm.ptr) -> ()
      } else {
        %cp = layout.addr %t, @task::@cpu : !llvm.ptr
        %tc = llvm.load %cp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %h = arith.addi %tc, %c1 : i64
        %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
        %hp = layout.addr %rq, @rq::@leapfrog : !llvm.ptr
        llvm.store %h, %hp : i64, !llvm.ptr
        // Waiting for t: lend it this task's urgency (sched/urgency.mlir);
        // t lives until this join releases it.
        %u = llvm.call @sched_urgency(%self) : (!llvm.ptr) -> i64
        llvm.call @sched_donate(%t, %u) : (!llvm.ptr, i64) -> ()
      }
      native.irq_restore %fl
    }
    %r = llvm.call @wait_block(%jw) : (!llvm.ptr) -> i64
    %me2 = func.call @sched_current() : () -> !llvm.ptr
    %nob = llvm.mlir.zero : !llvm.ptr
    %fl2 = native.irq_save
    func.call @set_blocked(%me2, %nob) : (!llvm.ptr, !llvm.ptr) -> ()
    native.irq_restore %fl2
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Runs t, just taken back from this CPU's deque, in place of its joiner
  // (the current task): the joiner leaves the CPU in state 4, carrying its
  // positive lag, with no wait-object registration, and t starts at once on
  // its own stack, placed as a new task.  When t exits, schedule_from
  // queues the joiner on that CPU (resume_joiner); the joiner then finds
  // the join object signalled.  Interrupts disabled.
  func.func private @handoff(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %j = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %now = llvm.call @sched_task_clock() : () -> i64
    func.call @sched_charge(%j, %now) : (!llvm.ptr, i64) -> ()
    %c0 = arith.constant 0 : i64
    %lag = func.call @sched_lag_in(%rq, %j, %j) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %debt = arith.maxsi %lag, %c0 : i64
    layout.store %debt, %j, @task::@vruntime : i64, !llvm.ptr
    layout.store %c4, %j, @task::@state : i64, !llvm.ptr
    %noown = llvm.mlir.zero : !llvm.ptr
    layout.store %noown, %j, @task::@owner atomic release : !llvm.ptr, !llvm.ptr
    layout.store %j, %t, @task::@joiner : !llvm.ptr, !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %td = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %tv = func.call @sched_place_v(%rq, %z, %t, %td) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %tv, %t, @task::@vruntime : i64, !llvm.ptr
    func.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
    layout.store %c1, %t, @task::@state : i64, !llvm.ptr
    layout.store %cpu, %t, @task::@cpu : i64, !llvm.ptr
    layout.store %now, %t, @task::@exec_start : i64, !llvm.ptr
    func.call @sched_own(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.store %t, %curp : !llvm.ptr, !llvm.ptr
    %oc = layout.addr %j, @task::@on_cpu : !llvm.ptr
    llvm.store %c1, %oc : i64, !llvm.ptr
    layout.store %j, %rq, @rq::@prev : !llvm.ptr, !llvm.ptr
    func.call @count_switch(%rq) : (!llvm.ptr) -> ()
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    native.context_switch %j, %t
    // Resumed by resume_joiner, possibly on another CPU.
    %rq2 = func.call @local_rq() : () -> !llvm.ptr
    func.call @finish_switch(%rq2) : (!llvm.ptr) -> ()
    func.call @resched_pending() : () -> ()
    return
  }

  // Gives up the handle of a spawned task instead of joining it: the task
  // is released when it exits (now, if it already has).  Never blocks, so
  // it may run in an interrupt handler (io/blk.mlir ra_done detaches the
  // copy tasks it spawns): a task that already exited may still be inside
  // its exit path's wait_wake of the join object, which sets the signal
  // and drops the object's lock in one interrupts-off section
  // (finish_switch); once the signal is seen under that lock the exit path
  // touches the task no more, so detach waits for that by spinning on the
  // lock, a bounded wait on another CPU's few instructions (on this CPU
  // the section cannot be interrupted).
  func.func @sched_detach(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %jsp = layout.addr %t, @task::@detach : !llvm.ptr
    %old = llvm.atomicrmw xchg %jsp, %c1 acq_rel : !llvm.ptr, i64
    %exited = arith.cmpi eq, %old, %c2 : i64
    scf.if %exited {
      %jw = layout.addr %t, @task::@join : !llvm.ptr
      %lk = layout.addr %jw, @wait::@lock : !llvm.ptr
      scf.while : () -> () {
        %fl = native.irq_save
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        %sig = llvm.call @wait_signalled(%jw) : (!llvm.ptr) -> i1
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        native.irq_restore %fl
        %t1 = arith.constant true
        %again = arith.xori %sig, %t1 : i1
        scf.if %again {
          native.pause
        }
        scf.condition(%again)
      } do {
        scf.yield
      }
      func.call @release(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // t's dependency edge (sched/urgency.mlir), under its pi_lock.
  func.func private @set_blocked(%t: !llvm.ptr, %b: !llvm.ptr) {
    %pl = layout.addr %t, @task::@pi_lock : !llvm.ptr
    llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
    layout.store %b, %t, @task::@blocked_on atomic release : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    return
  }

  // Frees a finished task (its stack is already gone).  The memory goes
  // back through the hazard-pointer retire list (sync/hazard.mlir): a
  // task that donates urgency to a delegation holder reads it through a
  // hazard (core/delegate.mlir) and may still be doing so.
  func.func private @release(%t: !llvm.ptr) {
    func.call @sched_reg_remove(%t) : (!llvm.ptr) -> ()
    // The deadline throttle timer lives in the task: its replenish callback
    // may still be finishing on another CPU.
    %tm = layout.addr %t, @task::@throttle : !llvm.ptr
    %x = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    %job = layout.load %t, @task::@group : !llvm.ptr -> !llvm.ptr
    llvm.call @sched_job_put(%job) : (!llvm.ptr) -> ()
    %node = layout.addr %t, @task::@hp : !llvm.ptr
    %fp = work.fn_addr @task_free
    sync.retire hazard %node object %t fn %fp
    return
  }

  func.func private @task_free(%t: !llvm.ptr) {
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  // Gives the CPU to other work: every item of this CPU's deque is
  // admitted (lazy children included, sched/distribute.mlir) and the
  // caller's virtual deadline moves behind them (sched/eevdf.mlir
  // sched_yield_deadline), so a task yield-polling for a flag that a child
  // it spawned sets lets that child run here.  A deadline task keeps its
  // EDF order.
  func.func @sched_yield() {
    %c3 = arith.constant 3 : i64
    %fl = native.irq_save
    %cur = func.call @sched_current() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %cur, %z : !llvm.ptr
    scf.if %has {
      %cpu = llvm.call @cpu_id() : () -> i64
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      %idle = layout.load %rq, @rq::@idle : !llvm.ptr -> !llvm.ptr
      %isidle = llvm.icmp "eq" %cur, %idle : !llvm.ptr
      scf.if %isidle {
      } else {
        func.call @sched_admit_all_local(%cpu) : (i64) -> ()
        %cls = layout.load %cur, @task::@class : !llvm.ptr -> i64
        %dl = arith.cmpi eq, %cls, %c3 : i64
        scf.if %dl {
        } else {
          // Under the queue lock: the running task's owner is this queue,
          // whose lock also covers a remote reweight (sched/urgency.mlir).
          llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
          func.call @sched_yield_deadline(%cur) : (!llvm.ptr) -> ()
          llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
        }
      }
    }
    func.call @schedule() : () -> ()
    native.irq_restore %fl
    return
  }

  // Blocks the current task until sched_wake (interrupts disabled; the
  // caller published itself on a wait list first).
  func.func @sched_block_current() {
    func.call @schedule() : () -> ()
    return
  }

  // True when the caller may block: it runs as a task, with interrupts
  // enabled and preemption allowed (no spinlock held).
  func.func @sched_may_block() -> i1 {
    %c0 = arith.constant 0 : i64
    %c512 = arith.constant 512 : i64
    %cur = func.call @sched_current() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %hascur = llvm.icmp "ne" %cur, %z : !llvm.ptr
    %fl = native.save_flags
    %ifb = arith.andi %fl, %c512 : i64
    %ion = arith.cmpi ne, %ifb, %c0 : i64
    %pcp = work.percpu_ref @percpu::@preempt_count
    %pc = llvm.load %pcp : !llvm.ptr -> i64
    %pre = arith.cmpi eq, %pc, %c0 : i64
    %a = arith.andi %hascur, %ion : i1
    %r = arith.andi %a, %pre : i1
    return %r : i1
  }

  // The current task's scratch arena (see the header); null when it
  // cannot be created.
  func.func @sched_scratch() -> !llvm.ptr {
    %cur = func.call @sched_current() : () -> !llvm.ptr
    %sp = layout.addr %cur, @task::@scratch : !llvm.ptr
    %a0 = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %a0, %z : !llvm.ptr
    %a = scf.if %none -> (!llvm.ptr) {
      %chunk = arith.constant 16384 : i64
      %n = llvm.call @arena_new(%chunk) : (i64) -> !llvm.ptr
      llvm.store %n, %sp : !llvm.ptr, !llvm.ptr
      scf.yield %n : !llvm.ptr
    } else {
      scf.yield %a0 : !llvm.ptr
    }
    return %a : !llvm.ptr
  }

  // The calling task.  Two reads, this CPU's id and then its queue's
  // current task, with interrupts disabled between them: a preemption in
  // between could move the caller to another CPU, and the second read would
  // then return whatever task runs on the first one now (a mutex owned by
  // the wrong task, a fork/join group counted by the wrong owner).
  func.func @sched_current() -> !llvm.ptr {
    %fl = native.irq_save
    %rq = func.call @local_rq() : () -> !llvm.ptr
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    native.irq_restore %fl
    return %cur : !llvm.ptr
  }

  // Context switches on all CPUs (each counted under its queue lock).
  func.func @sched_switch_count() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    // A reduction across CPUs (work.parallel_reduce: the runtime runs it
    // sequentially unless the CPUs are many enough to pay for a split).
    %sum = work.parallel_reduce addi %c0 to %n {
    ^bb0(%c: i64):
      %rq = func.call @sched_rq(%c) : (i64) -> !llvm.ptr
      %p = layout.addr %rq, @rq::@switches : !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      work.reduce_yield %v
    }
    return %sum : i64
  }
}
