// Scheduler idle CPUs and tick (sched/idle.mlir): the searching/idle CPU
// protocol, the per-CPU idle loop, the 1 ms tick and the interrupt-exit
// preemption point.
//
// Tickless (spec 5.2 "never fire a periodic interrupt just to switch from
// the only runnable task back to itself", 20.3; Linux NO_HZ_IDLE and the
// single-task case of NO_HZ_FULL).  The 1 ms tick runs only while this CPU
// needs it (tick_wanted): another task or deadline task queued, deque
// items awaiting admission, a deadline task running under its budget, a
// running task whose memory bandwidth is being measured (sched/membw.mlir),
// no scheduler yet (boot), a task running while trace stack sampling is on
// (core/trace.mlir: the sampler is the tick), or the first IDLE_TICKS (2)
// ticks after it went idle, in which per-CPU caches decay (stacks, kernel stacks, heap
// magazines: each is returned after one tick unused).  Otherwise
// sched/timer.mlir arms only the next timer event and @rq::@tick_stopped is
// set.  Work arriving at a CPU whose tick is stopped restarts it:
// sched_kick sends the reschedule IPI to an idle or tick-stopped CPU (whose
// handler re-checks, sched_resched_irq), a local enqueue or publish
// restarts it directly (sched_tick_restart).  The decision and the
// enqueue form a store->load pair (Dekker): the CPU stores tick_stopped
// and then re-reads its queues, the enqueuer stores the work and then
// reads tick_stopped, both sequentially consistent, so one of them sees
// the other.  An overloaded CPU's tick pushes a task to a tick-stopped
// neighbour with an empty queue, or wakes an idle one to steal
// (sched/distribute.mlir sched_balance), since neither runs a balance
// pull of its own.  RCU treats a halted idle CPU as quiescent
// (sync/rcu.mlir extended quiescent state) and kicks a busy tick-stopped
// one.  Per-CPU housekeeping that other CPUs wait for (heap cache drain
// requests, kernel-stack TLB flush generations: heap_drain_tick,
// kstack_tick) runs only in interrupt context (on every tick and on the
// reschedule IPI), never inline from the code that re-arms a timer, which
// may itself be inside the allocator.  A poster calls sched_poke_all: it
// marks every CPU (@rq::@hk_pending, which keeps or restarts its tick
// until a tick serves it) and then sends the reschedule IPI to every
// tick-stopped CPU; a CPU stopping its tick publishes the stop and then
// re-reads hk_pending (Dekker again), so no request is left unserved.
//
// Idle CPUs and wake-ups (spec 5.3 active-worker control, 39.5; WEWS
// PPoPP 2026; the "spinning thread" count of the Go runtime scheduler).  A
// CPU is running, searching or idle (bit in @idle_mask).  After a
// wake-up, a fork/join group's spawn (a parallel_for half or kernel piece,
// meant for another CPU), or another spawn that leaves at least two items
// on the deque (a lone child is usually joined at once), the publisher
// wakes the nearest idle CPU.  A
// searcher that finds work while work is left to steal (the victim's deque
// or any listed deque), and was the last searcher of its node, wakes the
// next one (Go's resetspinning: a publisher that saw a searcher woke
// nobody, so the searcher passes the wake-up on), so thieves ramp up one
// at a time and stop when the work runs out.  A counted searcher that
// leaves for a task without searching (sched_stop_search: claimed for a
// placed deadline task, or claimed and then handed a local task) passes
// the wake-up on the same way (test_parallel_for_claim_pass).  Going idle sets the mask bit,
// leaves the search count, fences and rechecks the deques before
// halting (the listed deques: sched/distribute.mlir per-node work); a
// publisher pushes, lists, fences and then reads the counts and mask, so
// one of the two sees the other (Dekker).
//
// Deadline bypass (spec 39.5 "deadline-sensitive arrivals bypass a
// conservative expansion delay").  A deadline task that wakes or is
// spawned onto a CPU whose running or queued deadline work has an earlier
// or equal deadline would wait for that work's budget; it takes an idle
// CPU at once instead (sched_claim_idle: nearest idle, undescheduled CPU in
// steal order, claimed by the same atomic bit clear), whatever the search counts say
// (sched/task.mlir sched_wake, sched_spawn_deadline).
//
//   sched_node_stat(node, key) -> count | -EINVAL   key 0 searching CPUs,
//       1 idle CPUs of the node, 2 its memory-bandwidth load (bytes per
//       us, sched/membw.mlir), 3 its CPUs whose deque is listed as
//       stealable work (sched/distribute.mlir)
//   sched_cpu_node(cpu) -> node    the CPU's NUMA node (dense ACPI id)
//   sched_claim_idle(near) -> cpu | -1   claims the idle CPU nearest to
//       `near` (searching from then on); the caller places work there
//   sched_claim_idle_in(near, node, whole) -> cpu | -1   the same within
//       `node` (-1: any), and with `whole` only a CPU whose SMT sibling is
//       idle too (sched/membw.mlir)
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @kstack_tick(i64)
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_task_clock() -> i64
  llvm.func @sched_victim(i64, i64) -> i64
  llvm.func @topology_level(i64, i64) -> i64
  llvm.func @sched_node_bw(i64) -> i64
  llvm.func @sched_membw_tick(i64, !llvm.ptr)
  llvm.func @sched_membw_active(i64, !llvm.ptr) -> i1
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @sched_cpu_up_self()
  llvm.func @steal_nearest(i64, i64) -> i64
  llvm.func @deque_size(!llvm.ptr) -> i64
  llvm.func @deque_reserve(!llvm.ptr) -> i1
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @msg_deque("sched: no memory for the deque of cpu\00")
  llvm.func @kvm_vcpu_preempted(i64) -> i1
  llvm.func @timer_tick_cpu(i64) -> i64
  llvm.func @timer_next_ns(i64) -> i64
  llvm.func @rcu_quiescent(i64)
  llvm.func @heap_drain_tick(i64)
  llvm.func @wheel_advance(i64, i64) -> i64
  llvm.func @clock_coarse_ns() -> i64
  llvm.func @haltpoll_idle(i64, i1)
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_charge(!llvm.ptr, i64)
  func.func private @sched_acct_start(!llvm.ptr, i64)
  func.func private @sched_need_resched_ptr() -> !llvm.ptr
  func.func private @schedule()
  func.func private @sched_dq(i64) -> !llvm.ptr
  func.func private @sched_out_of_budget(!llvm.ptr) -> i1
  func.func private @sched_kick(i64)
  func.func private @sched_stack_decay(i64)
  func.func private @sched_try_steal(i64) -> (i1, i64)
  func.func private @sched_balance(i64)
  func.func private @sched_dq_settle(i64)
  func.func private @sched_node_work(i64) -> i64
  func.func private @sched_work_listed() -> i1
  llvm.func @timer_rearm()
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @lapic_ipi(i32, i32)
  llvm.func @rcu_idle_enter()
  llvm.func @rcu_idle_exit()
  llvm.func @hp_reclaim() -> i64
  llvm.func @trace_on(i64) -> i1

  llvm.mlir.global internal @idle_tasks(dense<0> : tensor<6656xi64>) {alignment = 64 : i64} : !llvm.array<6656 x i64>
  llvm.mlir.global internal @node_resting(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @idle_mask(0 : i64) {alignment = 64 : i64} : i64

  //===-- searching and idle CPUs -------------------------------------------===//

  // NUMA node of `cpu` (dense ACPI id, below MAX_NODES).
  func.func @sched_cpu_node(%cpu: i64) -> i64 {
    %np = work.percpu_ref_of %cpu, @percpu::@node
    %v = llvm.load %np : !llvm.ptr -> i64
    %mx = layout.constant @MAX_NODES
    %c1 = arith.constant 1 : i64
    %top = arith.subi %mx, %c1 : i64
    %r = arith.minui %v, %top : i64
    return %r : i64
  }

  func.func private @resting_ptr(%node: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %g = llvm.mlir.addressof @node_resting : !llvm.ptr
    %o = arith.muli %node, %c8 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @resting_mask(%node: i64) -> i64 {
    %p = func.call @resting_ptr(%node) : (i64) -> !llvm.ptr
    %mask = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %mask : i64
  }

  func.func private @idle_bits() -> i64 {
    %mg = llvm.mlir.addressof @idle_mask : !llvm.ptr
    %v = llvm.load %mg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @without_cpu(%mask: i64, %cpu: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %bit = arith.shli %c1, %cpu : i64
    %keep = arith.xori %bit, %neg : i64
    %v = arith.andi %mask, %keep : i64
    return %v : i64
  }

  func.func private @needs_search(%resting: i64, %idle: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %notidle = arith.xori %idle, %neg : i64
    %search = arith.andi %resting, %notidle : i64
    %r:2 = scf.while (%mask = %search, %need = %true) : (i64, i1) -> (i64, i1) {
      %some = arith.cmpi ne, %mask, %c0 : i64
      %go = arith.andi %some, %need : i1
      scf.condition(%go) %mask, %need : i64, i1
    } do {
    ^bb0(%mask: i64, %need: i1):
      %cpu = math.cttz %mask : i64
      %pre = llvm.call @kvm_vcpu_preempted(%cpu) : (i64) -> i1
      %on = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
      %off = arith.xori %on, %true : i1
      %absent = arith.ori %pre, %off : i1
      %dec = arith.subi %mask, %c1 : i64
      %next = arith.andi %mask, %dec : i64
      scf.yield %next, %absent : i64, i1
    }
    return %r#1 : i1
  }

  func.func @sched_node_stat(%node: i64, %key: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %mx = layout.constant @MAX_NODES
    %okn = arith.cmpi ult, %node, %mx : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %okk = arith.cmpi ule, %key, %c3 : i64
    %ok = arith.andi %okn, %okk : i1
    %r = scf.if %ok -> (i64) {
      %isbw = arith.cmpi eq, %key, %c2 : i64
      %iswork = arith.cmpi eq, %key, %c3 : i64
      %v = scf.if %isbw -> (i64) {
        %b = llvm.call @sched_node_bw(%node) : (i64) -> i64
        scf.yield %b : i64
      } else {
        %v2 = scf.if %iswork -> (i64) {
          %w = func.call @sched_node_work(%node) : (i64) -> i64
          scf.yield %w : i64
        } else {
          %idle = arith.cmpi eq, %key, %c1 : i64
          %rest = func.call @resting_mask(%node) : (i64) -> i64
          %mask = func.call @idle_bits() : () -> i64
          %parked = arith.andi %rest, %mask : i64
          %search = arith.xori %rest, %parked : i64
          %bits = arith.select %idle, %parked, %search : i64
          %x = llvm.intr.ctpop(%bits) : (i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %v2 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func private @claim(%cpu: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %mg = llvm.mlir.addressof @idle_mask : !llvm.ptr
    %bit = arith.shli %c1, %cpu : i64
    %keep = arith.xori %bit, %neg : i64
    %old = llvm.atomicrmw _and %mg, %keep seq_cst : !llvm.ptr, i64
    %got = arith.andi %old, %bit : i64
    %won = arith.cmpi ne, %got, %c0 : i64
    return %won : i1
  }

  func.func @sched_claim_idle(%near: i64) -> i64 {
    %neg = arith.constant -1 : i64
    %f = arith.constant false
    %r = func.call @sched_claim_idle_in(%near, %neg, %f) : (i64, i64, i1) -> i64
    return %r : i64
  }

  // An idle CPU whose SMT sibling (its first steal-order entry when that
  // is at level 0) is idle too, or that has none.
  func.func private @whole_core_idle(%v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %s = llvm.call @sched_victim(%v, %c0) : (i64, i64) -> i64
    %hass = arith.cmpi ne, %s, %neg : i64
    %r = scf.if %hass -> (i1) {
      %lvl = llvm.call @topology_level(%v, %s) : (i64, i64) -> i64
      %sib = arith.cmpi eq, %lvl, %c0 : i64
      %bits = func.call @idle_bits() : () -> i64
      %bit = arith.shli %c1, %s : i64
      %b = arith.andi %bits, %bit : i64
      %si = arith.cmpi ne, %b, %c0 : i64
      %notsib = arith.xori %sib, %true : i1
      %ok = arith.ori %notsib, %si : i1
      scf.yield %ok : i1
    } else {
      scf.yield %true : i1
    }
    return %r : i1
  }

  func.func private @claim_near(%near: i64, %initial: i64, %whole: i1, %expand: i1, %allow_preempted: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %f = arith.constant false
    %r:2 = scf.while (%mask = %initial, %got = %neg) : (i64, i64) -> (i64, i64) {
      %left = arith.cmpi ne, %mask, %c0 : i64
      %need = arith.cmpi eq, %got, %neg : i64
      %go = arith.andi %left, %need : i1
      scf.condition(%go) %mask, %got : i64, i64
    } do {
    ^bb0(%mask: i64, %got: i64):
      %cpu = llvm.call @steal_nearest(%near, %mask) : (i64, i64) -> i64
      %rest = func.call @without_cpu(%mask, %cpu) : (i64, i64) -> i64
      %ready:2 = scf.if %expand -> (i1, i64) {
        %node = func.call @sched_cpu_node(%cpu) : (i64) -> i64
        %others = func.call @resting_mask(%node) : (i64) -> i64
        %idle = func.call @idle_bits() : () -> i64
        %quiet = func.call @needs_search(%others, %idle) : (i64, i64) -> i1
        %outside = arith.xori %others, %neg : i64
        %remote = arith.andi %rest, %outside : i64
        %next = arith.select %quiet, %rest, %remote : i64
        scf.yield %quiet, %next : i1, i64
      } else {
        scf.yield %true, %rest : i1, i64
      }
      %online = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
      %pre = llvm.call @kvm_vcpu_preempted(%cpu) : (i64) -> i1
      %running = arith.xori %pre, %true : i1
      %ok = arith.ori %running, %allow_preempted : i1
      %both = arith.andi %ok, %online : i1
      %eligible = arith.andi %both, %ready#0 : i1
      %try = scf.if %whole -> (i1) {
        %core = func.call @whole_core_idle(%cpu) : (i64) -> i1
        %can = arith.andi %eligible, %core : i1
        scf.yield %can : i1
      } else {
        scf.yield %eligible : i1
      }
      %won = scf.if %try -> (i1) {
        %w = func.call @claim(%cpu) : (i64) -> i1
        scf.yield %w : i1
      } else {
        scf.yield %f : i1
      }
      %v = arith.select %won, %cpu, %neg : i64
      scf.yield %ready#1, %v : i64, i64
    }
    return %r#1 : i64
  }

  func.func @sched_claim_idle_in(%near: i64, %onnode: i64, %whole: i1) -> i64 {
    %neg = arith.constant -1 : i64
    %f = arith.constant false
    %idle = func.call @idle_bits() : () -> i64
    %other = func.call @without_cpu(%idle, %near) : (i64, i64) -> i64
    %anynode = arith.cmpi eq, %onnode, %neg : i64
    %mask = scf.if %anynode -> (i64) {
      scf.yield %other : i64
    } else {
      %rest = func.call @resting_mask(%onnode) : (i64) -> i64
      %here = arith.andi %other, %rest : i64
      scf.yield %here : i64
    }
    %r = func.call @claim_near(%near, %mask, %whole, %f, %f) : (i64, i64, i1, i1, i1) -> i64
    return %r : i64
  }

  func.func private @search_leave(%cpu: i64, %rq: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    layout.store %c0, %rq, @rq::@search : i64, !llvm.ptr
    %node = func.call @sched_cpu_node(%cpu) : (i64) -> i64
    %p = func.call @resting_ptr(%node) : (i64) -> !llvm.ptr
    %keep = func.call @without_cpu(%neg, %cpu) : (i64, i64) -> i64
    %old = llvm.atomicrmw _and %p, %keep seq_cst : !llvm.ptr, i64
    %others = arith.andi %old, %keep : i64
    %idle = func.call @idle_bits() : () -> i64
    %last = func.call @needs_search(%others, %idle) : (i64, i64) -> i1
    return %last : i1
  }

  func.func @sched_stop_search(%rq: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %s = layout.load %rq, @rq::@search : !llvm.ptr -> i64
    %searching = arith.cmpi ne, %s, %c0 : i64
    %pass = scf.if %searching -> (i1) {
      %me = llvm.call @cpu_id() : () -> i64
      %last = func.call @search_leave(%me, %rq) : (i64, !llvm.ptr) -> i1
      %more = scf.if %last -> (i1) {
        %l = func.call @sched_work_listed() : () -> i1
        scf.yield %l : i1
      } else {
        scf.yield %f : i1
      }
      scf.yield %more : i1
    } else {
      scf.yield %f : i1
    }
    return %pass : i1
  }

  func.func @sched_kick_idle() {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    %f = arith.constant false
    %true = arith.constant true
    llvm.fence seq_cst
    %me = llvm.call @cpu_id() : () -> i64
    %node = func.call @sched_cpu_node(%me) : (i64) -> i64
    %rest = func.call @resting_mask(%node) : (i64) -> i64
    %idle = func.call @idle_bits() : () -> i64
    %mask = func.call @without_cpu(%idle, %me) : (i64, i64) -> i64
    %some = arith.cmpi ne, %mask, %c0 : i64
    scf.if %some {
      %need = func.call @needs_search(%rest, %idle) : (i64, i64) -> i1
      scf.if %need {
        %first = func.call @claim_near(%me, %mask, %f, %true, %f) : (i64, i64, i1, i1, i1) -> i64
        %none = arith.cmpi eq, %first, %neg : i64
        %cpu = scf.if %none -> (i64) {
          %any = func.call @claim_near(%me, %mask, %f, %true, %true) : (i64, i64, i1, i1, i1) -> i64
          scf.yield %any : i64
        } else {
          scf.yield %first : i64
        }
        %got = arith.cmpi ne, %cpu, %neg : i64
        scf.if %got {
          func.call @sched_kick(%cpu) : (i64) -> ()
        }
      }
    }
    return
  }

  // Work this idle CPU could run: a reschedule request, a queued task, or
  // an item on any deque.
  func.func private @work_visible(%me: i64, %rq: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    %nr = llvm.load %nrp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %wants = arith.cmpi ne, %nr, %c0 : i64
    %n = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %edf = layout.addr %rq, @rq::@edf : !llvm.ptr
    %e = llvm.load %edf : !llvm.ptr -> !llvm.ptr
    %en.z = llvm.mlir.zero : !llvm.ptr
    %en = llvm.icmp "eq" %e, %en.z : !llvm.ptr
    %true = arith.constant true
    %hasdl = arith.xori %en, %true : i1
    %l0 = arith.ori %wants, %some : i1
    %local = arith.ori %l0, %hasdl : i1
    // An offline CPU looks only at its own queue; an online one also at
    // the listed deques (every non-empty deque is listed,
    // sched/distribute.mlir).
    %online = llvm.call @sched_cpu_online(%me) : (i64) -> i1
    %look = arith.xori %local, %true : i1
    %far = arith.andi %online, %look : i1
    %any = scf.if %far -> (i1) {
      %w = func.call @sched_work_listed() : () -> i1
      scf.yield %w : i1
    } else {
      scf.yield %local : i1
    }
    return %any : i1
  }

  // Runnable tasks of `cpu`: queued plus the running one (racy hint for
  // core/resctl.mlir).
  func.func @sched_cpu_load(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %q = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
    %blk = work.percpu_ref_of %cpu, @percpu::@self
    %idle = layout.load %blk, @percpu::@idle atomic acquire : !llvm.ptr -> i64
    %busy = arith.cmpi eq, %idle, %c0 : i64
    %r = arith.extui %busy : i1 to i64
    %n = arith.addi %q, %r : i64
    return %n : i64
  }

  func.func @sched_queued(%rq: !llvm.ptr) -> i64 {
    %v = layout.load %rq, @rq::@count atomic monotonic : !llvm.ptr -> i64
    return %v : i64
  }

  // The task the caller runs as: the current task, or, before this CPU
  // entered sched_idle, the idle task its boot context turns into, so code
  // run by the boot context (kmain's initialisation) has a task identity,
  // the one it keeps afterwards (sync/mutex.mlir owners).
  func.func @sched_self() -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
    native.irq_restore %fl
    %none = llvm.icmp "eq" %cur, %z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %g = llvm.mlir.addressof @idle_tasks : !llvm.ptr
      %sz = layout.size @idle_slot
      %o = arith.muli %cpu, %sz : i64
      %slot = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %idle = layout.addr %slot, @idle_slot::@task : !llvm.ptr
      scf.yield %idle : !llvm.ptr
    } else {
      scf.yield %cur : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Turns the calling boot context into this CPU's idle task and never
  // returns: run local work, search (steal), otherwise halt until an
  // interrupt.  Runs with interrupts disabled except while halted.  The
  // CPU's deque gets its first array here, before the CPU goes online
  // (sched/deque.mlir deque_reserve), so no wake-up published on it later,
  // in interrupt context, allocates it; a CPU that cannot have one at
  // bring-up panics.
  func.func @sched_idle() {
    native.cli
    %cpu = llvm.call @cpu_id() : () -> i64
    %dq = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %dqok = llvm.call @deque_reserve(%dq) : (!llvm.ptr) -> i1
    scf.if %dqok {
    } else {
      %m = llvm.mlir.addressof @msg_deque : !llvm.ptr
      llvm.call @r0_panic(%m, %cpu) : (!llvm.ptr, i64) -> ()
    }
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @idle_tasks : !llvm.ptr
    %sz = layout.size @idle_slot
    %o = arith.muli %cpu, %sz : i64
    %slot = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %idle = layout.addr %slot, @idle_slot::@task : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %neg = arith.constant -1 : i64
    %f = arith.constant false
    layout.store %c1, %idle, @task::@state : i64, !llvm.ptr
    layout.store %cpu, %idle, @task::@cpu : i64, !llvm.ptr
    %ip = layout.addr %rq, @rq::@idle : !llvm.ptr
    llvm.store %idle, %ip : !llvm.ptr, !llvm.ptr
    layout.store %rq, %idle, @task::@owner atomic release : !llvm.ptr, !llvm.ptr
    %cp = layout.addr %rq, @rq::@current : !llvm.ptr
    llvm.store %idle, %cp : !llvm.ptr, !llvm.ptr
    // Idle and busy time count from here (sched/account.mlir).
    %t0 = llvm.call @sched_task_clock() : () -> i64
    func.call @sched_acct_start(%rq, %t0) : (!llvm.ptr, i64) -> ()
    // Online from here on (sched/hotplug.mlir).
    llvm.call @sched_cpu_up_self() : () -> ()
    %idleflag = work.percpu_ref @percpu::@idle
    %mg = llvm.mlir.addressof @idle_mask : !llvm.ptr
    %node = func.call @sched_cpu_node(%cpu) : (i64) -> i64
    %rest = func.call @resting_ptr(%node) : (i64) -> !llvm.ptr
    %bit = arith.shli %c1, %cpu : i64
    scf.while : () -> () {
      func.call @schedule() : () -> ()
      %s0 = layout.load %rq, @rq::@search : !llvm.ptr -> i64
      %enter = arith.cmpi eq, %s0, %c0 : i64
      scf.if %enter {
        layout.store %c1, %rq, @rq::@search : i64, !llvm.ptr
        %a = llvm.atomicrmw _or %rest, %bit seq_cst : !llvm.ptr, i64
      }
      // An offline CPU (sched/hotplug.mlir) takes no work: it only halts.
      %online = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
      %got:2 = scf.if %online -> (i1, i64) {
        %s:2 = func.call @sched_try_steal(%cpu) : (i64) -> (i1, i64)
        scf.yield %s#0, %s#1 : i1, i64
      } else {
        scf.yield %f, %neg : i1, i64
      }
      scf.if %got#0 {
        // Found work; if work is left to steal (the victim's deque, or any
        // listed deque: two publishers can each have found this CPU
        // searching and woken nobody, Go's resetspinning rule) and no other
        // CPU of this node is searching any more, wake the next thief.
        %last = func.call @search_leave(%cpu, %rq) : (i64, !llvm.ptr) -> i1
        %fromdq = arith.cmpi ne, %got#1, %neg : i64
        %more = scf.if %last -> (i1) {
          %vmore = scf.if %fromdq -> (i1) {
            %q = func.call @sched_dq(%got#1) : (i64) -> !llvm.ptr
            %k = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
            %nz = arith.cmpi ne, %k, %c0 : i64
            scf.yield %nz : i1
          } else {
            scf.yield %f : i1
          }
          %any = scf.if %vmore -> (i1) {
            scf.yield %vmore : i1
          } else {
            %l = func.call @sched_work_listed() : () -> i1
            scf.yield %l : i1
          }
          scf.yield %any : i1
        } else {
          scf.yield %f : i1
        }
        scf.if %more {
          func.call @sched_kick_idle() : () -> ()
        }
      } else {
        // Go idle: announce it, stop searching, then recheck everything a
        // publisher could have pushed meanwhile (it pushes, fences, then
        // reads the node and idle masks).  Retired objects are reclaimed here,
        // off the busy CPUs (sync/hazard.mlir).
        %hpf = llvm.call @hp_reclaim() : () -> i64
        llvm.call @rcu_quiescent(%cpu) : (i64) -> ()
        llvm.store %c1, %idleflag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        layout.store %c2, %rq, @rq::@search : i64, !llvm.ptr
        %park = llvm.atomicrmw _or %mg, %bit seq_cst : !llvm.ptr, i64
        llvm.fence seq_cst
        %work = func.call @work_visible(%cpu, %rq) : (i64, !llvm.ptr) -> i1
        %yes = arith.constant true
        %sleep = arith.xori %work, %yes : i1
        scf.if %sleep {
          // A timer due within 200 us is awaited by polling with interrupts
          // on: waking a halted vCPU costs the host tens of microseconds.
          // The loop has no PAUSE: KVM pause-loop exiting would deschedule
          // the vCPU and delay the timer by up to hundreds of microseconds.
          %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
          %now = llvm.call @monotonic_ns() : () -> i64
          %next = llvm.call @timer_next_ns(%cpu) : (i64) -> i64
          %gap = arith.subi %next, %now : i64
          %poll = arith.constant 200000 : i64
          %soon = arith.cmpi slt, %gap, %poll : i64
          scf.if %soon {
            native.sti
            scf.while : () -> () {
              %r = llvm.load %nrp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
              %t = llvm.call @monotonic_ns() : () -> i64
              %quiet = arith.cmpi eq, %r, %c0 : i64
              %before = arith.cmpi slt, %t, %next : i64
              %go = arith.andi %quiet, %before : i1
              scf.condition(%go)
            } do {
              scf.yield
            }
            native.cli
          } else {
            // Halt (sti;hlt: the wake-up IPI cannot slip between check and
            // halt), after an adaptive guest poll when KVM's host halt
            // polling is off (io/haltpoll.mlir).  Idle, the CPU is in an
            // RCU extended quiescent state.
            llvm.call @rcu_idle_enter() : () -> ()
            %first = arith.cmpi eq, %park, %c0 : i64
            llvm.call @haltpoll_idle(%cpu, %first) : (i64, i1) -> ()
            llvm.call @rcu_idle_exit() : () -> ()
          }
        }
        %mask = func.call @idle_bits() : () -> i64
        %mine = arith.andi %mask, %bit : i64
        %unclaimed = arith.cmpi ne, %mine, %c0 : i64
        scf.if %unclaimed {
          %self = func.call @claim(%cpu) : (i64) -> i1
        }
        layout.store %c1, %rq, @rq::@search : i64, !llvm.ptr
      }
      %t = arith.constant true
      scf.condition(%t)
    } do {
      scf.yield
    }
    return
  }

  // Timer interrupt: charge the running task, run expired timers, and ask
  // for a reschedule when the slice is spent or a deadline task is waiting.
  func.func @sched_timer_tick() {
    %true = arith.constant true
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    // The task clock is frozen at this interrupt's entry (sched/account.mlir).
    %now = llvm.call @sched_task_clock() : () -> i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %ip = layout.addr %rq, @rq::@idle : !llvm.ptr
    %idle = llvm.load %ip : !llvm.ptr -> !llvm.ptr
    %isidle = llvm.icmp "eq" %cur, %idle : !llvm.ptr
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    scf.if %isidle {
      llvm.call @rcu_quiescent(%cpu) : (i64) -> ()
      %itp = layout.addr %rq, @rq::@idle_ticks : !llvm.ptr
      %it = llvm.load %itp : !llvm.ptr -> i64
      %c0i = arith.constant 0 : i64
      %itpos = arith.cmpi sgt, %it, %c0i : i64
      %it1 = arith.subi %it, %c1 : i64
      %itn = arith.select %itpos, %it1, %c0i : i64
      llvm.store %itn, %itp : i64, !llvm.ptr
    } else {
      func.call @sched_charge(%cur, %now) : (!llvm.ptr, i64) -> ()
      %cls = layout.load %cur, @task::@class : !llvm.ptr -> i64
      %dl = arith.cmpi eq, %cls, %c3 : i64
      %v = layout.load %cur, @task::@vruntime : !llvm.ptr -> i64
      %d = layout.load %cur, @task::@vdeadline : !llvm.ptr -> i64
      %spent0 = arith.cmpi sge, %v, %d : i64
      %notdl = arith.xori %dl, %true : i1
      %spent = arith.andi %spent0, %notdl : i1
      %ep = layout.addr %rq, @rq::@edf : !llvm.ptr
      %e = llvm.load %ep : !llvm.ptr -> !llvm.ptr
      %en.z = llvm.mlir.zero : !llvm.ptr
      %en = llvm.icmp "eq" %e, %en.z : !llvm.ptr
      %hasdl = arith.xori %en, %true : i1
      %preemptdl = arith.andi %hasdl, %notdl : i1
      %broke = func.call @sched_out_of_budget(%cur) : (!llvm.ptr) -> i1
      %go0 = arith.ori %spent, %preemptdl : i1
      %go = arith.ori %go0, %broke : i1
      scf.if %go {
        llvm.store %c1, %nrp : i64, !llvm.ptr
      }
    }
    llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    // Memory-bandwidth placement of the running task (sched/membw.mlir).
    %busy = arith.xori %isidle, %true : i1
    scf.if %busy {
      llvm.call @sched_membw_tick(%cpu, %cur) : (i64, !llvm.ptr) -> ()
    }
    // Anything still on this CPU's deque is admitted at the end of this
    // interrupt: admission waits at most one tick.
    %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %qn = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    %c0q = arith.constant 0 : i64
    %pending = arith.cmpi ne, %qn, %c0q : i64
    scf.if %pending {
      llvm.store %c1, %nrp : i64, !llvm.ptr
    } else {
      // Emptied since its last push: no longer counted as stealable work.
      func.call @sched_dq_settle(%cpu) : (i64) -> ()
    }
    func.call @sched_stack_decay(%cpu) : (i64) -> ()
    func.call @sched_balance(%cpu) : (i64) -> ()
    func.call @housekeeping(%cpu) : (i64) -> ()
    // Coarse time: refreshed at this interrupt's entry.
    %cnow = llvm.call @clock_coarse_ns() : () -> i64
    %wfired = llvm.call @wheel_advance(%cpu, %cnow) : (i64, i64) -> i64
    %fired = llvm.call @timer_tick_cpu(%cpu) : (i64) -> i64
    return
  }

  // Called at the end of the interrupt handler: switch away from the
  // interrupted task when asked to and it is preemptible.  The idle task is
  // never switched away from here.  It runs with interrupts enabled only
  // while it polls or halts (sched_idle, io/haltpoll.mlir), both of which
  // end at the reschedule request, and its loop then calls schedule()
  // itself after leaving the idle state.  A task run from inside the poll
  // would run while this CPU is still in the idle mask in search state
  // idle: sched_kick_idle could claim the busy CPU as a thief, count it in
  // nsearch and so wake no idle CPU for the work it publishes.
  func.func @sched_irq_exit(%frame: !llvm.ptr) {
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    %nr = llvm.load %nrp : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %want = arith.cmpi ne, %nr, %c0 : i64
    scf.if %want {
      %pc = work.percpu_ref @percpu::@preempt_count
      %count = llvm.load %pc : !llvm.ptr -> i64
      %free = arith.cmpi eq, %count, %c0 : i64
      %fl = layout.load %frame, @irq_frame::@rflags : !llvm.ptr -> i64
      %if = arith.constant 512 : i64
      %ifs = arith.andi %fl, %if : i64
      %enabled = arith.cmpi ne, %ifs, %c0 : i64
      %cpu = llvm.call @cpu_id() : () -> i64
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
      %idle = layout.load %rq, @rq::@idle : !llvm.ptr -> !llvm.ptr
      %task = llvm.icmp "ne" %cur, %idle : !llvm.ptr
      %ok0 = arith.andi %free, %enabled : i1
      %ok = arith.andi %ok0, %task : i1
      scf.if %ok {
        func.call @schedule() : () -> ()
      }
    }
    return
  }

  // Preemption point of preempt_enable (core/atomic.mlir), called when it
  // saw need_resched set: switches tasks under the conditions of
  // sched_irq_exit (preemption count zero, interrupts enabled, not inside
  // an interrupt handler, a task running), else returns and the request
  // waits for the next point.  O(1) plus the switch.
  func.func @sched_preempt_point() {
    %c0 = arith.constant 0 : i64
    %c512 = arith.constant 512 : i64
    %pc = work.percpu_ref @percpu::@preempt_count
    %count = llvm.load %pc : !llvm.ptr -> i64
    %free = arith.cmpi eq, %count, %c0 : i64
    %dp = work.percpu_ref @percpu::@irq_depth
    %depth = llvm.load %dp : !llvm.ptr -> i64
    %task0 = arith.cmpi eq, %depth, %c0 : i64
    %fl0 = native.save_flags
    %ifb = arith.andi %fl0, %c512 : i64
    %ion = arith.cmpi ne, %ifb, %c0 : i64
    %a = arith.andi %free, %task0 : i1
    %go = arith.andi %a, %ion : i1
    scf.if %go {
      %fl = native.irq_save
      %cpu = llvm.call @cpu_id() : () -> i64
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
      %idle = layout.load %rq, @rq::@idle : !llvm.ptr -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %real = llvm.icmp "ne" %cur, %z : !llvm.ptr
      %notidle = llvm.icmp "ne" %cur, %idle : !llvm.ptr
      %t = arith.andi %real, %notidle : i1
      %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
      %nr = llvm.load %nrp : !llvm.ptr -> i64
      %want = arith.cmpi ne, %nr, %c0 : i64
      %sw = arith.andi %t, %want : i1
      scf.if %sw {
        func.call @schedule() : () -> ()
      }
      native.irq_restore %fl
    }
    return
  }

  // True while `cpu` needs its scheduler tick (see Tickless above).
  func.func private @tick_wanted(%cpu: i64, %rq: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %f = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %rq, @rq::@count atomic seq_cst : !llvm.ptr -> i64
    %queued = arith.cmpi ne, %n, %c0 : i64
    %ep = layout.addr %rq, @rq::@edf : !llvm.ptr
    %e = llvm.load %ep atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hasdl = llvm.icmp "ne" %e, %z : !llvm.ptr
    %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %k = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    %items = arith.cmpi ne, %k, %c0 : i64
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %ip = layout.addr %rq, @rq::@idle : !llvm.ptr
    %idle = llvm.load %ip : !llvm.ptr -> !llvm.ptr
    %boot = llvm.icmp "eq" %cur, %z : !llvm.ptr
    %isidle = llvm.icmp "eq" %cur, %idle : !llvm.ptr
    %running = arith.ori %boot, %isidle : i1
    %ksample = layout.constant @TRACE_SAMPLE
    %dl = scf.if %running -> (i1) {
      scf.yield %f : i1
    } else {
      %cls = layout.load %cur, @task::@class : !llvm.ptr -> i64
      %isdl = arith.cmpi eq, %cls, %c3 : i64
      %bw = llvm.call @sched_membw_active(%cpu, %cur) : (i64, !llvm.ptr) -> i1
      %sampling = llvm.call @trace_on(%ksample) : (i64) -> i1
      %need = arith.ori %isdl, %bw : i1
      %keep = arith.ori %need, %sampling : i1
      scf.yield %keep : i1
    }
    %it = layout.load %rq, @rq::@idle_ticks : !llvm.ptr -> i64
    %left = arith.cmpi sgt, %it, %c0 : i64
    %true_c = arith.constant true
    %nb = arith.xori %boot, %true_c : i1
    %idlehk = arith.andi %isidle, %left : i1
    %hk = arith.andi %idlehk, %nb : i1
    %a = arith.ori %queued, %hasdl : i1
    %b = arith.ori %a, %items : i1
    %c = arith.ori %b, %dl : i1
    %d = arith.ori %c, %hk : i1
    %hkp = layout.load %rq, @rq::@hk_pending atomic seq_cst : !llvm.ptr -> i64
    %hk2 = arith.cmpi ne, %hkp, %c0 : i64
    %d2 = arith.ori %d, %hk2 : i1
    %r = arith.ori %d2, %boot : i1
    return %r : i1
  }

  // The scheduler's next tick on `cpu` for sched/timer.mlir: now + 1 ms
  // while tick_wanted, else INT64_MAX (tick stopped).  Interrupts disabled.
  func.func @sched_tick_next(%cpu: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %tsp = layout.addr %rq, @rq::@tick_stopped : !llvm.ptr
    %w0 = func.call @tick_wanted(%cpu, %rq) : (i64, !llvm.ptr) -> i1
    %want = scf.if %w0 -> (i1) {
      llvm.store %c0, %tsp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %w0 : i1
    } else {
      // Publish the stop, then look again (see Tickless above).
      llvm.store %c1, %tsp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      %w1 = func.call @tick_wanted(%cpu, %rq) : (i64, !llvm.ptr) -> i1
      scf.if %w1 {
        llvm.store %c0, %tsp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      }
      scf.yield %w1 : i1
    }
    %tick = arith.constant 1000000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n = arith.addi %now, %tick : i64
    %r = arith.select %want, %n, %max : i64
    return %r : i64
  }

  // This CPU (interrupts disabled) gained work: restart its tick if it is
  // stopped and now needed.
  func.func @sched_tick_restart(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %ts = layout.load %rq, @rq::@tick_stopped atomic seq_cst : !llvm.ptr -> i64
    %stopped = arith.cmpi ne, %ts, %c0 : i64
    scf.if %stopped {
      %want = func.call @tick_wanted(%cpu, %rq) : (i64, !llvm.ptr) -> i1
      scf.if %want {
        llvm.call @timer_rearm() : () -> ()
      }
    }
    return
  }

  // Requests other CPUs wait for (see Tickless above).  Interrupts off.
  func.func private @housekeeping(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    layout.store %c0, %rq, @rq::@hk_pending atomic seq_cst : i64, !llvm.ptr
    llvm.call @kstack_tick(%cpu) : (i64) -> ()
    llvm.call @heap_drain_tick(%cpu) : (i64) -> ()
    return
  }

  // Reschedule IPI (0xF1): the sender queued work or posted housekeeping.
  func.func @sched_resched_irq() {
    %cpu = llvm.call @cpu_id() : () -> i64
    func.call @sched_tick_restart(%cpu) : (i64) -> ()
    func.call @housekeeping(%cpu) : (i64) -> ()
    return
  }

  // A housekeeping request was posted for every CPU: interrupt each one
  // whose tick is stopped (the others serve it at their next tick).
  func.func @sched_poke_all() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.fence seq_cst
    %me = llvm.call @cpu_id() : () -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %rq0 = func.call @sched_rq(%c) : (i64) -> !llvm.ptr
      layout.store %c1, %rq0, @rq::@hk_pending atomic seq_cst : i64, !llvm.ptr
    }
    llvm.fence seq_cst
    scf.for %c = %c0 to %n step %c1 : i64 {
      %other = arith.cmpi ne, %c, %me : i64
      %rq = func.call @sched_rq(%c) : (i64) -> !llvm.ptr
      %ts = layout.load %rq, @rq::@tick_stopped atomic seq_cst : !llvm.ptr -> i64
      %stopped = arith.cmpi ne, %ts, %c0 : i64
      %go = arith.andi %other, %stopped : i1
      scf.if %go {
        %apic = llvm.call @cpu_apic_id(%c) : (i64) -> i64
        %a32 = arith.trunci %apic : i64 to i32
        %vec = arith.constant 241 : i32
        llvm.call @lapic_ipi(%a32, %vec) : (i32, i32) -> ()
      }
    }
    return
  }

}
