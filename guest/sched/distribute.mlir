// Scheduler distribution layer (sched/distribute.mlir): per-CPU
// work-stealing deques, admission into the run queue, deque and run-queue
// stealing and the tick's balance pull.
//
// Distribution (spec 5.1, 5.3, 21 "Chase-Lev-family deque").  Each CPU owns
// a work-stealing deque (sched/deque.mlir: Chase & Lev, SPAA 2005, in the
// C11 formulation of Le, Pop, Cohen & Zappa Nardelli, PPoPP 2013).  Newly
// spawned and newly woken I/O and batch tasks, and ready I/O and batch
// continuation frames (sched/continuation.mlir), are pushed onto the deque
// of the CPU that spawned or woke them; interactive and deadline tasks go
// straight to a run queue (latency).  The deque is the cross-CPU layer in
// front of the run queues, never a second policy:
// - the owner admits deque items into its EEVDF queue, each task at the
//   queue's average V plus the lag debt it carried (lag 0 for a new task;
//   a woken one keeps only a positive debt, exactly the wake rule of a
//   local wake-up).  A requested reschedule (wake-up, remote kick, tick) or
//   a preemption admits the deque from the newest item down, and EEVDF
//   decides; the tick requests one whenever the deque is non-empty.  A
//   spawned child is lazy (work-first, Frigo, Leiserson & Randall, PLDI
//   1998; Blumofe & Leiserson, JACM 1999): it stays on its parent's deque,
//   where the parent's join takes it back by handoff, until it is stolen,
//   its CPU would otherwise idle, or it has waited LAZY_ADMIT_NS (the
//   batch slice), so admission stops at the first younger lazy child.
//   Fork/join thus runs depth-first with live tasks bounded by the
//   recursion depth per CPU plus what thieves took, instead of every
//   reschedule turning the spawn tree into hundreds of queued tasks (each
//   holding a 64 KiB stack), while a child its parent never joins (and
//   every item below it) still waits at most one slice plus one tick, so
//   EEVDF/EDF fairness holds.  A woken task or a frame is admitted at once.
//   A yield (sched_yield) admits the whole deque, lazy children included,
//   so a task that yields while it waits for a child it spawned lets the
//   child run on its own CPU instead of only by a thief.
//   A plain block, exit or handoff return takes only the newest item, lazy
//   or not, and only when the queue would otherwise idle (depth-first);
// - an idle CPU steals the oldest item (the top: in divide and conquer the
//   coarsest piece) from the deques in topology order (sched/topology.mlir:
//   SMT sibling, LLC, package, then NUMA distance), first from the CPU
//   running the child its last joiner waits for (leapfrogging, Wagner &
//   Calder 1993), and only then falls back to taking a task from a run
//   queue (persistent imbalance; the tick's balance pull is the slow
//   timescale, spec 5.3 "two timescales").
// Deque arrays are reclaimed through RCU; owner operations run with
// interrupts disabled on the owning CPU, steals inside the idle loop with
// interrupts disabled (an RCU read-side section under QSBR).
//
// Coarse batches from sampled victims (spec 5.3, 26.5, 38.4).  A thief
// first probes the leapfrog victim, then samples two of its STEAL_NEAR (4)
// nearest CPUs in topology order and takes from the fuller deque (the
// power of two choices, Mitzenmacher, IEEE TPDS 2001), and then searches
// guided by per-node masks (below).  A steal takes half of the victim's
// deque, at least one and at most STEAL_BATCH (8) items (steal-half, Hendler &
// Shavit, "Non-blocking steal-half work queues", PODC 2002), each a
// separate Chase-Lev steal from the top, so the coarsest pieces move and
// one search serves several later scheduling turns; a run-queue steal
// likewise moves up to half the imbalance, at most 4 tasks.  @rq::@steals
// and @rq::@stolen count both, @rq::@steal_fails the idle searches
// (sched_try_steal) that found nothing in any deque or run queue, the
// failed-steal count of work-stealing runtimes (sched_cpu_stat).  The sampling generator is
// the TSC mixed by a Fibonacci multiply; it only spreads probes.
//
// Per-node stealable work (spec 39.5; the hierarchical victim selection
// of NUMA-aware work stealing: steal locally first and cross a node only
// toward one that has work, Olivier et al., "OpenMP task scheduling
// strategies for multicore NUMA systems", IJHPCA 2012; Linux's
// find_busiest_group picks a group before a queue).  A deque is listed
// (@deque::@listed) from the push that finds it unlisted until its owner
// sees it empty (sched_dq_settle: at its tick, after admitting the whole
// deque on a requested reschedule and when it starts a search, all with
// interrupts off, so a listing never races the owner's own push);
// @node_work marks the listed deques of each NUMA node (one cache line
// per node).  Only the owner pushes and lists, so every
// non-empty deque is listed; a listed one may have been emptied by thieves
// or a join since (a stale listing costs one probe until the next tick).
// The listing costs an atomic OR on the node's line only when an
// unlisted deque gets work, not per push: a spawn/join loop that keeps
// its deque busy stays listed.  After the sampled probes a thief walks its
// steal order (nearest nodes first) and probes only listed deques of nodes
// whose mask is non-zero, counting a listed deque it finds empty in
// @rq::@steal_empty; when no node lists anything it probes no deque at
// all (O(nodes) instead of O(CPUs) remote cache lines).  The idle protocol
// checks the listed deques the same way before halting
// (sched_work_listed): a publisher lists before it reads the idle mask,
// so one of the two sees the other.
//
// Queue delay (spec 5.3 "preserve cache affinity until measured queue
// delay exceeds the migration cost", 5.4, 32.2).  Every enqueue stamps the
// task (@task::@enq_at) and every pick folds pick time - stamp into the
// CPU's EWMA @rq::@qdelay (weight 1/8; picking idle folds in 0), so an
// idle or lightly loaded CPU reads near zero.  The migration cost of a CPU
// at topology level L (sched/topology.mlir) is MIG_BASE_NS << L: 50 us for
// an SMT sibling up to 800 us across NUMA nodes.  The tick's balance pull
// moves a task only when the victim's queue is longer (by 2, 3 across
// nodes, as before) and its delay exceeds that cost, or when it is longer
// at all and its delay exceeds ours by twice that cost; a woken
// interactive task leaves a busy CPU whose delay exceeds the shared-cache
// cost for an idle CPU in its last-level cache, preferring a whole idle
// core (both SMT siblings idle: latency-sensitive work on an otherwise
// lightly loaded physical core).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @steal_order(i64, i64) -> i64
  llvm.func @steal_nearest(i64, i64) -> i64
  llvm.func @sched_victim(i64, i64) -> i64
  llvm.func @topology_level(i64, i64) -> i64
  llvm.func @deque_push(!llvm.ptr, i64) -> i1
  llvm.func @deque_take(!llvm.ptr) -> i64
  llvm.func @deque_peek(!llvm.ptr) -> i64
  llvm.func @deque_steal(!llvm.ptr) -> i64
  llvm.func @deque_size(!llvm.ptr) -> i64
  llvm.func @work_frame_run_local(!llvm.ptr)
  llvm.func @kvm_vcpu_preempted(i64) -> i1
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_cpu_node(i64) -> i64
  func.func private @sched_lag_in(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @sched_eq_remove(!llvm.ptr, !llvm.ptr)
  func.func private @sched_eq_movable(!llvm.ptr) -> !llvm.ptr
  func.func private @sched_need_resched_ptr() -> !llvm.ptr
  func.func private @sched_kick_idle()
  func.func private @sched_queued(!llvm.ptr) -> i64
  func.func private @sched_tick_restart(i64)
  func.func private @sched_kick(i64)
  func.func private @sched_place(!llvm.ptr, i64, i1)
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @clock_coarse_ns() -> i64

  // Work-stealing deque per CPU (24 words = 3 cache lines each; all-zero
  // is an empty deque).
  llvm.mlir.global internal @deques(dense<0> : tensor<1536xi64>) {alignment = 64 : i64} : !llvm.array<1536 x i64>
  // Listed deques per NUMA node: MAX_NODES lines of 8 words.
  llvm.mlir.global internal @node_work(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global external @acpi_numa_nodes() : i64

  // Admission from this CPU's deque before a switch, outside the run-queue
  // lock (admitting a frame may wake its executor task).  On a requested
  // reschedule (a wake-up, the tick, a remote kick) or when the current
  // task stays runnable (preemption, yield) everything is admitted and
  // EEVDF decides.  On a plain block, exit or handoff return only an empty
  // queue takes the newest item (depth-first), so a joiner's next child
  // stays on the deque for its handoff and the rest stays stealable.
  func.func @sched_admit_local(%cpu: i64, %rq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    %nr = llvm.load %nrp : !llvm.ptr -> i64
    %want = arith.cmpi ne, %nr, %c0 : i64
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cr = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %idlep = layout.addr %rq, @rq::@idle : !llvm.ptr
    %idle = llvm.load %idlep : !llvm.ptr -> !llvm.ptr
    %isidle = llvm.icmp "eq" %cr, %idle : !llvm.ptr
    %st = layout.load %cr, @task::@state : !llvm.ptr -> i64
    %running = arith.cmpi eq, %st, %c1 : i64
    %true = arith.constant true
    %task = arith.xori %isidle, %true : i1
    %stays = arith.andi %running, %task : i1
    %all = arith.ori %want, %stays : i1
    scf.if %all {
      func.call @drain(%cpu) : (i64) -> ()
      // Admitted to the last item: not stealable work any more.
      func.call @sched_dq_settle(%cpu) : (i64) -> ()
    } else {
      %n = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
      %edf = layout.addr %rq, @rq::@edf : !llvm.ptr
      %e = llvm.load %edf : !llvm.ptr -> !llvm.ptr
      %en.z = llvm.mlir.zero : !llvm.ptr
      %en = llvm.icmp "eq" %e, %en.z : !llvm.ptr
      %q0 = arith.cmpi eq, %n, %c0 : i64
      %empty = arith.andi %q0, %en : i1
      scf.if %empty {
        %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
        %k = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
        %some = arith.cmpi ne, %k, %c0 : i64
        scf.if %some {
          %x = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
          %got = arith.cmpi ne, %x, %c0 : i64
          scf.if %got {
            func.call @run_item(%x) : (i64) -> ()
          }
        }
      }
    }
    return
  }

  // A yield on this CPU: admits every item of its deque, lazy children
  // included (a task yielding in a loop may wait for a child it spawned,
  // which would otherwise stay on the deque until LAZY_ADMIT_NS or a
  // thief), then settles the deque.  Interrupts disabled.  O(items).
  func.func @sched_admit_all_local(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    scf.while : () -> () {
      %x = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
      %got = arith.cmpi ne, %x, %c0 : i64
      scf.if %got {
        func.call @run_item(%x) : (i64) -> ()
      }
      scf.condition(%got)
    } do {
      scf.yield
    }
    func.call @sched_dq_settle(%cpu) : (i64) -> ()
    return
  }

  //===-- deques, admission, stealing ---------------------------------------===//

  func.func @sched_dq(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @deques : !llvm.ptr
    %sz = layout.size @deque
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Admits task t from a deque into this CPU's queue at V + its debt
  // (sched/task.mlir sched_place; an offline CPU's items go to an online
  // one).  Interrupts disabled.
  func.func private @admit(%t: !llvm.ptr) {
    %cpu = llvm.call @cpu_id() : () -> i64
    %f = arith.constant false
    func.call @sched_place(%t, %cpu, %f) : (!llvm.ptr, i64, i1) -> ()
    return
  }

  // Runs a deque item on this CPU: a task (bit 1 set: lazy, a spawned
  // child) joins the run queue, a frame (bit 0 set) this CPU's executor for
  // its class.  Interrupts disabled.
  func.func @sched_run_item(%x: i64) {
    func.call @run_item(%x) : (i64) -> ()
    return
  }
  func.func private @run_item(%x: i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %tag = arith.andi %x, %c1 : i64
    %isframe = arith.cmpi ne, %tag, %c0 : i64
    scf.if %isframe {
      %fi = arith.subi %x, %c1 : i64
      %f = llvm.inttoptr %fi : i64 to !llvm.ptr
      llvm.call @work_frame_run_local(%f) : (!llvm.ptr) -> ()
    } else {
      %lazy = arith.constant 2 : i64
      %ti = arith.andi %x, %lazy : i64
      %tx = arith.xori %x, %ti : i64
      %t = llvm.inttoptr %tx : i64 to !llvm.ptr
      func.call @admit(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // True for a lazy child (bit 1) published less than LAZY_ADMIT_NS before
  // `now` (its @task::@enq_at stamp).
  func.func private @young(%x: i64, %now: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %tag = arith.andi %x, %c2 : i64
    %lazy = arith.cmpi ne, %tag, %c0 : i64
    %r = scf.if %lazy -> (i1) {
      %ti = arith.xori %x, %c2 : i64
      %t = llvm.inttoptr %ti : i64 to !llvm.ptr
      %at = layout.load %t, @task::@enq_at : !llvm.ptr -> i64
      %age = arith.subi %now, %at : i64
      %bound = layout.constant @LAZY_ADMIT_NS
      %y = arith.cmpi slt, %age, %bound : i64
      scf.yield %y : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Admits this CPU's deque newest first, up to the first lazy child
  // younger than LAZY_ADMIT_NS (see the header).  Only the owner pushes, so
  // an empty-looking deque is empty and costs no fence.  O(admitted).
  func.func private @drain(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %n = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      %now = llvm.call @clock_coarse_ns() : () -> i64
      scf.while : () -> () {
        %p = llvm.call @deque_peek(%q) : (!llvm.ptr) -> i64
        %any = arith.cmpi ne, %p, %c0 : i64
        %go = scf.if %any -> (i1) {
          %y = func.call @young(%p, %now) : (i64, i64) -> i1
          %t = arith.constant true
          %old = arith.xori %y, %t : i1
          %x = scf.if %old -> (i64) {
            %v = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %c0 : i64
          }
          %got = arith.cmpi ne, %x, %c0 : i64
          scf.if %got {
            func.call @run_item(%x) : (i64) -> ()
          }
          scf.yield %got : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%go)
      } do {
        scf.yield
      }
    }
    return
  }

  // Pushes item x (task, or frame | 1) onto this CPU's deque; when the
  // deque cannot grow, or this CPU is offline (sched/hotplug.mlir: nobody
  // steals from it), it is run at once: a task is placed on an online CPU,
  // a frame queued on this CPU's executor task, which runs elsewhere.  `resched` (wake-ups)
  // asks this CPU to admit it at its next interrupt and always looks for
  // an idle thief.  `offer` (a fork/join group's child: a lazily split
  // parallel_for half, a parallel kernel's piece) always looks for one
  // too: its parent goes on with its own share and joins only at the end,
  // so the child is there for another CPU, and a halted idle CPU takes no
  // tick that would find it (Linux likewise wakes an idle CPU for a new
  // task, wake_up_new_task -> select_task_rq).  A plain spawn looks only
  // once the deque holds two items: a lone child is most likely joined by
  // its parent right away (handoff), and waking a CPU for it would cost an
  // IPI and a failed search.
  func.func @sched_publish(%x: i64, %resched: i1, %offer: i1) {
    %c2 = arith.constant 2 : i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %online = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
    %ok = scf.if %online -> (i1) {
      %p = llvm.call @deque_push(%q, %x) : (!llvm.ptr, i64) -> i1
      scf.yield %p : i1
    } else {
      %nf = arith.constant false
      scf.yield %nf : i1
    }
    scf.if %ok {
      func.call @dq_list(%cpu, %q) : (i64, !llvm.ptr) -> ()
    } else {
      func.call @run_item(%x) : (i64) -> ()
    }
    scf.if %resched {
      %c1 = arith.constant 1 : i64
      %nr = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
      llvm.store %c1, %nr : i64, !llvm.ptr
    }
    // Admission waits at most one tick: restart a stopped one.
    func.call @sched_tick_restart(%cpu) : (i64) -> ()
    %k = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    %slack = arith.cmpi uge, %k, %c2 : i64
    %want = arith.ori %resched, %offer : i1
    %kick = arith.ori %want, %slack : i1
    native.irq_restore %fl
    scf.if %kick {
      func.call @sched_kick_idle() : () -> ()
    }
    return
  }

  // continuation.mlir: publish a queued I/O or batch frame.
  func.func @sched_publish_frame(%f: !llvm.ptr, %resched: i1) {
    %fi = llvm.ptrtoint %f : !llvm.ptr to i64
    %c1 = arith.constant 1 : i64
    %x = arith.ori %fi, %c1 : i64
    %no = arith.constant false
    func.call @sched_publish(%x, %resched, %no) : (i64, i1, i1) -> ()
    return
  }

  // Oldest item of `victim`'s deque, retrying lost races a few times; 0
  // when there is none.  Interrupts disabled (RCU read side).
  func.func private @steal_one(%victim: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %abort = arith.constant -1 : i64
    %q = func.call @sched_dq(%victim) : (i64) -> !llvm.ptr
    %r:2 = scf.while (%k = %c0, %x = %abort) : (i64, i64) -> (i64, i64) {
      %lost = arith.cmpi eq, %x, %abort : i64
      %left = arith.cmpi ult, %k, %c16 : i64
      %go = arith.andi %lost, %left : i1
      scf.condition(%go) %k, %x : i64, i64
    } do {
    ^bb0(%k: i64, %x: i64):
      %y = llvm.call @deque_steal(%q) : (!llvm.ptr) -> i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %y : i64, i64
    }
    %failed = arith.cmpi eq, %r#1, %abort : i64
    %v = arith.select %failed, %c0, %r#1 : i64
    return %v : i64
  }

  // Steals one deque item for this CPU: from the leapfrog victim first,
  // then a near sample, then node-guided.  Returns (stolen, victim).
  func.func private @steal_deques(%me: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %f = arith.constant false
    %true = arith.constant true
    %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
    %hp = layout.addr %rq, @rq::@leapfrog : !llvm.ptr
    %h = llvm.load %hp : !llvm.ptr -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %hv = arith.subi %h, %c1 : i64
    %hset = arith.cmpi ne, %h, %c0 : i64
    %notme = arith.cmpi ne, %hv, %me : i64
    %inr = arith.cmpi ult, %hv, %n : i64
    %h1 = arith.andi %hset, %notme : i1
    %usable = arith.andi %h1, %inr : i1
    %first = scf.if %usable -> (i1) {
      %k = func.call @steal_batch(%hv) : (i64) -> i64
      %got = arith.cmpi ne, %k, %c0 : i64
      scf.if %got {
      } else {
        llvm.store %c0, %hp : i64, !llvm.ptr
      }
      scf.yield %got : i1
    } else {
      scf.yield %f : i1
    }
    // Then two samples near, then the listed deques in steal order.
    %others = arith.subi %n, %c1 : i64
    %nearc = layout.constant @STEAL_NEAR
    %near = arith.minsi %nearc, %others : i64
    %s1:2 = scf.if %first -> (i1, i64) {
      scf.yield %true, %hv : i1, i64
    } else {
      %a:2 = func.call @steal_sampled(%me, %near) : (i64, i64) -> (i1, i64)
      scf.yield %a#0, %a#1 : i1, i64
    }
    %res:2 = scf.if %s1#0 -> (i1, i64) {
      scf.yield %s1#0, %s1#1 : i1, i64
    } else {
      %r:2 = func.call @steal_guided(%me) : (i64) -> (i1, i64)
      scf.yield %r#0, %r#1 : i1, i64
    }
    return %res#0, %res#1 : i1, i64
  }

  //===-- per-node stealable work ---------------------------------------------===//

  // NUMA nodes in use: acpi_numa_nodes, at least 1, at most MAX_NODES.
  func.func private @nodes() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    %mx = layout.constant @MAX_NODES
    %lo = arith.maxsi %v, %c1 : i64
    %r = arith.minsi %lo, %mx : i64
    return %r : i64
  }

  func.func private @work_mask_ptr(%node: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %g = llvm.mlir.addressof @node_work : !llvm.ptr
    %o = arith.muli %node, %c8 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @work_mask(%node: i64) -> i64 {
    %p = func.call @work_mask_ptr(%node) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @sched_node_work(%node: i64) -> i64 {
    %mask = func.call @work_mask(%node) : (i64) -> i64
    %count = llvm.intr.ctpop(%mask) : (i64) -> i64
    return %count : i64
  }

  func.func private @dq_list(%cpu: i64, %q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %l = layout.load %q, @deque::@listed : !llvm.ptr -> i64
    %un = arith.cmpi eq, %l, %c0 : i64
    scf.if %un {
      layout.store %c1, %q, @deque::@listed atomic release : i64, !llvm.ptr
      %node = func.call @sched_cpu_node(%cpu) : (i64) -> i64
      %p = func.call @work_mask_ptr(%node) : (i64) -> !llvm.ptr
      %bit = arith.shli %c1, %cpu : i64
      %o = llvm.atomicrmw _or %p, %bit seq_cst : !llvm.ptr, i64
    }
    return
  }

  // Unlists `cpu`'s deque if it is empty (its owner, interrupts off: no
  // push can intervene, and thieves only take).
  func.func @sched_dq_settle(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %l = layout.load %q, @deque::@listed : !llvm.ptr -> i64
    %on = arith.cmpi ne, %l, %c0 : i64
    scf.if %on {
      %k = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
      %empty = arith.cmpi eq, %k, %c0 : i64
      scf.if %empty {
        layout.store %c0, %q, @deque::@listed atomic release : i64, !llvm.ptr
        %node = func.call @sched_cpu_node(%cpu) : (i64) -> i64
        %p = func.call @work_mask_ptr(%node) : (i64) -> !llvm.ptr
        %neg = arith.constant -1 : i64
        %bit = arith.shli %c1, %cpu : i64
        %keep = arith.xori %bit, %neg : i64
        %o = llvm.atomicrmw _and %p, %keep seq_cst : !llvm.ptr, i64
      }
    }
    return
  }

  func.func private @listed_mask() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nn = func.call @nodes() : () -> i64
    %all = scf.for %node = %c0 to %nn step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %w = func.call @work_mask(%node) : (i64) -> i64
      %a1 = arith.ori %a, %w : i64
      scf.yield %a1 : i64
    }
    return %all : i64
  }

  func.func private @steal_guided(%me: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %mask = func.call @listed_mask() : () -> i64
    %bit = arith.shli %c1, %me : i64
    %other = arith.xori %bit, %neg : i64
    %initial = arith.andi %mask, %other : i64
    %r:3 = scf.while (%left = %initial, %victim = %neg, %empty = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ne, %left, %c0 : i64
      %miss = arith.cmpi eq, %victim, %neg : i64
      %go = arith.andi %more, %miss : i1
      scf.condition(%go) %left, %victim, %empty : i64, i64, i64
    } do {
    ^bb0(%left: i64, %victim: i64, %empty: i64):
      %v = llvm.call @steal_nearest(%me, %left) : (i64, i64) -> i64
      %vb = arith.shli %c1, %v : i64
      %next = arith.xori %left, %vb : i64
      %on = llvm.call @sched_cpu_online(%v) : (i64) -> i1
      %s:2 = scf.if %on -> (i64, i64) {
        %k = func.call @steal_batch(%v) : (i64) -> i64
        %got = arith.cmpi ne, %k, %c0 : i64
        %taken = arith.select %got, %v, %neg : i64
        %inc = arith.addi %empty, %c1 : i64
        %e = arith.select %got, %empty, %inc : i64
        scf.yield %taken, %e : i64, i64
      } else {
        scf.yield %neg, %empty : i64, i64
      }
      scf.yield %next, %s#0, %s#1 : i64, i64, i64
    }
    %some = arith.cmpi ne, %r#2, %c0 : i64
    scf.if %some {
      %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
      %se = layout.load %rq, @rq::@steal_empty : !llvm.ptr -> i64
      %se1 = arith.addi %se, %r#2 : i64
      layout.store %se1, %rq, @rq::@steal_empty atomic monotonic : i64, !llvm.ptr
    }
    %found = arith.cmpi ne, %r#1, %neg : i64
    return %found, %r#1 : i1, i64
  }

  func.func @sched_work_listed() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %true = arith.constant true
    %initial = func.call @listed_mask() : () -> i64
    %r:2 = scf.while (%mask = %initial, %found = %f) : (i64, i1) -> (i64, i1) {
      %some = arith.cmpi ne, %mask, %c0 : i64
      %need = arith.xori %found, %true : i1
      %go = arith.andi %some, %need : i1
      scf.condition(%go) %mask, %found : i64, i1
    } do {
    ^bb0(%mask: i64, %found: i1):
      %v = math.cttz %mask : i64
      %k = func.call @dq_size_of(%v) : (i64) -> i64
      %nz = arith.cmpi ne, %k, %c0 : i64
      %dec = arith.subi %mask, %c1 : i64
      %next = arith.andi %mask, %dec : i64
      scf.yield %next, %nz : i64, i1
    }
    return %r#1 : i1
  }

  //===-- idle, stealing, tick -------------------------------------------------===//

  // Takes one queued task from `victim` and queues it here, keeping its lag
  // relative to each queue's average vruntime.  Returns true on success.
  func.func private @steal_from(%victim: i64, %me: i64) -> i1 {
    %vrq = func.call @sched_rq(%victim) : (i64) -> !llvm.ptr
    llvm.call @ticket_lock(%vrq) : (!llvm.ptr) -> ()
    // A task still saving its registers on its old CPU cannot move yet,
    // a pinned one never moves, and one that only prefers its CPU (@pin <
    // 0) moves only while that CPU is busy (idle capacity is lent to it; an
    // idle preferred CPU runs it itself): sched/eevdf.mlir sched_eq_movable.
    %t = func.call @sched_eq_movable(%vrq) : (!llvm.ptr) -> !llvm.ptr
    %zr = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %t, %zr : !llvm.ptr
    scf.if %has {
      %curp = layout.addr %vrq, @rq::@current : !llvm.ptr
      %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
      %lag = func.call @sched_lag_in(%vrq, %cur, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      func.call @sched_eq_remove(%vrq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %lag, %t, @task::@vruntime : i64, !llvm.ptr
    }
    llvm.call @ticket_unlock(%vrq) : (!llvm.ptr) -> ()
    scf.if %has {
      %f = arith.constant false
      func.call @sched_place(%t, %me, %f) : (!llvm.ptr, i64, i1) -> ()
    }
    return %has : i1
  }

  // Finds work for idle CPU `me`: a deque item (leapfrog victim, a near
  // sample, then the listed deques of nodes with work in topology order),
  // else a queued task from the nearest run queue.
  // Returns (found, deque victim or -1).
  func.func @sched_try_steal(%me: i64) -> (i1, i64) {
    %neg = arith.constant -1 : i64
    // This CPU searches: its own deque is empty unless an interrupt
    // published since; stop counting it.
    func.call @sched_dq_settle(%me) : (i64) -> ()
    %d:2 = func.call @steal_deques(%me) : (i64) -> (i1, i64)
    %res:2 = scf.if %d#0 -> (i1, i64) {
      scf.yield %d#0, %d#1 : i1, i64
    } else {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg : !llvm.ptr -> i64
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %f = arith.constant false
      %got:2 = scf.while (%i = %c0, %g = %f) : (i64, i1) -> (i64, i1) {
        %true = arith.constant true
        %more = arith.cmpi ult, %i, %n : i64
        %need = arith.xori %g, %true : i1
        %go = arith.andi %more, %need : i1
        scf.condition(%go) %i, %g : i64, i1
      } do {
      ^bb0(%i: i64, %g: i1):
        %v = llvm.call @sched_victim(%me, %i) : (i64, i64) -> i64
        %valid = arith.cmpi ne, %v, %neg : i64
        %hit = scf.if %valid -> (i1) {
          %ok = func.call @steal_rq_batch(%v, %me) : (i64, i64) -> i1
          scf.yield %ok : i1
        } else {
          scf.yield %f : i1
        }
        %next = arith.addi %i, %c1 : i64
        scf.yield %next, %hit : i64, i1
      }
      scf.yield %got#1, %neg : i1, i64
    }
    // Only `me` writes its counter (its idle loop, interrupts off).
    %found = arith.constant true
    %failed = arith.xori %res#0, %found : i1
    scf.if %failed {
      %c1f = arith.constant 1 : i64
      %rqm = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
      %sf = layout.load %rqm, @rq::@steal_fails : !llvm.ptr -> i64
      %sf1 = arith.addi %sf, %c1f : i64
      layout.store %sf1, %rqm, @rq::@steal_fails atomic monotonic : i64, !llvm.ptr
    }
    return %res#0, %res#1 : i1, i64
  }

  // Periodic balancing (every tick): pull one task from the nearest CPU
  // whose queue is at least two longer than ours (three across NUMA
  // nodes, where the task leaves its memory behind) and whose queue delay
  // exceeds the migration cost, or whose queue is longer and whose delay
  // exceeds ours by twice that cost (see Queue delay above).  Counts are
  // read without locks; steal_from rechecks under the victim's lock.
  func.func @sched_balance(%me: i64) {
    %true_b = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
    %mine = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %f = arith.constant false
    %done = scf.for %i = %c0 to %n step %c1 iter_args(%d = %f) -> (i1) : i64 {
      %r = scf.if %d -> (i1) {
        scf.yield %d : i1
      } else {
        %v = llvm.call @sched_victim(%me, %i) : (i64, i64) -> i64
        %neg = arith.constant -1 : i64
        %valid = arith.cmpi ne, %v, %neg : i64
        %r2 = scf.if %valid -> (i1) {
          %vrq = func.call @sched_rq(%v) : (i64) -> !llvm.ptr
          %theirs = func.call @sched_queued(%vrq) : (!llvm.ptr) -> i64
          %lvl = llvm.call @topology_level(%me, %v) : (i64, i64) -> i64
          %remote = arith.cmpi eq, %lvl, %c4 : i64
          %extra = arith.extui %remote : i1 to i64
          %m2 = arith.addi %mine, %c2 : i64
          %need = arith.addi %m2, %extra : i64
          %longer = arith.cmpi sge, %theirs, %need : i64
          %cost = func.call @mig_cost(%me, %v) : (i64, i64) -> i64
          %tq = layout.load %vrq, @rq::@qdelay atomic monotonic : !llvm.ptr -> i64
          %mq = layout.load %rq, @rq::@qdelay atomic monotonic : !llvm.ptr -> i64
          %slow = arith.cmpi sge, %tq, %cost : i64
          %pull0 = arith.andi %longer, %slow : i1
          %gap = arith.subi %tq, %mq : i64
          %cost2 = arith.addi %cost, %cost : i64
          %worse = arith.cmpi sge, %gap, %cost2 : i64
          %more = arith.cmpi sgt, %theirs, %mine : i64
          %pull1 = arith.andi %more, %worse : i1
          %busy0 = arith.ori %pull0, %pull1 : i1
          // Work queued behind a vCPU the host descheduled waits for the
          // host: take it as soon as this CPU has nothing queued.
          %pre = llvm.call @kvm_vcpu_preempted(%v) : (i64) -> i1
          %some = arith.cmpi sge, %theirs, %c1 : i64
          %idle = arith.cmpi eq, %mine, %c0 : i64
          %p1 = arith.andi %pre, %some : i1
          %p2 = arith.andi %p1, %idle : i1
          %busy = arith.ori %busy0, %p2 : i1
          %r3 = scf.if %busy -> (i1) {
            %ok = func.call @steal_from(%v, %me) : (i64, i64) -> i1
            scf.yield %ok : i1
          } else {
            scf.yield %f : i1
          }
          scf.yield %r3 : i1
        } else {
          scf.yield %f : i1
        }
        scf.yield %r2 : i1
      }
      scf.yield %r : i1
    }
    // The pulled task waits for this CPU's next switch: request one now, or
    // an idle CPU would poll and halt past it until its next tick.
    scf.if %done {
      func.call @sched_kick(%me) : (i64) -> ()
    }
    // Tick-stopped CPUs run no pull of their own: when this queue holds
    // work, wake the nearest idle one to steal it, or push a task to the
    // nearest busy one whose queue is empty (sched/idle.mlir Tickless).
    %now = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
    %spare = arith.cmpi sge, %now, %c1 : i64
    %two = arith.cmpi sge, %now, %c2 : i64
    scf.if %spare {
      %pushed = scf.for %i = %c0 to %n step %c1 iter_args(%d = %f) -> (i1) : i64 {
        %r = scf.if %d -> (i1) {
          scf.yield %d : i1
        } else {
          %v = llvm.call @sched_victim(%me, %i) : (i64, i64) -> i64
          %neg = arith.constant -1 : i64
          %valid = arith.cmpi ne, %v, %neg : i64
          %r2 = scf.if %valid -> (i1) {
            %vrq = func.call @sched_rq(%v) : (i64) -> !llvm.ptr
            %ts = layout.load %vrq, @rq::@tick_stopped atomic monotonic : !llvm.ptr -> i64
            %stopped = arith.cmpi ne, %ts, %c0 : i64
            %blk = work.percpu_ref_of %v, @percpu::@self
            %vidle = layout.load %blk, @percpu::@idle atomic acquire : !llvm.ptr -> i64
            %isidle = arith.cmpi ne, %vidle, %c0 : i64
            %theirs = func.call @sched_queued(%vrq) : (!llvm.ptr) -> i64
            %empty = arith.cmpi eq, %theirs, %c0 : i64
            %wake = arith.andi %stopped, %isidle : i1
            %busy = arith.xori %isidle, %true_b : i1
            %p0 = arith.andi %stopped, %busy : i1
            %p1 = arith.andi %p0, %empty : i1
            %push = arith.andi %p1, %two : i1
            scf.if %wake {
              func.call @sched_kick(%v) : (i64) -> ()
            }
            %moved = scf.if %push -> (i1) {
              // sched_place kicks v.
              %ok = func.call @steal_from(%me, %v) : (i64, i64) -> i1
              scf.yield %ok : i1
            } else {
              scf.yield %f : i1
            }
            %acted = arith.ori %wake, %moved : i1
            scf.yield %acted : i1
          } else {
            scf.yield %f : i1
          }
          scf.yield %r2 : i1
        }
        scf.yield %r : i1
      }
    }
    return
  }

  // Folds the queue delay of `next` (picked on rq, lock held) into
  // @rq::@qdelay; picking the idle task folds in 0.  The coarse time was
  // refreshed by this switch's task-clock read.
  func.func @sched_note_delay(%rq: !llvm.ptr, %next: !llvm.ptr, %idle: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %isidle = llvm.icmp "eq" %next, %idle : !llvm.ptr
    %d = scf.if %isidle -> (i64) {
      scf.yield %c0 : i64
    } else {
      %now = llvm.call @clock_coarse_ns() : () -> i64
      %at = layout.load %next, @task::@enq_at : !llvm.ptr -> i64
      %w = arith.subi %now, %at : i64
      %w1 = arith.maxsi %w, %c0 : i64
      scf.yield %w1 : i64
    }
    %q = layout.load %rq, @rq::@qdelay : !llvm.ptr -> i64
    %diff = arith.subi %d, %q : i64
    %step = arith.divsi %diff, %c8 : i64
    %nq = arith.addi %q, %step : i64
    layout.store %nq, %rq, @rq::@qdelay atomic monotonic : i64, !llvm.ptr
    return
  }

  // Migration cost to `b` from `a`: MIG_BASE_NS << topology level.
  func.func private @mig_cost(%a: i64, %b: i64) -> i64 {
    %lvl = llvm.call @topology_level(%a, %b) : (i64, i64) -> i64
    %base = layout.constant @MIG_BASE_NS
    %c = arith.shli %base, %lvl : i64
    return %c : i64
  }

  func.func private @cpu_idle(%cpu: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %blk = work.percpu_ref_of %cpu, @percpu::@self
    %v = layout.load %blk, @percpu::@idle atomic acquire : !llvm.ptr -> i64
    %r = arith.cmpi ne, %v, %c0 : i64
    return %r : i1
  }

  // Wake placement for an unpinned interactive task last run on `prev`
  // (see Queue delay above): prev while it is idle or its delay is below
  // the shared-cache migration cost, else an idle CPU in its last-level
  // cache, a whole idle core first; prev when there is none.  O(CPUs),
  // stopping at the first whole idle core.
  func.func @sched_select_cpu(%prev: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %pidle = func.call @cpu_idle(%prev) : (i64) -> i1
    %prq = func.call @sched_rq(%prev) : (i64) -> !llvm.ptr
    %q = layout.load %prq, @rq::@qdelay atomic monotonic : !llvm.ptr -> i64
    %base = layout.constant @MIG_BASE_NS
    %llccost = arith.shli %base, %c1 : i64
    %short = arith.cmpi slt, %q, %llccost : i64
    %stay = arith.ori %pidle, %short : i1
    %r = scf.if %stay -> (i64) {
      scf.yield %prev : i64
    } else {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg : !llvm.ptr -> i64
      // In steal (topology) order until the first whole idle core, which
      // wins; the first idle CPU otherwise.
      %pick:3 = scf.while (%i = %c0, %any = %neg, %core = %neg) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ult, %i, %n : i64
        %open = arith.cmpi eq, %core, %neg : i64
        %go = arith.andi %more, %open : i1
        scf.condition(%go) %i, %any, %core : i64, i64, i64
      } do {
      ^bb0(%i: i64, %any: i64, %core: i64):
        %v = llvm.call @sched_victim(%prev, %i) : (i64, i64) -> i64
        %valid = arith.cmpi ne, %v, %neg : i64
        %res:2 = scf.if %valid -> (i64, i64) {
          %lvl = llvm.call @topology_level(%prev, %v) : (i64, i64) -> i64
          %inllc = arith.cmpi ule, %lvl, %c1 : i64
          %vidle = func.call @cpu_idle(%v) : (i64) -> i1
          %cand = arith.andi %inllc, %vidle : i1
          %res2:2 = scf.if %cand -> (i64, i64) {
            // The SMT sibling is v's first steal-order entry.
            %true_s = arith.constant true
            %s = llvm.call @steal_order(%v, %c0) : (i64, i64) -> i64
            %hass = arith.cmpi ne, %s, %neg : i64
            %sibidle = scf.if %hass -> (i1) {
              %sl = llvm.call @topology_level(%v, %s) : (i64, i64) -> i64
              %sib = arith.cmpi eq, %sl, %c0 : i64
              %si = func.call @cpu_idle(%s) : (i64) -> i1
              %notsib = arith.xori %sib, %true_s : i1
              %ok = arith.ori %notsib, %si : i1
              scf.yield %ok : i1
            } else {
              %t = arith.constant true
              scf.yield %t : i1
            }
            %noany = arith.cmpi eq, %any, %neg : i64
            %a1 = arith.select %noany, %v, %any : i64
            %nocore = arith.cmpi eq, %core, %neg : i64
            %takecore = arith.andi %nocore, %sibidle : i1
            %c2 = arith.select %takecore, %v, %core : i64
            scf.yield %a1, %c2 : i64, i64
          } else {
            scf.yield %any, %core : i64, i64
          }
          scf.yield %res2#0, %res2#1 : i64, i64
        } else {
          scf.yield %any, %core : i64, i64
        }
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %res#0, %res#1 : i64, i64, i64
      }
      %hascore = arith.cmpi ne, %pick#2, %neg : i64
      %hasany = arith.cmpi ne, %pick#1, %neg : i64
      %a = arith.select %hasany, %pick#1, %prev : i64
      %b = arith.select %hascore, %pick#2, %a : i64
      scf.yield %b : i64
    }
    return %r : i64
  }

  // Size of `cpu`'s deque; 0 for -1 (no CPU).
  func.func private @dq_size_of(%cpu: i64) -> i64 {
    %neg = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %none = arith.cmpi eq, %cpu, %neg : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %q = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
      %n = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Takes half of `victim`'s deque (at least one item, at most
  // STEAL_BATCH) and runs each item here; returns how many.  Interrupts
  // disabled (RCU read side).
  func.func private @steal_batch(%victim: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %q = func.call @sched_dq(%victim) : (i64) -> !llvm.ptr
    %size = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    %h0 = arith.addi %size, %c1 : i64
    %h = arith.divui %h0, %c2 : i64
    %cap = layout.constant @STEAL_BATCH
    %w0 = arith.minsi %h, %cap : i64
    %want = arith.maxsi %w0, %c1 : i64
    %k = scf.while (%n = %c0) : (i64) -> i64 {
      %left = arith.cmpi slt, %n, %want : i64
      %x = scf.if %left -> (i64) {
        %y = func.call @steal_one(%victim) : (i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %got = arith.cmpi ne, %x, %c0 : i64
      scf.if %got {
        func.call @run_item(%x) : (i64) -> ()
      }
      %n1 = arith.addi %n, %c1 : i64
      %nn = arith.select %got, %n1, %n : i64
      scf.condition(%got) %nn : i64
    } do {
    ^bb0(%n: i64):
      scf.yield %n : i64
    }
    %any = arith.cmpi ne, %k, %c0 : i64
    scf.if %any {
      %me = llvm.call @cpu_id() : () -> i64
      %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
      %s = layout.load %rq, @rq::@steals : !llvm.ptr -> i64
      %s1 = arith.addi %s, %c1 : i64
      layout.store %s1, %rq, @rq::@steals atomic monotonic : i64, !llvm.ptr
      %t = layout.load %rq, @rq::@stolen : !llvm.ptr -> i64
      %t1 = arith.addi %t, %k : i64
      layout.store %t1, %rq, @rq::@stolen atomic monotonic : i64, !llvm.ptr
    }
    return %k : i64
  }

  // Samples two CPUs among the first `span` of me's steal order and steals
  // a batch from the fuller deque; returns (stolen, victim).
  func.func private @steal_sampled(%me: i64, %span: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %neg = arith.constant -1 : i64
    %f = arith.constant false
    %none = arith.cmpi sle, %span, %c0 : i64
    %r:2 = scf.if %none -> (i1, i64) {
      scf.yield %f, %neg : i1, i64
    } else {
      %tsc = native.rdtsc
      %phi = arith.constant -7046029254386353131 : i64
      %h = arith.muli %tsc, %phi : i64
      %c32 = arith.constant 32 : i64
      %hi = arith.shrui %h, %c32 : i64
      %i1 = arith.remui %hi, %span : i64
      %hj = arith.shrui %hi, %c16 : i64
      %i2 = arith.remui %hj, %span : i64
      %v1 = llvm.call @sched_victim(%me, %i1) : (i64, i64) -> i64
      %v2 = llvm.call @sched_victim(%me, %i2) : (i64, i64) -> i64
      %s1 = func.call @dq_size_of(%v1) : (i64) -> i64
      %s2 = func.call @dq_size_of(%v2) : (i64) -> i64
      %second = arith.cmpi sgt, %s2, %s1 : i64
      %v = arith.select %second, %v2, %v1 : i64
      %s = arith.maxsi %s1, %s2 : i64
      %some = arith.cmpi sgt, %s, %c0 : i64
      %got = scf.if %some -> (i1) {
        %k = func.call @steal_batch(%v) : (i64) -> i64
        %ok = arith.cmpi ne, %k, %c0 : i64
        scf.yield %ok : i1
      } else {
        scf.yield %f : i1
      }
      %vv = arith.select %got, %v, %neg : i64
      scf.yield %got, %vv : i1, i64
    }
    return %r#0, %r#1 : i1, i64
  }

  // Moves up to half of victim's surplus over this CPU (at most 4 tasks)
  // to this CPU's queue; true when at least one moved.
  func.func private @steal_rq_batch(%victim: i64, %me: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %first = func.call @steal_from(%victim, %me) : (i64, i64) -> i1
    scf.if %first {
      %vrq = func.call @sched_rq(%victim) : (i64) -> !llvm.ptr
      %rq = func.call @sched_rq(%me) : (i64) -> !llvm.ptr
      %k = scf.while (%n = %c1) : (i64) -> i64 {
        %theirs = func.call @sched_queued(%vrq) : (!llvm.ptr) -> i64
        %mine = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
        %surplus = arith.subi %theirs, %mine : i64
        %more = arith.cmpi sge, %surplus, %c2 : i64
        %room = arith.cmpi slt, %n, %c4 : i64
        %go = arith.andi %more, %room : i1
        %ok = scf.if %go -> (i1) {
          %s = func.call @steal_from(%victim, %me) : (i64, i64) -> i1
          scf.yield %s : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %n1 = arith.addi %n, %c1 : i64
        %nn = arith.select %ok, %n1, %n : i64
        scf.condition(%ok) %nn : i64
      } do {
      ^bb0(%n: i64):
        scf.yield %n : i64
      }
      %s = layout.load %rq, @rq::@steals : !llvm.ptr -> i64
      %s1 = arith.addi %s, %c1 : i64
      layout.store %s1, %rq, @rq::@steals atomic monotonic : i64, !llvm.ptr
      %t = layout.load %rq, @rq::@stolen : !llvm.ptr -> i64
      %t1 = arith.addi %t, %k : i64
      layout.store %t1, %rq, @rq::@stolen atomic monotonic : i64, !llvm.ptr
    }
    return %first : i1
  }
}
