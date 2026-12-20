// Urgency donation (spec 26.2, 32.3, 42.4, 6.5): a task that waits for
// another one lends it its urgency along the actual dependency, bounded in
// time, and the loan ends when the dependency does.
//
// Urgency is the EEVDF weight (sched/eevdf.mlir): interactive 2048, I/O
// 1536, batch 1024; a waiting deadline task lends URGENCY_DEADLINE (4096).
// A task's @weight is its effective weight max(@base_weight, @donated):
// a higher weight advances its vruntime more slowly and, through the slice
// of that weight (1, 2 or 4 ms), gives it an earlier virtual deadline, so
// EEVDF runs it sooner and longer: priority inheritance (Sha, Rajkumar &
// Lehoczky, "Priority Inheritance Protocols", IEEE TC 1990) expressed in
// EEVDF's terms, the eligibility rule still bounding its lag.  Reweighting
// a queued task removes and reinserts it (O(log n)); vruntime is kept.
// Deadline tasks are never reweighted (EDF orders them by deadline).
//
// Dependencies followed (sched_donate, at most DONATE_DEPTH = 8 steps,
// stopping at the first task already as urgent):
// - a mutex waiter -> the owner (sync/mutex.mlir; the caller holds the
//   mutex's lock, which keeps the owner alive);
// - a task in sched_join -> the joined child (@task::@blocked_on = child
//   | 1);
// - a task blocked in mutex_lock -> that mutex's owner.
// Weight and queue position are guarded by the task's owner run queue
// (@task::@owner: the run queue whose treap holds it or that runs it, set
// only under that queue's lock, sched/eevdf.mlir sched_own), not by its
// last CPU: a task taken off one queue and placed on another (steal,
// admission, wake-up or hotplug move) is reweighted under the queue it is
// actually in, never a stale one.  A task on no queue gets the loan
// recorded and applied when it is next placed.
// Each step reads the next edge under the current task's @pi_lock (which
// its own blocked_on changes take, so the edge and its target stay valid)
// and takes a mutex's lock only with a try-lock (the unlock path takes
// mutex lock -> pi_lock), so the walk cannot deadlock; at most two locks
// are held at once.  A delegation requester lends to the combiner through
// a hazard pointer (core/delegate.mlir).
//
// Bounds (spec 32.3 "urgency propagation carries a budget and stops when
// the dependency is resolved"): a donation lasts until the donor's
// dependency ends - mutex_unlock recomputes the owner's loan from the
// waiters of the mutexes it still holds (@task::@held), the end of a
// delegation combining run drops it - and in any case for at most
// BOOST_BUDGET_NS (10 ms) of the receiver's CPU time (sched_charge), so a
// stale donation cannot promote a task for good.
//
//   sched_urgency(t) -> urgency (max of @weight and a recorded loan)
//   sched_donate(t, u)       interrupts disabled; t kept alive by caller
//   sched_unboost()          the current task's loan, recomputed
module {
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @preempt_disable()
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @sched_eq_remove(!llvm.ptr, !llvm.ptr)
  func.func private @sched_enqueue(!llvm.ptr, !llvm.ptr)
  func.func private @sched_set_deadline(!llvm.ptr)

  // Effective urgency: a loan recorded on a task on no queue counts
  // before its next placement applies it to @weight.
  func.func @sched_urgency(%t: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %w0 = layout.load %t, @task::@weight atomic monotonic : !llvm.ptr -> i64
    %d = layout.load %t, @task::@donated atomic monotonic : !llvm.ptr -> i64
    %w = arith.maxsi %w0, %d : i64
    %dl = arith.cmpi eq, %cls, %c3 : i64
    %du = layout.constant @URGENCY_DEADLINE
    %u = arith.select %dl, %du, %w : i64
    return %u : i64
  }

  // Sets t's effective weight; rq is t's owner, locked: t runs there or
  // sits in its treap (deadline tasks are never reweighted).
  func.func private @reweight(%rq: !llvm.ptr, %t: !llvm.ptr, %w: i64) {
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %queued = llvm.icmp "ne" %cur, %t : !llvm.ptr
    scf.if %queued {
      func.call @sched_eq_remove(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    layout.store %w, %t, @task::@weight : i64, !llvm.ptr
    func.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
    scf.if %queued {
      func.call @sched_enqueue(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Locks t's owner (@task::@owner, sched/eevdf.mlir sched_own): the run
  // queue whose treap holds t or that runs it; t cannot leave it without
  // that lock.  Null, nothing locked, when t is on no queue.
  func.func private @lock_owner(%t: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %true = arith.constant true
    %rq = scf.while : () -> !llvm.ptr {
      %o = layout.load %t, @task::@owner atomic acquire : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %o, %z : !llvm.ptr
      %r:2 = scf.if %none -> (!llvm.ptr, i1) {
        scf.yield %z, %f : !llvm.ptr, i1
      } else {
        llvm.call @ticket_lock(%o) : (!llvm.ptr) -> ()
        %o2 = layout.load %t, @task::@owner atomic monotonic : !llvm.ptr -> !llvm.ptr
        %same = llvm.icmp "eq" %o2, %o : !llvm.ptr
        scf.if %same {
        } else {
          llvm.call @ticket_unlock(%o) : (!llvm.ptr) -> ()
        }
        %res = arith.select %same, %o, %z : !llvm.ptr
        %again = arith.xori %same, %true : i1
        scf.yield %res, %again : !llvm.ptr, i1
      }
      scf.condition(%r#1) %r#0 : !llvm.ptr
    } do {
    ^bb0(%x: !llvm.ptr):
      scf.yield
    }
    return %rq : !llvm.ptr
  }

  // Raises t to urgency u for one budget; true when it was less urgent.
  // A task with an owner is reweighted under the owner's lock.  A task on
  // no queue (blocked, on a deque, moving between CPUs) only records the
  // loan, which its next placement applies (sched_own); the loan store and
  // the owner re-read pair with sched_own's owner store and loan read
  // (Dekker), and a task placed meanwhile is raised under its new owner.
  func.func private @raise(%t: !llvm.ptr, %u: i64) -> i1 {
    %c3 = arith.constant 3 : i64
    %f = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %dl = arith.cmpi eq, %cls, %c3 : i64
    %r = scf.if %dl -> (i1) {
      scf.yield %f : i1
    } else {
      %res = scf.while (%acc = %f) : (i1) -> i1 {
        %rq = func.call @lock_owner(%t) : (!llvm.ptr) -> !llvm.ptr
        %owned = llvm.icmp "ne" %rq, %z : !llvm.ptr
        %o:2 = scf.if %owned -> (i1, i1) {
          %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
          %less = arith.cmpi sgt, %u, %w : i64
          scf.if %less {
            %d = layout.load %t, @task::@donated atomic monotonic : !llvm.ptr -> i64
            %nd = arith.maxsi %d, %u : i64
            layout.store %nd, %t, @task::@donated atomic monotonic : i64, !llvm.ptr
            %b = layout.constant @BOOST_BUDGET_NS
            layout.store %b, %t, @task::@boost_left atomic monotonic : i64, !llvm.ptr
            func.call @reweight(%rq, %t, %u) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
          scf.yield %less, %f : i1, i1
        } else {
          %d = layout.load %t, @task::@donated atomic monotonic : !llvm.ptr -> i64
          %bw = layout.load %t, @task::@base_weight : !llvm.ptr -> i64
          %cur = arith.maxsi %bw, %d : i64
          %less = arith.cmpi sgt, %u, %cur : i64
          %placed = scf.if %less -> (i1) {
            %b = layout.constant @BOOST_BUDGET_NS
            layout.store %b, %t, @task::@boost_left atomic monotonic : i64, !llvm.ptr
            %dp = layout.addr %t, @task::@donated : !llvm.ptr
            %old = llvm.atomicrmw max %dp, %u seq_cst : !llvm.ptr, i64
            %o3 = layout.load %t, @task::@owner atomic seq_cst : !llvm.ptr -> !llvm.ptr
            %p = llvm.icmp "ne" %o3, %z : !llvm.ptr
            scf.yield %p : i1
          } else {
            scf.yield %f : i1
          }
          scf.yield %less, %placed : i1, i1
        }
        %acc1 = arith.ori %acc, %o#0 : i1
        scf.condition(%o#1) %acc1 : i1
      } do {
      ^bb0(%a: i1):
        scf.yield %a : i1
      }
      scf.yield %res : i1
    }
    return %r : i1
  }

  // Try-lock of a spinlock word (preemption disabled on success).
  func.func private @trylock(%l: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %v = llvm.load %l atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %free = arith.cmpi eq, %v, %c0 : i32
    %won = scf.if %free -> (i1) {
      %pair = llvm.cmpxchg %l, %c0, %c1 acquire monotonic {alignment = 4 : i64} : !llvm.ptr, i32
      %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i32, i1)>
      scf.if %ok {
        llvm.call @preempt_disable() : () -> ()
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %won : i1
  }

  func.func private @unlock_if(%l: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %l, %z : !llvm.ptr
    scf.if %has {
      llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    }
    return
  }

  // Lends urgency u to t and down its dependency chain (see the header).
  func.func @sched_donate(%t0: !llvm.ptr, %u: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m2 = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %maxd = layout.constant @DONATE_DEPTH
    // State: target, depth, pi lock held, mutex lock held.
    %end:4 = scf.while (%t = %t0, %d = %c0, %hpi = %z, %hm = %z) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) {
      %live = llvm.icmp "ne" %t, %z : !llvm.ptr
      %room = arith.cmpi slt, %d, %maxd : i64
      %go = arith.andi %live, %room : i1
      scf.condition(%go) %t, %d, %hpi, %hm : !llvm.ptr, i64, !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%t: !llvm.ptr, %d: i64, %hpi: !llvm.ptr, %hm: !llvm.ptr):
      %up = func.call @raise(%t, %u) : (!llvm.ptr, i64) -> i1
      %r:3 = scf.if %up -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) {
        // Pin t's dependency, then drop what pinned t.
        %pl = layout.addr %t, @task::@pi_lock : !llvm.ptr
        llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
        func.call @unlock_if(%hpi) : (!llvm.ptr) -> ()
        func.call @unlock_if(%hm) : (!llvm.ptr) -> ()
        %b = layout.load %t, @task::@blocked_on atomic acquire : !llvm.ptr -> !llvm.ptr
        %bi = llvm.ptrtoint %b : !llvm.ptr to i64
        %tag = arith.andi %bi, %c1 : i64
        %isjoin = arith.cmpi ne, %tag, %c0 : i64
        %none = llvm.icmp "eq" %b, %z : !llvm.ptr
        %n:2 = scf.if %none -> (!llvm.ptr, !llvm.ptr) {
          scf.yield %z, %z : !llvm.ptr, !llvm.ptr
        } else {
          %n2:2 = scf.if %isjoin -> (!llvm.ptr, !llvm.ptr) {
            %ci = arith.andi %bi, %m2 : i64
            %child = llvm.inttoptr %ci : i64 to !llvm.ptr
            scf.yield %child, %z : !llvm.ptr, !llvm.ptr
          } else {
            %ml = layout.addr %b, @mutex::@lock : !llvm.ptr
            %got = func.call @trylock(%ml) : (!llvm.ptr) -> i1
            %n3:2 = scf.if %got -> (!llvm.ptr, !llvm.ptr) {
              %o = layout.load %b, @mutex::@owner atomic acquire : !llvm.ptr -> !llvm.ptr
              %oi = llvm.ptrtoint %o : !llvm.ptr to i64
              // Owner word: task | three flag bits (sync/mutex.mlir).
              %m8 = arith.constant -8 : i64
              %own = arith.andi %oi, %m8 : i64
              %owner = llvm.inttoptr %own : i64 to !llvm.ptr
              scf.yield %owner, %ml : !llvm.ptr, !llvm.ptr
            } else {
              scf.yield %z, %z : !llvm.ptr, !llvm.ptr
            }
            scf.yield %n3#0, %n3#1 : !llvm.ptr, !llvm.ptr
          }
          scf.yield %n2#0, %n2#1 : !llvm.ptr, !llvm.ptr
        }
        scf.yield %n#0, %pl, %n#1 : !llvm.ptr, !llvm.ptr, !llvm.ptr
      } else {
        scf.yield %z, %hpi, %hm : !llvm.ptr, !llvm.ptr, !llvm.ptr
      }
      %d1 = arith.addi %d, %c1 : i64
      scf.yield %r#0, %d1, %r#1, %r#2 : !llvm.ptr, i64, !llvm.ptr, !llvm.ptr
    }
    // Locks are released in the reverse order of acquisition.
    func.call @unlock_if(%end#3) : (!llvm.ptr) -> ()
    func.call @unlock_if(%end#2) : (!llvm.ptr) -> ()
    return
  }

  // Recomputes the current task's loan from the waiters of the mutexes it
  // still holds (@task::@held); drops everything else.  Interrupts
  // disabled.
  func.func @sched_unboost() {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
    } else {
      %pl = layout.addr %t, @task::@pi_lock : !llvm.ptr
      %hl = layout.addr %t, @task::@held : !llvm.ptr
      %hoff = layout.offset @mutex::@held
      %nh = arith.subi %c0, %hoff : i64
      llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
      %n0 = llvm.call @il_first(%hl) : (!llvm.ptr) -> !llvm.ptr
      %top:2 = scf.while (%n = %n0, %m = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
        %more = llvm.icmp "ne" %n, %z : !llvm.ptr
        scf.condition(%more) %n, %m : !llvm.ptr, i64
      } do {
      ^bb0(%n: !llvm.ptr, %m: i64):
        %mx = llvm.getelementptr %n[%nh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = layout.load %mx, @mutex::@urgency atomic monotonic : !llvm.ptr -> i64
        %m1 = arith.maxsi %m, %u : i64
        %nx = llvm.call @il_next(%hl, %n) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        scf.yield %nx, %m1 : !llvm.ptr, i64
      }
      llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
      // The running task's owner is the run queue running it.
      %rq = func.call @lock_owner(%t) : (!llvm.ptr) -> !llvm.ptr
      %base = layout.load %t, @task::@base_weight : !llvm.ptr -> i64
      %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
      %d = arith.maxsi %top#1, %c0 : i64
      layout.store %d, %t, @task::@donated atomic monotonic : i64, !llvm.ptr
      %nw = arith.maxsi %base, %d : i64
      %c3 = arith.constant 3 : i64
      %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
      %dl = arith.cmpi eq, %cls, %c3 : i64
      %changed = arith.cmpi ne, %nw, %w : i64
      %true = arith.constant true
      %ndl = arith.xori %dl, %true : i1
      %go = arith.andi %changed, %ndl : i1
      scf.if %go {
        func.call @reweight(%rq, %t, %nw) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
    }
    return
  }
}
