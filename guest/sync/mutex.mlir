// Scheduler-aware mutex (spec 6.2 "potentially long wait", 26.2 "long
// critical section: scheduler-aware mutex with targeted priority
// donation", 39.8 "bounded spinning for a short expected wait, park for a
// longer one").
//
// Algorithm: the Linux mutex (kernel/locking/mutex.c since 4.10): an owner
// word holding the owner task and three flags in its low bits, an
// uncontended lock and unlock of one CAS each, optimistic spinning while
// the owner runs, a FIFO wait list, and handoff only on demand.
// - Owner word: task | WAITERS (1: the wait list is not empty) | HANDOFF
//   (2: the first waiter lost a race after a wakeup; the next unlock gives
//   it the mutex directly) | WOKEN (4: the first waiter was woken and has
//   not run its re-check yet, so no further unlock wakes it again).  Task
//   structs are 64-byte aligned (slab line stride, sched/idle.mlir
//   @idle_tasks), so the low three bits are free.  Every
//   flag change happens under @lock; an acquire (task part 0 -> self, no
//   HANDOFF) and a release (self -> flags) are lock-free CASes.
// - Spin then park.  A contender spins with test-and-test-and-set while
//   the owner is running on a CPU whose vCPU the host has not descheduled
//   (kvm_vcpu_preempted), no handoff is pending, this CPU has no
//   reschedule pending, and for at most MUTEX_SPIN_NS (20 us, about the
//   cost of parking and waking: two switches and an IPI).  Spinning for
//   the cost of blocking and then blocking is 2-competitive (Karlin, Li,
//   Manasse & Owicki, "Empirical Studies of Competitive Spinning for a
//   Shared-Memory Multiprocessor", SOSP 1991).  Parked waiters do not stop
//   spinners: a released mutex goes to whoever is running and asks first,
//   so short critical sections pass the mutex between running CPUs at the
//   cost of a cache-line transfer, never a context switch (a strict FIFO
//   handoff on every unlock serialises the lock on wakeup latency: the
//   lock convoy, Blasgen, Gray, Mitoma & Price, "The Convoy Phenomenon",
//   OSR 13(2), 1979).  The spinner reads the owner through a hazard
//   pointer (sync/hazard.mlir; task structs retire through it): the
//   untagged owner is published (again only when the owner changes), then
//   the owner word re-read, so an owner still named after the hazard is
//   visible is not yet retired.
// - Fairness.  Unlock with waiters releases the word and wakes the first
//   waiter (once: WOKEN).  The woken waiter re-checks under @lock: a free
//   mutex is its; one taken meanwhile gets HANDOFF set, after which
//   spinners and new arrivals stop taking it and the owner's unlock gives
//   it straight to that waiter.  A waiter thus loses at most one race per
//   wait, as in Linux's MUTEX_FLAG_HANDOFF.
// - Donation.  A parking waiter lends its urgency to the owner and down
//   the owner's chain (sched/urgency.mlir); @urgency keeps the most urgent
//   waiter's, and a contended mutex is linked on its owner's @task::@held
//   list, so mutex_unlock recomputes the owner's remaining loan from the
//   mutexes it still holds.  A task that takes a mutex with waiters queued
//   (from the wait list or past it) links it and takes the waiters'
//   urgency; a running spinner that takes it receives the loan when the
//   woken waiter re-parks behind it (one critical section later).
// The spinlock @lock guards the wait list, the flags, @urgency and the
// held link; lock order: mutex lock -> task pi_lock -> run-queue lock.
// An owner whose word has WAITERS set always takes @lock in its unlock,
// so a task holding @lock may use the owner it read from the word.
// Costs: uncontended O(1) (one CAS); a contended acquire by a spinner
// O(1) CASes plus the spin; a park O(1) plus the donation walk (at most
// DONATE_DEPTH steps, each O(log n) for the reweight); an unlock with
// waiters O(waiters) for the new urgency summary only on handoff,
// otherwise O(1) plus one wakeup per waiter wait.
// Callers that cannot block (no task yet, interrupts disabled, a spinlock
// held: sched_may_block) spin until the mutex is free instead of parking;
// the boot context owns it as the idle task it later becomes (sched_self).
//
//   mutex_lock(m), mutex_unlock(m)    an all-zero @mutex is unlocked
module {
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sched_self() -> !llvm.ptr
  llvm.func @sched_may_block() -> i1
  llvm.func @sched_block_current()
  llvm.func @sched_wake(!llvm.ptr)
  llvm.func @sched_need_resched_ptr() -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @kvm_vcpu_preempted(i64) -> i1
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_empty(!llvm.ptr) -> i1
  llvm.func @il_linked(!llvm.ptr) -> i1
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @sched_urgency(!llvm.ptr) -> i64
  llvm.func @sched_donate(!llvm.ptr, i64)
  llvm.func @sched_unboost()

  // Owner o is on a CPU whose vCPU runs.
  func.func private @owner_running(%o: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %st = layout.load %o, @task::@state atomic monotonic : !llvm.ptr -> i64
    %run = arith.cmpi eq, %st, %c1 : i64
    %cpu = layout.load %o, @task::@cpu atomic monotonic : !llvm.ptr -> i64
    %pre = llvm.call @kvm_vcpu_preempted(%cpu) : (i64) -> i1
    %np = arith.xori %pre, %true : i1
    %r = arith.andi %run, %np : i1
    return %r : i1
  }

  // Bounded optimistic spin (see the header); true when it took the lock.
  func.func private @spin(%m: !llvm.ptr, %self: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %mask = arith.constant -8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %true = arith.constant true
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rec = sync.acquire hazard
    %norec = llvm.icmp "eq" %rec, %z : !llvm.ptr
    %r = scf.if %norec -> (i1) {
      scf.yield %f : i1
    } else {
      %op = layout.addr %m, @mutex::@owner : !llvm.ptr
      %si = llvm.ptrtoint %self : !llvm.ptr to i64
      %budget = layout.constant @MUTEX_SPIN_NS
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %nrp = llvm.call @sched_need_resched_ptr() : () -> !llvm.ptr
      // Loop state: 0 spinning, 1 acquired, 2 gave up; and the owner the
      // hazard slot names (0 before the first protection): an unchanged
      // owner is checked without publishing it again.
      %out:2 = scf.while (%s = %c0, %last = %c0) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi eq, %s, %c0 : i64
        scf.condition(%go) %s, %last : i64, i64
      } do {
      ^bb0(%s: i64, %last: i64):
        %o = llvm.load %op atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %own = arith.andi %o, %mask : i64
        %hb = arith.andi %o, %c2 : i64
        %ho = arith.cmpi ne, %hb, %c0 : i64
        %free = arith.cmpi eq, %own, %c0 : i64
        %ns:2 = scf.if %free -> (i64, i64) {
          %v = scf.if %ho -> (i64) {
            scf.yield %c2 : i64
          } else {
            %new = arith.ori %o, %si : i64
            %pair = llvm.cmpxchg %op, %o, %new acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
            %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
            %a = arith.select %ok, %c1, %c0 : i64
            scf.yield %a : i64
          }
          scf.yield %v, %last : i64, i64
        } else {
          %r2:2 = scf.if %ho -> (i1, i64) {
            scf.yield %true, %last : i1, i64
          } else {
            // Protect the untagged owner, then re-read the word.
            %ownp = llvm.inttoptr %own : i64 to !llvm.ptr
            %known = arith.cmpi eq, %own, %last : i64
            %p = scf.if %known -> (!llvm.ptr) {
              scf.yield %ownp : !llvm.ptr
            } else {
              llvm.store %ownp, %slot : !llvm.ptr, !llvm.ptr
              %q = sync.protect hazard %rec[%c0], %slot
              scf.yield %q : !llvm.ptr
            }
            %o2 = llvm.load %op atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
            %own2 = arith.andi %o2, %mask : i64
            %same = arith.cmpi eq, %own2, %own : i64
            %st = scf.if %same -> (i1) {
              %runs = func.call @owner_running(%p) : (!llvm.ptr) -> i1
              %now = llvm.call @monotonic_ns() : () -> i64
              %el = arith.subi %now, %t0 : i64
              %late = arith.cmpi sge, %el, %budget : i64
              %nr = llvm.load %nrp : !llvm.ptr -> i64
              %want = arith.cmpi ne, %nr, %c0 : i64
              %idle = arith.xori %runs, %true : i1
              %x = arith.ori %idle, %late : i1
              %y = arith.ori %x, %want : i1
              scf.yield %y : i1
            } else {
              scf.yield %f : i1
            }
            %nl = arith.select %same, %own, %c0 : i64
            scf.yield %st, %nl : i1, i64
          }
          scf.if %r2#0 {
          } else {
            native.pause
          }
          %v = arith.select %r2#0, %c2, %c0 : i64
          scf.yield %v, %r2#1 : i64, i64
        }
        scf.yield %ns#0, %ns#1 : i64, i64
      }
      sync.release hazard %rec
      %got = arith.cmpi eq, %out#0, %c1 : i64
      scf.yield %got : i1
    }
    return %r : i1
  }

  // The task of waiter list node n.
  func.func private @waiter_task(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %off = layout.offset @waiter::@node
    %no = arith.subi %c0, %off : i64
    %w = llvm.getelementptr %n[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = layout.load %w, @waiter::@who : !llvm.ptr -> !llvm.ptr
    return %t : !llvm.ptr
  }

  // Most urgent waiter (lock held).
  func.func private @top_urgency(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wl = layout.addr %m, @mutex::@waiters : !llvm.ptr
    %n0 = llvm.call @il_first(%wl) : (!llvm.ptr) -> !llvm.ptr
    %r:2 = scf.while (%n = %n0, %u = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.condition(%more) %n, %u : !llvm.ptr, i64
    } do {
    ^bb0(%n: !llvm.ptr, %u: i64):
      %t = func.call @waiter_task(%n) : (!llvm.ptr) -> !llvm.ptr
      %tu = llvm.call @sched_urgency(%t) : (!llvm.ptr) -> i64
      %u1 = arith.maxsi %u, %tu : i64
      %nx = llvm.call @il_next(%wl, %n) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %nx, %u1 : !llvm.ptr, i64
    }
    return %r#1 : i64
  }

  func.func private @set_blocked(%t: !llvm.ptr, %b: !llvm.ptr) {
    %pl = layout.addr %t, @task::@pi_lock : !llvm.ptr
    llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
    layout.store %b, %t, @task::@blocked_on atomic release : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    return
  }

  // Links m on task o's held list (o owns m; m's lock held).
  func.func private @link_held(%m: !llvm.ptr, %o: !llvm.ptr) {
    %pl = layout.addr %o, @task::@pi_lock : !llvm.ptr
    %hn = layout.addr %m, @mutex::@held : !llvm.ptr
    llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
    %on = llvm.call @il_linked(%hn) : (!llvm.ptr) -> i1
    scf.if %on {
    } else {
      %hl = layout.addr %o, @task::@held : !llvm.ptr
      llvm.call @il_push_back(%hl, %hn) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    return
  }

  // Unlinks m from task t's held list; true when it was linked.
  func.func private @unlink_held(%m: !llvm.ptr, %t: !llvm.ptr) -> i1 {
    %pl = layout.addr %t, @task::@pi_lock : !llvm.ptr
    %hn = layout.addr %m, @mutex::@held : !llvm.ptr
    llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
    %linked = llvm.call @il_linked(%hn) : (!llvm.ptr) -> i1
    scf.if %linked {
      llvm.call @il_remove(%hn) : (!llvm.ptr) -> ()
    }
    llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    return %linked : i1
  }

  // Task t now owns m with waiters still queued (m's lock held): m goes on
  // t's held list and t takes the waiters' urgency.
  func.func private @adopt(%m: !llvm.ptr, %t: !llvm.ptr) {
    %u = func.call @top_urgency(%m) : (!llvm.ptr) -> i64
    layout.store %u, %m, @mutex::@urgency atomic monotonic : i64, !llvm.ptr
    func.call @link_held(%m, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sched_donate(%t, %u) : (!llvm.ptr, i64) -> ()
    return
  }

  // Waiter self lends urgency u to the owner task part own (m's lock
  // held; own may be 0 only while a handoff to self is in flight).
  func.func private @lend(%m: !llvm.ptr, %own: i64, %u: i64) {
    %c0 = arith.constant 0 : i64
    %has = arith.cmpi ne, %own, %c0 : i64
    scf.if %has {
      %o = llvm.inttoptr %own : i64 to !llvm.ptr
      func.call @link_held(%m, %o) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @sched_donate(%o, %u) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Woken waiter's re-check (m's lock held): true to wait again.
  func.func private @recheck(%m: !llvm.ptr, %self: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %mask = arith.constant -8 : i64
    %nok = arith.constant -5 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %wl = layout.addr %m, @mutex::@waiters : !llvm.ptr
    %w = layout.addr %self, @task::@waiter : !llvm.ptr
    %wn = layout.addr %w, @waiter::@node : !llvm.ptr
    %si = llvm.ptrtoint %self : !llvm.ptr to i64
    // Loop state: 0 retry (a CAS lost), 1 owner, 2 wait again.
    %out = scf.while (%s = %c0) : (i64) -> i64 {
      %go = arith.cmpi eq, %s, %c0 : i64
      scf.condition(%go) %s : i64
    } do {
    ^bb0(%s: i64):
      %o = llvm.load %op atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %own = arith.andi %o, %mask : i64
      %mine = arith.cmpi eq, %own, %si : i64
      %ns = scf.if %mine -> (i64) {
        // Handed off: the unlock dequeued self and did the bookkeeping.
        scf.yield %c1 : i64
      } else {
        %fst = llvm.call @il_first(%wl) : (!llvm.ptr) -> !llvm.ptr
        %first = llvm.icmp "eq" %fst, %wn : !llvm.ptr
        %hb = arith.andi %o, %c2 : i64
        %noh = arith.cmpi eq, %hb, %c0 : i64
        %unowned = arith.cmpi eq, %own, %c0 : i64
        %free = arith.andi %unowned, %noh : i1
        %v = scf.if %free -> (i64) {
          // Take it; WAITERS stays while others queue, WOKEN is self's.
          %nx = llvm.call @il_next(%wl, %wn) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %notfirst = llvm.icmp "ne" %fst, %wn : !llvm.ptr
          %hasnx = llvm.icmp "ne" %nx, %z : !llvm.ptr
          %more = arith.ori %notfirst, %hasnx : i1
          %wbit = arith.extui %more : i1 to i64
          %kb = arith.andi %o, %c4 : i64
          %kkeep = arith.select %first, %c0, %kb : i64
          %n0 = arith.ori %si, %wbit : i64
          %new = arith.ori %n0, %kkeep : i64
          %pair = llvm.cmpxchg %op, %o, %new acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
          scf.if %ok {
            llvm.call @il_remove(%wn) : (!llvm.ptr) -> ()
            func.call @set_blocked(%self, %z) : (!llvm.ptr, !llvm.ptr) -> ()
            scf.if %more {
              func.call @adopt(%m, %self) : (!llvm.ptr, !llvm.ptr) -> ()
            } else {
              layout.store %c0, %m, @mutex::@urgency atomic monotonic : i64, !llvm.ptr
            }
          }
          %a = arith.select %ok, %c1, %c0 : i64
          scf.yield %a : i64
        } else {
          %b = scf.if %first -> (i64) {
            // Lost to a running task: the next unlock hands off to self.
            %h0 = arith.ori %o, %c2 : i64
            %new = arith.andi %h0, %nok : i64
            %pair = llvm.cmpxchg %op, %o, %new acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
            %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
            scf.if %ok {
              layout.store %c2, %self, @task::@state : i64, !llvm.ptr
              %u = layout.load %m, @mutex::@urgency : !llvm.ptr -> i64
              func.call @lend(%m, %own, %u) : (!llvm.ptr, i64, i64) -> ()
            }
            %a = arith.select %ok, %c2, %c0 : i64
            scf.yield %a : i64
          } else {
            layout.store %c2, %self, @task::@state : i64, !llvm.ptr
            scf.yield %c2 : i64
          }
          scf.yield %b : i64
        }
        scf.yield %v : i64
      }
      scf.yield %ns : i64
    }
    %again = arith.cmpi eq, %out, %c2 : i64
    return %again : i1
  }

  // Takes m or queues on it, then sleeps until it is the caller's.
  func.func private @park(%m: !llvm.ptr, %self: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %mask = arith.constant -8 : i64
    %ml = layout.addr %m, @mutex::@lock : !llvm.ptr
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %wl = layout.addr %m, @mutex::@waiters : !llvm.ptr
    %w = layout.addr %self, @task::@waiter : !llvm.ptr
    %wn = layout.addr %w, @waiter::@node : !llvm.ptr
    %si = llvm.ptrtoint %self : !llvm.ptr to i64
    %u = llvm.call @sched_urgency(%self) : (!llvm.ptr) -> i64
    %fl = native.irq_save
    llvm.call @spin_lock(%ml) : (!llvm.ptr) -> ()
    // Loop state: 0 retry (a CAS lost), 1 owner, 2 queued.
    %ra = scf.while (%s = %c0) : (i64) -> i64 {
      %go = arith.cmpi eq, %s, %c0 : i64
      scf.condition(%go) %s : i64
    } do {
    ^bb0(%s: i64):
      %o = llvm.load %op atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %own = arith.andi %o, %mask : i64
      %hb = arith.andi %o, %c2 : i64
      %noh = arith.cmpi eq, %hb, %c0 : i64
      %unowned = arith.cmpi eq, %own, %c0 : i64
      %free = arith.andi %unowned, %noh : i1
      %ns = scf.if %free -> (i64) {
        %new = arith.ori %o, %si : i64
        %pair = llvm.cmpxchg %op, %o, %new acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %wb = arith.andi %o, %c1 : i64
        %queued = arith.cmpi ne, %wb, %c0 : i64
        %adopt = arith.andi %ok, %queued : i1
        scf.if %adopt {
          func.call @adopt(%m, %self) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %a = arith.select %ok, %c1, %c0 : i64
        scf.yield %a : i64
      } else {
        // WAITERS set by a CAS that saw the owner: an owner whose unlock
        // succeeds after this takes m's lock first (see the header).
        %new = arith.ori %o, %c1 : i64
        %pair = llvm.cmpxchg %op, %o, %new acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.if %ok {
          layout.store %self, %w, @waiter::@who : !llvm.ptr, !llvm.ptr
          llvm.call @il_push_back(%wl, %wn) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @set_blocked(%self, %m) : (!llvm.ptr, !llvm.ptr) -> ()
          layout.store %c2, %self, @task::@state : i64, !llvm.ptr
          %mu = layout.load %m, @mutex::@urgency : !llvm.ptr -> i64
          %nu = arith.maxsi %mu, %u : i64
          layout.store %nu, %m, @mutex::@urgency atomic monotonic : i64, !llvm.ptr
          func.call @lend(%m, %own, %nu) : (!llvm.ptr, i64, i64) -> ()
        }
        %a = arith.select %ok, %c2, %c0 : i64
        scf.yield %a : i64
      }
      scf.yield %ns : i64
    }
    llvm.call @spin_unlock(%ml) : (!llvm.ptr) -> ()
    %queued = arith.cmpi eq, %ra, %c2 : i64
    scf.if %queued {
      // The state and the re-check are under the lock the waking unlock
      // takes, so a wakeup between them is not lost.
      scf.while : () -> () {
        llvm.call @sched_block_current() : () -> ()
        llvm.call @spin_lock(%ml) : (!llvm.ptr) -> ()
        %again = func.call @recheck(%m, %self) : (!llvm.ptr, !llvm.ptr) -> i1
        llvm.call @spin_unlock(%ml) : (!llvm.ptr) -> ()
        scf.condition(%again)
      } do {
        scf.yield
      }
    }
    native.irq_restore %fl
    return
  }

  // A caller that cannot block (sched_may_block: no task yet, interrupts
  // disabled or a spinlock held) spins until it takes m: a released mutex
  // with no handoff pending, by CAS, never parking.
  func.func private @spin_wait(%m: !llvm.ptr, %self: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %mask = arith.constant -8 : i64
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %si = llvm.ptrtoint %self : !llvm.ptr to i64
    scf.while : () -> () {
      %o = llvm.load %op atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %own = arith.andi %o, %mask : i64
      %hb = arith.andi %o, %c2 : i64
      %unowned = arith.cmpi eq, %own, %c0 : i64
      %noh = arith.cmpi eq, %hb, %c0 : i64
      %free = arith.andi %unowned, %noh : i1
      %got = scf.if %free -> (i1) {
        %new = arith.ori %o, %si : i64
        %pair = llvm.cmpxchg %op, %o, %new acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %true = arith.constant true
      %again = arith.xori %got, %true : i1
      scf.if %again {
        native.pause
      }
      scf.condition(%again)
    } do {
      scf.yield
    }
    return
  }

  func.func @mutex_lock(%m: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %self = llvm.call @sched_self() : () -> !llvm.ptr
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %pair = llvm.cmpxchg %op, %z, %self acquire monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fast = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    scf.if %fast {
    } else {
      %may = llvm.call @sched_may_block() : () -> i1
      scf.if %may {
        %spun = func.call @spin(%m, %self) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.if %spun {
        } else {
          func.call @park(%m, %self) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      } else {
        func.call @spin_wait(%m, %self) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // HANDOFF pending (m's lock not held): the first waiter, which asked
  // for it, becomes the owner with the others' urgency.
  func.func private @handoff(%m: !llvm.ptr, %self: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %ml = layout.addr %m, @mutex::@lock : !llvm.ptr
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %wl = layout.addr %m, @mutex::@waiters : !llvm.ptr
    llvm.call @spin_lock(%ml) : (!llvm.ptr) -> ()
    %n = llvm.call @il_pop(%wl) : (!llvm.ptr) -> !llvm.ptr
    %w = func.call @waiter_task(%n) : (!llvm.ptr) -> !llvm.ptr
    %empty = llvm.call @il_empty(%wl) : (!llvm.ptr) -> i1
    %more = arith.xori %empty, %true : i1
    %u = func.call @top_urgency(%m) : (!llvm.ptr) -> i64
    layout.store %u, %m, @mutex::@urgency atomic monotonic : i64, !llvm.ptr
    %lk = func.call @unlink_held(%m, %self) : (!llvm.ptr, !llvm.ptr) -> i1
    // Only the owner changes a word with HANDOFF set, so a plain release
    // store replaces it; HANDOFF and WOKEN go with the handoff.
    %wi = llvm.ptrtoint %w : !llvm.ptr to i64
    %tag = arith.extui %more : i1 to i64
    %nv = arith.ori %wi, %tag : i64
    llvm.store %nv, %op atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @set_blocked(%w, %z) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.if %more {
      func.call @link_held(%m, %w) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @sched_donate(%w, %u) : (!llvm.ptr, i64) -> ()
    }
    // Woken under the lock its re-check takes, so it is still parked.
    llvm.call @sched_wake(%w) : (!llvm.ptr) -> ()
    llvm.call @spin_unlock(%ml) : (!llvm.ptr) -> ()
    llvm.call @sched_unboost() : () -> ()
    return
  }

  // Released with WAITERS set (m's lock not held): m leaves the caller's
  // held list, and the first waiter is woken unless one already was.
  func.func private @after_release(%m: !llvm.ptr, %self: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ml = layout.addr %m, @mutex::@lock : !llvm.ptr
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %wl = layout.addr %m, @mutex::@waiters : !llvm.ptr
    llvm.call @spin_lock(%ml) : (!llvm.ptr) -> ()
    %lk = func.call @unlink_held(%m, %self) : (!llvm.ptr, !llvm.ptr) -> i1
    %fst = llvm.call @il_first(%wl) : (!llvm.ptr) -> !llvm.ptr
    %some = llvm.icmp "ne" %fst, %z : !llvm.ptr
    %t = scf.if %some -> (!llvm.ptr) {
      %old = llvm.atomicrmw _or %op, %c4 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %kb = arith.andi %old, %c4 : i64
      %woken = arith.cmpi ne, %kb, %c0 : i64
      %x = scf.if %woken -> (!llvm.ptr) {
        scf.yield %z : !llvm.ptr
      } else {
        %wt = func.call @waiter_task(%fst) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %wt : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    // Woken under the lock its re-check takes (lock order: mutex lock ->
    // run-queue lock), so it cannot have left mutex_lock meanwhile.
    %wake = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %wake {
      llvm.call @sched_wake(%t) : (!llvm.ptr) -> ()
    }
    llvm.call @spin_unlock(%ml) : (!llvm.ptr) -> ()
    %d = layout.load %self, @task::@donated atomic monotonic : !llvm.ptr -> i64
    %loan = arith.cmpi ne, %d, %c0 : i64
    %re = arith.ori %lk, %loan : i1
    scf.if %re {
      llvm.call @sched_unboost() : () -> ()
    }
    return
  }

  func.func @mutex_unlock(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %self = llvm.call @sched_self() : () -> !llvm.ptr
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %pair = llvm.cmpxchg %op, %self, %z release monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fast = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    scf.if %fast {
    } else {
      %fl = native.irq_save
      // Loop state: 0 retry (a flag changed), 1 handed off, 2 released.
      %out = scf.while (%s = %c0) : (i64) -> i64 {
        %go = arith.cmpi eq, %s, %c0 : i64
        scf.condition(%go) %s : i64
      } do {
      ^bb0(%s: i64):
        %o = llvm.load %op atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %hb = arith.andi %o, %c2 : i64
        %ho = arith.cmpi ne, %hb, %c0 : i64
        %ns = scf.if %ho -> (i64) {
          func.call @handoff(%m, %self) : (!llvm.ptr, !llvm.ptr) -> ()
          %c1 = arith.constant 1 : i64
          scf.yield %c1 : i64
        } else {
          // Keep WAITERS and WOKEN, drop the owner.
          %new = arith.andi %o, %c5 : i64
          %p2 = llvm.cmpxchg %op, %o, %new release monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %ok = llvm.extractvalue %p2[1] : !llvm.struct<(i64, i1)>
          %a = arith.select %ok, %c2, %c0 : i64
          scf.yield %a : i64
        }
        scf.yield %ns : i64
      }
      %rel = arith.cmpi eq, %out, %c2 : i64
      scf.if %rel {
        func.call @after_release(%m, %self) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      native.irq_restore %fl
    }
    return
  }
}
