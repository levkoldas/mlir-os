// Scheduler run-queue policy (sched/eevdf.mlir): the per-CPU EEVDF treap,
// the EDF list of deadline tasks, enqueue/pick, runtime charging and the
// constant-bandwidth-server budget of deadline tasks.
//
// Policy.  Interactive, I/O and batch tasks share an EEVDF run queue
// (Stoica & Abdel-Wahab 1995; the Linux 6.6 formulation): a task's
// vruntime advances by runtime * 1024 / weight; it is eligible when its
// vruntime is at most the queue's weighted average V, and the eligible task
// with the earliest virtual deadline (vruntime + slice * 1024 / weight) runs.
// The queue is a treap ordered by (virtual deadline, address) and augmented
// with the subtree's minimum vruntime, so the pick is O(log n) expected.
// V is kept as base + floor(sum w (v - base) / W) with base the queue's
// minimum vruntime (rebased at every insert and remove), so V >= the
// minimum and some queued task is always eligible.
// Deadline tasks run first, earliest absolute deadline first (EDF), each
// under a hard constant-bandwidth server (Abeni & Buttazzo 1998; Linux
// SCHED_DEADLINE): a task that spends its budget is throttled until its
// current deadline, then gets runtime more budget per period until the
// budget is positive again (an overrun past zero is paid back, Linux
// replenish_dl_entity) with the deadline moved as many periods; a
// replenishment or a wake-up whose deadline has passed, and a wake-up
// whose remaining budget would exceed the reserved bandwidth until the
// deadline (budget * period > (deadline - now) * runtime, the CBS wake-up
// rule, Linux dl_entity_overflow), restarts the server with deadline
// now + period and a full budget, so a task cannot use a budget saved
// across a sleep at more than its reserved rate.
//
// Lag (Linux 6.6 update_entity_lag / place_entity).  A task's lag is its
// vruntime's lead over V with the task counted in V (positive: a debt,
// it received more than its share; negative: a credit), bounded by
// max(2 slices, 1 ms) of its weight in virtual time.  A task leaving a
// queue carries it (sched_lag_in when it is queued or running there,
// sched_lag_out when it already left: W (v - V) / (W + w) with W and V
// the queue's weight and average without it); one placed on a queue of
// weight W with average V gets vruntime V + lag (W + w) / W
// (sched_place_v), which leaves its lag exactly as it was once its own
// weight moves V.  Placing at V + lag alone would shrink every carried
// lag by W / (W + w) at each wake-up, steal or migration.  A sleeper
// carries only a debt (no credit accumulates while blocked).
//
// Yield (sched_yield_deadline; Linux's yield_task_fair moves the deadline
// one slice on): the yielding task's virtual deadline becomes its vruntime
// plus two slices, behind a task placed at V meanwhile (deadline V + one
// slice), so a task that yields in a loop lets queued work run first.
// Relative to its own vruntime, so repeated yields do not accumulate.
//
// Run queue: @rq per CPU (guest/layout/task.mlir); treap priorities are
// drawn from a PCG32 stream per queue (lib/math/pcg32.mlir, @rq::@rng).
//
// Compact array (spec 26.2 "small local populations may use a compact
// array").  A queue holding at most RQ_ARRAY (8) tasks keeps them in an
// unordered array inside @rq instead of the treap: insert appends, remove
// swaps the last slot in, and pick scans for the eligible task with the
// earliest (virtual deadline, address) - exactly the treap's choice, so
// the policy is unchanged.  O(n) for n <= 8 against the treap's O(log n)
// expected with a PCG32 draw, rotations and a min-vruntime fix-up per level
// and a recursive descent per pick.  The insert that would overflow the
// array moves its tasks into the treap; a treap that shrinks to
// RQ_ARRAY_BACK (4) returns to the array (hysteresis: a queue oscillating
// around 8 does not rebuild every time).  Measured by test_rq_bench
// (guest/test/sched/sched_test.mlir), which runs the same pick/charge/
// requeue stream through a queue of each kind for 1 to 8 tasks; @rq::@
// tree_only marks its treap-only queue.
module {
  llvm.func @monotonic_ns() -> i64
  llvm.func @pcg32_seed(!llvm.ptr, i64, i64)
  llvm.func @pcg32_step(!llvm.ptr) -> i64
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @sched_job_charge(!llvm.ptr, i64)
  llvm.func @sched_membw_charge(!llvm.ptr, i64)
  func.func private @sched_wake_replenished(!llvm.ptr)

  //===-- treap ---------------------------------------------------------------===//

  // Key order: virtual deadline, then address.
  func.func private @before(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %da = layout.load %a, @task::@vdeadline : !llvm.ptr -> i64
    %db = layout.load %b, @task::@vdeadline : !llvm.ptr -> i64
    %lt = arith.cmpi slt, %da, %db : i64
    %eq = arith.cmpi eq, %da, %db : i64
    %ai = llvm.ptrtoint %a : !llvm.ptr to i64
    %bi = llvm.ptrtoint %b : !llvm.ptr to i64
    %al = arith.cmpi ult, %ai, %bi : i64
    %tie = arith.andi %eq, %al : i1
    %r = arith.ori %lt, %tie : i1
    return %r : i1
  }

  // min_vruntime = min(own vruntime, children's min_vruntime).
  func.func private @fix(%t: !llvm.ptr) {
    %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %l = layout.load %t, @task::@left : !llvm.ptr -> !llvm.ptr
    %r = layout.load %t, @task::@right : !llvm.ptr -> !llvm.ptr
    %ln.z = llvm.mlir.zero : !llvm.ptr
    %ln = llvm.icmp "eq" %l, %ln.z : !llvm.ptr
    %m1 = scf.if %ln -> (i64) {
      scf.yield %v : i64
    } else {
      %lm = layout.load %l, @task::@min_vruntime : !llvm.ptr -> i64
      %m = arith.minsi %v, %lm : i64
      scf.yield %m : i64
    }
    %rn.z = llvm.mlir.zero : !llvm.ptr
    %rn = llvm.icmp "eq" %r, %rn.z : !llvm.ptr
    %m2 = scf.if %rn -> (i64) {
      scf.yield %m1 : i64
    } else {
      %rm = layout.load %r, @task::@min_vruntime : !llvm.ptr -> i64
      %m = arith.minsi %m1, %rm : i64
      scf.yield %m : i64
    }
    layout.store %m2, %t, @task::@min_vruntime : i64, !llvm.ptr
    return
  }

  // Inserts t into the treap rooted at `root`; returns the new root.
  func.func private @tr_insert(%root: !llvm.ptr, %t: !llvm.ptr) -> !llvm.ptr {
    %empty.z = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %root, %empty.z : !llvm.ptr
    %r = scf.if %empty -> (!llvm.ptr) {
      %z = llvm.mlir.zero : !llvm.ptr
      layout.store %z, %t, @task::@left : !llvm.ptr, !llvm.ptr
      layout.store %z, %t, @task::@right : !llvm.ptr, !llvm.ptr
      func.call @fix(%t) : (!llvm.ptr) -> ()
      scf.yield %t : !llvm.ptr
    } else {
      %goleft = func.call @before(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i1
      %pt = layout.load %t, @task::@priority : !llvm.ptr -> i64
      %pr = layout.load %root, @task::@priority : !llvm.ptr -> i64
      %rotate = arith.cmpi ult, %pt, %pr : i64
      %nr = scf.if %goleft -> (!llvm.ptr) {
        %l = layout.load %root, @task::@left : !llvm.ptr -> !llvm.ptr
        %nl = func.call @tr_insert(%l, %t) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        layout.store %nl, %root, @task::@left : !llvm.ptr, !llvm.ptr
        // Heap order on priority: rotate t up (right rotation).
        %isT = llvm.icmp "eq" %nl, %t : !llvm.ptr
        %rot = arith.andi %rotate, %isT : i1
        %res = scf.if %rot -> (!llvm.ptr) {
          %tr = layout.load %t, @task::@right : !llvm.ptr -> !llvm.ptr
          layout.store %tr, %root, @task::@left : !llvm.ptr, !llvm.ptr
          func.call @fix(%root) : (!llvm.ptr) -> ()
          layout.store %root, %t, @task::@right : !llvm.ptr, !llvm.ptr
          func.call @fix(%t) : (!llvm.ptr) -> ()
          scf.yield %t : !llvm.ptr
        } else {
          func.call @fix(%root) : (!llvm.ptr) -> ()
          scf.yield %root : !llvm.ptr
        }
        scf.yield %res : !llvm.ptr
      } else {
        %rr = layout.load %root, @task::@right : !llvm.ptr -> !llvm.ptr
        %nrr = func.call @tr_insert(%rr, %t) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        layout.store %nrr, %root, @task::@right : !llvm.ptr, !llvm.ptr
        %isT = llvm.icmp "eq" %nrr, %t : !llvm.ptr
        %rot = arith.andi %rotate, %isT : i1
        %res = scf.if %rot -> (!llvm.ptr) {
          %tl = layout.load %t, @task::@left : !llvm.ptr -> !llvm.ptr
          layout.store %tl, %root, @task::@right : !llvm.ptr, !llvm.ptr
          func.call @fix(%root) : (!llvm.ptr) -> ()
          layout.store %root, %t, @task::@left : !llvm.ptr, !llvm.ptr
          func.call @fix(%t) : (!llvm.ptr) -> ()
          scf.yield %t : !llvm.ptr
        } else {
          func.call @fix(%root) : (!llvm.ptr) -> ()
          scf.yield %root : !llvm.ptr
        }
        scf.yield %res : !llvm.ptr
      }
      scf.yield %nr : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Joins two treaps whose keys are ordered (all of a before all of b).
  func.func private @tr_merge(%a: !llvm.ptr, %b: !llvm.ptr) -> !llvm.ptr {
    %an.z = llvm.mlir.zero : !llvm.ptr
    %an = llvm.icmp "eq" %a, %an.z : !llvm.ptr
    %r = scf.if %an -> (!llvm.ptr) {
      scf.yield %b : !llvm.ptr
    } else {
      %bn.z = llvm.mlir.zero : !llvm.ptr
      %bn = llvm.icmp "eq" %b, %bn.z : !llvm.ptr
      %r2 = scf.if %bn -> (!llvm.ptr) {
        scf.yield %a : !llvm.ptr
      } else {
        %pa = layout.load %a, @task::@priority : !llvm.ptr -> i64
        %pb = layout.load %b, @task::@priority : !llvm.ptr -> i64
        %atop = arith.cmpi ult, %pa, %pb : i64
        %r3 = scf.if %atop -> (!llvm.ptr) {
          %ar = layout.load %a, @task::@right : !llvm.ptr -> !llvm.ptr
          %m = func.call @tr_merge(%ar, %b) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          layout.store %m, %a, @task::@right : !llvm.ptr, !llvm.ptr
          func.call @fix(%a) : (!llvm.ptr) -> ()
          scf.yield %a : !llvm.ptr
        } else {
          %bl = layout.load %b, @task::@left : !llvm.ptr -> !llvm.ptr
          %m = func.call @tr_merge(%a, %bl) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          layout.store %m, %b, @task::@left : !llvm.ptr, !llvm.ptr
          func.call @fix(%b) : (!llvm.ptr) -> ()
          scf.yield %b : !llvm.ptr
        }
        scf.yield %r3 : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Removes t (present in the treap); returns the new root.
  func.func private @tr_erase(%root: !llvm.ptr, %t: !llvm.ptr) -> !llvm.ptr {
    %hit = llvm.icmp "eq" %root, %t : !llvm.ptr
    %r = scf.if %hit -> (!llvm.ptr) {
      %l = layout.load %t, @task::@left : !llvm.ptr -> !llvm.ptr
      %rr = layout.load %t, @task::@right : !llvm.ptr -> !llvm.ptr
      %m = func.call @tr_merge(%l, %rr) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %m : !llvm.ptr
    } else {
      %goleft = func.call @before(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.if %goleft {
        %l = layout.load %root, @task::@left : !llvm.ptr -> !llvm.ptr
        %nl = func.call @tr_erase(%l, %t) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        layout.store %nl, %root, @task::@left : !llvm.ptr, !llvm.ptr
      } else {
        %rr = layout.load %root, @task::@right : !llvm.ptr -> !llvm.ptr
        %nr = func.call @tr_erase(%rr, %t) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        layout.store %nr, %root, @task::@right : !llvm.ptr, !llvm.ptr
      }
      func.call @fix(%root) : (!llvm.ptr) -> ()
      scf.yield %root : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Earliest-deadline task with vruntime <= v; null when none.
  func.func private @tr_pick(%root: !llvm.ptr, %v: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %empty.z = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %root, %empty.z : !llvm.ptr
    %r = scf.if %empty -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %rm = layout.load %root, @task::@min_vruntime : !llvm.ptr -> i64
      %none = arith.cmpi sgt, %rm, %v : i64
      %r1 = scf.if %none -> (!llvm.ptr) {
        scf.yield %z : !llvm.ptr
      } else {
        %l = layout.load %root, @task::@left : !llvm.ptr -> !llvm.ptr
        %fromleft = func.call @tr_pick(%l, %v) : (!llvm.ptr, i64) -> !llvm.ptr
        %lok.z = llvm.mlir.zero : !llvm.ptr
        %lok = llvm.icmp "eq" %fromleft, %lok.z : !llvm.ptr
        %r2 = scf.if %lok -> (!llvm.ptr) {
          %own = layout.load %root, @task::@vruntime : !llvm.ptr -> i64
          %eligible = arith.cmpi sle, %own, %v : i64
          %r3 = scf.if %eligible -> (!llvm.ptr) {
            scf.yield %root : !llvm.ptr
          } else {
            %rr = layout.load %root, @task::@right : !llvm.ptr -> !llvm.ptr
            %fr = func.call @tr_pick(%rr, %v) : (!llvm.ptr, i64) -> !llvm.ptr
            scf.yield %fr : !llvm.ptr
          }
          scf.yield %r3 : !llvm.ptr
        } else {
          scf.yield %fromleft : !llvm.ptr
        }
        scf.yield %r2 : !llvm.ptr
      }
      scf.yield %r1 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  //===-- EEVDF queue accounting ---------------------------------------------===//

  // Total weight W and weighted average vruntime V of the queued tasks
  // plus `cur` (may be null; the idle task weighs 0).  V rounds down
  // (Linux avg_vruntime), so it never exceeds the true average and a task
  // at the minimum is eligible.  O(1).
  func.func private @queue_wv(%rq: !llvm.ptr, %cur: !llvm.ptr) -> (i64, i64) {
    %tw = layout.load %rq, @rq::@total_weight : !llvm.ptr -> i64
    %sum = layout.load %rq, @rq::@wsum : !llvm.ptr -> i64
    %base = layout.load %rq, @rq::@base : !llvm.ptr -> i64
    %cn.z = llvm.mlir.zero : !llvm.ptr
    %cn = llvm.icmp "eq" %cur, %cn.z : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c:2 = scf.if %cn -> (i64, i64) {
      scf.yield %c0, %c0 : i64, i64
    } else {
      %w = layout.load %cur, @task::@weight : !llvm.ptr -> i64
      %v = layout.load %cur, @task::@vruntime : !llvm.ptr -> i64
      %d = arith.subi %v, %base : i64
      %p = arith.muli %d, %w : i64
      scf.yield %w, %p : i64, i64
    }
    %w = arith.addi %tw, %c#0 : i64
    %s = arith.addi %sum, %c#1 : i64
    %zero = arith.cmpi eq, %w, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %base : i64
    } else {
      %q = arith.floordivsi %s, %w : i64
      %v = arith.addi %base, %q : i64
      scf.yield %v : i64
    }
    return %w, %r : i64, i64
  }

  // Weighted average vruntime of the queued tasks plus `cur` (may be null).
  func.func @sched_avg_v(%rq: !llvm.ptr, %cur: !llvm.ptr) -> i64 {
    %wv:2 = func.call @queue_wv(%rq, %cur) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
    return %wv#1 : i64
  }

  // Lag bound of weight w (header): max(2 slices, 1 ms) * 1024 / w.
  func.func private @clamp_lag(%lag: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c1024 = arith.constant 1024 : i64
    %ms = arith.constant 1000000 : i64
    %s = func.call @slice_ns(%w) : (i64) -> i64
    %s2 = arith.muli %s, %c2 : i64
    %b = arith.maxsi %s2, %ms : i64
    %bv = arith.muli %b, %c1024 : i64
    %lim = arith.divui %bv, %w : i64
    %nlim = arith.subi %c0, %lim : i64
    %hi = arith.minsi %lag, %lim : i64
    %r = arith.maxsi %hi, %nlim : i64
    return %r : i64
  }

  // Lag of t queued on rq or running there as `cur` (lock held): its
  // vruntime's lead over V, bounded (header).  O(1).
  func.func @sched_lag_in(%rq: !llvm.ptr, %cur: !llvm.ptr, %t: !llvm.ptr) -> i64 {
    %v = func.call @sched_avg_v(%rq, %cur) : (!llvm.ptr, !llvm.ptr) -> i64
    %tv = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %d = arith.subi %tv, %v : i64
    %r = func.call @clamp_lag(%d, %w) : (i64, i64) -> i64
    return %r : i64
  }

  // Lag of t, on no queue, against rq (lock held) with `cur` running: the
  // lead over the average t would make with the queue, W (v - V) / (W + w),
  // bounded (header).  The lead is capped at 2^40 ns first, far above any
  // bound, so the product cannot overflow.  O(1).
  func.func @sched_lag_out(%rq: !llvm.ptr, %cur: !llvm.ptr, %t: !llvm.ptr) -> i64 {
    %wv:2 = func.call @queue_wv(%rq, %cur) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
    %tv = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %d0 = arith.subi %tv, %wv#1 : i64
    %cap = arith.constant 1099511627776 : i64
    %c0 = arith.constant 0 : i64
    %ncap = arith.subi %c0, %cap : i64
    %d1 = arith.minsi %d0, %cap : i64
    %d = arith.maxsi %d1, %ncap : i64
    %tot = arith.addi %wv#0, %w : i64
    %p = arith.muli %d, %wv#0 : i64
    %lag = arith.divsi %p, %tot : i64
    %r = func.call @clamp_lag(%lag, %w) : (i64, i64) -> i64
    return %r : i64
  }

  // The vruntime that gives t (on no queue) lag `lag` on rq once queued
  // there with `cur` running: V + lag (W + w) / W (Linux 6.6
  // place_entity), V when rq holds no weight.  O(1).
  func.func @sched_place_v(%rq: !llvm.ptr, %cur: !llvm.ptr, %t: !llvm.ptr, %lag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %wv:2 = func.call @queue_wv(%rq, %cur) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %wv#0, %c0 : i64
    %off = scf.if %empty -> (i64) {
      scf.yield %lag : i64
    } else {
      %tot = arith.addi %wv#0, %w : i64
      %p = arith.muli %lag, %tot : i64
      %o = arith.divsi %p, %wv#0 : i64
      scf.yield %o : i64
    }
    %r = arith.addi %wv#1, %off : i64
    return %r : i64
  }

  // Slice by effective weight: 1 ms at the interactive weight (2048) and
  // above, 2 ms at I/O (1536), 4 ms at batch (1024); a task lent urgency
  // (sched/urgency.mlir) gets the lender's slice.
  func.func private @slice_ns(%w: i64) -> i64 {
    %c2048 = arith.constant 2048 : i64
    %c1536 = arith.constant 1536 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms2 = arith.constant 2000000 : i64
    %ms4 = arith.constant 4000000 : i64
    %hi = arith.cmpi sge, %w, %c2048 : i64
    %mid = arith.cmpi sge, %w, %c1536 : i64
    %s0 = arith.select %mid, %ms2, %ms4 : i64
    %s = arith.select %hi, %ms1, %s0 : i64
    return %s : i64
  }

  func.func @sched_set_deadline(%t: !llvm.ptr) {
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %s = func.call @slice_ns(%w) : (i64) -> i64
    %c1024 = arith.constant 1024 : i64
    %sw = arith.muli %s, %c1024 : i64
    %vs = arith.divui %sw, %w : i64
    %d = arith.addi %v, %vs : i64
    layout.store %d, %t, @task::@vdeadline : i64, !llvm.ptr
    return
  }

  // A yielding task (running, on no queue) goes behind the tasks placed at
  // V: virtual deadline vruntime + 2 slices (header).  O(1).
  func.func @sched_yield_deadline(%t: !llvm.ptr) {
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %s = func.call @slice_ns(%w) : (i64) -> i64
    %c2048 = arith.constant 2048 : i64
    %sw = arith.muli %s, %c2048 : i64
    %vs = arith.divui %sw, %w : i64
    %d = arith.addi %v, %vs : i64
    layout.store %d, %t, @task::@vdeadline : i64, !llvm.ptr
    return
  }

  //===-- compact array ------------------------------------------------------===//

  // Slot i of rq's compact array.
  func.func private @slot(%rq: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %rq, @rq::@arr[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Earliest (virtual deadline, address) among the array's tasks with
  // vruntime <= v; null when none (the treap's tr_pick over the array).
  func.func private @arr_pick(%rq: !llvm.ptr, %n: i64, %v: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %best = scf.for %i = %c0 to %n step %c1 iter_args(%b = %z) -> (!llvm.ptr) : i64 {
      %sp = func.call @slot(%rq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %tv = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
      %elig = arith.cmpi sle, %tv, %v : i64
      %none = llvm.icmp "eq" %b, %z : !llvm.ptr
      %better = scf.if %none -> (i1) {
        scf.yield %elig : i1
      } else {
        %bf = func.call @before(%t, %b) : (!llvm.ptr, !llvm.ptr) -> i1
        %bb = arith.andi %elig, %bf : i1
        scf.yield %bb : i1
      }
      %nb = llvm.select %better, %t, %b : i1, !llvm.ptr
      scf.yield %nb : !llvm.ptr
    }
    return %best : !llvm.ptr
  }

  // Smallest vruntime in the array (n > 0).
  func.func private @arr_min_v(%rq: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %big = arith.constant 9223372036854775807 : i64
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %big) -> (i64) : i64 {
      %sp = func.call @slot(%rq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %tv = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
      %a = arith.minsi %acc, %tv : i64
      scf.yield %a : i64
    }
    return %m : i64
  }

  // Inserts t into rq's treap with a fresh priority from the queue's
  // PCG32 stream (@rq::@rng, seeded on first use: the TSC as state, the
  // queue address as stream, so every queue draws from its own sequence;
  // the increment is odd once seeded, so 0 marks an unseeded queue).
  func.func private @tr_add(%rq: !llvm.ptr, %t: !llvm.ptr) {
    %rng = layout.addr %rq, @rq::@rng : !llvm.ptr
    %c0s = arith.constant 0 : i64
    %c1s = arith.constant 1 : i64
    %inc = layout.load %rq, @rq::@rng[%c1s] : !llvm.ptr -> i64
    %unseeded = arith.cmpi eq, %inc, %c0s : i64
    scf.if %unseeded {
      %tsc = native.rdtsc
      %rqi = llvm.ptrtoint %rq : !llvm.ptr to i64
      llvm.call @pcg32_seed(%rng, %tsc, %rqi) : (!llvm.ptr, i64, i64) -> ()
    }
    %prio = llvm.call @pcg32_step(%rng) : (!llvm.ptr) -> i64
    layout.store %prio, %t, @task::@priority : i64, !llvm.ptr
    %root = layout.addr %rq, @rq::@root : !llvm.ptr
    %r0 = llvm.load %root : !llvm.ptr -> !llvm.ptr
    %nr = func.call @tr_insert(%r0, %t) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.store %nr, %root : !llvm.ptr, !llvm.ptr
    return
  }

  // Writes the treap under node x into the array from slot i in key
  // order; returns the next free slot.
  func.func private @tr_collect(%rq: !llvm.ptr, %x: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %x, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %i : i64
    } else {
      %l = layout.load %x, @task::@left : !llvm.ptr -> !llvm.ptr
      %i1 = func.call @tr_collect(%rq, %l, %i) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %sp = func.call @slot(%rq, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %x, %sp : !llvm.ptr, !llvm.ptr
      %i2 = arith.addi %i1, %c1 : i64
      %rr = layout.load %x, @task::@right : !llvm.ptr -> !llvm.ptr
      %i3 = func.call @tr_collect(%rq, %rr, %i2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %i3 : i64
    }
    return %r : i64
  }

  // t may leave its queue for another CPU: its registers are saved
  // (on_cpu clear) and it is not pinned; one that only prefers its CPU
  // (@pin < 0) only while rq's CPU is busy (idle capacity is lent to it).
  func.func private @movable(%t: !llvm.ptr, %busy: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %oc = layout.addr %t, @task::@on_cpu : !llvm.ptr
    %on = llvm.load %oc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %saved = arith.cmpi eq, %on, %c0 : i64
    %pin = layout.load %t, @task::@pin : !llvm.ptr -> i64
    %free0 = arith.cmpi eq, %pin, %c0 : i64
    %soft = arith.cmpi slt, %pin, %c0 : i64
    %lend = arith.andi %soft, %busy : i1
    %unpinned = arith.ori %free0, %lend : i1
    %r = arith.andi %saved, %unpinned : i1
    return %r : i1
  }

  // A queued task of rq (lock held) that the run-queue steal may take: the
  // treap's root (a uniformly random task) when movable, or the first
  // movable task of the array; null when there is none.
  func.func @sched_eq_movable(%rq: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %rq, @rq::@root : !llvm.ptr -> !llvm.ptr
    %n = layout.load %rq, @rq::@count : !llvm.ptr -> i64
    %intree = llvm.icmp "ne" %root, %z : !llvm.ptr
    %curp = layout.addr %rq, @rq::@current : !llvm.ptr
    %cur = llvm.load %curp : !llvm.ptr -> !llvm.ptr
    %idlep = layout.addr %rq, @rq::@idle : !llvm.ptr
    %idle = llvm.load %idlep : !llvm.ptr -> !llvm.ptr
    %busy = llvm.icmp "ne" %cur, %idle : !llvm.ptr
    %r = scf.if %intree -> (!llvm.ptr) {
      %m = func.call @movable(%root, %busy) : (!llvm.ptr, i1) -> i1
      %x = llvm.select %m, %root, %z : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      %a = scf.for %i = %c0 to %n step %c1 iter_args(%got = %z) -> (!llvm.ptr) : i64 {
        %have = llvm.icmp "ne" %got, %z : !llvm.ptr
        %g2 = scf.if %have -> (!llvm.ptr) {
          scf.yield %got : !llvm.ptr
        } else {
          %sp = func.call @slot(%rq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %t = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %m = func.call @movable(%t, %busy) : (!llvm.ptr, i1) -> i1
          %x = llvm.select %m, %t, %z : i1, !llvm.ptr
          scf.yield %x : !llvm.ptr
        }
        scf.yield %g2 : !llvm.ptr
      }
      scf.yield %a : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Queue insert/remove keep total weight and sum w*(v-base) in step.  A
  // queue keeps up to RQ_ARRAY tasks in its compact array while @root is
  // null; the insert that would overflow it moves them into the treap,
  // and a treap that shrinks to RQ_ARRAY_BACK returns to the array.
  func.func private @eq_insert(%rq: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %rq, @rq::@count : !llvm.ptr -> i64
    %root = layout.load %rq, @rq::@root : !llvm.ptr -> !llvm.ptr
    %noroot = llvm.icmp "eq" %root, %z : !llvm.ptr
    %to = layout.load %rq, @rq::@tree_only : !llvm.ptr -> i64
    %arrok = arith.cmpi eq, %to, %c0 : i64
    %cap = layout.constant @RQ_ARRAY
    %room = arith.cmpi slt, %n, %cap : i64
    %a0 = arith.andi %noroot, %arrok : i1
    %inarr = arith.andi %a0, %room : i1
    scf.if %inarr {
      %sp = func.call @slot(%rq, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %t, %sp : !llvm.ptr, !llvm.ptr
    } else {
      // A full array moves into the treap first.
      %moving = arith.andi %noroot, %arrok : i1
      scf.if %moving {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %sp = func.call @slot(%rq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %x = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          func.call @tr_add(%rq, %x) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
      func.call @tr_add(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %rq, @rq::@count : i64, !llvm.ptr
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %tw = layout.load %rq, @rq::@total_weight : !llvm.ptr -> i64
    %tw1 = arith.addi %tw, %w : i64
    layout.store %tw1, %rq, @rq::@total_weight : i64, !llvm.ptr
    %base = layout.load %rq, @rq::@base : !llvm.ptr -> i64
    %d = arith.subi %v, %base : i64
    %p = arith.muli %d, %w : i64
    %sum = layout.load %rq, @rq::@wsum : !llvm.ptr -> i64
    %sum1 = arith.addi %sum, %p : i64
    layout.store %sum1, %rq, @rq::@wsum : i64, !llvm.ptr
    func.call @rebase(%rq) : (!llvm.ptr) -> ()
    return
  }

  // Moves the base to the queue's minimum vruntime (the treap root's
  // subtree minimum, or the array's): sum -= total_weight * (new_base -
  // base).
  func.func private @rebase(%rq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %rp = layout.addr %rq, @rq::@root : !llvm.ptr
    %root = llvm.load %rp : !llvm.ptr -> !llvm.ptr
    %n = layout.load %rq, @rq::@count : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    scf.if %empty {
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      %intree = llvm.icmp "ne" %root, %z : !llvm.ptr
      %nb = scf.if %intree -> (i64) {
        %m = layout.load %root, @task::@min_vruntime : !llvm.ptr -> i64
        scf.yield %m : i64
      } else {
        %m = func.call @arr_min_v(%rq, %n) : (!llvm.ptr, i64) -> i64
        scf.yield %m : i64
      }
      %base = layout.load %rq, @rq::@base : !llvm.ptr -> i64
      %tw = layout.load %rq, @rq::@total_weight : !llvm.ptr -> i64
      %sum = layout.load %rq, @rq::@wsum : !llvm.ptr -> i64
      %d = arith.subi %nb, %base : i64
      %dw = arith.muli %d, %tw : i64
      %ns = arith.subi %sum, %dw : i64
      layout.store %ns, %rq, @rq::@wsum : i64, !llvm.ptr
      layout.store %nb, %rq, @rq::@base : i64, !llvm.ptr
    }
    return
  }

  func.func @sched_eq_remove(%rq: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none.o = llvm.mlir.zero : !llvm.ptr
    layout.store %none.o, %t, @task::@owner atomic release : !llvm.ptr, !llvm.ptr
    %rootp = layout.addr %rq, @rq::@root : !llvm.ptr
    %r0 = llvm.load %rootp : !llvm.ptr -> !llvm.ptr
    %n = layout.load %rq, @rq::@count : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    %intree = llvm.icmp "ne" %r0, %z : !llvm.ptr
    scf.if %intree {
      %nr = func.call @tr_erase(%r0, %t) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      llvm.store %nr, %rootp : !llvm.ptr, !llvm.ptr
      // A small treap returns to the array.
      %to = layout.load %rq, @rq::@tree_only : !llvm.ptr -> i64
      %arrok = arith.cmpi eq, %to, %c0 : i64
      %back = layout.constant @RQ_ARRAY_BACK
      %small = arith.cmpi sle, %n1, %back : i64
      %go = arith.andi %arrok, %small : i1
      scf.if %go {
        %k = func.call @tr_collect(%rq, %nr, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        llvm.store %z, %rootp : !llvm.ptr, !llvm.ptr
      }
    } else {
      // Swap the last slot into t's.
      %last = func.call @slot(%rq, %n1) : (!llvm.ptr, i64) -> !llvm.ptr
      %lt = llvm.load %last : !llvm.ptr -> !llvm.ptr
      scf.for %i = %c0 to %n1 step %c1 : i64 {
        %sp = func.call @slot(%rq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %hit = llvm.icmp "eq" %x, %t : !llvm.ptr
        scf.if %hit {
          llvm.store %lt, %sp : !llvm.ptr, !llvm.ptr
        }
      }
    }
    layout.store %n1, %rq, @rq::@count : i64, !llvm.ptr
    %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
    %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %tw = layout.load %rq, @rq::@total_weight : !llvm.ptr -> i64
    %tw1 = arith.subi %tw, %w : i64
    layout.store %tw1, %rq, @rq::@total_weight : i64, !llvm.ptr
    %base = layout.load %rq, @rq::@base : !llvm.ptr -> i64
    %d = arith.subi %v, %base : i64
    %p = arith.muli %d, %w : i64
    %sum = layout.load %rq, @rq::@wsum : !llvm.ptr -> i64
    %sum1 = arith.subi %sum, %p : i64
    layout.store %sum1, %rq, @rq::@wsum : i64, !llvm.ptr
    // The weighted sum is exact; zero it when the queue empties.
    %none = arith.cmpi eq, %n1, %c0 : i64
    scf.if %none {
      layout.store %c0, %rq, @rq::@wsum : i64, !llvm.ptr
    }
    func.call @rebase(%rq) : (!llvm.ptr) -> ()
    return
  }

  //===-- EDF list -------------------------------------------------------------===//

  // Inserts t into the EDF list (sorted by absolute deadline at +192).
  func.func private @edf_insert(%rq: !llvm.ptr, %t: !llvm.ptr) {
    %d = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %head = layout.addr %rq, @rq::@edf : !llvm.ptr
    // Find the link slot after which t goes.
    %slot = scf.while (%s = %head) : (!llvm.ptr) -> !llvm.ptr {
      %n = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %nn.z = llvm.mlir.zero : !llvm.ptr
      %nn = llvm.icmp "eq" %n, %nn.z : !llvm.ptr
      %go = scf.if %nn -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %nd = layout.load %n, @task::@deadline : !llvm.ptr -> i64
        %earlier = arith.cmpi sle, %nd, %d : i64
        scf.yield %earlier : i1
      }
      scf.condition(%go) %s : !llvm.ptr
    } do {
    ^bb0(%s: !llvm.ptr):
      %n = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %ns = layout.addr %n, @task::@link : !llvm.ptr
      scf.yield %ns : !llvm.ptr
    }
    %next = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    layout.store %next, %t, @task::@link : !llvm.ptr, !llvm.ptr
    llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    return
  }

  func.func private @edf_pop(%rq: !llvm.ptr) -> !llvm.ptr {
    %head = layout.addr %rq, @rq::@edf : !llvm.ptr
    %t = llvm.load %head : !llvm.ptr -> !llvm.ptr
    %tn.z = llvm.mlir.zero : !llvm.ptr
    %tn = llvm.icmp "eq" %t, %tn.z : !llvm.ptr
    scf.if %tn {
    } else {
      %n = layout.load %t, @task::@link : !llvm.ptr -> !llvm.ptr
      llvm.store %n, %head : !llvm.ptr, !llvm.ptr
      %none.o = llvm.mlir.zero : !llvm.ptr
      layout.store %none.o, %t, @task::@owner atomic release : !llvm.ptr, !llvm.ptr
    }
    return %t : !llvm.ptr
  }

  //===-- enqueue / pick ----------------------------------------------------===//

  // Makes rq (lock held) the owner of t (@task::@owner, sched/urgency.mlir):
  // t enters rq's queue or starts running there.  The owner store precedes
  // the read of t's loan, both sequentially consistent, and a donation to a
  // task on no queue stores the loan and then reads the owner (Dekker), so
  // at least one of the two applies it: the effective weight becomes
  // max(@base_weight, @donated), with a new virtual deadline when that
  // changes it.  Deadline tasks carry no loan.  O(1).
  func.func @sched_own(%rq: !llvm.ptr, %t: !llvm.ptr) {
    layout.store %rq, %t, @task::@owner atomic seq_cst : !llvm.ptr, !llvm.ptr
    %c3 = arith.constant 3 : i64
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %fair = arith.cmpi ne, %cls, %c3 : i64
    scf.if %fair {
      %d = layout.load %t, @task::@donated atomic seq_cst : !llvm.ptr -> i64
      %b = layout.load %t, @task::@base_weight : !llvm.ptr -> i64
      %nw = arith.maxsi %b, %d : i64
      %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
      %changed = arith.cmpi ne, %nw, %w : i64
      scf.if %changed {
        layout.store %nw, %t, @task::@weight : i64, !llvm.ptr
        func.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Queues runnable task t on rq (lock held), which becomes its owner.
  func.func @sched_enqueue(%rq: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %t, @task::@state : i64, !llvm.ptr
    func.call @sched_own(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    // Queue delay starts here (sched/distribute.mlir sched_note_delay).
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %now, %t, @task::@enq_at : i64, !llvm.ptr
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %c3 = arith.constant 3 : i64
    %dl = arith.cmpi eq, %cls, %c3 : i64
    scf.if %dl {
      func.call @edf_insert(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @eq_insert(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Next task to run on rq (lock held), removed from its queue; null when
  // nothing is runnable.  `cur` is the still-running task, if runnable.
  func.func @sched_pick_next(%rq: !llvm.ptr) -> !llvm.ptr {
    %e = func.call @edf_pop(%rq) : (!llvm.ptr) -> !llvm.ptr
    %en.z = llvm.mlir.zero : !llvm.ptr
    %en = llvm.icmp "eq" %e, %en.z : !llvm.ptr
    %r = scf.if %en -> (!llvm.ptr) {
      %rootp = layout.addr %rq, @rq::@root : !llvm.ptr
      %root = llvm.load %rootp : !llvm.ptr -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %v = func.call @sched_avg_v(%rq, %z) : (!llvm.ptr, !llvm.ptr) -> i64
      %n = layout.load %rq, @rq::@count : !llvm.ptr -> i64
      %intree = llvm.icmp "ne" %root, %z : !llvm.ptr
      // V >= the queue's minimum vruntime (sched_avg_v rounds down from
      // the minimum as base), so a non-empty queue has an eligible task.
      %t = scf.if %intree -> (!llvm.ptr) {
        %t0 = func.call @tr_pick(%root, %v) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %t0 : !llvm.ptr
      } else {
        %t0 = func.call @arr_pick(%rq, %n, %v) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        scf.yield %t0 : !llvm.ptr
      }
      %tn.z = llvm.mlir.zero : !llvm.ptr
      %tn = llvm.icmp "eq" %t, %tn.z : !llvm.ptr
      scf.if %tn {
      } else {
        func.call @sched_eq_remove(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %t : !llvm.ptr
    } else {
      scf.yield %e : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Charges the running task for task-clock time since exec_start
  // (sched/account.mlir), and its job.
  func.func @sched_charge(%t: !llvm.ptr, %now: i64) {
    %start = layout.load %t, @task::@exec_start : !llvm.ptr -> i64
    %d0 = arith.subi %now, %start : i64
    %c0 = arith.constant 0 : i64
    %d = arith.maxsi %d0, %c0 : i64
    layout.store %now, %t, @task::@exec_start : i64, !llvm.ptr
    %s = layout.load %t, @task::@sum_exec : !llvm.ptr -> i64
    %s1 = arith.addi %s, %d : i64
    layout.store %s1, %t, @task::@sum_exec : i64, !llvm.ptr
    // ... and to the job it works for (sched/job.mlir); the bytes it
    // streamed meanwhile feed its bandwidth rate (sched/membw.mlir).
    %job = layout.load %t, @task::@group : !llvm.ptr -> !llvm.ptr
    llvm.call @sched_job_charge(%job, %d) : (!llvm.ptr, i64) -> ()
    llvm.call @sched_membw_charge(%t, %d) : (!llvm.ptr, i64) -> ()
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %c3 = arith.constant 3 : i64
    %dl = arith.cmpi eq, %cls, %c3 : i64
    scf.if %dl {
      // CBS: spend budget (throttling happens in schedule).
      %b = layout.load %t, @task::@budget : !llvm.ptr -> i64
      %b1 = arith.subi %b, %d : i64
      layout.store %b1, %t, @task::@budget : i64, !llvm.ptr
    } else {
      %w = layout.load %t, @task::@weight : !llvm.ptr -> i64
      %c1024 = arith.constant 1024 : i64
      %dw = arith.muli %d, %c1024 : i64
      %dv = arith.divui %dw, %w : i64
      %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
      %v1 = arith.addi %v, %dv : i64
      layout.store %v1, %t, @task::@vruntime : i64, !llvm.ptr
      // A loan (sched/urgency.mlir) lasts BOOST_BUDGET_NS of CPU time; t
      // is running, so not in a treap: the weight changes in place.
      %don = layout.load %t, @task::@donated atomic monotonic : !llvm.ptr -> i64
      %lent = arith.cmpi sgt, %don, %c0 : i64
      scf.if %lent {
        %bl = layout.load %t, @task::@boost_left : !llvm.ptr -> i64
        %bl1 = arith.subi %bl, %d : i64
        layout.store %bl1, %t, @task::@boost_left : i64, !llvm.ptr
        %spent = arith.cmpi sle, %bl1, %c0 : i64
        scf.if %spent {
          layout.store %c0, %t, @task::@donated atomic monotonic : i64, !llvm.ptr
          %bw = layout.load %t, @task::@base_weight : !llvm.ptr -> i64
          layout.store %bw, %t, @task::@weight : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // Deadline task with its budget spent.
  func.func @sched_out_of_budget(%t: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %b = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %dl = arith.cmpi eq, %cls, %c3 : i64
    %empty = arith.cmpi sle, %b, %c0 : i64
    %r = arith.andi %dl, %empty : i1
    return %r : i1
  }

  // Parks t (rq lock held, t leaving the CPU) until its current deadline.
  // With this CPU's timer heap full it is replenished and requeued at once
  // (soft CBS for that period).
  func.func @sched_throttle(%rq: !llvm.ptr, %t: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    layout.store %c2, %t, @task::@state : i64, !llvm.ptr
    %tm = layout.addr %t, @task::@throttle : !llvm.ptr
    %d = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %ok = llvm.call @timer_add(%tm, %d) : (!llvm.ptr, i64) -> i1
    scf.if %ok {
    } else {
      func.call @sched_dl_replenish(%t) : (!llvm.ptr) -> ()
      func.call @sched_enqueue(%rq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // A new server period for t: deadline now + period, a full budget.
  func.func private @dl_restart(%t: !llvm.ptr, %now: i64) {
    %p = layout.load %t, @task::@period : !llvm.ptr -> i64
    %q = layout.load %t, @task::@runtime : !llvm.ptr -> i64
    %nd = arith.addi %now, %p : i64
    layout.store %nd, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %q, %t, @task::@budget : i64, !llvm.ptr
    return
  }

  // Replenishment of a spent budget (b <= 0, header): n = 1 + (-b) /
  // runtime periods of budget and deadline, so the overrun is paid back
  // (Linux replenish_dl_entity's loop in closed form); a deadline that is
  // then still not in the future restarts the server.  O(1).
  func.func @sched_dl_replenish(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d = layout.load %t, @task::@deadline : !llvm.ptr -> i64
    %p = layout.load %t, @task::@period : !llvm.ptr -> i64
    %q = layout.load %t, @task::@runtime : !llvm.ptr -> i64
    %b = layout.load %t, @task::@budget : !llvm.ptr -> i64
    %nb0 = arith.subi %c0, %b : i64
    %owe = arith.maxsi %nb0, %c0 : i64
    %k = arith.divui %owe, %q : i64
    %n = arith.addi %k, %c1 : i64
    %np = arith.muli %n, %p : i64
    %nq = arith.muli %n, %q : i64
    %nd = arith.addi %d, %np : i64
    %b1 = arith.addi %b, %nq : i64
    layout.store %nd, %t, @task::@deadline : i64, !llvm.ptr
    layout.store %b1, %t, @task::@budget : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %lagging = arith.cmpi sle, %nd, %now : i64
    scf.if %lagging {
      func.call @dl_restart(%t, %now) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @sched_replenish_fire(%t: !llvm.ptr) {
    func.call @sched_dl_replenish(%t) : (!llvm.ptr) -> ()
    func.call @sched_wake_replenished(%t) : (!llvm.ptr) -> ()
    return
  }

  // A task whose slice is spent gets a new virtual deadline.
  func.func @sched_set_deadline_if_spent(%t: !llvm.ptr) {
    %v = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
    %d = layout.load %t, @task::@vdeadline : !llvm.ptr -> i64
    %spent = arith.cmpi sge, %v, %d : i64
    scf.if %spent {
      func.call @sched_set_deadline(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // CBS wake-up rule (header): a deadline task waking after its deadline,
  // or with more budget left than its bandwidth allows until the deadline
  // (budget * period > (deadline - now) * runtime, compared in 128 bits),
  // restarts its server.  O(1).
  func.func @sched_dl_wake_rule(%t: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %cls = layout.load %t, @task::@class : !llvm.ptr -> i64
    %dl = arith.cmpi eq, %cls, %c3 : i64
    scf.if %dl {
      %now = llvm.call @monotonic_ns() : () -> i64
      %d = layout.load %t, @task::@deadline : !llvm.ptr -> i64
      %late = arith.cmpi sle, %d, %now : i64
      %b = layout.load %t, @task::@budget : !llvm.ptr -> i64
      %p = layout.load %t, @task::@period : !llvm.ptr -> i64
      %q = layout.load %t, @task::@runtime : !llvm.ptr -> i64
      %left = arith.subi %d, %now : i64
      %b2 = arith.extsi %b : i64 to i128
      %p2 = arith.extsi %p : i64 to i128
      %q2 = arith.extsi %q : i64 to i128
      %l2 = arith.extsi %left : i64 to i128
      %lhs = arith.muli %b2, %p2 : i128
      %rhs = arith.muli %l2, %q2 : i128
      %over = arith.cmpi sgt, %lhs, %rhs : i128
      %restart = arith.ori %late, %over : i1
      scf.if %restart {
        func.call @dl_restart(%t, %now) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // EEVDF / EDF wake-up preemption (Linux check_preempt_wakeup_fair and
  // the dl class's check_preempt_curr): t, just queued on rq (lock held),
  // should run before rq's current task.  A deadline task preempts a
  // fair one or one due later; a fair task never preempts a deadline one
  // and otherwise preempts when it is eligible and the current task is
  // not, or its virtual deadline is earlier.  The current task's last
  // tick-to-now interval is not charged yet, which can only make the
  // current task look better.  O(1).
  func.func @sched_wake_preempts(%rq: !llvm.ptr, %t: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %f = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %cur = layout.load %rq, @rq::@current : !llvm.ptr -> !llvm.ptr
    %idle = layout.load %rq, @rq::@idle : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %cur, %z : !llvm.ptr
    %isidle = llvm.icmp "eq" %cur, %idle : !llvm.ptr
    %self = llvm.icmp "eq" %cur, %t : !llvm.ptr
    %n0 = arith.ori %none, %isidle : i1
    %skip = arith.ori %n0, %self : i1
    %r = scf.if %skip -> (i1) {
      scf.yield %f : i1
    } else {
      %tc = layout.load %t, @task::@class : !llvm.ptr -> i64
      %cc = layout.load %cur, @task::@class : !llvm.ptr -> i64
      %tdl = arith.cmpi eq, %tc, %c3 : i64
      %cdl = arith.cmpi eq, %cc, %c3 : i64
      %p = scf.if %tdl -> (i1) {
        %td = layout.load %t, @task::@deadline : !llvm.ptr -> i64
        %cd = layout.load %cur, @task::@deadline : !llvm.ptr -> i64
        %sooner = arith.cmpi slt, %td, %cd : i64
        %true = arith.constant true
        %ncdl = arith.xori %cdl, %true : i1
        %pp = arith.ori %ncdl, %sooner : i1
        scf.yield %pp : i1
      } else {
        %pf = scf.if %cdl -> (i1) {
          scf.yield %f : i1
        } else {
          %v = func.call @sched_avg_v(%rq, %cur) : (!llvm.ptr, !llvm.ptr) -> i64
          %tv = layout.load %t, @task::@vruntime : !llvm.ptr -> i64
          %cv = layout.load %cur, @task::@vruntime : !llvm.ptr -> i64
          %tvd = layout.load %t, @task::@vdeadline : !llvm.ptr -> i64
          %cvd = layout.load %cur, @task::@vdeadline : !llvm.ptr -> i64
          %telig = arith.cmpi sle, %tv, %v : i64
          %cinel = arith.cmpi sgt, %cv, %v : i64
          %earlier = arith.cmpi slt, %tvd, %cvd : i64
          %better = arith.ori %cinel, %earlier : i1
          %pp = arith.andi %telig, %better : i1
          scf.yield %pp : i1
        }
        scf.yield %pf : i1
      }
      scf.yield %p : i1
    }
    return %r : i1
  }
}
