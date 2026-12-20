// Adaptive delegation for hot shared mutation (spec 6.5, 39.8): direct
// execution, a short lock or owner execution of batched requests (flat
// combining: D. Hendler, I. Incze, N. Shavit, M. Tzafrir, "Flat combining
// and the synchronization-parallelism tradeoff", SPAA 2010), chosen per
// object from observed contention.
//
// Combining.  A requester publishes a record describing its operation on
// the object's publication list and tries the combiner lock.  The winner
// becomes the combiner (an ordinary task, no dedicated core): it applies
// every published request through the object's fn while the other
// requesters sleep on their records' wait objects, so the shared state's
// cache lines stay with one CPU and the lock is taken once per batch.
// Differences from the paper: the publication list is a Treiber stack
// (R. K. Treiber, IBM RJ 5118, 1986) of single-use records detached whole
// by one exchange per pass, instead of persistent per-thread records that
// the combiner scans and ages out; requesters block instead of spinning;
// and the lock can be held as an exclusive lock (fc_lock) for operations
// spanning several objects, with ownership handed directly to the next
// lock requester.
//
// Mode selection (spec 6.5 "select from observed contention and transfer
// cost"; the static choice between a lock and delegation is the subject of
// ffwd, Roghanchi, Eriksson & Basu, SOSP 2017).  Each object keeps two
// EWMAs (weight 1/16, x 256): @miss, the fraction of arrivals that found
// the lock held, and @batch, the records served per pass.  The holder
// re-decides at every pass, with hysteresis:
//   FC_DIRECT   miss < 24 (stays while <= 48): the caller tries the lock
//               first and, when it wins, runs its own request at once -
//               no publication, wait object or wake-up (the uncontended
//               cost is one CAS and the call); a lost try publishes;
//   FC_LOCK     contended but batch < 1.25 (stays while < 1.75): combining
//               would gather nothing, so a caller spins for the lock up to
//               FC_SPIN_NS (20 us, the cost of a sleep and wake-up; spin
//               then park is 2-competitive, Karlin et al., SOSP 1991) and
//               runs its request itself, else publishes;
//   FC_COMBINE  batch > 1.75 (stays while >= 1.25): publish, then try.
// Every mode ends with the combining release below, so a record published
// by a caller that lost is always served.  A request whose caller already
// holds the lock (an fc_lock holder, or fn applying to its own object)
// runs directly: same-owner calls stay direct.
//
// Commuting batches (spec 6.5 "batch only commuting or order-compatible
// operations").  @commute (fc_init) is a bit set of op codes (bit op & 63)
// that commute with one another; fn is called once per maximal run of
// consecutive commuting records, and a record whose op is not in the set
// is applied alone, in submission order.  Within a run fn may reorder or
// merge the operations.
//
// Batch accounting (spec 32.2).  Each run is timed once by the holder's
// own CPU time (sched_task_runtime) and divided among its records' jobs in
// proportion to their @cost (1 by default; fn may store bytes or a
// calibrated operation cost): sched_job_transfer moves every other job's
// share off the combiner's job.
//
// Persistent overload (spec 6.5 "persistent overload triggers partitioning
// or ownership reassignment; transient bursts do not").  Overload is a
// queue that does not drain: @waiting counts the requesters that lost the
// lock and wait (published, spinning or requesting the lock); each one
// arriving samples the number already waiting and each one leaving the
// number it leaves waiting, folded into the EWMA @queue (weight 1/4, x
// 256).  Sampling both sides keeps the mean fair when a combining pass
// serves everyone at once (departures then see the queue shrink, the
// re-arrivals see it grow).  @over_since records when @queue reached 2
// (FC_OVER_QUEUE) and is cleared once it fell below 1/2 (FC_CALM_QUEUE)
// or the arrivals' @miss fell below 1 in 4 (FC_CALM_MISS: a few lone
// requests end it at once; fc_lock arrivals count in @miss too);
// fc_overloaded is true once the stamp is FC_OVER_NS (100 ms) old.  The
// queue is sampled per requester, not per pass or per release: in FC_LOCK
// mode batches stay small, and an exclusive-lock user (fc_lock) hands the
// lock on without passes or releases, while its requesters still queue;
// and the requesters that pile up behind one slow holder (a commit queue
// serving one device write at a time) show at once, where an average of
// per-arrival contention would converge only after many arrivals.
// Its user repartitions: store/partition.mlir splits a partition early
// when its shard's commit queue is overloaded.
//
// Combining (lock holder; fc_apply winner or fc_unlock), at most 8 passes:
//   1. detach the whole list (exchange with null); empty -> stop;
//   2. reverse it into submission order, splitting operation records (the
//      batch) from lock requests (op -1, appended to a holder-private FIFO);
//   3. fn(ctx, run) per commuting run, then for each batch record: read
//      its next link, store status 1 (release), wait_wake it.  The owner
//      may return and reuse its stack record once woken, so the combiner
//      reads the link first and touches nothing after the wake;
//   4. a queued lock request -> grant the oldest one (status 2, wake): the
//      lock word becomes that requester's task, so ownership passes
//      without a release, and the new holder combines everything left at
//      its fc_unlock.
// After an empty pass or the 8th, the holder releases the lock and re-reads
// the list head; when it is non-empty it tries the lock again and goes on.
// No request is lost: a requester publishes (seq_cst CAS on the head)
// before it tries the lock (seq_cst), and a releaser stores 0 (seq_cst)
// before it re-reads the head (seq_cst).  This is the store->load (Dekker)
// pattern of spec 6.4, so release ordering alone is not enough: a requester
// whose attempt failed published before the release, and the releaser's
// re-read finds its record (or a later combiner already took it).  The
// private FIFO is emptied by handoff before every release, so a requester
// that wins the lock finds its own record either served or still on the
// list; fc_lock then removes its own lock request in its first pass.
//
// Urgency (spec 6.5 "urgent waiters can donate a bounded amount of
// urgency to the owner").  The lock word holds the holder task.  A
// requester that has to sleep (fc_apply after a lost try-lock, a
// contended fc_lock) reads the holder through a hazard pointer
// (sync/hazard.mlir: the holder may release and exit meanwhile) and lends
// it its urgency (sched/urgency.mlir sched_donate); a holder drops every
// loan once it gave up the lock (sched_unboost).  A handed-off lock word
// becomes the new holder (the lock request record names its task).
//
// Object: @fc (guest/layout/delegate.mlir, 128 B, caller-owned): lock,
// publication list head (Treiber stack, newest first), fn(ctx, batch),
// ctx, statistics, the holder-private FIFO of lock requests awaiting
// handoff, the mode, the miss, batch and queue EWMAs, the waiting count,
// the overload stamp and the commuting set.
// Record: @fc_rec (112 B, caller-owned, may live on the caller's stack):
// next (list link; also links the batch passed to fn), op (caller-defined
// 0..; -1 is reserved for lock requests), arguments a[0..2], result (set by
// fn), status (0 pending, 1 done, 2 lock granted), a wait object, the
// requester's job and the record's cost.
//
// API:
//   fc_init(fc, fn, ctx, commute) fn(ctx, run) -> void gets the records of
//                               one commuting run in submission order,
//                               linked through next (null-terminated), and
//                               sets each record's result (and may set its
//                               cost).  fn runs only on the lock holder, so
//                               calls are serialised; it may block.  It
//                               must not modify next, status or wait.
//                               commute: the bit set above.
//   fc_apply(fc, rec) -> i64    caller sets op and a0..a2; runs it directly
//                               or publishes it (see Mode selection) and
//                               returns the result fn stored; -EINVAL (-22)
//                               without running it when op is -1.
//   fc_lock(fc)                 exclusive ownership of the combiner role;
//                               blocks until granted.  While held, other
//                               callers' fc_apply sleep; the holder's own
//                               fc_apply runs directly.  Several objects
//                               are locked in one global order.
//   fc_unlock(fc)               serves every pending record, then hands the
//                               lock to the oldest lock requester or
//                               releases it.  Only the holder calls it.
//   fc_stat(fc, k) -> i64       k = 0 passes, 1 records served, 2 requests
//                               run directly, 3 mode, 4 overloaded (0/1);
//                               -EINVAL (-22) for any other k.
//   fc_overloaded(fc) -> i1     see Persistent overload
// Every call may block (task context only, no spinlock held).
//
// Complexity: a direct request is one CAS plus fn; publishing is one
// lock-free push (CAS retried only under contention) and one lock attempt;
// a pass costs O(k) for its k records plus fn per run and two runtime
// readings per run.  A holder runs at most 8 passes per acquisition but
// re-acquires while records keep arriving, serving at least one record
// per pass.  A requester that waits adds one atomic increment and one
// decrement of the waiting count and an O(1) queue update.  Space: 128 B
// per object, 112 B per in-flight request.
module {
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_urgency(!llvm.ptr) -> i64
  llvm.func @sched_donate(!llvm.ptr, i64)
  llvm.func @sched_unboost()
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_task_runtime(!llvm.ptr) -> i64
  llvm.func @sched_job_current() -> !llvm.ptr
  llvm.func @sched_job_transfer(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  // The lock word of the calling task: its task, 1 before the scheduler.
  func.func private @holder_word() -> i64 {
    %c1 = arith.constant 1 : i64
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %ti = llvm.ptrtoint %t : !llvm.ptr to i64
    %c0 = arith.constant 0 : i64
    %none = arith.cmpi eq, %ti, %c0 : i64
    %w = arith.select %none, %c1, %ti : i64
    return %w : i64
  }

  // Lends the caller's urgency to the current holder of fc, read through a
  // hazard pointer.
  func.func private @lend(%fc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rec = sync.acquire hazard
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    scf.if %has {
      %fl = native.irq_save
      %lk = layout.addr %fc, @fc::@lock : !llvm.ptr
      %h = sync.protect hazard %rec[%c0], %lk
      %hi = llvm.ptrtoint %h : !llvm.ptr to i64
      %self = llvm.call @sched_current() : () -> !llvm.ptr
      %task = arith.cmpi ugt, %hi, %c1 : i64
      %other = llvm.icmp "ne" %h, %self : !llvm.ptr
      %go = arith.andi %task, %other : i1
      scf.if %go {
        %u = llvm.call @sched_urgency(%self) : (!llvm.ptr) -> i64
        llvm.call @sched_donate(%h, %u) : (!llvm.ptr, i64) -> ()
      }
      native.irq_restore %fl
      sync.release hazard %rec
    }
    return
  }

  func.func @fc_init(%fc: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr, %commute: i64) {
    %z8 = arith.constant 0 : i8
    %sz = layout.size @fc
    %m = llvm.call @memset(%fc, %z8, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %fp = layout.addr %fc, @fc::@fn : !llvm.ptr
    llvm.store %fn, %fp : !llvm.ptr, !llvm.ptr
    %cp = layout.addr %fc, @fc::@ctx : !llvm.ptr
    llvm.store %ctx, %cp : !llvm.ptr, !llvm.ptr
    layout.store %commute, %fc, @fc::@commute : i64, !llvm.ptr
    %direct = layout.constant @FC_DIRECT
    layout.store %direct, %fc, @fc::@mode : i64, !llvm.ptr
    return
  }

  //===-- mode selection, runs, accounting ---------------------------------===//

  // Adds d to the 64-bit statistic at p (racy readers; one writer at a
  // time or a lost update is harmless).
  func.func private @bump(%p: !llvm.ptr, %d: i64) {
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %v1 = arith.addi %v, %d : i64
    llvm.store %v1, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // EWMA step (weight 1/16) of the x 256 value at p towards x (0 or more).
  func.func private @ewma(%p: !llvm.ptr, %x: i64) {
    %c16 = arith.constant 16 : i64
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = arith.subi %x, %v : i64
    %q = arith.divsi %d, %c16 : i64
    %v1 = arith.addi %v, %q : i64
    llvm.store %v1, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // An arrival found the lock held (contended) or free.
  func.func private @note(%fc: !llvm.ptr, %contended: i1) {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %x = arith.select %contended, %c256, %c0 : i64
    %p = layout.addr %fc, @fc::@miss : !llvm.ptr
    func.call @ewma(%p, %x) : (!llvm.ptr, i64) -> ()
    // Most arrivals find it free: no persistent overload.
    %m = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %calm = layout.constant @FC_CALM_MISS
    %quiet = arith.cmpi slt, %m, %calm : i64
    scf.if %quiet {
      func.call @over_clear(%fc) : (!llvm.ptr) -> ()
    }
    return
  }

  // Clears the overload stamp (written only when set).
  func.func private @over_clear(%fc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %osp = layout.addr %fc, @fc::@over_since : !llvm.ptr
    %os = llvm.load %osp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %set = arith.cmpi ne, %os, %c0 : i64
    scf.if %set {
      llvm.store %c0, %osp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  // A requester starts waiting for fc (it lost the lock: published,
  // spinning or requesting the lock); the requesters already waiting are a
  // queue sample.
  func.func private @wait_enter(%fc: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %wp = layout.addr %fc, @fc::@waiting : !llvm.ptr
    %o = llvm.atomicrmw add %wp, %c1 seq_cst : !llvm.ptr, i64
    func.call @queue_sample(%fc, %o) : (!llvm.ptr, i64) -> ()
    return
  }

  // A waiting requester is done; the requesters it leaves waiting are a
  // queue sample.
  func.func private @wait_leave(%fc: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %wp = layout.addr %fc, @fc::@waiting : !llvm.ptr
    %o = llvm.atomicrmw sub %wp, %c1 seq_cst : !llvm.ptr, i64
    %left = arith.subi %o, %c1 : i64
    func.call @queue_sample(%fc, %left) : (!llvm.ptr, i64) -> ()
    return
  }

  // Folds n waiting requesters into the queue EWMA (weight 1/4, x 256),
  // which sets or clears the overload stamp (see Persistent overload).
  func.func private @queue_sample(%fc: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c256 = arith.constant 256 : i64
    %n0 = arith.maxsi %n, %c0 : i64
    %x = arith.muli %n0, %c256 : i64
    %qp = layout.addr %fc, @fc::@queue : !llvm.ptr
    %q = llvm.load %qp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = arith.subi %x, %q : i64
    %dq = arith.divsi %d, %c4 : i64
    %q1 = arith.addi %q, %dq : i64
    llvm.store %q1, %qp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %over = layout.constant @FC_OVER_QUEUE
    %calm = layout.constant @FC_CALM_QUEUE
    %osp = layout.addr %fc, @fc::@over_since : !llvm.ptr
    %os = llvm.load %osp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %unset = arith.cmpi eq, %os, %c0 : i64
    %hot = arith.cmpi sge, %q1, %over : i64
    %start = arith.andi %hot, %unset : i1
    scf.if %start {
      %now = llvm.call @monotonic_ns() : () -> i64
      llvm.store %now, %osp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %cool = arith.cmpi slt, %q1, %calm : i64
    scf.if %cool {
      func.call @over_clear(%fc) : (!llvm.ptr) -> ()
    }
    return
  }

  // A pass of n records ended (lock held): batch EWMA and the mode for the
  // next arrivals (see Mode selection).
  func.func private @decide(%fc: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %c256 = arith.constant 256 : i64
    %c320 = arith.constant 320 : i64
    %c448 = arith.constant 448 : i64
    %bp = layout.addr %fc, @fc::@batch : !llvm.ptr
    %x = arith.muli %n, %c256 : i64
    func.call @ewma(%bp, %x) : (!llvm.ptr, i64) -> ()
    %b = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %miss = layout.load %fc, @fc::@miss atomic monotonic : !llvm.ptr -> i64
    %mp = layout.addr %fc, @fc::@mode : !llvm.ptr
    %mode = llvm.load %mp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %dmode = layout.constant @FC_DIRECT
    %lmode = layout.constant @FC_LOCK
    %cmode = layout.constant @FC_COMBINE
    %wasd = arith.cmpi eq, %mode, %dmode : i64
    %wasc = arith.cmpi eq, %mode, %cmode : i64
    %d0 = arith.cmpi slt, %miss, %c24 : i64
    %d1a = arith.cmpi sle, %miss, %c48 : i64
    %d1 = arith.andi %wasd, %d1a : i1
    %direct = arith.ori %d0, %d1 : i1
    %c0b = arith.cmpi sgt, %b, %c448 : i64
    %c1a = arith.cmpi sge, %b, %c320 : i64
    %c1 = arith.andi %wasc, %c1a : i1
    %comb = arith.ori %c0b, %c1 : i1
    %m1 = arith.select %comb, %cmode, %lmode : i64
    %m = arith.select %direct, %dmode, %m1 : i64
    llvm.store %m, %mp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @fc_overloaded(%fc: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %os = layout.load %fc, @fc::@over_since atomic monotonic : !llvm.ptr -> i64
    %set = arith.cmpi ne, %os, %c0 : i64
    %r = scf.if %set -> (i1) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %age = arith.subi %now, %os : i64
      %lim = layout.constant @FC_OVER_NS
      %long = arith.cmpi sge, %age, %lim : i64
      scf.yield %long : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // op belongs to the object's commuting set.
  func.func private @commutes(%fc: !llvm.ptr, %op: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %mask = layout.load %fc, @fc::@commute : !llvm.ptr -> i64
    %inr = arith.cmpi ult, %op, %c64 : i64
    %r = scf.if %inr -> (i1) {
      %sh = arith.shrui %mask, %op : i64
      %b = arith.andi %sh, %c1 : i64
      %set = arith.cmpi ne, %b, %c0 : i64
      scf.yield %set : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // True when a record of the run works for another job than `mine`.
  func.func private @any_foreign(%run: !llvm.ptr, %mine: !llvm.ptr) -> i1 {
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %r:2 = scf.while (%q = %run, %a = %f) : (!llvm.ptr, i1) -> (!llvm.ptr, i1) {
      %m = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.condition(%m) %q, %a : !llvm.ptr, i1
    } do {
    ^bb0(%q2: !llvm.ptr, %a2: i1):
      %j = layout.load %q2, @fc_rec::@job : !llvm.ptr -> !llvm.ptr
      %other = llvm.icmp "ne" %j, %mine : !llvm.ptr
      %a3 = arith.ori %a2, %other : i1
      %nq = layout.load %q2, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nq, %a3 : !llvm.ptr, i1
    }
    return %r#1 : i1
  }

  // fn over one run (lock held).  When a record works for another job than
  // the caller's, the run is timed by the caller's CPU time and each other
  // job gets its cost-proportional share (see Batch accounting).
  func.func private @run_one(%fc: !llvm.ptr, %run: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fnp = layout.addr %fc, @fc::@fn : !llvm.ptr
    %fn = llvm.load %fnp : !llvm.ptr -> !llvm.ptr
    %ctxp = layout.addr %fc, @fc::@ctx : !llvm.ptr
    %ctx = llvm.load %ctxp : !llvm.ptr -> !llvm.ptr
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %hasself = llvm.icmp "ne" %self, %null : !llvm.ptr
    %mine = llvm.call @sched_job_current() : () -> !llvm.ptr
    %foreign = func.call @any_foreign(%run, %mine) : (!llvm.ptr, !llvm.ptr) -> i1
    %timed = arith.andi %foreign, %hasself : i1
    %t0 = scf.if %timed -> (i64) {
      %v = llvm.call @sched_task_runtime(%self) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call %fn(%ctx, %run) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
    scf.if %timed {
      %t1 = llvm.call @sched_task_runtime(%self) : (!llvm.ptr) -> i64
      %d0 = arith.subi %t1, %t0 : i64
      %d = arith.maxsi %d0, %c0 : i64
      %total = func.call @cost_sum(%run) : (!llvm.ptr) -> i64
      %pos = arith.cmpi sgt, %total, %c0 : i64
      scf.if %pos {
        func.call @split_charge(%run, %mine, %d, %total) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Sum of the run's positive costs.
  func.func private @cost_sum(%run: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r:2 = scf.while (%q = %run, %s = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %m = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.condition(%m) %q, %s : !llvm.ptr, i64
    } do {
    ^bb0(%q2: !llvm.ptr, %s2: i64):
      %k = layout.load %q2, @fc_rec::@cost : !llvm.ptr -> i64
      %kp = arith.maxsi %k, %c0 : i64
      %s3 = arith.addi %s2, %kp : i64
      %nq = layout.load %q2, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nq, %s3 : !llvm.ptr, i64
    }
    return %r#1 : i64
  }

  // Moves each foreign record's share d * cost / total from job `mine`.
  func.func private @split_charge(%run: !llvm.ptr, %mine: !llvm.ptr, %d: i64, %total: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %e = scf.while (%q = %run) : (!llvm.ptr) -> !llvm.ptr {
      %m = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.condition(%m) %q : !llvm.ptr
    } do {
    ^bb0(%q2: !llvm.ptr):
      %j = layout.load %q2, @fc_rec::@job : !llvm.ptr -> !llvm.ptr
      %other = llvm.icmp "ne" %j, %mine : !llvm.ptr
      scf.if %other {
        %k = layout.load %q2, @fc_rec::@cost : !llvm.ptr -> i64
        %kp = arith.maxsi %k, %c0 : i64
        %dk = arith.muli %d, %kp : i64
        %share = arith.divui %dk, %total : i64
        llvm.call @sched_job_transfer(%mine, %j, %share) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %nq = layout.load %q2, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nq : !llvm.ptr
    }
    return
  }

  // fn over the batch (lock held), one call per commuting run.  A run is
  // cut out of the list for its call and linked back afterwards.
  func.func private @run_batch(%fc: !llvm.ptr, %batch: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %e = scf.while (%r = %batch) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%more) %r : !llvm.ptr
    } do {
    ^bb0(%r2: !llvm.ptr):
      %op = layout.load %r2, @fc_rec::@op : !llvm.ptr -> i64
      %c = func.call @commutes(%fc, %op) : (!llvm.ptr, i64) -> i1
      // The run's last record: r2 alone, or the last of the commuting
      // records that follow it.
      %end = scf.if %c -> (!llvm.ptr) {
        %last = scf.while (%x = %r2) : (!llvm.ptr) -> !llvm.ptr {
          %nx = layout.load %x, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
          %has = llvm.icmp "ne" %nx, %null : !llvm.ptr
          %go = scf.if %has -> (i1) {
            %nop = layout.load %nx, @fc_rec::@op : !llvm.ptr -> i64
            %nc = func.call @commutes(%fc, %nop) : (!llvm.ptr, i64) -> i1
            scf.yield %nc : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%go) %x : !llvm.ptr
        } do {
        ^bb0(%x2: !llvm.ptr):
          %nx2 = layout.load %x2, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
          scf.yield %nx2 : !llvm.ptr
        }
        scf.yield %last : !llvm.ptr
      } else {
        scf.yield %r2 : !llvm.ptr
      }
      %rest = layout.load %end, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      layout.store %null, %end, @fc_rec::@next : !llvm.ptr, !llvm.ptr
      func.call @run_one(%fc, %r2) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %rest, %end, @fc_rec::@next : !llvm.ptr, !llvm.ptr
      scf.yield %rest : !llvm.ptr
    }
    return
  }

  // Spins up to FC_SPIN_NS for the lock (FC_LOCK mode); true when taken.
  func.func private @spin_acquire(%fc: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %lim = layout.constant @FC_SPIN_NS
    %end = arith.addi %t0, %lim : i64
    %r:2 = scf.while (%done = %c0) : (i64) -> (i64, i1) {
      %won = func.call @fc_trylock(%fc) : (!llvm.ptr) -> i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sge, %now, %end : i64
      %stop = arith.ori %won, %late : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %done, %won : i64, i1
    } do {
    ^bb0(%d: i64, %w: i1):
      native.pause
      scf.yield %d : i64
    }
    return %r#1 : i1
  }

  // Test-and-test-and-set: true when the caller now holds the lock.
  func.func private @fc_trylock(%fc: !llvm.ptr) -> i1 {
    %lk = layout.addr %fc, @fc::@lock : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = func.call @holder_word() : () -> i64
    %v = layout.load %fc, @fc::@lock atomic seq_cst : !llvm.ptr -> i64
    %free = arith.cmpi eq, %v, %c0 : i64
    %ok = scf.if %free -> (i1) {
      %pair = llvm.cmpxchg %lk, %c0, %c1 seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      scf.yield %won : i1
    } else {
      %no = arith.constant false
      scf.yield %no : i1
    }
    return %ok : i1
  }

  // Treiber push of rec onto the publication list.
  func.func private @fc_push(%fc: !llvm.ptr, %rec: !llvm.ptr) {
    %true = arith.constant true
    %hp = layout.addr %fc, @fc::@head : !llvm.ptr
    %h0 = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %last = scf.while (%h = %h0) : (!llvm.ptr) -> !llvm.ptr {
      layout.store %h, %rec, @fc_rec::@next : !llvm.ptr, !llvm.ptr
      %pair = llvm.cmpxchg %hp, %h, %rec seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %cur = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
      %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
      %again = arith.xori %ok, %true : i1
      scf.condition(%again) %cur : !llvm.ptr
    } do {
    ^bb0(%seen: !llvm.ptr):
      scf.yield %seen : !llvm.ptr
    }
    return
  }

  // One combining pass (lock held).  Returns 0 when the list was empty,
  // 1 after serving it, 2 when it also held `self`, the caller's own lock
  // request, which is consumed instead of queued.
  func.func private @fc_pass(%fc: !llvm.ptr, %self: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %hp = layout.addr %fc, @fc::@head : !llvm.ptr
    %list = llvm.atomicrmw xchg %hp, %null acq_rel {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %empty = llvm.icmp "eq" %list, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      // The list runs newest to oldest; prepending each record to its
      // output list leaves both lists oldest first.
      %w:6 = scf.while (%r = %list, %bh = %null, %n = %c0, %lh = %null, %lt = %null, %found = %false) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1) -> (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1) {
        %more = llvm.icmp "ne" %r, %null : !llvm.ptr
        scf.condition(%more) %r, %bh, %n, %lh, %lt, %found : !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1
      } do {
      ^bb0(%x: !llvm.ptr, %xbh: !llvm.ptr, %xn: i64, %xlh: !llvm.ptr, %xlt: !llvm.ptr, %xf: i1):
        %nx = layout.load %x, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
        %opp = layout.addr %x, @fc_rec::@op : !llvm.ptr
        %op = llvm.load %opp : !llvm.ptr -> i64
        %islock = arith.cmpi eq, %op, %cm1 : i64
        %o:5 = scf.if %islock -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1) {
          %isself = llvm.icmp "eq" %x, %self : !llvm.ptr
          %q:3 = scf.if %isself -> (!llvm.ptr, !llvm.ptr, i1) {
            scf.yield %xlh, %xlt, %true : !llvm.ptr, !llvm.ptr, i1
          } else {
            layout.store %xlh, %x, @fc_rec::@next : !llvm.ptr, !llvm.ptr
            %first = llvm.icmp "eq" %xlh, %null : !llvm.ptr
            %nlt = arith.select %first, %x, %xlt : !llvm.ptr
            scf.yield %x, %nlt, %xf : !llvm.ptr, !llvm.ptr, i1
          }
          scf.yield %xbh, %xn, %q#0, %q#1, %q#2 : !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1
        } else {
          layout.store %xbh, %x, @fc_rec::@next : !llvm.ptr, !llvm.ptr
          %xn1 = arith.addi %xn, %c1 : i64
          scf.yield %x, %xn1, %xlh, %xlt, %xf : !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1
        }
        scf.yield %nx, %o#0, %o#1, %o#2, %o#3, %o#4 : !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1
      }
      // Lock requests join the holder-private FIFO for handoff.
      %haslock = llvm.icmp "ne" %w#3, %null : !llvm.ptr
      scf.if %haslock {
        %qhp = layout.addr %fc, @fc::@lqhead : !llvm.ptr
        %qtp = layout.addr %fc, @fc::@lqtail : !llvm.ptr
        %qt = llvm.load %qtp : !llvm.ptr -> !llvm.ptr
        %qempty = llvm.icmp "eq" %qt, %null : !llvm.ptr
        scf.if %qempty {
          llvm.store %w#3, %qhp : !llvm.ptr, !llvm.ptr
        } else {
          llvm.store %w#3, %qt : !llvm.ptr, !llvm.ptr
        }
        llvm.store %w#4, %qtp : !llvm.ptr, !llvm.ptr
      }
      %hasbatch = llvm.icmp "ne" %w#1, %null : !llvm.ptr
      scf.if %hasbatch {
        func.call @run_batch(%fc, %w#1) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @decide(%fc, %w#2) : (!llvm.ptr, i64) -> ()
      }
      %pp = layout.addr %fc, @fc::@passes : !llvm.ptr
      %pv = llvm.load %pp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %pv1 = arith.addi %pv, %c1 : i64
      llvm.store %pv1, %pp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %sp = layout.addr %fc, @fc::@served : !llvm.ptr
      %sv = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %sv1 = arith.addi %sv, %w#2 : i64
      llvm.store %sv1, %sp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      %end = scf.while (%d = %w#1) : (!llvm.ptr) -> !llvm.ptr {
        %dmore = llvm.icmp "ne" %d, %null : !llvm.ptr
        scf.condition(%dmore) %d : !llvm.ptr
      } do {
      ^bb0(%e: !llvm.ptr):
        %enx = layout.load %e, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
        %erp = layout.addr %e, @fc_rec::@result : !llvm.ptr
        %ev = llvm.load %erp : !llvm.ptr -> i64
        %esp = layout.addr %e, @fc_rec::@status : !llvm.ptr
        llvm.store %c1, %esp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %ewp = layout.addr %e, @fc_rec::@wait : !llvm.ptr
        llvm.call @wait_wake(%ewp, %ev) : (!llvm.ptr, i64) -> ()
        scf.yield %enx : !llvm.ptr
      }
      %code = arith.select %w#5, %c2, %c1 : i64
      scf.yield %code : i64
    }
    return %res : i64
  }

  // Up to 8 passes (lock held).  True when the lock was handed to a lock
  // requester (the caller no longer holds it), false when the caller still
  // holds it with no lock request queued.
  func.func private @fc_serve(%fc: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cmax = arith.constant 8 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %qhp = layout.addr %fc, @fc::@lqhead : !llvm.ptr
    %qtp = layout.addr %fc, @fc::@lqtail : !llvm.ptr
    %out:2 = scf.while (%n = %c0) : (i64) -> (i64, i1) {
      %r = func.call @fc_pass(%fc, %null) : (!llvm.ptr, !llvm.ptr) -> i64
      %n1 = arith.addi %n, %c1 : i64
      %qh = llvm.load %qhp : !llvm.ptr -> !llvm.ptr
      %handoff = llvm.icmp "ne" %qh, %null : !llvm.ptr
      scf.if %handoff {
        %qn = layout.load %qh, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
        llvm.store %qn, %qhp : !llvm.ptr, !llvm.ptr
        %drained = llvm.icmp "eq" %qn, %null : !llvm.ptr
        scf.if %drained {
          llvm.store %null, %qtp : !llvm.ptr, !llvm.ptr
        }
        // The lock word names the new holder before it is woken.
        %nh = layout.load %qh, @fc_rec::@task : !llvm.ptr -> !llvm.ptr
        %nhi = llvm.ptrtoint %nh : !llvm.ptr to i64
        %one = arith.constant 1 : i64
        %znh = arith.constant 0 : i64
        %nonh = arith.cmpi eq, %nhi, %znh : i64
        %nw = arith.select %nonh, %one, %nhi : i64
        layout.store %nw, %fc, @fc::@lock atomic release : i64, !llvm.ptr
        %gsp = layout.addr %qh, @fc_rec::@status : !llvm.ptr
        llvm.store %c2, %gsp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gwp = layout.addr %qh, @fc_rec::@wait : !llvm.ptr
        llvm.call @wait_wake(%gwp, %c2) : (!llvm.ptr, i64) -> ()
      }
      %idle = arith.cmpi eq, %r, %c0 : i64
      %spent = arith.cmpi uge, %n1, %cmax : i64
      %s0 = arith.ori %idle, %spent : i1
      %stop = arith.ori %s0, %handoff : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %n1, %handoff : i64, i1
    } do {
    ^bb0(%m: i64, %h: i1):
      scf.yield %m : i64
    }
    return %out#1 : i1
  }

  // Combines until the lock is handed off, or released with the list
  // found empty (or another task won it) on the re-read after release.
  func.func private @fc_combine(%fc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %hp = layout.addr %fc, @fc::@head : !llvm.ptr
    scf.while : () -> () {
      %handed = func.call @fc_serve(%fc) : (!llvm.ptr) -> i1
      %again = scf.if %handed -> (i1) {
        scf.yield %false : i1
      } else {
        layout.store %c0, %fc, @fc::@lock atomic seq_cst : i64, !llvm.ptr
        %h = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %pending = llvm.icmp "ne" %h, %null : !llvm.ptr
        %retake = scf.if %pending -> (i1) {
          %t = func.call @fc_trylock(%fc) : (!llvm.ptr) -> i1
          scf.yield %t : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %retake : i1
      }
      scf.condition(%again)
    } do {
      scf.yield
    }
    // The lock is gone: so are the loans it attracted.
    %fl = native.irq_save
    llvm.call @sched_unboost() : () -> ()
    native.irq_restore %fl
    return
  }

  // Runs rec alone on the caller (lock held by it), counted as served
  // directly.
  func.func private @direct(%fc: !llvm.ptr, %rec: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %rec, @fc_rec::@next : !llvm.ptr, !llvm.ptr
    func.call @run_one(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    %dp = layout.addr %fc, @fc::@directs : !llvm.ptr
    func.call @bump(%dp, %c1) : (!llvm.ptr, i64) -> ()
    %sp = layout.addr %fc, @fc::@served : !llvm.ptr
    func.call @bump(%sp, %c1) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @fc_apply(%fc: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %false = arith.constant false
    %opp = layout.addr %rec, @fc_rec::@op : !llvm.ptr
    %op = llvm.load %opp : !llvm.ptr -> i64
    %reserved = arith.cmpi eq, %op, %cm1 : i64
    %r = scf.if %reserved -> (i64) {
      scf.yield %einval : i64
    } else {
      %resp = layout.addr %rec, @fc_rec::@result : !llvm.ptr
      llvm.store %c0, %resp : i64, !llvm.ptr
      %sp = layout.addr %rec, @fc_rec::@status : !llvm.ptr
      llvm.store %c0, %sp : i64, !llvm.ptr
      %job = llvm.call @sched_job_current() : () -> !llvm.ptr
      layout.store %job, %rec, @fc_rec::@job : !llvm.ptr, !llvm.ptr
      layout.store %c1, %rec, @fc_rec::@cost : i64, !llvm.ptr
      // Same owner: the caller holds the lock (fc_lock, or fn applying to
      // its own object).
      %me = func.call @holder_word() : () -> i64
      %lk = layout.load %fc, @fc::@lock atomic monotonic : !llvm.ptr -> i64
      %own = arith.cmpi eq, %lk, %me : i64
      %done = scf.if %own -> (i1) {
        func.call @direct(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %true : i1
      } else {
        %mode = layout.load %fc, @fc::@mode atomic monotonic : !llvm.ptr -> i64
        %cmode = layout.constant @FC_COMBINE
        %lmode = layout.constant @FC_LOCK
        %fast = arith.cmpi ne, %mode, %cmode : i64
        %ran:2 = scf.if %fast -> (i1, i1) {
          %won = func.call @fc_trylock(%fc) : (!llvm.ptr) -> i1
          %lost = arith.xori %won, %true : i1
          func.call @note(%fc, %lost) : (!llvm.ptr, i1) -> ()
          scf.if %lost {
            func.call @wait_enter(%fc) : (!llvm.ptr) -> ()
          }
          %spin = arith.cmpi eq, %mode, %lmode : i64
          %trysp = arith.andi %lost, %spin : i1
          %got = scf.if %trysp -> (i1) {
            %g = func.call @spin_acquire(%fc) : (!llvm.ptr) -> i1
            scf.yield %g : i1
          } else {
            scf.yield %won : i1
          }
          scf.if %got {
            func.call @direct(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @decide(%fc, %c1) : (!llvm.ptr, i64) -> ()
            // Serve what was published meanwhile, then release.
            func.call @fc_combine(%fc) : (!llvm.ptr) -> ()
          }
          scf.yield %got, %lost : i1, i1
        } else {
          scf.yield %false, %true : i1, i1
        }
        scf.if %ran#0 {
        } else {
          %wp = layout.addr %rec, @fc_rec::@wait : !llvm.ptr
          llvm.call @wait_init(%wp) : (!llvm.ptr) -> ()
          %comb = arith.xori %fast, %true : i1
          scf.if %comb {
            func.call @wait_enter(%fc) : (!llvm.ptr) -> ()
          }
          func.call @fc_push(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
          %won = func.call @fc_trylock(%fc) : (!llvm.ptr) -> i1
          scf.if %comb {
            %lost = arith.xori %won, %true : i1
            func.call @note(%fc, %lost) : (!llvm.ptr, i1) -> ()
          }
          scf.if %won {
            func.call @fc_combine(%fc) : (!llvm.ptr) -> ()
          } else {
            func.call @lend(%fc) : (!llvm.ptr) -> ()
          }
          %v = llvm.call @wait_block(%wp) : (!llvm.ptr) -> i64
        }
        scf.if %ran#1 {
          func.call @wait_leave(%fc) : (!llvm.ptr) -> ()
        }
        scf.yield %ran#0 : i1
      }
      %res = llvm.load %resp : !llvm.ptr -> i64
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func @fc_lock(%fc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %rsz = layout.size @fc_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %got = func.call @fc_trylock(%fc) : (!llvm.ptr) -> i1
    %contended = arith.xori %got, %true : i1
    func.call @note(%fc, %contended) : (!llvm.ptr, i1) -> ()
    scf.if %contended {
      func.call @wait_enter(%fc) : (!llvm.ptr) -> ()
      %opp = layout.addr %rec, @fc_rec::@op : !llvm.ptr
      llvm.store %cm1, %opp : i64, !llvm.ptr
      %sp = layout.addr %rec, @fc_rec::@status : !llvm.ptr
      llvm.store %c0, %sp : i64, !llvm.ptr
      %me = llvm.call @sched_current() : () -> !llvm.ptr
      layout.store %me, %rec, @fc_rec::@task : !llvm.ptr, !llvm.ptr
      %wp = layout.addr %rec, @fc_rec::@wait : !llvm.ptr
      llvm.call @wait_init(%wp) : (!llvm.ptr) -> ()
      func.call @fc_push(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
      %won = func.call @fc_trylock(%fc) : (!llvm.ptr) -> i1
      scf.if %won {
        // Our request is still on the list: take it off (serving what is
        // published with it) and keep the lock.
        scf.while : () -> () {
          %r = func.call @fc_pass(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
          %more = arith.cmpi ne, %r, %c2 : i64
          scf.condition(%more)
        } do {
          scf.yield
        }
      } else {
        func.call @lend(%fc) : (!llvm.ptr) -> ()
        %g = llvm.call @wait_block(%wp) : (!llvm.ptr) -> i64
      }
      func.call @wait_leave(%fc) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @fc_unlock(%fc: !llvm.ptr) {
    func.call @fc_combine(%fc) : (!llvm.ptr) -> ()
    return
  }

  func.func @fc_stat(%fc: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %fc, @fc::@passes atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %fc, @fc::@served atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %fc, @fc::@directs atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = layout.load %fc, @fc::@mode atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 4 {
      %o = func.call @fc_overloaded(%fc) : (!llvm.ptr) -> i1
      %v = arith.extui %o : i1 to i64
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
