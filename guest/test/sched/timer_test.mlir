// Timer tests.
//
// test_timer_order: 10000 timers with pseudo-random deadlines over 50 ms,
// armed on one CPU with interrupts off while adding (so none fires before a
// later-added earlier deadline is queued), are all accepted by
// timer_add, all fire, and fire in exact deadline order.
//
// test_timer_lateness: 200 timers with pseudo-random deadlines over 50 ms
// record how late each fired, less the host steal its vCPU accrued after
// its deadline (test/sched/hoststeal.mlir t_late_net: a vCPU the host
// does not run fires nothing); the 99th-percentile of that lateness (the
// 198th smallest of 200) must be at most 2 ms.  Systematic guest lateness
// (slow interrupt path, wrong deadline programming) moves the percentile
// whatever the host does.  Prints "timer: lateness p99 <us> us raw <us>
// us steal max <us> us" (raw: without the steal subtracted).
//
// test_timer_rearm_running: a timer armed on CPU 1 fires there and its
// callback waits (at most 2 s, interrupts off) until the task on CPU 0
// that re-arms it with timer_add sets a release flag after timer_add
// returned -- the shape of a timer re-armed under a lock its callback
// takes (netdrv's transmit timer).  timer_add must return without waiting
// for the callback, and the re-armed timer must fire once more, on CPU 1,
// after the first callback returned (no overlap).  Codes: 1 the first arm
// refused, 2 the callback never started, 4 the re-arm refused, 8 the
// callback was not released within 2 s (timer_add waited for it), 16 not
// exactly two fires within 2 s, 32 overlapping callbacks, 64 a fire off
// CPU 1, 128 no task on CPU 0 or 1.
module {
  llvm.mlir.global internal constant @m_one("timer: one CPU\00")
  // Fire log (@tt_log).
  llvm.mlir.global internal @log(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @cpu_id() -> i64
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.mlir.global external @cpu_count() : i64
  func.func private @t_skip(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @t_late_reset()
  llvm.func @t_late_net(i64) -> i64
  llvm.func @t_late_steal() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_late("timer: lateness p99 \00")
  llvm.mlir.global internal constant @m_late_raw(" us raw \00")
  llvm.mlir.global internal constant @m_late_st(" us steal max \00")
  llvm.mlir.global internal constant @m_late_us(" us\0A\00")

  // Callback of a @tt_rec's timer (argument: the record).
  func.func private @fire(%r: !llvm.ptr) {
    %t = layout.addr %r, @tt_rec::@timer : !llvm.ptr
    %d = layout.load %t, @timer::@deadline : !llvm.ptr -> i64
    %g = llvm.mlir.addressof @log : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %n = layout.load %g, @tt_log::@count : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %g, @tt_log::@count : i64, !llvm.ptr
    %last = layout.load %g, @tt_log::@last : !llvm.ptr -> i64
    layout.store %d, %g, @tt_log::@last : i64, !llvm.ptr
    %ooo = arith.cmpi slt, %d, %last : i64
    scf.if %ooo {
      %o = layout.load %g, @tt_log::@ooo : !llvm.ptr -> i64
      %o1 = arith.addi %o, %c1 : i64
      layout.store %o1, %g, @tt_log::@ooo : i64, !llvm.ptr
    }
    return
  }

  // Arms `n` timers (@tt_rec records) at pseudo-random deadlines in
  // [now + 5 ms, now + 55 ms) on this CPU with interrupts off; returns how
  // many timer_add calls refused.
  func.func private @arm_all(%ts: !llvm.ptr, %n: i64, %fp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %start = llvm.call @monotonic_ns() : () -> i64
    %lead = arith.constant 5000000 : i64
    %base = arith.addi %start, %lead : i64
    %span = arith.constant 50000000 : i64
    %seed = arith.constant -7046029254386353131 : i64
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %true = arith.constant true
    %fl = native.irq_save
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %bad = %c0) -> (i64, i64) : i64 {
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %c = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %c : i64
      %off = arith.remui %x3, %span : i64
      %d = arith.addi %base, %off : i64
      %rsz = layout.size @tt_rec
      %w = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %ts[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = layout.addr %r, @tt_rec::@timer : !llvm.ptr
      llvm.call @timer_init(%t, %fp, %r) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %ok = llvm.call @timer_add(%t, %d) : (!llvm.ptr, i64) -> i1
      %no = arith.xori %ok, %true : i1
      %e = arith.extui %no : i1 to i64
      %bad1 = arith.addi %bad, %e : i64
      scf.yield %x3, %bad1 : i64, i64
    }
    native.irq_restore %fl
    return %res#1 : i64
  }

  func.func @test_timer_order() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 10000 : i64
    %g = llvm.mlir.addressof @log : !llvm.ptr
    layout.store %c0, %g, @tt_log::@count : i64, !llvm.ptr
    layout.store %c0, %g, @tt_log::@last : i64, !llvm.ptr
    layout.store %c0, %g, @tt_log::@ooo : i64, !llvm.ptr
    %rsz = layout.size @tt_rec
    %bytes = arith.muli %n, %rsz : i64
    %ts = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @fire
    %refused = func.call @arm_all(%ts, %n, %fp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // All deadlines are within lead + span; wait past them.
    %wait = arith.constant 80000000 : i64
    %s = llvm.call @sleep_ns(%wait) : (i64) -> i1
    %fired = layout.load %g, @tt_log::@count : !llvm.ptr -> i64
    %ooo = layout.load %g, @tt_log::@ooo : !llvm.ptr -> i64
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    %all = arith.cmpi eq, %fired, %n : i64
    %inorder = arith.cmpi eq, %ooo, %c0 : i64
    %accepted = arith.cmpi eq, %refused, %c0 : i64
    %r0 = arith.select %all, %c0, %c1 : i64
    %r1 = arith.select %inorder, %c0, %c2 : i64
    %r2 = arith.select %accepted, %c0, %c4 : i64
    %r01 = arith.ori %r0, %r1 : i64
    %r = arith.ori %r01, %r2 : i64
    return %r : i64
  }

  // Callback of a @tt_rec's timer (argument: the record): stores the
  // lateness net of host steal and the raw lateness.
  func.func private @late(%r: !llvm.ptr) {
    %now = llvm.call @monotonic_ns() : () -> i64
    %t = layout.addr %r, @tt_rec::@timer : !llvm.ptr
    %d = layout.load %t, @timer::@deadline : !llvm.ptr -> i64
    %net = llvm.call @t_late_net(%d) : (i64) -> i64
    %l = arith.subi %now, %d : i64
    layout.store %l, %r, @tt_rec::@raw : i64, !llvm.ptr
    layout.store %net, %r, @tt_rec::@late : i64, !llvm.ptr
    return
  }

  // The k-th smallest (from 0) of n i64 at a (insertion sort in place,
  // O(n^2) on the few hundred values here).
  func.func private @kth(%a: !llvm.ptr, %n: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c1 to %n step %c1 : i64 {
      %ip = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %ip : !llvm.ptr -> i64
      %j = scf.while (%j = %i) : (i64) -> i64 {
        %pos = arith.cmpi ugt, %j, %c0 : i64
        %shift = scf.if %pos -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %a[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pv = llvm.load %pp : !llvm.ptr -> i64
          %gt = arith.cmpi sgt, %pv, %v : i64
          scf.yield %gt : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%shift) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm = arith.subi %j, %c1 : i64
        %pp = llvm.getelementptr %a[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pv = llvm.load %pp : !llvm.ptr -> i64
        %dp = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pv, %dp : i64, !llvm.ptr
        scf.yield %jm : i64
      }
      %dp = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %dp : i64, !llvm.ptr
    }
    %kp = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r = llvm.load %kp : !llvm.ptr -> i64
    return %r : i64
  }

  func.func @test_timer_lateness() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %neg = arith.constant -1 : i64
    %n = arith.constant 200 : i64
    %rsz = layout.size @tt_rec
    %bytes = arith.muli %n, %rsz : i64
    %lbytes = arith.muli %n, %c8 : i64
    %ts = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %lat = llvm.call @alloc_zeroed(%lbytes) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %w = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %ts[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %neg, %r, @tt_rec::@late : i64, !llvm.ptr
    }
    %fp = work.fn_addr @late
    llvm.call @t_late_reset() : () -> ()
    %refused = func.call @arm_all(%ts, %n, %fp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %wait = arith.constant 80000000 : i64
    %s = llvm.call @sleep_ns(%wait) : (i64) -> i1
    // Net latenesses (unfired timers count as missing), then the raw ones.
    %missing = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %w = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %ts[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = layout.load %r, @tt_rec::@late : !llvm.ptr -> i64
      %unfired = arith.cmpi eq, %v, %neg : i64
      %dp = llvm.getelementptr %lat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %dp : i64, !llvm.ptr
      %u = arith.extui %unfired : i1 to i64
      %m1 = arith.addi %m, %u : i64
      scf.yield %m1 : i64
    }
    %p99i = arith.constant 197 : i64
    %p99 = func.call @kth(%lat, %n, %p99i) : (!llvm.ptr, i64, i64) -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %w = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %ts[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = layout.load %r, @tt_rec::@raw : !llvm.ptr -> i64
      %dp = llvm.getelementptr %lat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %dp : i64, !llvm.ptr
    }
    %raw99 = func.call @kth(%lat, %n, %p99i) : (!llvm.ptr, i64, i64) -> i64
    %stmax = llvm.call @t_late_steal() : () -> i64
    llvm.call @free(%lat) : (!llvm.ptr) -> ()
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    %k1000 = arith.constant 1000 : i64
    %m0 = llvm.mlir.addressof @m_late : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_late_raw : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_late_st : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_late_us : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %pu = arith.divsi %p99, %k1000 : i64
    llvm.call @putu64(%pu) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    %ru = arith.divsi %raw99, %k1000 : i64
    llvm.call @putu64(%ru) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %su = arith.divsi %stmax, %k1000 : i64
    llvm.call @putu64(%su) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %limit = arith.constant 2000000 : i64
    %ontime = arith.cmpi sle, %p99, %limit : i64
    %all = arith.cmpi eq, %missing, %c0 : i64
    %accepted = arith.cmpi eq, %refused, %c0 : i64
    %r0 = arith.select %all, %c0, %c1 : i64
    %r1 = arith.select %ontime, %c0, %c2 : i64
    %r2 = arith.select %accepted, %c0, %c4 : i64
    %r01 = arith.ori %r0, %r1 : i64
    %r = arith.ori %r01, %r2 : i64
    return %r : i64
  }

  // Spins until the i64 at p is nonzero or `ns` passed; true when it is.
  func.func private @spin_set(%p: !llvm.ptr, %ns: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ns : i64
    %r = scf.while : () -> i1 {
      %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %set = arith.cmpi ne, %v, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sge, %now, %end : i64
      %stop = arith.ori %set, %late : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %set : i1
    } do {
    ^bb0(%s: i1):
      native.pause
      scf.yield
    }
    return %r : i1
  }

  // Callback of the @tt_rearm timer (argument: the record).  The first
  // fire waits for @release.
  func.func private @rr_fire(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %two_s = arith.constant 2000000000 : i64
    %in = layout.load %r, @tt_rearm::@inside atomic seq_cst : !llvm.ptr -> i64
    %over = arith.cmpi ne, %in, %c0 : i64
    scf.if %over {
      %o = layout.addr %r, @tt_rearm::@overlap : !llvm.ptr
      %x = llvm.atomicrmw add %o, %c1 seq_cst : !llvm.ptr, i64
    }
    layout.store %c1, %r, @tt_rearm::@inside atomic seq_cst : i64, !llvm.ptr
    %n = layout.load %r, @tt_rearm::@fires atomic acquire : !llvm.ptr -> i64
    %first = arith.cmpi eq, %n, %c0 : i64
    scf.if %first {
      layout.store %c1, %r, @tt_rearm::@started atomic release : i64, !llvm.ptr
      %rp = layout.addr %r, @tt_rearm::@release : !llvm.ptr
      %ok = func.call @spin_set(%rp, %two_s) : (!llvm.ptr, i64) -> i1
      %true = arith.constant true
      %late = arith.xori %ok, %true : i1
      scf.if %late {
        layout.store %c1, %r, @tt_rearm::@timed_out : i64, !llvm.ptr
      }
    }
    %cpu = llvm.call @cpu_id() : () -> i64
    %bit = arith.shli %c1, %cpu : i64
    %cp = layout.addr %r, @tt_rearm::@cpus : !llvm.ptr
    %y = llvm.atomicrmw _or %cp, %bit seq_cst : !llvm.ptr, i64
    layout.store %c0, %r, @tt_rearm::@inside atomic seq_cst : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @tt_rearm::@fires atomic release : i64, !llvm.ptr
    return
  }

  // Task on CPU 1: arms the timer due now (it fires on CPU 1).  0 | 1.
  func.func private @rr_arm(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = layout.addr %r, @tt_rearm::@timer : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %ok = llvm.call @timer_add(%t, %now) : (!llvm.ptr, i64) -> i1
    %v = arith.select %ok, %c0, %c1 : i64
    return %v : i64
  }

  // Task on CPU 0: the test body (codes in the header).
  func.func private @rr_body(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %two_s = arith.constant 2000000000 : i64
    %io = arith.constant 1 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %fa = work.fn_addr @rr_arm
    %h = llvm.call @sched_spawn_on(%fa, %r, %io, %c1) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %noh = llvm.icmp "eq" %h, %null : !llvm.ptr
    %res = scf.if %noh -> (i64) {
      %e = arith.constant 128 : i64
      scf.yield %e : i64
    } else {
      // The arming task is joined only after the release: the callback
      // may interrupt it on CPU 1 right after its timer_add.
      %sp = layout.addr %r, @tt_rearm::@started : !llvm.ptr
      %st = func.call @spin_set(%sp, %two_s) : (!llvm.ptr, i64) -> i1
      %e2 = scf.if %st -> (i64) {
        // The callback runs on CPU 1 and waits for the release.
        %t = layout.addr %r, @tt_rearm::@timer : !llvm.ptr
        %now = llvm.call @monotonic_ns() : () -> i64
        %ok = llvm.call @timer_add(%t, %now) : (!llvm.ptr, i64) -> i1
        %v = arith.select %ok, %c0, %c4 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c2 : i64
      }
      layout.store %c1, %r, @tt_rearm::@release atomic release : i64, !llvm.ptr
      %a = llvm.call @sched_join(%h) : (!llvm.ptr) -> i64
      // Both fires done (or 2 s).
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %two_s : i64
      scf.while : () -> () {
        %f = layout.load %r, @tt_rearm::@fires atomic acquire : !llvm.ptr -> i64
        %more = arith.cmpi ult, %f, %c2 : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %early = arith.cmpi slt, %now, %end : i64
        %go = arith.andi %more, %early : i1
        scf.condition(%go)
      } do {
        native.pause
        scf.yield
      }
      %f = layout.load %r, @tt_rearm::@fires atomic acquire : !llvm.ptr -> i64
      %to = layout.load %r, @tt_rearm::@timed_out : !llvm.ptr -> i64
      %ov = layout.load %r, @tt_rearm::@overlap : !llvm.ptr -> i64
      %cpus = layout.load %r, @tt_rearm::@cpus : !llvm.ptr -> i64
      %bad_a = arith.cmpi ne, %a, %c0 : i64
      %x1 = arith.select %bad_a, %c1, %c0 : i64
      %bad_to = arith.cmpi ne, %to, %c0 : i64
      %x8 = arith.select %bad_to, %c8, %c0 : i64
      %bad_f = arith.cmpi ne, %f, %c2 : i64
      %x16 = arith.select %bad_f, %c16, %c0 : i64
      %bad_ov = arith.cmpi ne, %ov, %c0 : i64
      %x32 = arith.select %bad_ov, %c32, %c0 : i64
      %bad_cpu = arith.cmpi ne, %cpus, %c2 : i64
      %x64 = arith.select %bad_cpu, %c64, %c0 : i64
      %o1 = arith.ori %e2, %x1 : i64
      %o2 = arith.ori %o1, %x8 : i64
      %o3 = arith.ori %o2, %x16 : i64
      %o4 = arith.ori %o3, %x32 : i64
      %o5 = arith.ori %o4, %x64 : i64
      scf.yield %o5 : i64
    }
    return %res : i64
  }

  func.func @test_timer_rearm_running() -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %one = arith.cmpi ult, %ncpu, %c2 : i64
    %r = scf.if %one -> (i64) {
      %m = llvm.mlir.addressof @m_one : !llvm.ptr
      %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    } else {
      %sz = layout.size @tt_rearm
      %rec = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %t = layout.addr %rec, @tt_rearm::@timer : !llvm.ptr
      %fp = work.fn_addr @rr_fire
      llvm.call @timer_init(%t, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %fb = work.fn_addr @rr_body
      %io = arith.constant 1 : i32
      %h = llvm.call @sched_spawn_on(%fb, %rec, %io, %c0) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %noh = llvm.icmp "eq" %h, %null : !llvm.ptr
      %v = scf.if %noh -> (i64) {
        %e = arith.constant 128 : i64
        scf.yield %e : i64
      } else {
        %x = llvm.call @sched_join(%h) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      // A fire still pending or running (failure paths) must be over
      // before the record is freed.
      %c = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    }
    return %r : i64
  }
}
