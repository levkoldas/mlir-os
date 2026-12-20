// Timing wheel tests.
//
// test_wheel_fire: 400 timers with delays 1..700 ms (levels 0 and 1) plus
// one of 4200 ms (level 2, cascaded twice) fire no earlier than their
// expiry tick and at most 3 ms after it plus the host steal time their CPU
// accrued after the expiry tick (t_late_stolen, hoststeal.mlir: a vCPU the
// host does not run fires nothing); every other one of a further 200
// timers is cancelled before expiry and must not fire.
//
// test_wheel_catchup_order: with interrupts off (no scheduler tick advances
// this CPU's wheel), timers at +1..+5 ticks are caught up by one
// wheel_advance call five ticks later and fire in expiry order 1..5.
//
// test_wheel_cascade_exact: a timer armed at a tick that is a multiple of
// 64 with a delay of exactly 64 ticks lives in level 1 and is cascaded on
// its expiry tick; it must fire on that tick, not one later.  Arming at
// that tick takes this CPU's wheel caught up to it: the test sleeps until
// 8 ms before a multiple-of-64 tick b at least 10 ticks ahead and spins
// with interrupts on (the scheduler tick keeps the wheel current) to the
// tick before b, then with interrupts off runs the wheel up to now, spins
// to b, runs the wheel to b (at most two ticks of other timers) and arms.
// A try whose arming missed b (the expiry is not b + 64: the vCPU was
// descheduled past the tick -- a sleep on a loaded host woke 131 ms late
// --, or other timers' callbacks ran past it) is retried, up to 32 tries;
// when every try missed, prints "wheel_cascade: try <k> missed by
// <ticks>, fired <n> callbacks, armed <ns> ns after b, steal <ns> ns" for
// the last one (steal: this vCPU's KVM steal time over the irq-off
// window).  The tries only establish the precondition: an armed timer
// that does not fire on its expiry tick fails at once.
module {
  // fired count, early count, late count, cancelled-but-fired count
  llvm.mlir.global internal @wlog(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // Catch-up log: count, then the record index of each fire in order.
  llvm.mlir.global internal @olog(dense<0> : tensor<6xi64>) {alignment = 8 : i64} : !llvm.array<6 x i64>
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @cpu_id() -> i64
  llvm.func @wheel_timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @wheel_add(!llvm.ptr, i64) -> i64
  llvm.func @wheel_cancel(!llvm.ptr) -> i64
  llvm.func @wheel_advance(i64, i64) -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @t_late_reset()
  llvm.func @t_late_stolen(i64, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_wc("wheel_cascade: try \00")
  llvm.mlir.global internal constant @m_wc_by(" missed by \00")
  llvm.mlir.global internal constant @m_wc_f(", fired \00")
  llvm.mlir.global internal constant @m_wc_at(" callbacks, armed \00")
  llvm.mlir.global internal constant @m_wc_st(" ns after b, steal \00")
  llvm.mlir.global internal constant @m_wc_ns(" ns\0A\00")

  // The wheel's tick: whole milliseconds of monotonic time.
  func.func private @tick() -> i64 {
    %ns = llvm.call @monotonic_ns() : () -> i64
    %ms = arith.constant 1000000 : i64
    %t = arith.divui %ns, %ms : i64
    return %t : i64
  }

  // Spins (interrupts off) until the tick reaches `until`.
  func.func private @spin_to(%until: i64) {
    scf.while : () -> () {
      %t = func.call @tick() : () -> i64
      %wait = arith.cmpi slt, %t, %until : i64
      scf.condition(%wait)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  // @wt_rec tag: record index.  Appends the index to olog.
  func.func private @ord(%rec: !llvm.ptr) {
    %g = llvm.mlir.addressof @olog : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %ip = layout.addr %rec, @wt_rec::@tag : !llvm.ptr
    %idx = llvm.load %ip : !llvm.ptr -> i64
    %n = llvm.load %g : !llvm.ptr -> i64
    %c4 = arith.constant 4 : i64
    %room = arith.cmpi ule, %n, %c4 : i64
    scf.if %room {
      %s = arith.addi %n, %c1 : i64
      %sp = llvm.getelementptr %g[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %idx, %sp : i64, !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %g : i64, !llvm.ptr
    return
  }

  func.func @test_wheel_catchup_order() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %g = llvm.mlir.addressof @olog : !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %c5r = arith.constant 5 : i64
    %rsz5 = layout.size @wt_rec
    %bytes = arith.muli %c5r, %rsz5 : i64
    %recs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @ord
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    // Bring the wheel up to date first so the five ticks are all catch-up.
    %wnow1 = llvm.call @monotonic_ns() : () -> i64
    %pre = llvm.call @wheel_advance(%cpu, %wnow1) : (i64, i64) -> i64
    %errs = scf.for %i = %c0 to %c6 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %valid = arith.cmpi ugt, %i, %c0 : i64
      %r = scf.if %valid -> (i64) {
        %k = arith.subi %i, %c1 : i64
        %rsz = layout.size @wt_rec
        %o = arith.muli %k, %rsz : i64
        %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tm = layout.addr %rec, @wt_rec::@timer : !llvm.ptr
        llvm.call @wheel_timer_init(%tm, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %ip = layout.addr %rec, @wt_rec::@tag : !llvm.ptr
        llvm.store %i, %ip : i64, !llvm.ptr
        %a = llvm.call @wheel_add(%tm, %i) : (!llvm.ptr, i64) -> i64
        scf.yield %a : i64
      } else {
        scf.yield %c0 : i64
      }
      %bad = arith.cmpi ne, %r, %c0 : i64
      %b = arith.extui %bad : i1 to i64
      %e1 = arith.addi %e, %b : i64
      scf.yield %e1 : i64
    }
    // The last timer's expiry tick; one advance then covers all five.
    %c4l = arith.constant 4 : i64
    %lsz = layout.size @wt_rec
    %lo = arith.muli %c4l, %lsz : i64
    %last = llvm.getelementptr %recs[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ltm = layout.addr %last, @wt_rec::@timer : !llvm.ptr
    %lexp = layout.load %ltm, @wheel_timer::@expiry : !llvm.ptr -> i64
    func.call @spin_to(%lexp) : (i64) -> ()
    %wnow2 = llvm.call @monotonic_ns() : () -> i64
    %fired = llvm.call @wheel_advance(%cpu, %wnow2) : (i64, i64) -> i64
    native.irq_restore %fl
    %n = llvm.load %g : !llvm.ptr -> i64
    %wrong = scf.for %i = %c1 to %c6 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %v, %i : i64
      %b = arith.extui %ne : i1 to i64
      %w1 = arith.addi %w, %b : i64
      scf.yield %w1 : i64
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    %c5 = arith.constant 5 : i64
    %all = arith.cmpi eq, %n, %c5 : i64
    %inorder = arith.cmpi eq, %wrong, %c0 : i64
    %noerr = arith.cmpi eq, %errs, %c0 : i64
    %r0 = arith.select %all, %c0, %c1 : i64
    %r1 = arith.select %inorder, %c0, %c2 : i64
    %r2 = arith.select %noerr, %c0, %c4 : i64
    %a = arith.ori %r0, %r1 : i64
    %r = arith.ori %a, %r2 : i64
    return %r : i64
  }

  // @wt_rec tag: fired flag.
  func.func private @hit(%rec: !llvm.ptr) {
    %fp = layout.addr %rec, @wt_rec::@tag : !llvm.ptr
    %c1 = arith.constant 1 : i64
    llvm.store %c1, %fp : i64, !llvm.ptr
    return
  }

  func.func @test_wheel_cascade_exact() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %bytes = layout.size @wt_rec
    %rec = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @hit
    %flagp = layout.addr %rec, @wt_rec::@tag : !llvm.ptr
    %ep0 = layout.addr %rec, @wt_rec::@timer : !llvm.ptr
    %ep = layout.addr %ep0, @wheel_timer::@expiry : !llvm.ptr
    %tm = layout.addr %rec, @wt_rec::@timer : !llvm.ptr
    llvm.call @wheel_timer_init(%tm, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %tries = arith.constant 32 : i64
    %ms = arith.constant 1000000 : i64
    %mask = arith.constant -64 : i64
    %budget = layout.constant @WHEEL_BUDGET
    // Per try: (tries, result, missed by, fired before arming, arming ns
    // after b, steal ns).
    %res:6 = scf.while (%try = %c0, %r0 = %c2, %by0 = %c0, %pf0 = %c0, %at0 = %c0, %sd0 = %c0) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
      %again = arith.cmpi eq, %r0, %c2 : i64
      %more = arith.cmpi ult, %try, %tries : i64
      %loop = arith.andi %again, %more : i1
      scf.condition(%loop) %try, %r0, %by0, %pf0, %at0, %sd0 : i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%try: i64, %r0: i64, %by0: i64, %pf0: i64, %at0: i64, %sd0: i64):
      %t0 = func.call @tick() : () -> i64
      %up0 = arith.addi %t0, %c10 : i64
      %up = arith.addi %up0, %c63 : i64
      %b = arith.andi %up, %mask : i64
      // Asleep until 8 ms before b, then spinning with interrupts on (the
      // scheduler tick keeps the wheel current) to the tick before it.
      %bm8 = arith.subi %b, %c8 : i64
      %wake = arith.muli %bm8, %ms : i64
      %now0 = llvm.call @monotonic_ns() : () -> i64
      %nap = arith.subi %wake, %now0 : i64
      %early = arith.cmpi sgt, %nap, %c0 : i64
      scf.if %early {
        %s = llvm.call @sleep_ns(%nap) : (i64) -> i1
      }
      %bm1 = arith.subi %b, %c1 : i64
      func.call @spin_to(%bm1) : (i64) -> ()
      %fl = native.irq_save
      %cpu = llvm.call @cpu_id() : () -> i64
      %st0 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %wnow2 = llvm.call @monotonic_ns() : () -> i64
      %drain = llvm.call @wheel_advance(%cpu, %wnow2) : (i64, i64) -> i64
      func.call @spin_to(%b) : (i64) -> ()
      %wnow3 = llvm.call @monotonic_ns() : () -> i64
      %pre = llvm.call @wheel_advance(%cpu, %wnow3) : (i64, i64) -> i64
      llvm.store %c0, %flagp : i64, !llvm.ptr
      %a = llvm.call @wheel_add(%tm, %c64) : (!llvm.ptr, i64) -> i64
      %armed = llvm.call @monotonic_ns() : () -> i64
      %st1 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %exp = llvm.load %ep : !llvm.ptr -> i64
      %want = arith.addi %b, %c64 : i64
      %aligned = arith.cmpi eq, %exp, %want : i64
      %res = scf.if %aligned -> (i64) {
        // Advance exactly to the expiry tick (the real tick has reached
        // it): the timer must fire now.  Other timers due by then may fill
        // a call's budget: further calls in the same tick run the rest.
        func.call @spin_to(%exp) : (i64) -> ()
        %wn4 = arith.muli %exp, %ms : i64
        scf.while : () -> () {
          %f = llvm.call @wheel_advance(%cpu, %wn4) : (i64, i64) -> i64
          %full = arith.cmpi eq, %f, %budget : i64
          %hit0 = llvm.load %flagp : !llvm.ptr -> i64
          %none = arith.cmpi eq, %hit0, %c0 : i64
          %go = arith.andi %full, %none : i1
          scf.condition(%go)
        } do {
          scf.yield
        }
        %hit = llvm.load %flagp : !llvm.ptr -> i64
        %ok = arith.cmpi eq, %hit, %c1 : i64
        %v = arith.select %ok, %c0, %c1 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c2 : i64
      }
      %cn = llvm.call @wheel_cancel(%tm) : (!llvm.ptr) -> i64
      native.irq_restore %fl
      %try1 = arith.addi %try, %c1 : i64
      %by = arith.subi %exp, %want : i64
      %bns = arith.muli %b, %ms : i64
      %at = arith.subi %armed, %bns : i64
      %sd = arith.subi %st1, %st0 : i64
      scf.yield %try1, %res, %by, %pre, %at, %sd : i64, i64, i64, i64, i64, i64
    }
    %missed = arith.cmpi eq, %res#1, %c2 : i64
    scf.if %missed {
      %m0 = llvm.mlir.addressof @m_wc : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#0) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_wc_by : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#2) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_wc_f : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#3) : (i64) -> ()
      %m3 = llvm.mlir.addressof @m_wc_at : !llvm.ptr
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#4) : (i64) -> ()
      %m4 = llvm.mlir.addressof @m_wc_st : !llvm.ptr
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#5) : (i64) -> ()
      %m5 = llvm.mlir.addressof @m_wc_ns : !llvm.ptr
      llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    return %res#1 : i64
  }

  func.func private @bump(%i: i64) {
    %g = llvm.mlir.addressof @wlog : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %p, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  // @wt_rec tag: due ns.
  func.func private @fire(%rec: !llvm.ptr) {
    %now = llvm.call @monotonic_ns() : () -> i64
    %dp = layout.addr %rec, @wt_rec::@tag : !llvm.ptr
    %due = llvm.load %dp : !llvm.ptr -> i64
    %cp = layout.addr %rec, @wt_rec::@cancelled : !llvm.ptr
    %cancelled = llvm.load %cp : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    func.call @bump(%c0) : (i64) -> ()
    // The wheel counts whole milliseconds: a timer may fire up to 1 ms
    // before `due` measured in ns (tick boundary), never a full tick early.
    %ms = arith.constant 1000000 : i64
    %early_lim = arith.subi %due, %ms : i64
    %early = arith.cmpi slt, %now, %early_lim : i64
    scf.if %early {
      func.call @bump(%c1) : (i64) -> ()
    }
    // Late: more than 3 ms after `due` less the host steal this CPU
    // accrued after the expiry tick (hoststeal.mlir; the wheel fires in
    // expiry-tick order, the chain's order).
    %tm = layout.addr %rec, @wt_rec::@timer : !llvm.ptr
    %exp = layout.load %tm, @wheel_timer::@expiry : !llvm.ptr -> i64
    %expns = arith.muli %exp, %ms : i64
    %stolen = llvm.call @t_late_stolen(%expns, %now) : (i64, i64) -> i64
    %late_lim0 = arith.constant 3000000 : i64
    %late_lim1 = arith.addi %due, %late_lim0 : i64
    %late_lim = arith.addi %late_lim1, %stolen : i64
    %late = arith.cmpi sgt, %now, %late_lim : i64
    scf.if %late {
      func.call @bump(%c2) : (i64) -> ()
    }
    %wasc = arith.cmpi ne, %cancelled, %c0 : i64
    scf.if %wasc {
      func.call @bump(%c3) : (i64) -> ()
    }
    return
  }

  func.func @test_wheel_fire() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 601 : i64
    %g = llvm.mlir.addressof @wlog : !llvm.ptr
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %p3 = llvm.getelementptr %g[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %p3 : i64, !llvm.ptr
    %rsz601 = layout.size @wt_rec
    %bytes = arith.muli %n, %rsz601 : i64
    %recs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @fire
    llvm.call @t_late_reset() : () -> ()
    %ms = arith.constant 1000000 : i64
    %c700 = arith.constant 700 : i64
    %c400 = arith.constant 400 : i64
    %c600 = arith.constant 600 : i64
    %long = arith.constant 4200 : i64
    %errs = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %rsz = layout.size @wt_rec
      %o = arith.muli %i, %rsz : i64
      %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tm = layout.addr %rec, @wt_rec::@timer : !llvm.ptr
      llvm.call @wheel_timer_init(%tm, %fp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // Delays 1..700 ms spread by a multiplicative hash; the last is 4.2 s.
      %h0 = arith.constant 2654435761 : i64
      %h = arith.muli %i, %h0 : i64
      %m = arith.remui %h, %c700 : i64
      %d0 = arith.addi %m, %c1 : i64
      %islast = arith.cmpi eq, %i, %c600 : i64
      %d = arith.select %islast, %long, %d0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %dns = arith.muli %d, %ms : i64
      %due = arith.addi %now, %dns : i64
      %dp = layout.addr %rec, @wt_rec::@tag : !llvm.ptr
      llvm.store %due, %dp : i64, !llvm.ptr
      %r = llvm.call @wheel_add(%tm, %d) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      %b = arith.extui %bad : i1 to i64
      %e1 = arith.addi %e, %b : i64
      scf.yield %e1 : i64
    }
    // Cancel every other timer among indices 400..599 (delay >= 1 ms;
    // a cancel that loses the race with firing is not counted as such).
    %ncancel = scf.for %i = %c400 to %c600 step %c2 iter_args(%k = %c0) -> (i64) : i64 {
      %rsz = layout.size @wt_rec
      %o = arith.muli %i, %rsz : i64
      %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = layout.addr %rec, @wt_rec::@cancelled : !llvm.ptr
      %tm = layout.addr %rec, @wt_rec::@timer : !llvm.ptr
      %r = llvm.call @wheel_cancel(%tm) : (!llvm.ptr) -> i64
      %done = arith.cmpi eq, %r, %c1 : i64
      scf.if %done {
        llvm.store %c1, %cp : i64, !llvm.ptr
      }
      %k1 = arith.addi %k, %r : i64
      scf.yield %k1 : i64
    }
    %wait = arith.constant 4400000000 : i64
    %s = llvm.call @sleep_ns(%wait) : (i64) -> i1
    %fired = llvm.load %g : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %early = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %late = llvm.load %p2 : !llvm.ptr -> i64
    %wrong = llvm.load %p3 : !llvm.ptr -> i64
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    %expect = arith.subi %n, %ncancel : i64
    %allf = arith.cmpi eq, %fired, %expect : i64
    %noearly = arith.cmpi eq, %early, %c0 : i64
    // Host stalls can delay a tick; allow 1% late.
    %c6 = arith.constant 6 : i64
    %fewlate = arith.cmpi sle, %late, %c6 : i64
    %nowrong = arith.cmpi eq, %wrong, %c0 : i64
    %noerr = arith.cmpi eq, %errs, %c0 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %r0 = arith.select %allf, %c0, %c1 : i64
    %r1 = arith.select %noearly, %c0, %c2 : i64
    %r2 = arith.select %fewlate, %c0, %c4 : i64
    %r3 = arith.select %nowrong, %c0, %c8 : i64
    %r4 = arith.select %noerr, %c0, %c16 : i64
    %a = arith.ori %r0, %r1 : i64
    %b = arith.ori %a, %r2 : i64
    %c = arith.ori %b, %r3 : i64
    %r = arith.ori %c, %r4 : i64
    return %r : i64
  }
}
