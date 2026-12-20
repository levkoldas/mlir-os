// Tickless timer tests (sched/idle.mlir, sched/timer.mlir, sched/wheel.mlir,
// sync/rcu.mlir).
//
// test_tick_idle_stops: while the test sleeps 100 ms, at least one CPU
// takes fewer than 20 interrupts (a periodic 1 ms tick would give it 100).
// test_tick_single_task: a task alone on the last CPU spins 200 ms and its
// CPU must take fewer than 100 interrupts; meanwhile synchronize_rcu from
// CPU 0 must return within 100 ms (the spinning CPU reports no quiescent
// state by itself; the grace period kicks it), less the larger of the two
// vCPUs' host steal time (KVM steal time) meanwhile: while the host does
// not run either one, the grace period cannot end.  A slow grace period
// prints "tick_single: grace <ns> steal <ns> <ns>": the steal time CPU 0
// and the spinning CPU accrued.
// test_timer_remote_kick: CPU 0 arms 50 wheel timers of 5 ms on the last
// (idle, tick-stopped) CPU; the first must fire within 3 ms of its expiry
// tick (the remote insert kicked that CPU's timer) plus the host steal that
// CPU accrued after it (t_late_stolen, hoststeal.mlir), and the burst may
// cost that CPU at most 4 interrupts before the expiry (kicks coalesce,
// and a later deadline sends none).
// test_wheel_budget: 200 timers expiring in the same tick are fired in
// batches of WHEEL_BUDGET (64, 64, 64, 8) by successive wheel_advance calls,
// in arming order.
module {
  llvm.mlir.global external @cpu_count() : i64
  // Remote-kick log: fired count, first fire time, its host steal.
  llvm.mlir.global internal @klog(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  // Budget log: fired count, then the order violations.
  llvm.mlir.global internal @blog(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @cpu_id() -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @t_late_reset()
  llvm.func @t_late_stolen(i64, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_ts("tick_single: grace \00 steal \00 \00\0A\00")
  llvm.mlir.global internal constant @m_ti("tick_single: interrupts \00\0A\00")
  llvm.func @synchronize_rcu()
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wheel_timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @wheel_add(!llvm.ptr, i64) -> i64
  llvm.func @wheel_add_on(!llvm.ptr, i64, i64) -> i64
  llvm.func @wheel_cancel(!llvm.ptr) -> i64
  llvm.func @wheel_advance(i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @isr(%cpu: i64) -> i64 {
    %p = work.percpu_ref_of %cpu, @percpu::@isr_entries
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @spin_until(%t: i64) {
    scf.while : () -> () {
      %n = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %n, %t : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  func.func @test_tick_idle_stops() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %before = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @isr(%i) : (i64) -> i64
      %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    %ms100 = arith.constant 100000000 : i64
    %s = llvm.call @sleep_ns(%ms100) : (i64) -> i1
    %big = arith.constant 9223372036854775807 : i64
    %min = scf.for %i = %c0 to %n step %c1 iter_args(%m = %big) -> (i64) : i64 {
      %v = func.call @isr(%i) : (i64) -> i64
      %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b = llvm.load %p : !llvm.ptr -> i64
      %d = arith.subi %v, %b : i64
      %m1 = arith.minsi %m, %d : i64
      scf.yield %m1 : i64
    }
    %c20 = arith.constant 20 : i64
    %quiet = arith.cmpi slt, %min, %c20 : i64
    %r = func.call @t_expect(%c0, %quiet, %c1) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // Spins 200 ms alone on its CPU; returns that CPU's interrupt count.
  func.func private @lone_spin(%unused: !llvm.ptr) -> i64 {
    %cpu = llvm.call @cpu_id() : () -> i64
    %ms60 = arith.constant 200000000 : i64
    %e0 = func.call @isr(%cpu) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ms60 : i64
    func.call @spin_until(%end) : (i64) -> ()
    %e1 = func.call @isr(%cpu) : (i64) -> i64
    %d = arith.subi %e1, %e0 : i64
    return %d : i64
  }

  // On CPU 0: start the spinner on the last CPU, then time a grace period.
  func.func private @single_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @lone_spin(%z) batch on %last
    %ms10 = arith.constant 10000000 : i64
    %s = llvm.call @sleep_ns(%ms10) : (i64) -> i1
    %me = llvm.call @cpu_id() : () -> i64
    %sa0 = llvm.call @kvm_steal_ns(%me) : (i64) -> i64
    %sb0 = llvm.call @kvm_steal_ns(%last) : (i64) -> i64
    %g0 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @synchronize_rcu() : () -> ()
    %g1 = llvm.call @monotonic_ns() : () -> i64
    %sa1 = llvm.call @kvm_steal_ns(%me) : (i64) -> i64
    %sb1 = llvm.call @kvm_steal_ns(%last) : (i64) -> i64
    %ints = work.join %t
    %c100 = arith.constant 100 : i64
    %quiet = arith.cmpi slt, %ints, %c100 : i64
    %acc0 = func.call @t_expect(%c0, %quiet, %c1) : (i64, i1, i64) -> i64
    scf.if %quiet {
    } else {
      %mi = llvm.mlir.addressof @m_ti : !llvm.ptr
      llvm.call @puts(%mi) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ints) : (i64) -> ()
      %mi1 = llvm.getelementptr %mi[25] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%mi1) : (!llvm.ptr) -> ()
    }
    %gp = arith.subi %g1, %g0 : i64
    // Host steal time (KVM steal time) of either vCPU delays the grace
    // period without any guest work being slow: the larger of the two is
    // deducted (they may overlap); -1 without KVM steal time: none.
    %da0 = arith.subi %sa1, %sa0 : i64
    %db0 = arith.subi %sb1, %sb0 : i64
    %da = arith.maxsi %da0, %c0 : i64
    %db = arith.maxsi %db0, %c0 : i64
    %known = arith.cmpi sge, %sa0, %c0 : i64
    %dmax = arith.maxsi %da, %db : i64
    %stolen = arith.select %known, %dmax, %c0 : i64
    %net = arith.subi %gp, %stolen : i64
    %ms100 = arith.constant 100000000 : i64
    %fast = arith.cmpi slt, %net, %ms100 : i64
    scf.if %fast {
    } else {
      %m = llvm.mlir.addressof @m_ts : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%gp) : (i64) -> ()
      %m1 = llvm.getelementptr %m[20] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%da0) : (i64) -> ()
      %m2 = llvm.getelementptr %m[28] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%db0) : (i64) -> ()
      %m3 = llvm.getelementptr %m[30] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    }
    %acc1 = func.call @t_expect(%acc0, %fast, %c2) : (i64, i1, i64) -> i64
    return %acc1 : i64
  }

  func.func @test_tick_single_task() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @single_driver(%z) interactive on %c0
    %r = work.join %t
    return %r : i64
  }

  // Wheel callback (arg: its timer): count, and the time of the first fire
  // and the host steal its CPU accrued after the expiry tick.
  func.func private @kfire(%tm: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @klog : !llvm.ptr
    %old = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    %first = arith.cmpi eq, %old, %c0 : i64
    scf.if %first {
      %now = llvm.call @monotonic_ns() : () -> i64
      %exp = layout.load %tm, @wheel_timer::@expiry : !llvm.ptr -> i64
      %msns = arith.constant 1000000 : i64
      %expns = arith.muli %exp, %msns : i64
      %st = llvm.call @t_late_stolen(%expns, %now) : (i64, i64) -> i64
      %sp = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %st, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %tp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %now, %tp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  func.func private @kick_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c50 = arith.constant 50 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %g = llvm.mlir.addressof @klog : !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %tsz = layout.size @wheel_timer
    %bytes = arith.muli %tsz, %c50 : i64
    %tms = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @kfire
    %z = llvm.mlir.zero : !llvm.ptr
    // Let the target settle into its tick-stopped idle state.
    %ms20 = arith.constant 20000000 : i64
    %s0 = llvm.call @sleep_ns(%ms20) : (i64) -> i1
    llvm.call @t_late_reset() : () -> ()
    %e0 = func.call @isr(%last) : (i64) -> i64
    %bad = scf.for %k = %c0 to %c50 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %o = arith.muli %k, %tsz : i64
      %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @wheel_timer_init(%tm, %fp, %tm) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %r = llvm.call @wheel_add_on(%tm, %c5, %last) : (!llvm.ptr, i64, i64) -> i64
      %ne = arith.cmpi ne, %r, %c0 : i64
      %ni = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %ni : i64
      scf.yield %b1 : i64
    }
    %e1 = func.call @isr(%last) : (i64) -> i64
    %exp = layout.load %tms, @wheel_timer::@expiry : !llvm.ptr -> i64
    %ms50 = arith.constant 50000000 : i64
    %s1 = llvm.call @sleep_ns(%ms50) : (i64) -> i1
    %fired = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %tp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %at = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %k = %c0 to %c50 step %c1 : i64 {
      %o = arith.muli %k, %tsz : i64
      %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @wheel_cancel(%tm) : (!llvm.ptr) -> i64
    }
    llvm.call @free(%tms) : (!llvm.ptr) -> ()
    %bad0 = arith.cmpi eq, %bad, %c0 : i64
    %acc0 = func.call @t_expect(%c0, %bad0, %c1) : (i64, i1, i64) -> i64
    %all = arith.cmpi eq, %fired, %c50 : i64
    %acc1 = func.call @t_expect(%acc0, %all, %c2) : (i64, i1, i64) -> i64
    %msns = arith.constant 1000000 : i64
    %expns = arith.muli %exp, %msns : i64
    %sp = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %stolen = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %late0 = arith.subi %at, %expns : i64
    %late = arith.subi %late0, %stolen : i64
    %ms3 = arith.constant 3000000 : i64
    %ontime = arith.cmpi slt, %late, %ms3 : i64
    %acc2 = func.call @t_expect(%acc1, %ontime, %c3) : (i64, i1, i64) -> i64
    %kicks = arith.subi %e1, %e0 : i64
    %few = arith.cmpi sle, %kicks, %c4 : i64
    %acc3 = func.call @t_expect(%acc2, %few, %c4) : (i64, i1, i64) -> i64
    return %acc3 : i64
  }

  func.func @test_timer_remote_kick() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @kick_driver(%z) interactive on %c0
    %r = work.join %t
    return %r : i64
  }

  // Budget callback: arg is the timer's index; checks arming order.
  func.func private @bfire(%arg: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @blog : !llvm.ptr
    %idx = llvm.ptrtoint %arg : !llvm.ptr to i64
    %n = llvm.load %g : !llvm.ptr -> i64
    %wrong = arith.cmpi ne, %idx, %n : i64
    scf.if %wrong {
      %bp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %b = llvm.load %bp : !llvm.ptr -> i64
      %b1 = arith.addi %b, %c1 : i64
      llvm.store %b1, %bp : i64, !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %g : i64, !llvm.ptr
    return
  }

  func.func @test_wheel_budget() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c200 = arith.constant 200 : i64
    %g = llvm.mlir.addressof @blog : !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %bp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %bp : i64, !llvm.ptr
    %tsz = layout.size @wheel_timer
    %bytes = arith.muli %tsz, %c200 : i64
    %tms = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %fp = work.fn_addr @bfire
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    // Bring the wheel up to date, then arm all 200 one tick ahead.
    %w0 = llvm.call @monotonic_ns() : () -> i64
    %pre = llvm.call @wheel_advance(%cpu, %w0) : (i64, i64) -> i64
    scf.for %k = %c0 to %c200 step %c1 : i64 {
      %o = arith.muli %k, %tsz : i64
      %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = llvm.inttoptr %k : i64 to !llvm.ptr
      llvm.call @wheel_timer_init(%tm, %fp, %a) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %r = llvm.call @wheel_add(%tm, %c1) : (!llvm.ptr, i64) -> i64
    }
    // Every timer of one arming tick shares the expiry; the last one's
    // covers them all.
    %lo = arith.muli %c200, %tsz : i64
    %lo1 = arith.subi %lo, %tsz : i64
    %lt = llvm.getelementptr %tms[%lo1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %exp = layout.load %lt, @wheel_timer::@expiry : !llvm.ptr -> i64
    %msns = arith.constant 1000000 : i64
    %expns = arith.muli %exp, %msns : i64
    func.call @spin_until(%expns) : (i64) -> ()
    %w1 = llvm.call @monotonic_ns() : () -> i64
    %f1 = llvm.call @wheel_advance(%cpu, %w1) : (i64, i64) -> i64
    %f2 = llvm.call @wheel_advance(%cpu, %w1) : (i64, i64) -> i64
    %f3 = llvm.call @wheel_advance(%cpu, %w1) : (i64, i64) -> i64
    %f4 = llvm.call @wheel_advance(%cpu, %w1) : (i64, i64) -> i64
    %f5 = llvm.call @wheel_advance(%cpu, %w1) : (i64, i64) -> i64
    native.irq_restore %fl
    scf.for %k = %c0 to %c200 step %c1 : i64 {
      %o = arith.muli %k, %tsz : i64
      %tm = llvm.getelementptr %tms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @wheel_cancel(%tm) : (!llvm.ptr) -> i64
    }
    llvm.call @free(%tms) : (!llvm.ptr) -> ()
    %e1 = arith.cmpi eq, %f1, %c64 : i64
    %e2 = arith.cmpi eq, %f2, %c64 : i64
    %e3 = arith.cmpi eq, %f3, %c64 : i64
    %e4 = arith.cmpi eq, %f4, %c8 : i64
    %e5 = arith.cmpi eq, %f5, %c0 : i64
    %acc1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %acc2 = func.call @t_expect(%acc1, %e2, %c2) : (i64, i1, i64) -> i64
    %acc3 = func.call @t_expect(%acc2, %e3, %c3) : (i64, i1, i64) -> i64
    %acc4 = func.call @t_expect(%acc3, %e4, %c4) : (i64, i1, i64) -> i64
    %acc5 = func.call @t_expect(%acc4, %e5, %c5) : (i64, i1, i64) -> i64
    %wrong = llvm.load %bp : !llvm.ptr -> i64
    %inorder = arith.cmpi eq, %wrong, %c0 : i64
    %c6 = arith.constant 6 : i64
    %acc6 = func.call @t_expect(%acc5, %inorder, %c6) : (i64, i1, i64) -> i64
    return %acc6 : i64
  }
}
