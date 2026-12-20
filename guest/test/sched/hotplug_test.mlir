// CPU hotplug test (sched/hotplug.mlir).
//
// test_cpu_offline: on the last CPU sit a pinned task blocked on a wait
// object, three pinned 20 ms spinners, an exact timer and a wheel timer
// (both 300 ms out, so the offline surely moves them first even when the
// stopper waits behind the spinners).  Taking the CPU offline from CPU 0
// must succeed; the spinners finish, the blocked task wakes and runs, and
// both timers fire within 50 ms of their time not counting host steal
// time on the CPU that fires them (KVM steal time: the host keeping the
// woken vCPU runnable but not running), all on other CPUs; a pinned
// spawn there fails while it is offline.  Bringing it back online, a
// pinned spawn runs there again.  Skipped on a single CPU.  Prints
// "cpu_offline: exact cpu C late_us L own_us O wheel cpu C late_us L
// own_us O" (raw lateness and lateness less the firing CPU's host steal).
//
// test_cpu_offline_deps: on the last CPU sit, all blocked, a pinned joiner
// J waiting for its child C (blocked on a wait object), a pinned mutex
// owner O (blocked on a wait object while holding M) and a pinned donor D
// blocked in mutex_lock(M), lending O its urgency.  With the CPU offline,
// wheel timers armed on it wake C and O from its own interrupts: C, O, D
// and J must all run on online CPUs.  Back online, a task pinned there
// holding M again receives a donor's loan (urgency 2048 while blocked),
// and a joiner pinned there joins its child.  Skipped on a single CPU.
module {
  llvm.mlir.global external @cpu_count() : i64
  // cpu of: 0 woken task, 1 exact timer, 2 wheel timer; 3/4 timer
  // lateness; 5/6 that CPU's KVM steal time when the timer fired.
  llvm.mlir.global internal @where(dense<-1> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal @wobj(dense<0> : tensor<4xi64>) {alignment = 16 : i64} : !llvm.array<4 x i64>
  // Timers: exact (@timer, 48 B), wheel (@wheel_timer, 48 B).
  llvm.mlir.global internal @tms(dense<0> : tensor<12xi64>) {alignment = 16 : i64} : !llvm.array<12 x i64>
  llvm.mlir.global internal @due(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_single("one CPU\00")
  llvm.mlir.global internal constant @m_late("cpu_offline: exact cpu \00")
  llvm.mlir.global internal constant @m_wheel(" wheel cpu \00")
  llvm.mlir.global internal constant @m_lat(" late_us \00")
  llvm.mlir.global internal constant @m_own(" own_us \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  // test_cpu_offline_deps: cpu of 0 C, 1 O, 2 D, 3 J after the wake-ups,
  // 4/5 the wheel callbacks waking C/O; 6 the owner task after onlining.
  llvm.mlir.global internal @dwhere(dense<-1> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  // Wait objects: 0 C's, 1 O's, 2 "O holds M".
  llvm.mlir.global internal @dobjs(dense<0> : tensor<12xi64>) {alignment = 16 : i64} : !llvm.array<12 x i64>
  llvm.mlir.global internal @dmtx(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  // Two @wheel_timer.
  llvm.mlir.global internal @dtms(dense<0> : tensor<12xi64>) {alignment = 16 : i64} : !llvm.array<12 x i64>
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @cpu_id() -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @wheel_timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @wheel_add(!llvm.ptr, i64) -> i64
  llvm.func @wheel_cancel(!llvm.ptr) -> i64
  llvm.func @sched_cpu_offline(i64) -> i64
  llvm.func @sched_cpu_online_up(i64) -> i64
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @wheel_add_on(!llvm.ptr, i64, i64) -> i64
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_urgency(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_skip(!llvm.ptr) -> i64

  func.func private @slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @where : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @note(%i: i64) {
    %cpu = llvm.call @cpu_id() : () -> i64
    %p = func.call @slot(%i) : (i64) -> !llvm.ptr
    llvm.store %cpu, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @late(%i: i64) {
    %now = llvm.call @monotonic_ns() : () -> i64
    %dg = llvm.mlir.addressof @due : !llvm.ptr
    %d = llvm.load %dg : !llvm.ptr -> i64
    %l = arith.subi %now, %d : i64
    %p = func.call @slot(%i) : (i64) -> !llvm.ptr
    llvm.store %l, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @stolen(%i: i64) {
    %cpu = llvm.call @cpu_id() : () -> i64
    %st = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %p = func.call @slot(%i) : (i64) -> !llvm.ptr
    llvm.store %st, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @exact_fire(%unused: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    func.call @note(%c1) : (i64) -> ()
    func.call @late(%c3) : (i64) -> ()
    func.call @stolen(%c5) : (i64) -> ()
    return
  }
  func.func private @wheel_fire(%unused: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    func.call @note(%c2) : (i64) -> ()
    func.call @late(%c4) : (i64) -> ()
    func.call @stolen(%c6) : (i64) -> ()
    return
  }

  // Lateness of the timer whose slots are cpu `wi`, lateness `li`, steal
  // at firing `si`, less the host steal time its CPU accrued since `snap`
  // (per-CPU steal sampled 2 ms before the deadline; no deduction
  // without KVM steal time or when the timer did not fire).
  func.func private @own_late(%snap: !llvm.ptr, %n: i64, %wi: i64, %li: i64, %si: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %wp = func.call @slot(%wi) : (i64) -> !llvm.ptr
    %w = llvm.load %wp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %lp = func.call @slot(%li) : (i64) -> !llvm.ptr
    %l = llvm.load %lp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %sp = func.call @slot(%si) : (i64) -> !llvm.ptr
    %sf = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %lo = arith.cmpi sge, %w, %c0 : i64
    %hi = arith.cmpi slt, %w, %n : i64
    %valid = arith.andi %lo, %hi : i1
    %r = scf.if %valid -> (i64) {
      %bp = llvm.getelementptr %snap[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s0 = llvm.load %bp : !llvm.ptr -> i64
      %h0 = arith.cmpi sge, %s0, %c0 : i64
      %h1 = arith.cmpi sge, %sf, %c0 : i64
      %have = arith.andi %h0, %h1 : i1
      %d0 = arith.subi %sf, %s0 : i64
      %d1 = arith.maxsi %d0, %c0 : i64
      %d = arith.select %have, %d1, %c0 : i64
      %own = arith.subi %l, %d : i64
      scf.yield %own : i64
    } else {
      scf.yield %l : i64
    }
    return %r : i64
  }

  func.func private @blocked(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = work.wait %o
    func.call @note(%c0) : (i64) -> ()
    return %c0 : i64
  }

  func.func private @spinner(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms20 = arith.constant 20000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ms20 : i64
    scf.while : () -> () {
      %n = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %n, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  // On the target CPU: arm both timers 300 ms out.
  func.func private @arm_timers(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c30 = arith.constant 300 : i64
    %ms30 = arith.constant 300000000 : i64
    %g = llvm.mlir.addressof @tms : !llvm.ptr
    %wt = llvm.getelementptr %g[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ef = work.fn_addr @exact_fire
    %wf = work.fn_addr @wheel_fire
    llvm.call @timer_init(%g, %ef, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @wheel_timer_init(%wt, %wf, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %d = arith.addi %now, %ms30 : i64
    %dg = llvm.mlir.addressof @due : !llvm.ptr
    llvm.store %d, %dg : i64, !llvm.ptr
    %a = llvm.call @timer_add(%g, %d) : (!llvm.ptr, i64) -> i1
    %b = llvm.call @wheel_add(%wt, %c30) : (!llvm.ptr, i64) -> i64
    return %c0 : i64
  }

  func.func private @report(%unused: !llvm.ptr) -> i64 {
    %cpu = llvm.call @cpu_id() : () -> i64
    return %cpu : i64
  }

  // Prints both timers' firing CPU, raw lateness and lateness less the
  // host steal time (us; negative values print as 0), so a failure of
  // check 7 or 8 shows whether the host or the guest was late.
  func.func private @say_late(%w1: i64, %li1: i64, %own1: i64, %w2: i64, %li2: i64, %own2: i64) {
    %c0 = arith.constant 0 : i64
    %k = arith.constant 1000 : i64
    %p1 = func.call @slot(%li1) : (i64) -> !llvm.ptr
    %r1 = llvm.load %p1 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p2 = func.call @slot(%li2) : (i64) -> !llvm.ptr
    %r2 = llvm.load %p2 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ml = llvm.mlir.addressof @m_late : !llvm.ptr
    %mw = llvm.mlir.addressof @m_wheel : !llvm.ptr
    %mt = llvm.mlir.addressof @m_lat : !llvm.ptr
    %mo = llvm.mlir.addressof @m_own : !llvm.ptr
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    %a1 = arith.maxsi %r1, %c0 : i64
    %b1 = arith.maxsi %own1, %c0 : i64
    %a2 = arith.maxsi %r2, %c0 : i64
    %b2 = arith.maxsi %own2, %c0 : i64
    %ua1 = arith.divui %a1, %k : i64
    %ub1 = arith.divui %b1, %k : i64
    %ua2 = arith.divui %a2, %k : i64
    %ub2 = arith.divui %b2, %k : i64
    llvm.call @puts(%ml) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w1) : (i64) -> ()
    llvm.call @puts(%mt) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ua1) : (i64) -> ()
    llvm.call @puts(%mo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ub1) : (i64) -> ()
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w2) : (i64) -> ()
    llvm.call @puts(%mt) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ua2) : (i64) -> ()
    llvm.call @puts(%mo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ub2) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    return
  }

  func.func private @driver(%unused: !llvm.ptr) -> i64 {
    %true_d = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %batch = arith.constant 2 : i32
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %tgt = arith.subi %n, %c1 : i64
    %o = llvm.mlir.addressof @wobj : !llvm.ptr
    llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
    %z = llvm.mlir.zero : !llvm.ptr
    %bp = work.fn_addr @blocked
    %tb = llvm.call @sched_spawn_on(%bp, %o, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %ta = work.spawn @arm_timers(%z) batch on %tgt
    %ra = work.join %ta
    %sp = work.fn_addr @spinner
    %ts = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %t = llvm.call @sched_spawn_on(%sp, %z, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    %ms2 = arith.constant 2000000 : i64
    %s0 = llvm.call @sleep_ns(%ms2) : (i64) -> i1
    %rc = llvm.call @sched_cpu_offline(%tgt) : (i64) -> i64
    %acc0 = func.call @t_expect_eq(%c0, %rc, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %on1 = llvm.call @sched_cpu_online(%tgt) : (i64) -> i1
    %off = arith.xori %on1, %true_d : i1
    %acc1 = func.call @t_expect(%acc0, %off, %c2) : (i64, i1, i64) -> i64
    // Pinned spawns there fail while it is offline.
    %rp = work.fn_addr @report
    %tn = llvm.call @sched_spawn_on(%rp, %z, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %null = llvm.icmp "eq" %tn, %z : !llvm.ptr
    %acc2 = func.call @t_expect(%acc1, %null, %c3) : (i64, i1, i64) -> i64
    work.wake %o, %c0
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %rb = work.join %tb
    // Sample every CPU's host steal time 2 ms before the deadline (a
    // halted vCPU's record is current: it accrues steal only while
    // runnable), then wait until 200 ms past it.
    %dg = llvm.mlir.addressof @due : !llvm.ptr
    %due = llvm.load %dg : !llvm.ptr -> i64
    %ms2b = arith.constant 2000000 : i64
    %pre = arith.subi %due, %ms2b : i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %w1n = arith.subi %pre, %t1 : i64
    %early = arith.cmpi sgt, %w1n, %c0 : i64
    scf.if %early {
      %sl = llvm.call @sleep_ns(%w1n) : (i64) -> i1
    }
    %snap = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %st = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
      %snp = llvm.getelementptr %snap[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %st, %snp : i64, !llvm.ptr
    }
    %ms200 = arith.constant 200000000 : i64
    %end = arith.addi %due, %ms200 : i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %w2n = arith.subi %end, %t2 : i64
    %more = arith.cmpi sgt, %w2n, %c0 : i64
    scf.if %more {
      %sl = llvm.call @sleep_ns(%w2n) : (i64) -> i1
    }
    %s0p = func.call @slot(%c0) : (i64) -> !llvm.ptr
    %w0 = llvm.load %s0p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s1p = func.call @slot(%c1) : (i64) -> !llvm.ptr
    %w1 = llvm.load %s1p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s2p = func.call @slot(%c2) : (i64) -> !llvm.ptr
    %w2 = llvm.load %s2p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %neg = arith.constant -1 : i64
    %moved0a = arith.cmpi ne, %w0, %tgt : i64
    %moved0b = arith.cmpi ne, %w0, %neg : i64
    %moved0 = arith.andi %moved0a, %moved0b : i1
    %acc3 = func.call @t_expect(%acc2, %moved0, %c4) : (i64, i1, i64) -> i64
    %moved1a = arith.cmpi ne, %w1, %tgt : i64
    %moved1b = arith.cmpi ne, %w1, %neg : i64
    %moved1 = arith.andi %moved1a, %moved1b : i1
    %acc4 = func.call @t_expect(%acc3, %moved1, %c5) : (i64, i1, i64) -> i64
    %moved2a = arith.cmpi ne, %w2, %tgt : i64
    %moved2b = arith.cmpi ne, %w2, %neg : i64
    %moved2 = arith.andi %moved2a, %moved2b : i1
    %acc5 = func.call @t_expect(%acc4, %moved2, %c6) : (i64, i1, i64) -> i64
    %ms20 = arith.constant 50000000 : i64
    %l1 = func.call @own_late(%snap, %n, %c1, %c3, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %l2 = func.call @own_late(%snap, %n, %c2, %c4, %c6) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi slt, %l1, %ms20 : i64
    %ok2 = arith.cmpi slt, %l2, %ms20 : i64
    func.call @say_late(%w1, %c3, %l1, %w2, %c4, %l2) : (i64, i64, i64, i64, i64, i64) -> ()
    %acc6 = func.call @t_expect(%acc5, %ok1, %c7) : (i64, i1, i64) -> i64
    %acc7 = func.call @t_expect(%acc6, %ok2, %c8) : (i64, i1, i64) -> i64
    // Back online: a pinned task runs there.
    %ru = llvm.call @sched_cpu_online_up(%tgt) : (i64) -> i64
    %acc8 = func.call @t_expect_eq(%acc7, %ru, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %tr = llvm.call @sched_spawn_on(%rp, %z, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %nn = llvm.icmp "ne" %tr, %z : !llvm.ptr
    %acc9 = func.call @t_expect(%acc8, %nn, %c10) : (i64, i1, i64) -> i64
    %acc10 = scf.if %nn -> (i64) {
      %ran = work.join %tr
      %a = func.call @t_expect_eq(%acc9, %ran, %tgt, %c11) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %acc9 : i64
    }
    %g = llvm.mlir.addressof @tms : !llvm.ptr
    %wt = llvm.getelementptr %g[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %x1 = llvm.call @timer_cancel(%g) : (!llvm.ptr) -> i1
    %x2 = llvm.call @wheel_cancel(%wt) : (!llvm.ptr) -> i64
    return %acc10 : i64
  }

  func.func @test_cpu_offline() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %single = arith.cmpi sle, %n, %c1 : i64
    %r = scf.if %single -> (i64) {
      %m = llvm.mlir.addressof @m_single : !llvm.ptr
      %s = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      %t = work.spawn @driver(%z) interactive on %c0
      %v = work.join %t
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- test_cpu_offline_deps ---------------------------------------------===//

  func.func private @dslot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @dwhere : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @dnote(%i: i64) {
    %cpu = llvm.call @cpu_id() : () -> i64
    %p = func.call @dslot(%i) : (i64) -> !llvm.ptr
    llvm.store %cpu, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @dget(%i: i64) -> i64 {
    %p = func.call @dslot(%i) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @dobj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @dobjs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @dreset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %o = func.call @dobj(%i) : (i64) -> !llvm.ptr
      llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
    }
    return
  }

  // C: blocks on object 0.
  func.func private @dchild(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %o = func.call @dobj(%c0) : (i64) -> !llvm.ptr
    %v = work.wait %o
    func.call @dnote(%c0) : (i64) -> ()
    return %c0 : i64
  }
  // J: spawns C (from its CPU's deque) and joins it.
  func.func private @djoiner(%unused: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @dchild(%z) batch
    %r = work.join %t
    func.call @dnote(%c3) : (i64) -> ()
    return %r : i64
  }
  // O: takes M, says so, blocks on object 1, then releases M.
  func.func private @downer(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %si = llvm.ptrtoint %self : !llvm.ptr to i64
    %p6 = func.call @dslot(%c6) : (i64) -> !llvm.ptr
    llvm.store %si, %p6 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
    %held = func.call @dobj(%c2) : (i64) -> !llvm.ptr
    work.wake %held, %c0
    %o = func.call @dobj(%c1) : (i64) -> !llvm.ptr
    %v = work.wait %o
    func.call @dnote(%c1) : (i64) -> ()
    llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // D: blocks in mutex_lock(M), lending O its urgency.
  func.func private @ddonor(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
    func.call @dnote(%c2) : (i64) -> ()
    llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // Wheel callbacks on the offline CPU: wake C / O.
  func.func private @dwake_c(%unused: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    func.call @dnote(%c4) : (i64) -> ()
    %o = func.call @dobj(%c0) : (i64) -> !llvm.ptr
    work.wake %o, %c0
    return
  }
  func.func private @dwake_o(%unused: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    func.call @dnote(%c5) : (i64) -> ()
    %o = func.call @dobj(%c1) : (i64) -> !llvm.ptr
    work.wake %o, %c0
    return
  }

  // acc with `code` added unless slot i holds a CPU other than tgt.
  func.func private @dmoved(%acc: i64, %i: i64, %tgt: i64, %code: i64) -> i64 {
    %neg = arith.constant -1 : i64
    %w = func.call @dget(%i) : (i64) -> i64
    %a = arith.cmpi ne, %w, %tgt : i64
    %b = arith.cmpi ne, %w, %neg : i64
    %ok = arith.andi %a, %b : i1
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func private @ddriver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %batch = arith.constant 2 : i32
    %inter = arith.constant 0 : i32
    %z = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %tgt = arith.subi %n, %c1 : i64
    %m = llvm.mlir.addressof @dmtx : !llvm.ptr
    %b0 = arith.constant 0 : i8
    %msz = layout.size @mutex
    %ms = llvm.call @memset(%m, %b0, %msz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @dreset() : () -> ()
    %held = func.call @dobj(%c2) : (i64) -> !llvm.ptr
    %jf = work.fn_addr @djoiner
    %of = work.fn_addr @downer
    %df = work.fn_addr @ddonor
    %tj = llvm.call @sched_spawn_on(%jf, %z, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %to = llvm.call @sched_spawn_on(%of, %m, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %h = work.wait %held
    %td = llvm.call @sched_spawn_on(%df, %m, %inter, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    // Everything there blocks: C on its object, J in its join, O on its
    // object holding M, D in mutex_lock(M).
    %ms5 = arith.constant 5000000 : i64
    %s0 = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %rc = llvm.call @sched_cpu_offline(%tgt) : (i64) -> i64
    %acc0 = func.call @t_expect_eq(%c0, %rc, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Wake C and O from the offline CPU's own timer interrupts.
    %g = llvm.mlir.addressof @dtms : !llvm.ptr
    %t2 = llvm.getelementptr %g[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %wc = work.fn_addr @dwake_c
    %wo = work.fn_addr @dwake_o
    llvm.call @wheel_timer_init(%g, %wc, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @wheel_timer_init(%t2, %wo, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %a1 = llvm.call @wheel_add_on(%g, %c2, %tgt) : (!llvm.ptr, i64, i64) -> i64
    %a2 = llvm.call @wheel_add_on(%t2, %c3, %tgt) : (!llvm.ptr, i64, i64) -> i64
    %rd = work.join %td
    %ro = work.join %to
    %rj = work.join %tj
    %w4 = func.call @dget(%c4) : (i64) -> i64
    %w5 = func.call @dget(%c5) : (i64) -> i64
    %acc1 = func.call @t_expect_eq(%acc0, %w4, %tgt, %c2) : (i64, i64, i64, i64) -> i64
    %acc2 = func.call @t_expect_eq(%acc1, %w5, %tgt, %c3) : (i64, i64, i64, i64) -> i64
    %acc3 = func.call @dmoved(%acc2, %c0, %tgt, %c4) : (i64, i64, i64, i64) -> i64
    %acc4 = func.call @dmoved(%acc3, %c1, %tgt, %c5) : (i64, i64, i64, i64) -> i64
    %acc5 = func.call @dmoved(%acc4, %c2, %tgt, %c6) : (i64, i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %acc6 = func.call @dmoved(%acc5, %c3, %tgt, %c7) : (i64, i64, i64, i64) -> i64
    // Back online: donate to a blocked owner pinned there, and join.
    %ru = llvm.call @sched_cpu_online_up(%tgt) : (i64) -> i64
    %c8 = arith.constant 8 : i64
    %acc7 = func.call @t_expect_eq(%acc6, %ru, %c0, %c8) : (i64, i64, i64, i64) -> i64
    func.call @dreset() : () -> ()
    %to2 = llvm.call @sched_spawn_on(%of, %m, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %h2 = work.wait %held
    %tu = work.spawn @ddonor(%m) interactive on %c0
    %s1 = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %p6 = func.call @dslot(%c6) : (i64) -> !llvm.ptr
    %oi = llvm.load %p6 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %op = llvm.inttoptr %oi : i64 to !llvm.ptr
    %uo = llvm.call @sched_urgency(%op) : (!llvm.ptr) -> i64
    %w2048 = arith.constant 2048 : i64
    %c9 = arith.constant 9 : i64
    %acc8 = func.call @t_expect_eq(%acc7, %uo, %w2048, %c9) : (i64, i64, i64, i64) -> i64
    %o1 = func.call @dobj(%c1) : (i64) -> !llvm.ptr
    work.wake %o1, %c0
    %ru2 = work.join %tu
    %ro2 = work.join %to2
    %tj2 = llvm.call @sched_spawn_on(%jf, %z, %batch, %tgt) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %o0 = func.call @dobj(%c0) : (i64) -> !llvm.ptr
    work.wake %o0, %c0
    %rj2 = work.join %tj2
    %c10 = arith.constant 10 : i64
    %acc9 = func.call @t_expect_eq(%acc8, %rj2, %c0, %c10) : (i64, i64, i64, i64) -> i64
    return %acc9 : i64
  }

  func.func @test_cpu_offline_deps() -> i64 {
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %single = arith.cmpi sle, %n, %c1 : i64
    %r = scf.if %single -> (i64) {
      %m = llvm.mlir.addressof @m_single : !llvm.ptr
      %s = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      %c0 = arith.constant 0 : i64
      %t = work.spawn @ddriver(%z) interactive on %c0
      %v = work.join %t
      scf.yield %v : i64
    }
    return %r : i64
  }
}
