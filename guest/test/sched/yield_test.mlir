// Yield and run-queue lock regression tests (sched/task.mlir sched_yield,
// sched/distribute.mlir sched_admit_all_local, core/atomic.mlir
// ticket_lock).
//
// test_sched_yield_child: 50 rounds of a task that spawns a batch child
// (a lazy child on its own deque, joined later) which sets a flag, and
// yield-polls for the flag: every round sees the flag within 1 s.  A yield
// used to leave a young lazy child on the deque (only a thief could run
// it), so with the other CPUs spinning on a run-queue lock the poller never
// saw it.  Codes: 1 a round timed out, 2 a child's result.
// test_rq_lock_fair: a task pinned to CPU 1 takes and releases a ticket
// lock back to back for as long as the test runs while this task (another
// CPU) takes it 2000 times: all 2000 acquisitions complete within 5 s (a
// test-and-set lock lets the releasing CPU win every race, its line being
// local, and could starve this one).  Codes: 1 timed out, 2 the counter
// the lock protects is not the sum of both sides' increments.
// test_preempt_enable_point: a batch task pinned to every CPU loops
// preempt_disable, 50 us of spinning, preempt_enable (at most 10 s) while
// an interactive task pinned to CPU 0 sleeps 2 ms 100 times: every
// wake-up runs within 100 ms of its deadline, less the host steal time
// (KVM steal time) its CPU accrued over that sleep: a vCPU the host does
// not run wakes no task.  The reschedule its wake-up
// requests can only be honoured by preempt_enable (an interrupt almost
// never arrives in the hogs' instants with preemption on), so before
// preempt_enable was a preemption point the sleeper starved until the
// hogs stopped (seconds).  Codes: 1 a wake-up later than 100 ms, 2 the
// hogs ran out their 10 s.  Prints "sched: preempt_enable point, worst
// wake-up lateness ns <ns> (raw <ns>, host steal ns <ns>)".
module {
  llvm.mlir.global internal @flag(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @lk(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @hog_stop(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @counter(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_one("sched: one CPU\00")
  llvm.mlir.global internal @pe_stop(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pe_expired(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_pe("sched: preempt_enable point, worst wake-up lateness ns \00")
  llvm.mlir.global internal constant @m_pe_raw(" (raw \00")
  llvm.mlir.global internal constant @m_pe_steal(", host steal ns \00")
  // The worst wake-up's raw lateness and the steal deducted from it.
  llvm.mlir.global internal @pe_raw(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @sched_yield()
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_spawn_on(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_skip(!llvm.ptr) -> i64

  func.func private @set_flag(%f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.store %c1, %f atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @test_sched_yield_child() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c50 = arith.constant 50 : i64
    %batch = arith.constant 2 : i32
    %sec = arith.constant 1000000000 : i64
    %f = llvm.mlir.addressof @flag : !llvm.ptr
    %fn = work.fn_addr @set_flag
    %r = scf.for %i = %c0 to %c50 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      llvm.store %c0, %f atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %t = llvm.call @sched_spawn(%fn, %f, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %sec : i64
      %seen = scf.while : () -> i1 {
        %v = llvm.load %f atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %set = arith.cmpi ne, %v, %c0 : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %late = arith.cmpi sgt, %now, %end : i64
        %stop = arith.ori %set, %late : i1
        %t1 = arith.constant true
        %cont = arith.xori %stop, %t1 : i1
        scf.condition(%cont) %set : i1
      } do {
      ^bb0(%s: i1):
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
      %rc = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
      %a1 = func.call @t_expect(%acc, %seen, %c1) : (i64, i1, i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %rc, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // Takes and releases @lk back to back until @hog_stop; its number of
  // increments of @counter.
  func.func private @hog(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %l = llvm.mlir.addressof @lk : !llvm.ptr
    %s = llvm.mlir.addressof @hog_stop : !llvm.ptr
    %cnt = llvm.mlir.addressof @counter : !llvm.ptr
    %mine = scf.while (%k = %c0) : (i64) -> i64 {
      llvm.call @ticket_lock(%l) : (!llvm.ptr) -> ()
      %v = llvm.load %cnt : !llvm.ptr -> i64
      %v1 = arith.addi %v, %c1 : i64
      llvm.store %v1, %cnt : i64, !llvm.ptr
      llvm.call @ticket_unlock(%l) : (!llvm.ptr) -> ()
      %k1 = arith.addi %k, %c1 : i64
      %st = llvm.load %s atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %k1 : i64
    } do {
    ^bb0(%k: i64):
      scf.yield %k : i64
    }
    return %mine : i64
  }

  func.func @test_rq_lock_fair() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 2000 : i64
    %io = arith.constant 1 : i32
    %limit = arith.constant 5000000000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %one = arith.cmpi ult, %ncpu, %c2 : i64
    %r = scf.if %one -> (i64) {
      %m = llvm.mlir.addressof @m_one : !llvm.ptr
      %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    } else {
      %l = llvm.mlir.addressof @lk : !llvm.ptr
      %s = llvm.mlir.addressof @hog_stop : !llvm.ptr
      %cnt = llvm.mlir.addressof @counter : !llvm.ptr
      llvm.store %c0, %s atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %c0, %cnt : i64, !llvm.ptr
      // The hog on a CPU other than this one.
      %me = llvm.call @cpu_id() : () -> i64
      %is1 = arith.cmpi eq, %me, %c1 : i64
      %hc = arith.select %is1, %c0, %c1 : i64
      %fn = work.fn_addr @hog
      %z = llvm.mlir.zero : !llvm.ptr
      %t = llvm.call @sched_spawn_on(%fn, %z, %io, %hc) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %limit : i64
      // (acquisitions done, in time)
      %res:2 = scf.while (%k = %c0) : (i64) -> (i64, i1) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %ok = arith.cmpi sle, %now, %end : i64
        %more = arith.cmpi ult, %k, %n : i64
        %go = arith.andi %ok, %more : i1
        scf.condition(%go) %k, %ok : i64, i1
      } do {
      ^bb0(%k: i64, %ok: i1):
        llvm.call @ticket_lock(%l) : (!llvm.ptr) -> ()
        %v = llvm.load %cnt : !llvm.ptr -> i64
        %v1 = arith.addi %v, %c1 : i64
        llvm.store %v1, %cnt : i64, !llvm.ptr
        llvm.call @ticket_unlock(%l) : (!llvm.ptr) -> ()
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      llvm.store %c1, %s atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %hr = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
      %done = arith.cmpi eq, %res#0, %n : i64
      %a1 = func.call @t_expect(%c0, %done, %c1) : (i64, i1, i64) -> i64
      // Mutual exclusion: every increment of both sides is in the counter.
      %total = llvm.load %cnt : !llvm.ptr -> i64
      %both = arith.addi %res#0, %hr : i64
      %a2 = func.call @t_expect_eq(%a1, %total, %both, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // Loops preempt_disable, 50 us spin, preempt_enable until @pe_stop or
  // 10 s (then sets @pe_expired).
  func.func private @pe_hog(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %us50 = arith.constant 50000 : i64
    %sec10 = arith.constant 10000000000 : i64
    %st = llvm.mlir.addressof @pe_stop : !llvm.ptr
    %ex = llvm.mlir.addressof @pe_expired : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %sec10 : i64
    scf.while : () -> () {
      llvm.call @preempt_disable() : () -> ()
      %a = llvm.call @monotonic_ns() : () -> i64
      %b = arith.addi %a, %us50 : i64
      scf.while : () -> () {
        %n = llvm.call @monotonic_ns() : () -> i64
        %more = arith.cmpi slt, %n, %b : i64
        scf.condition(%more)
      } do {
        native.pause
        scf.yield
      }
      llvm.call @preempt_enable() : () -> ()
      %s = llvm.load %st atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %end : i64
      scf.if %late {
        llvm.store %c1, %ex atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %run = arith.cmpi eq, %s, %c0 : i64
      %intime = arith.cmpi sle, %now, %end : i64
      %go = arith.andi %run, %intime : i1
      scf.condition(%go)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // Sleeps 2 ms 100 times; the worst lateness of its wake-ups less the
  // host steal time its CPU accrued over that sleep (KVM steal time, read
  // on the sleeper's own CPU, so it is current; -1 without the facility:
  // nothing deducted).  @pe_raw gets that wake-up's raw lateness and steal.
  func.func private @pe_sleeper(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %ms2 = arith.constant 2000000 : i64
    %min = arith.constant -9223372036854775807 : i64
    %worst:3 = scf.for %i = %c0 to %c100 step %c1 iter_args(%w = %min, %wr = %c0, %ws = %c0) -> (i64, i64, i64) : i64 {
      %cpu = llvm.call @cpu_id() : () -> i64
      %s0 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %s = llvm.call @sleep_ns(%ms2) : (i64) -> i1
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %s1 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
      %d = arith.subi %t1, %t0 : i64
      %raw = arith.subi %d, %ms2 : i64
      %known = arith.cmpi sge, %s0, %c0 : i64
      %sd0 = arith.subi %s1, %s0 : i64
      %sd1 = arith.maxsi %sd0, %c0 : i64
      %sd = arith.select %known, %sd1, %c0 : i64
      %late = arith.subi %raw, %sd : i64
      %more = arith.cmpi sgt, %late, %w : i64
      %w1 = arith.select %more, %late, %w : i64
      %wr1 = arith.select %more, %raw, %wr : i64
      %ws1 = arith.select %more, %sd, %ws : i64
      scf.yield %w1, %wr1, %ws1 : i64, i64, i64
    }
    %g = llvm.mlir.addressof @pe_raw : !llvm.ptr
    llvm.store %worst#1, %g : i64, !llvm.ptr
    %g1 = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %worst#2, %g1 : i64, !llvm.ptr
    %wn = arith.maxsi %worst#0, %c0 : i64
    return %wn : i64
  }

  func.func @test_preempt_enable_point() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %batch = arith.constant 2 : i32
    %inter = arith.constant 0 : i32
    %bound = arith.constant 100000000 : i64
    %st = llvm.mlir.addressof @pe_stop : !llvm.ptr
    %ex = llvm.mlir.addressof @pe_expired : !llvm.ptr
    llvm.store %c0, %st atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %ex atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hogs = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    %hf = work.fn_addr @pe_hog
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = llvm.call @sched_spawn_on(%hf, %z, %batch, %i) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
      %p = llvm.getelementptr %hogs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    %sf = work.fn_addr @pe_sleeper
    %ts = llvm.call @sched_spawn_on(%sf, %z, %inter, %c0) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
    %worst = llvm.call @sched_join(%ts) : (!llvm.ptr) -> i64
    llvm.store %c1, %st atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %hogs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    }
    %m = llvm.mlir.addressof @m_pe : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%worst) : (i64) -> ()
    %mr = llvm.mlir.addressof @m_pe_raw : !llvm.ptr
    llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @pe_raw : !llvm.ptr
    %raw = llvm.load %g : !llvm.ptr -> i64
    llvm.call @putu64(%raw) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_pe_steal : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    %g1 = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %stl = llvm.load %g1 : !llvm.ptr -> i64
    llvm.call @putu64(%stl) : (i64) -> ()
    %rp = arith.constant 41 : i8
    llvm.call @putc(%rp) : (i8) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %ok = arith.cmpi slt, %worst, %bound : i64
    %a1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %e = llvm.load %ex atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %noexp = arith.cmpi eq, %e, %c0 : i64
    %a2 = func.call @t_expect(%a1, %noexp, %c2) : (i64, i1, i64) -> i64
    return %a2 : i64
  }
}
