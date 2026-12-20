// Fork/join group and parallel loop tests (sched/group.mlir,
// sched/pfor.mlir, ring0-lower-work).
//
// test_work_group: a task spawns 16 group children that each add 1 after a
// 1 ms spin and waits for the group: the count is 16 when the wait
// returns.  A continuation does the same with 8 children and resumes from
// work.group_wait (its frame is the parent continuation) only after all 8.
// test_parallel_for: a parallel loop of 4096 iterations of about 20 us
// (sum of squares into an array, the iteration's CPU recorded) without a
// grain, inside a fresh job: every element is right, more than one CPU ran
// iterations (the runtime split the range) and the job counts 4096 units
// done of 4096 planned.  A second loop with grain 4096 (one unit) runs on
// one CPU only.
// test_parallel_for_blocking: a `blocking` loop of 24 iterations that each
// sleep 30 ms (counting themselves inside while asleep) inside a fresh job:
// every iteration runs exactly once, the most asleep at once is between 4
// and PFOR_BLOCKING_WORKERS (16; eager workers, not one lazily held
// range), and the job counts 24 units done of 24 planned.
// test_parallel_for_idle_wake: after 50 ms asleep (every other CPU halted
// with its tick stopped), a parallel loop of eight 250 us iterations per
// CPU (up to 64 CPUs, grain 1) must start on every CPU within 1 ms of the
// loop's start, plus host steal time (KVM steal time): a CPU c may start
// later by the steal it accrued itself (a vCPU the host does not run
// starts nothing) plus the largest steal of any other CPU (the CPU that
// had to publish the piece c takes, or to wake c, may have been the one
// the host did not run); a CPU that started nothing counts as starting
// when the loop ended.  Each lazily split
// half is a group child, and publishing it wakes an idle CPU to steal it
// (sched/distribute.mlir sched_publish `offer`); a thief that finds work
// while more is listed wakes the next (sched/idle.mlir).  Without those
// wake-ups a half waited for its CPU's 1 ms tick (balance pull, which
// wakes one idle CPU) and each further thief for another tick, so short
// pieces, such as a parallel CRC's, ran on the splitting CPU alone.
// The steal time is read after a task pinned to each CPU has run once the
// loop ended: KVM publishes a vCPU's steal time only when it next enters
// the guest (record_steal_time on the KVM_REQ_STEAL_UPDATE of vcpu_load),
// so a vCPU still waiting for a host CPU at the loop's end -- the one that
// started nothing -- showed none of the wait that kept it out (measured
// under host load 52-60: a CPU that started nothing read 14.3 ms of steal
// at the loop's end and 57.7 ms after its pinned task ran).
// Prints "pfor: idle wake <cpus> of <n> CPUs, last started <us> us,
// steal <us> us" (the largest steal) and, on a failure, "pfor: cpu <i>
// started <us> us steal <us> us at end <us> us" per CPU (steal after the
// pinned task ran, and as read at the loop's end; started 0: never).
// test_parallel_for_coarse: a parallel loop of 4 P iterations (P = CPUs),
// each one call spinning 2 ms, without a grain: the static cost estimate
// sees only the call, so a grain sample of ceil(CHUNK_NS / cost)
// iterations would hold the whole loop; the sample is capped at the grain
// floor ceil(n / (8 P)), and more than one CPU runs iterations.  Skips on
// one CPU or when no other CPU is free (sched_parallel_width() = 1).
// test_parallel_for_claim_pass: a CPU claimed as a searcher that runs a
// placed task instead of searching passes the wake-up on, so a fork's
// half published meanwhile is taken by another CPU (sched/idle.mlir
// sched_stop_search); details at the test.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_iw("pfor: idle wake \00")
  llvm.mlir.global internal constant @m_iw_of(" of \00")
  llvm.mlir.global internal constant @m_iw_in(" CPUs, last started \00")
  llvm.mlir.global internal constant @m_iw_st(" us, steal \00")
  llvm.mlir.global internal constant @m_iw_us(" us\0A\00")
  llvm.mlir.global internal constant @m_iw_cpu("pfor: cpu \00")
  llvm.mlir.global internal constant @m_iw_cst(" started \00")
  llvm.mlir.global internal constant @m_iw_cs(" us steal \00")
  llvm.mlir.global internal constant @m_iw_ce(" us at end \00")
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal @gcount(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @ccount(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cdone(dense<0> : tensor<4xi64>) {alignment = 16 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @bl_inside(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @bl_most(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @sched_job_new() -> !llvm.ptr
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @sched_job_stat(!llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_skip(!llvm.ptr) -> i64
  func.func private @sched_parallel_width() -> i64
  llvm.mlir.global internal constant @s_one("one CPU\00")
  llvm.mlir.global internal constant @s_busy("no other CPU free (parallel width 1)\00")

  func.func private @spin_ns(%ns: i64) {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ns : i64
    scf.while : () -> () {
      %n = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %n, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  func.func private @child(%counter: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 1000000 : i64
    func.call @spin_ns(%ms) : (i64) -> ()
    %o = llvm.atomicrmw add %counter, %c1 seq_cst : !llvm.ptr, i64
    return %c0 : i64
  }

  func.func private @cont_parent(%unused: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cc = llvm.mlir.addressof @ccount : !llvm.ptr
    %g = work.group_new
    cf.br ^loop(%c0 : i64)
  ^loop(%i: i64):
    %more = arith.cmpi slt, %i, %c8 : i64
    cf.cond_br %more, ^body, ^wait
  ^body:
    work.group_spawn %g, @child(%cc) batch
    %i1 = arith.addi %i, %c1 : i64
    cf.br ^loop(%i1 : i64)
  ^wait:
    work.group_wait %g
    %v = llvm.load %cc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %w = llvm.mlir.addressof @cdone : !llvm.ptr
    work.wake %w, %v
    return
  }

  func.func @test_work_group() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %gc = llvm.mlir.addressof @gcount : !llvm.ptr
    llvm.store %c0, %gc : i64, !llvm.ptr
    %g = work.group_new
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      work.group_spawn %g, @child(%gc) batch
    }
    work.group_wait %g
    %v = llvm.load %gc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %acc0 = func.call @t_expect_eq(%c0, %v, %c16, %c1) : (i64, i64, i64, i64) -> i64
    %cc = llvm.mlir.addressof @ccount : !llvm.ptr
    llvm.store %c0, %cc : i64, !llvm.ptr
    %w = llvm.mlir.addressof @cdone : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = work.start @cont_parent(%z) io
    %r = work.wait %w
    %acc1 = func.call @t_expect_eq(%acc0, %r, %c8, %c2) : (i64, i64, i64, i64) -> i64
    %okv = arith.extui %ok : i1 to i64
    %acc2 = func.call @t_expect_eq(%acc1, %okv, %c1, %c3) : (i64, i64, i64, i64) -> i64
    return %acc2 : i64
  }

  // out[i] = i * i after ~20 us; mask |= 1 << cpu.
  func.func private @squares(%out: !llvm.ptr, %mask: !llvm.ptr, %n: i64, %grain: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %us20 = arith.constant 20000 : i64
    %auto = arith.cmpi eq, %grain, %c0 : i64
    scf.if %auto {
      work.parallel_for %c0 to %n {
      ^bb0(%i: i64):
        func.call @spin_ns(%us20) : (i64) -> ()
        %sq = arith.muli %i, %i : i64
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %sq, %p : i64, !llvm.ptr
        %cpu = llvm.call @cpu_id() : () -> i64
        %bit = arith.shli %c1, %cpu : i64
        %o = llvm.atomicrmw _or %mask, %bit monotonic : !llvm.ptr, i64
        work.parallel_yield
      }
    } else {
      work.parallel_for %c0 to %n grain %grain {
      ^bb0(%i: i64):
        %sq = arith.muli %i, %i : i64
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %sq, %p : i64, !llvm.ptr
        %cpu = llvm.call @cpu_id() : () -> i64
        %bit = arith.shli %c1, %cpu : i64
        %o = llvm.atomicrmw _or %mask, %bit monotonic : !llvm.ptr, i64
        work.parallel_yield
      }
    }
    return
  }

  func.func private @count_wrong(%out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %sq = arith.muli %i, %i : i64
      %bad = arith.cmpi ne, %v, %sq : i64
      %b = arith.extui %bad : i1 to i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    return %w : i64
  }

  func.func @test_parallel_for() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 4096 : i64
    %bytes = arith.muli %n, %c8 : i64
    %out = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %mask = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %mask : i64, !llvm.ptr
    %job = llvm.call @sched_job_new() : () -> !llvm.ptr
    %prev = llvm.call @sched_job_switch(%job) : (!llvm.ptr) -> !llvm.ptr
    func.call @squares(%out, %mask, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %back = llvm.call @sched_job_switch(%prev) : (!llvm.ptr) -> !llvm.ptr
    %wrong = func.call @count_wrong(%out, %n) : (!llvm.ptr, i64) -> i64
    %acc0 = func.call @t_expect_eq(%c0, %wrong, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %m = llvm.load %mask : !llvm.ptr -> i64
    %cpus = llvm.intr.ctpop(%m) : (i64) -> i64
    %spread = arith.cmpi sge, %cpus, %c2 : i64
    %acc1 = func.call @t_expect(%acc0, %spread, %c2) : (i64, i1, i64) -> i64
    %done = llvm.call @sched_job_stat(%job, %c1) : (!llvm.ptr, i64) -> i64
    %plan = llvm.call @sched_job_stat(%job, %c2) : (!llvm.ptr, i64) -> i64
    %acc2 = func.call @t_expect_eq(%acc1, %done, %n, %c3) : (i64, i64, i64, i64) -> i64
    %acc3 = func.call @t_expect_eq(%acc2, %plan, %n, %c4) : (i64, i64, i64, i64) -> i64
    llvm.call @sched_job_put(%job) : (!llvm.ptr) -> ()
    // One grain covering the loop: no split, one CPU.
    llvm.store %c0, %mask : i64, !llvm.ptr
    func.call @squares(%out, %mask, %n, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %m2 = llvm.load %mask : !llvm.ptr -> i64
    %one = llvm.intr.ctpop(%m2) : (i64) -> i64
    %acc4 = func.call @t_expect_eq(%acc3, %one, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %wrong2 = func.call @count_wrong(%out, %n) : (!llvm.ptr, i64) -> i64
    %acc5 = func.call @t_expect_eq(%acc4, %wrong2, %c0, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %acc5 : i64
  }

  func.func @test_parallel_for_blocking() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %n = arith.constant 24 : i64
    %ms30 = arith.constant 30000000 : i64
    %bytes = arith.muli %n, %c8 : i64
    %runs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %in = llvm.mlir.addressof @bl_inside : !llvm.ptr
    %most = llvm.mlir.addressof @bl_most : !llvm.ptr
    llvm.store %c0, %in atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %most atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %job = llvm.call @sched_job_new() : () -> !llvm.ptr
    %prev = llvm.call @sched_job_switch(%job) : (!llvm.ptr) -> !llvm.ptr
    work.parallel_for %c0 to %n blocking {
    ^bb0(%i: i64):
      %old = llvm.atomicrmw add %in, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      %now = arith.addi %old, %c1 : i64
      %m = llvm.atomicrmw max %most, %now seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      %s = llvm.call @sleep_ns(%ms30) : (i64) -> i1
      %o2 = llvm.atomicrmw sub %in, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      %rp = llvm.getelementptr %runs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o3 = llvm.atomicrmw add %rp, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      work.parallel_yield
    }
    %back = llvm.call @sched_job_switch(%prev) : (!llvm.ptr) -> !llvm.ptr
    %wrong = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %runs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %bad = arith.cmpi ne, %v, %c1 : i64
      %b = arith.extui %bad : i1 to i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    %acc0 = func.call @t_expect_eq(%c0, %wrong, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %mx = llvm.load %most atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %lo = arith.cmpi sge, %mx, %c4 : i64
    %hi = arith.cmpi sle, %mx, %c16 : i64
    %acc1 = func.call @t_expect(%acc0, %lo, %c2) : (i64, i1, i64) -> i64
    %acc2 = func.call @t_expect(%acc1, %hi, %c3) : (i64, i1, i64) -> i64
    %done = llvm.call @sched_job_stat(%job, %c1) : (!llvm.ptr, i64) -> i64
    %plan = llvm.call @sched_job_stat(%job, %c2) : (!llvm.ptr, i64) -> i64
    %acc3 = func.call @t_expect_eq(%acc2, %done, %n, %c4) : (i64, i64, i64, i64) -> i64
    %acc4 = func.call @t_expect_eq(%acc3, %plan, %n, %c5) : (i64, i64, i64, i64) -> i64
    llvm.call @sched_job_put(%job) : (!llvm.ptr) -> ()
    llvm.call @free(%runs) : (!llvm.ptr) -> ()
    return %acc4 : i64
  }

  // Every vCPU's cumulative steal time into out[0..n) (-1 without KVM
  // steal time).
  func.func private @steal_snap(%out: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return
  }

  // Runs on the CPU it is pinned to: that vCPU has entered the guest since.
  func.func private @ran(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @test_parallel_for_idle_wake() -> i64 attributes {test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %us250 = arith.constant 250000 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms50 = arith.constant 50000000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %nc = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = arith.minui %nc, %c64 : i64
    %iters = arith.muli %n, %c8 : i64
    %mask = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %mask : i64, !llvm.ptr
    // First start per CPU, ns after t0 plus 1 (0: none yet).
    %first = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %p = llvm.getelementptr %first[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %st = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %s = llvm.call @sleep_ns(%ms50) : (i64) -> i1
    func.call @steal_snap(%st, %n) : (!llvm.ptr, i64) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    work.parallel_for %c0 to %iters grain %c1 {
    ^bb0(%i: i64):
      %cpu = llvm.call @cpu_id() : () -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %rel0 = arith.subi %now, %t0 : i64
      %rel = arith.addi %rel0, %c1 : i64
      %fp = llvm.getelementptr %first[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pair = llvm.cmpxchg %fp, %c0, %rel monotonic monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %bit = arith.shli %c1, %cpu : i64
      %o = llvm.atomicrmw _or %mask, %bit monotonic : !llvm.ptr, i64
      func.call @spin_ns(%us250) : (i64) -> ()
      work.parallel_yield
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    // Steal as published at the loop's end, then once each vCPU entered
    // the guest again (a task pinned to it ran).
    %se = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    func.call @steal_snap(%se, %n) : (!llvm.ptr, i64) -> ()
    %zp = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pt = work.spawn @ran(%zp) interactive on %i
      %pr = work.join %pt
    }
    // Steal each CPU accrued over the loop (0 without KVM steal time).
    %sa = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    func.call @steal_snap(%sa, %n) : (!llvm.ptr, i64) -> ()
    %stolen = scf.for %i = %c0 to %n step %c1 iter_args(%mx = %c0) -> (i64) : i64 {
      %bp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b = llvm.load %bp : !llvm.ptr -> i64
      %ap = llvm.getelementptr %sa[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %ap : !llvm.ptr -> i64
      %known = arith.cmpi sge, %b, %c0 : i64
      %d0 = arith.subi %a, %b : i64
      %d1 = arith.maxsi %d0, %c0 : i64
      %d = arith.select %known, %d1, %c0 : i64
      llvm.store %d, %ap : i64, !llvm.ptr
      %mx1 = arith.maxsi %mx, %d : i64
      scf.yield %mx1 : i64
    }
    %m = llvm.load %mask : !llvm.ptr -> i64
    %cpus = llvm.intr.ctpop(%m) : (i64) -> i64
    %ended = arith.subi %t1, %t0 : i64
    %last = scf.for %i = %c0 to %n step %c1 iter_args(%mx = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %first[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %never = arith.cmpi eq, %v, %c0 : i64
      %at = arith.select %never, %ended, %v : i64
      %mx1 = arith.maxui %mx, %at : i64
      scf.yield %mx1 : i64
    }
    %k = arith.constant 1000 : i64
    %lus = arith.divui %last, %k : i64
    %sus = arith.divui %stolen, %k : i64
    %p0 = llvm.mlir.addressof @m_iw : !llvm.ptr
    llvm.call @puts(%p0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%cpus) : (i64) -> ()
    %p1 = llvm.mlir.addressof @m_iw_of : !llvm.ptr
    llvm.call @puts(%p1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %p2 = llvm.mlir.addressof @m_iw_in : !llvm.ptr
    llvm.call @puts(%p2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%lus) : (i64) -> ()
    %p4 = llvm.mlir.addressof @m_iw_st : !llvm.ptr
    llvm.call @puts(%p4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%sus) : (i64) -> ()
    %p3 = llvm.mlir.addressof @m_iw_us : !llvm.ptr
    llvm.call @puts(%p3) : (!llvm.ptr) -> ()
    // CPUs that started (or, never starting, the loop ended) past 1 ms
    // plus their own steal plus the largest other CPU's.
    %over = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %fp = llvm.getelementptr %first[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %fp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %never = arith.cmpi eq, %v, %c0 : i64
      %at = arith.select %never, %ended, %v : i64
      %other = scf.for %j = %c0 to %n step %c1 iter_args(%mx = %c0) -> (i64) : i64 {
        %self = arith.cmpi eq, %j, %i : i64
        %jp = llvm.getelementptr %sa[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dj = llvm.load %jp : !llvm.ptr -> i64
        %mx1 = arith.maxsi %mx, %dj : i64
        %r = arith.select %self, %mx, %mx1 : i64
        scf.yield %r : i64
      }
      %ip = llvm.getelementptr %sa[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %di = llvm.load %ip : !llvm.ptr -> i64
      %b0 = arith.addi %ms1, %di : i64
      %bound = arith.addi %b0, %other : i64
      %late = arith.cmpi uge, %at, %bound : i64
      %li = arith.extui %late : i1 to i64
      %bad1 = arith.addi %bad, %li : i64
      scf.yield %bad1 : i64
    }
    %soon = arith.cmpi eq, %over, %c0 : i64
    %acc = func.call @t_expect(%c0, %soon, %c1) : (i64, i1, i64) -> i64
    scf.if %soon {
    } else {
      %mc = llvm.mlir.addressof @m_iw_cpu : !llvm.ptr
      %mst = llvm.mlir.addressof @m_iw_cst : !llvm.ptr
      %ms = llvm.mlir.addressof @m_iw_cs : !llvm.ptr
      %me = llvm.mlir.addressof @m_iw_ce : !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %fp = llvm.getelementptr %first[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %f = llvm.load %fp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %bp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = llvm.load %bp : !llvm.ptr -> i64
        %ep = llvm.getelementptr %se[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %ap = llvm.getelementptr %sa[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dn = llvm.load %ap : !llvm.ptr -> i64
        %de = arith.subi %e, %b : i64
        llvm.call @puts(%mc) : (!llvm.ptr) -> ()
        llvm.call @putu64(%i) : (i64) -> ()
        llvm.call @puts(%mst) : (!llvm.ptr) -> ()
        %fu = arith.divui %f, %k : i64
        llvm.call @putu64(%fu) : (i64) -> ()
        llvm.call @puts(%ms) : (!llvm.ptr) -> ()
        %dnu = arith.divsi %dn, %k : i64
        llvm.call @putu64(%dnu) : (i64) -> ()
        llvm.call @puts(%me) : (!llvm.ptr) -> ()
        %deu = arith.divsi %de, %k : i64
        llvm.call @putu64(%deu) : (i64) -> ()
        llvm.call @puts(%p3) : (!llvm.ptr) -> ()
      }
    }
    return %acc : i64
  }

  func.func @test_parallel_for_coarse() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %ms2 = arith.constant 2000000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %p = llvm.load %cg : !llvm.ptr -> i64
    %solo = arith.cmpi slt, %p, %c2 : i64
    cf.cond_br %solo, ^one, ^width
  ^one:
    %s1 = llvm.mlir.addressof @s_one : !llvm.ptr
    %r1 = func.call @t_skip(%s1) : (!llvm.ptr) -> i64
    return %r1 : i64
  ^width:
    %w = func.call @sched_parallel_width() : () -> i64
    %narrow = arith.cmpi slt, %w, %c2 : i64
    cf.cond_br %narrow, ^busy, ^run
  ^busy:
    %s2 = llvm.mlir.addressof @s_busy : !llvm.ptr
    %r2 = func.call @t_skip(%s2) : (!llvm.ptr) -> i64
    return %r2 : i64
  ^run:
    %n = arith.muli %p, %c4 : i64
    %mask = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %mask : i64, !llvm.ptr
    work.parallel_for %c0 to %n {
    ^bb0(%i: i64):
      func.call @spin_ns(%ms2) : (i64) -> ()
      %cpu = llvm.call @cpu_id() : () -> i64
      %bit = arith.shli %c1, %cpu : i64
      %o = llvm.atomicrmw _or %mask, %bit monotonic : !llvm.ptr, i64
      work.parallel_yield
    }
    %m = llvm.load %mask : !llvm.ptr -> i64
    %cpus = llvm.intr.ctpop(%m) : (i64) -> i64
    %spread = arith.cmpi sgt, %cpus, %c1 : i64
    %e = func.call @t_expect(%c0, %spread, %c1) : (i64, i1, i64) -> i64
    return %e : i64
  }

  // test_parallel_for_claim_pass: a CPU claimed as a searcher that runs a
  // task instead of searching must pass the wake-up on.  50 rounds, each
  // after 1 ms asleep: sched_claim_idle claims an idle CPU X (counted as
  // searching, still halted), a 4 ms spinner pinned to X is spawned (X is
  // kicked) and a two-way fork at once publishes its half, waking no CPU
  // while X counts as searching; X runs the spinner on waking instead of
  // searching.  The parent waits up to 5 ms for the half to start on
  // another CPU; the median time to that start must be at most 300 us (a
  // round not taken counts as 5 ms).  Prints "pfor: claim pass taken <k>
  // of <rounds>, slowest <us> us, median <us> us"; skips with fewer than
  // 3 CPUs (no third CPU to take it).
  llvm.mlir.global internal constant @m_cp("pfor: claim pass taken \00")
  llvm.mlir.global internal constant @m_cp_of(" of \00")
  llvm.mlir.global internal constant @m_cp_sl(", slowest \00")
  llvm.mlir.global internal constant @m_cp_md(" us, median \00")
  llvm.mlir.global internal constant @m_cp_us(" us\0A\00")
  llvm.mlir.global internal constant @s_three("fewer than 3 CPUs\00")
  llvm.func @sched_claim_idle(i64) -> i64
  func.func private @spin4(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms4 = arith.constant 4000000 : i64
    func.call @spin_ns(%ms4) : (i64) -> ()
    return %c0 : i64
  }
  func.func @test_parallel_for_claim_pass() -> i64 attributes {test.exclusive, test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %neg = arith.constant -1 : i64
    %rounds = arith.constant 50 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms5 = arith.constant 5000000 : i64
    %k1000 = arith.constant 1000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %nc = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %few = arith.cmpi ult, %nc, %c3 : i64
    %res = scf.if %few -> (i64) {
      %s = llvm.mlir.addressof @s_three : !llvm.ptr
      %k = func.call @t_skip(%s) : (!llvm.ptr) -> i64
      scf.yield %k : i64
    } else {
      // st: [0] start of iteration 1 (ns after t0, plus 1), [1] its CPU,
      // [2] t0, [3] X; lat: each round's take time (ns, 5 ms + 1 late).
      %st = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %st1 = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %st2 = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %st3 = llvm.getelementptr %st[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %lat = llvm.alloca %rounds x i64 : (i64) -> !llvm.ptr
      %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %zp = llvm.mlir.zero : !llvm.ptr
      %r:2 = scf.for %rep = %c0 to %rounds step %c1 iter_args(%tk = %c0, %slow = %c0) -> (i64, i64) : i64 {
        %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
        llvm.store %c0, %st atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.store %neg, %st1 : i64, !llvm.ptr
        llvm.store %zp, %tp : !llvm.ptr, !llvm.ptr
        %me = llvm.call @cpu_id() : () -> i64
        %x = llvm.call @sched_claim_idle(%me) : (i64) -> i64
        llvm.store %x, %st3 : i64, !llvm.ptr
        // X gets a spinner (its run queue, and the IPI that wakes it) just
        // before the fork publishes the half, so it runs the spinner on
        // waking instead of searching.
        %got = arith.cmpi ne, %x, %neg : i64
        scf.if %got {
          %sp = work.spawn @spin4(%zp) io on %x
          llvm.store %sp, %tp : !llvm.ptr, !llvm.ptr
        }
        %t0 = llvm.call @monotonic_ns() : () -> i64
        llvm.store %t0, %st2 : i64, !llvm.ptr
        work.parallel_for %c0 to %c2 grain %c1 {
        ^bb0(%i: i64):
          %first = arith.cmpi eq, %i, %c0 : i64
          scf.if %first {
            // The half is published; X counts as searching until it runs
            // the spinner.
            %tb = llvm.load %st2 : !llvm.ptr -> i64
            %end = arith.addi %tb, %ms5 : i64
            scf.while : () -> () {
              %v = llvm.load %st atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
              %n = llvm.call @monotonic_ns() : () -> i64
              %none = arith.cmpi eq, %v, %c0 : i64
              %before = arith.cmpi slt, %n, %end : i64
              %go = arith.andi %none, %before : i1
              scf.condition(%go)
            } do {
              native.pause
              scf.yield
            }
          } else {
            %tb = llvm.load %st2 : !llvm.ptr -> i64
            %n = llvm.call @monotonic_ns() : () -> i64
            %rel0 = arith.subi %n, %tb : i64
            %rel = arith.addi %rel0, %c1 : i64
            %cpu = llvm.call @cpu_id() : () -> i64
            llvm.store %cpu, %st1 : i64, !llvm.ptr
            llvm.store %rel, %st atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          work.parallel_yield
        }
        %sp = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %spawned = llvm.icmp "ne" %sp, %zp : !llvm.ptr
        scf.if %spawned {
          %j = work.join %sp
        }
        %at = llvm.load %st atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %on = llvm.load %st1 : !llvm.ptr -> i64
        %away = arith.cmpi ne, %on, %me : i64
        %intime = arith.cmpi ule, %at, %ms5 : i64
        %remote = arith.andi %away, %intime : i1
        %other = arith.cmpi ne, %on, %x : i64
        %third = arith.andi %other, %remote : i1
        %taken = arith.andi %got, %third : i1
        %late = arith.addi %ms5, %c1 : i64
        %l = arith.select %taken, %at, %late : i64
        %lp = llvm.getelementptr %lat[%rep] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
        %tk1 = arith.extui %taken : i1 to i64
        %tk2 = arith.addi %tk, %tk1 : i64
        %slow2 = arith.maxui %slow, %l : i64
        scf.yield %tk2, %slow2 : i64, i64
      }
      // Median: the round whose time has rounds / 2 others below it.
      %half = arith.divui %rounds, %c2 : i64
      %med = scf.for %i = %c0 to %rounds step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %ip = llvm.getelementptr %lat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %ip : !llvm.ptr -> i64
        %below = scf.for %j = %c0 to %rounds step %c1 iter_args(%b = %c0) -> (i64) : i64 {
          %jp = llvm.getelementptr %lat[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %w = llvm.load %jp : !llvm.ptr -> i64
          %lt = arith.cmpi ult, %w, %v : i64
          %one = arith.extui %lt : i1 to i64
          %b1 = arith.addi %b, %one : i64
          scf.yield %b1 : i64
        }
        %le = arith.cmpi ule, %below, %half : i64
        %gt = arith.cmpi ugt, %v, %m : i64
        %pick = arith.andi %le, %gt : i1
        %m1 = arith.select %pick, %v, %m : i64
        scf.yield %m1 : i64
      }
      %p0 = llvm.mlir.addressof @m_cp : !llvm.ptr
      llvm.call @puts(%p0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%r#0) : (i64) -> ()
      %p1 = llvm.mlir.addressof @m_cp_of : !llvm.ptr
      llvm.call @puts(%p1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%rounds) : (i64) -> ()
      %p2 = llvm.mlir.addressof @m_cp_sl : !llvm.ptr
      llvm.call @puts(%p2) : (!llvm.ptr) -> ()
      %sus = arith.divui %r#1, %k1000 : i64
      llvm.call @putu64(%sus) : (i64) -> ()
      %p3 = llvm.mlir.addressof @m_cp_md : !llvm.ptr
      llvm.call @puts(%p3) : (!llvm.ptr) -> ()
      %mus = arith.divui %med, %k1000 : i64
      llvm.call @putu64(%mus) : (i64) -> ()
      %p4 = llvm.mlir.addressof @m_cp_us : !llvm.ptr
      llvm.call @puts(%p4) : (!llvm.ptr) -> ()
      // Passed on, a third CPU takes the half in tens of microseconds;
      // without it the half waited for the parent's tick (about 900 us
      // median, measured pinned).  The median keeps a round the host
      // delayed from failing the test.
      %us300 = arith.constant 300000 : i64
      %fast = arith.cmpi ule, %med, %us300 : i64
      %e = func.call @t_expect(%c0, %fast, %c1) : (i64, i1, i64) -> i64
      scf.yield %e : i64
    }
    return %res : i64
  }
}
