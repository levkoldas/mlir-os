// Job accounting tests (sched/job.mlir).
//
// test_job_descendants: a task switches into a new job and spawns three
// batch tasks that each spin 5 ms of their own CPU time (charged task-clock
// time: host steal excluded) and spawn a child doing the same (six descendants,
// 30 ms); the job's CPU time must reach 29 ms.  Then a continuation
// started under the job waits on an object that a task outside the job
// signals; the continuation spins 3 ms of CPU time when resumed: the job
// must gain at least 2.9 ms (deferred work charged to the job that started
// it, not to its executor).  Progress: one descendant reports 5 of
// 10 units.
module {
  // Wait objects: 0 resume the continuation, 1 continuation done.
  llvm.mlir.global internal @objs(dense<0> : tensor<8xi64>) {alignment = 16 : i64} : !llvm.array<8 x i64>
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_task_runtime(!llvm.ptr) -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_job_new() -> !llvm.ptr
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @sched_job_stat(!llvm.ptr, i64) -> i64
  llvm.func @sched_job_progress(i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @obj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @objs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // CPU time of the calling task, its current interval included (task
  // clock: host steal excluded).
  func.func private @mycpu() -> i64 {
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %v = llvm.call @sched_task_runtime(%cur) : (!llvm.ptr) -> i64
    return %v : i64
  }

  // Spins until the calling task used `ns` more CPU time.
  func.func private @spin_ns(%ns: i64) {
    %t0 = func.call @mycpu() : () -> i64
    %end = arith.addi %t0, %ns : i64
    scf.while : () -> () {
      %n = func.call @mycpu() : () -> i64
      %more = arith.cmpi slt, %n, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  func.func private @leaf(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms5 = arith.constant 5000000 : i64
    func.call @spin_ns(%ms5) : (i64) -> ()
    return %c0 : i64
  }

  func.func private @branch(%report: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms5 = arith.constant 5000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @leaf(%z) batch
    func.call @spin_ns(%ms5) : (i64) -> ()
    %r = work.join %t
    %rep = llvm.icmp "ne" %report, %z : !llvm.ptr
    scf.if %rep {
      %c5 = arith.constant 5 : i64
      %c10 = arith.constant 10 : i64
      llvm.call @sched_job_progress(%c5, %c10) : (i64, i64) -> ()
    }
    return %c0 : i64
  }

  func.func private @deferred(%unused: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    %v = work.wait %o0
    %ms3 = arith.constant 3000000 : i64
    func.call @spin_ns(%ms3) : (i64) -> ()
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    work.wake %o1, %c0
    return
  }

  func.func private @outsider(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    work.wake %o0, %c0
    return %c0 : i64
  }

  func.func @test_job_descendants() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    llvm.call @wait_init(%o0) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%o1) : (!llvm.ptr) -> ()
    %job = llvm.call @sched_job_new() : () -> !llvm.ptr
    %prev = llvm.call @sched_job_switch(%job) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %one = llvm.inttoptr %c1 : i64 to !llvm.ptr
    %t0 = work.spawn @branch(%one) batch
    %t1 = work.spawn @branch(%z) batch
    %t2 = work.spawn @branch(%z) batch
    %r0 = work.join %t0
    %r1 = work.join %t1
    %r2 = work.join %t2
    %ok = work.start @deferred(%z) io
    %back = llvm.call @sched_job_switch(%prev) : (!llvm.ptr) -> !llvm.ptr
    %cpu1 = llvm.call @sched_job_stat(%job, %c0) : (!llvm.ptr, i64) -> i64
    %ms28 = arith.constant 29000000 : i64
    %enough = arith.cmpi sge, %cpu1, %ms28 : i64
    %acc0 = func.call @t_expect(%c0, %enough, %c1) : (i64, i1, i64) -> i64
    // Resume the continuation from a task outside the job.
    %ms2 = arith.constant 2000000 : i64
    %s = llvm.call @sleep_ns(%ms2) : (i64) -> i1
    %tw = work.spawn @outsider(%z) batch
    %rw = work.join %tw
    %d = work.wait %o1
    // The executor's charge lands at its next switch or tick.
    %ms10 = arith.constant 10000000 : i64
    %s2 = llvm.call @sleep_ns(%ms10) : (i64) -> i1
    %cpu2 = llvm.call @sched_job_stat(%job, %c0) : (!llvm.ptr, i64) -> i64
    %gain = arith.subi %cpu2, %cpu1 : i64
    %want = arith.constant 2900000 : i64
    %deferred = arith.cmpi sge, %gain, %want : i64
    %acc1 = func.call @t_expect(%acc0, %deferred, %c2) : (i64, i1, i64) -> i64
    %done = llvm.call @sched_job_stat(%job, %c1) : (!llvm.ptr, i64) -> i64
    %plan = llvm.call @sched_job_stat(%job, %c2) : (!llvm.ptr, i64) -> i64
    %acc2 = func.call @t_expect_eq(%acc1, %done, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %acc3 = func.call @t_expect_eq(%acc2, %plan, %c10, %c4) : (i64, i64, i64, i64) -> i64
    %okv = arith.extui %ok : i1 to i64
    %acc4 = func.call @t_expect_eq(%acc3, %okv, %c1, %c5) : (i64, i64, i64, i64) -> i64
    llvm.call @sched_job_put(%job) : (!llvm.ptr) -> ()
    return %acc4 : i64
  }
}
