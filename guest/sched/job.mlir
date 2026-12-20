// Job accounting (spec 5.1, 32.1-32.2): CPU service and useful progress
// charged to a job shared by all its descendants.
//
// A job (@sched_job, 64 bytes) is a unit of useful activity - a shell
// command line, for instance - not a process.  Every task records the job
// it works for (@task::@group); a spawned task inherits its spawner's
// (sched/task.mlir make_task), so all descendants charge the same job
// unless one explicitly moves to another (sched_job_switch).  Charging
// (sched/eevdf.mlir sched_charge) adds each interval of the task clock
// (sched/account.mlir: interrupt and host steal time excluded) to the
// task and atomically to its job, so subdividing work into more tasks or
// continuations neither escapes the charge nor double-counts it.
//
// Deferred completion work: a continuation frame records the job of the
// task that started it (work_frame_alloc), and its executor switches to
// that job around each resume (sched/continuation.mlir), so processing
// that a device completion resumes later is charged to the originating
// job, not to the executor.
//
// Combined batches (spec 32.2 "divide measured batch work using actual
// bytes, request kinds or calibrated operation costs").  Work one task does
// for several jobs at once - a flat-combining pass serving requesters of
// different jobs (core/delegate.mlir) - is measured once around the batch
// and divided by each request's cost (bytes, or a calibrated operation
// cost the handler records; 1 per request by default): sched_job_transfer
// moves each share from the doing task's job to the requester's, so no
// clock is read per request and the doer's job keeps only its own share.
// The doing task's own CPU time (fairness) is unchanged: it did the work.
//
// Progress (spec 5.1 "track completed useful units and estimated
// remaining work separately from CPU fairness"): sched_job_progress adds
// completed and planned units (work.parallel_for reports its iterations,
// sched/pfor.mlir); sched_job_stat reads CPU ns, units done and planned.
//
// Lifetime: a reference count held by the creator, every task working for
// the job and every frame started under it; freed at 0.  O(1) per
// operation, one atomic add per charge.
//
//   sched_job_new() -> job | null          the caller holds one reference
//   sched_job_switch(job) -> previous      the current task works for job
//                                          from now (charged up to now first)
//   sched_job_get(job), sched_job_put(job)
//   sched_job_progress(done, planned)      the current task's job
//   sched_job_stat(job, key) -> value | -EINVAL   0 CPU ns, 1 units done,
//                                          2 units planned
//   sched_job_current() -> job | null      the current task's job
//   sched_job_transfer(from, to, ns)       moves ns of charged CPU time
//                                          from job `from` to job `to`
//                                          (either may be null: added or
//                                          removed only)
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @ticket_lock(!llvm.ptr)
  llvm.func @ticket_unlock(!llvm.ptr)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_task_clock() -> i64
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_charge(!llvm.ptr, i64)

  func.func @sched_job_new() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %sz = layout.size @sched_job
    %j = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %j, %z : !llvm.ptr
    scf.if %ok {
      layout.store %c1, %j, @sched_job::@refs : i64, !llvm.ptr
    }
    return %j : !llvm.ptr
  }

  func.func @sched_job_get(%j: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %j, %z : !llvm.ptr
    scf.if %has {
      %rp = layout.addr %j, @sched_job::@refs : !llvm.ptr
      %o = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
    }
    return
  }

  func.func @sched_job_put(%j: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %j, %z : !llvm.ptr
    scf.if %has {
      %rp = layout.addr %j, @sched_job::@refs : !llvm.ptr
      %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %o, %c1 : i64
      scf.if %last {
        llvm.call @free(%j) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Adds d ns of CPU time to job j (sched_charge).
  func.func @sched_job_charge(%j: !llvm.ptr, %d: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %j, %z : !llvm.ptr
    scf.if %has {
      %cp = layout.addr %j, @sched_job::@cpu_ns : !llvm.ptr
      %o = llvm.atomicrmw add %cp, %d monotonic : !llvm.ptr, i64
    }
    return
  }

  func.func @sched_job_current() -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %j = scf.if %none -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %g = layout.load %t, @task::@group : !llvm.ptr -> !llvm.ptr
      scf.yield %g : !llvm.ptr
    }
    return %j : !llvm.ptr
  }

  func.func @sched_job_transfer(%from: !llvm.ptr, %to: !llvm.ptr, %ns: i64) {
    %c0 = arith.constant 0 : i64
    %same = llvm.icmp "eq" %from, %to : !llvm.ptr
    scf.if %same {
    } else {
      %neg = arith.subi %c0, %ns : i64
      func.call @sched_job_charge(%from, %neg) : (!llvm.ptr, i64) -> ()
      func.call @sched_job_charge(%to, %ns) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @sched_job_switch(%j: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %old = scf.if %none -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      func.call @sched_job_get(%j) : (!llvm.ptr) -> ()
      %fl = native.irq_save
      %cpu = llvm.call @cpu_id() : () -> i64
      %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
      llvm.call @ticket_lock(%rq) : (!llvm.ptr) -> ()
      // What ran so far belongs to the previous job.
      %now = llvm.call @sched_task_clock() : () -> i64
      func.call @sched_charge(%t, %now) : (!llvm.ptr, i64) -> ()
      %o = layout.load %t, @task::@group : !llvm.ptr -> !llvm.ptr
      layout.store %j, %t, @task::@group : !llvm.ptr, !llvm.ptr
      llvm.call @ticket_unlock(%rq) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      func.call @sched_job_put(%o) : (!llvm.ptr) -> ()
      scf.yield %o : !llvm.ptr
    }
    return %old : !llvm.ptr
  }

  func.func @sched_job_progress(%done: i64, %planned: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
    } else {
      %j = layout.load %t, @task::@group : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %j, %z : !llvm.ptr
      scf.if %has {
        %dp = layout.addr %j, @sched_job::@done : !llvm.ptr
        %pp = layout.addr %j, @sched_job::@planned : !llvm.ptr
        %a = llvm.atomicrmw add %dp, %done monotonic : !llvm.ptr, i64
        %b = llvm.atomicrmw add %pp, %planned monotonic : !llvm.ptr, i64
      }
    }
    return
  }

  func.func @sched_job_stat(%j: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %j, %z : !llvm.ptr
    %known = arith.cmpi ule, %key, %c2 : i64
    %ok = arith.andi %has, %known : i1
    %r = scf.if %ok -> (i64) {
      %cpu = layout.load %j, @sched_job::@cpu_ns atomic monotonic : !llvm.ptr -> i64
      %done = layout.load %j, @sched_job::@done atomic monotonic : !llvm.ptr -> i64
      %plan = layout.load %j, @sched_job::@planned atomic monotonic : !llvm.ptr -> i64
      %is0 = arith.cmpi eq, %key, %c0 : i64
      %is1 = arith.cmpi eq, %key, %c1 : i64
      %v1 = arith.select %is1, %done, %plan : i64
      %v = arith.select %is0, %cpu, %v1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
