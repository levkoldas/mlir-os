// Parallel loops (spec 32.4-32.6): the runtime of work.parallel_for.
// ring0-lower-work outlines the loop body into body(env, lo, hi) over
// iterations [lo, hi) and calls
//   work_parallel_for(body, env, lb, ub, grain, cost, class)
// grain 0 asks the runtime to choose it; cost is the body's static size
// per iteration (operations, calls weighted 32); class is the run queue of
// the split-off tasks (the op's task class, chosen by a Transform schedule
// with transform.ring0.choose_queue), -1 to derive it from the caller.
//
// Grain (spec 32.6 "static estimates for known loops and sampled costs for
// data-dependent algorithms").  The first min(ceil(CHUNK_NS / cost),
// ceil(n / (8 P))) iterations (a static estimate at 1 ns per operation,
// capped at the grain floor below: the estimate does not see the work
// inside calls, and a loop of a few coarse iterations, one call each,
// would otherwise run entirely in its sample) run sequentially and are
// timed; the measured time per iteration then sets
//   grain = max(CHUNK_NS / per_iteration, ceil(n / (8 P)))
// so a stealable unit carries about CHUNK_NS (100 us, against a few
// microseconds of spawn, steal and switch: under 5% overhead) and there
// are at most 8 per online CPU P, which bounds the tasks (and their
// stacks) a loop keeps in flight.  One CPU, or n <= grain: the whole loop
// runs sequentially (the sequential fast form).
//
// Splitting: lazy binary splitting (Tzannes, Caragea, Barua & Vishkin,
// "Lazy Binary-Splitting: A Run-Time Adaptive Work-Stealing Scheduler",
// PPoPP 2010).  A worker holding [lo, hi) with more than one grain left
// splits off the upper half as a child task only when its CPU's deque is
// empty, i.e. no stealable work is visible; otherwise it runs one grain
// sequentially and checks again.  Splits therefore follow actual demand:
// a crowded machine (or a nested loop inside an already parallel region)
// runs sequentially, an idle one gets a binary tree of stealable halves,
// each split O(1).  Children are tasks of the requested class, else
// I/O class (batch when the caller is batch), so they go through the
// work-stealing deques; they share one
// fork/join group (sched/group.mlir, 56 bytes from the heap; without it
// every split runs inline), and the call
// returns once every iteration ran.  Each child gets its range in a 56-byte
// record; a child that cannot be created runs inline.  Iterations count as
// the caller's job's useful units (sched/job.mlir): planned at the call,
// done as each chunk finishes.
//
// Blocking loops (work.parallel_for ... blocking): iterations that wait
// (device requests, sleeps) rather than compute.  Lazy splitting suits
// them badly: a worker blocked inside one grain keeps the rest of its range
// out of reach, so neighbouring iterations wait one after another.
//   work_parallel_for_blocking(body, env, lb, ub, grain, class)
// forks eagerly instead: min(grains, PFOR_BLOCKING_WORKERS) workers (the
// caller and group children) claim grains (default 1 iteration) from a
// shared counter in the loop's record with one atomic add each (dynamic
// self-scheduling), so up to that many grains wait at once, on one CPU too.
// O(1) per grain plus O(workers) spawns.
//
// Reductions (work.parallel_reduce): ring0-lower-work outlines the body
// into body(env, lo, hi) -> partial (the chunk's iterations combined from
// the combiner's identity) and calls
//   work_parallel_reduce(body, env, lb, ub, grain, cost, kind) -> i64
// with the same grain choice and lazy splitting.  Every range keeps the
// combination of the chunks it ran itself in its record (@preduce_range,
// 88 bytes); a split-off range's record is pushed on the reduction's list
// (one CAS) and outlives its task.  After the group wait the caller
// combines its own result with every listed record's and frees them:
// O(splits) extra work, no shared accumulator and no lock on the hot path.
// The kinds (work.ReduceKind) are the associative, commutative integer
// combiners: 0 addi 1 muli 2 andi 3 ori 4 xori 5 minsi 6 maxsi 7 minui
// 8 maxui, so the order of combination does not change the result.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @deque_size(!llvm.ptr) -> i64
  llvm.func @sched_dq(i64) -> !llvm.ptr
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_online_count() -> i64
  llvm.func @work_group_new() -> !llvm.ptr
  llvm.func @work_group_spawn(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32)
  llvm.func @work_group_wait(!llvm.ptr)
  llvm.func @sched_job_progress(i64, i64)

  // Runs iterations [lo, hi) and reports them as done units of the
  // caller's job (sched/job.mlir).
  func.func private @run_body(%body: !llvm.ptr, %env: !llvm.ptr, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    llvm.call %body(%env, %lo, %hi) : !llvm.ptr, (!llvm.ptr, i64, i64) -> ()
    %n = arith.subi %hi, %lo : i64
    llvm.call @sched_job_progress(%n, %c0) : (i64, i64) -> ()
    return
  }

  // True when this CPU's deque holds stealable work (no split needed).
  func.func private @crowded() -> i1 {
    %c0 = arith.constant 0 : i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %q = llvm.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %n = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    native.irq_restore %fl
    %busy = arith.cmpi ne, %n, %c0 : i64
    return %busy : i1
  }

  // Runs [lo, hi) of the loop in `rec` (@pfor_range), splitting lazily.
  func.func private @run_range(%rec: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %body = layout.load %rec, @pfor_range::@body : !llvm.ptr -> !llvm.ptr
    %env = layout.load %rec, @pfor_range::@env : !llvm.ptr -> !llvm.ptr
    %grain = layout.load %rec, @pfor_range::@grain : !llvm.ptr -> i64
    %g = layout.load %rec, @pfor_range::@group : !llvm.ptr -> !llvm.ptr
    %cls = layout.load %rec, @pfor_range::@class : !llvm.ptr -> i64
    %cls32 = arith.trunci %cls : i64 to i32
    %lo0 = layout.load %rec, @pfor_range::@lo : !llvm.ptr -> i64
    %hi0 = layout.load %rec, @pfor_range::@hi : !llvm.ptr -> i64
    %rsz = layout.size @pfor_range
    %fp = work.fn_addr @pfor_child
    %end:2 = scf.while (%lo = %lo0, %hi = %hi0) : (i64, i64) -> (i64, i64) {
      %left = arith.subi %hi, %lo : i64
      %more = arith.cmpi sgt, %left, %grain : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %busy = func.call @crowded() : () -> i1
      %r:2 = scf.if %busy -> (i64, i64) {
        %step = arith.addi %lo, %grain : i64
        func.call @run_body(%body, %env, %lo, %step) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        scf.yield %step, %hi : i64, i64
      } else {
        %left = arith.subi %hi, %lo : i64
        %half = arith.divui %left, %c2 : i64
        %mid = arith.addi %lo, %half : i64
        %child = llvm.call @alloc(%rsz) : (i64) -> !llvm.ptr
        %z = llvm.mlir.zero : !llvm.ptr
        %ok = llvm.icmp "ne" %child, %z : !llvm.ptr
        %nhi = scf.if %ok -> (i64) {
          layout.store %body, %child, @pfor_range::@body : !llvm.ptr, !llvm.ptr
          layout.store %env, %child, @pfor_range::@env : !llvm.ptr, !llvm.ptr
          layout.store %grain, %child, @pfor_range::@grain : i64, !llvm.ptr
          layout.store %g, %child, @pfor_range::@group : !llvm.ptr, !llvm.ptr
          layout.store %cls, %child, @pfor_range::@class : i64, !llvm.ptr
          layout.store %mid, %child, @pfor_range::@lo : i64, !llvm.ptr
          layout.store %hi, %child, @pfor_range::@hi : i64, !llvm.ptr
          llvm.call @work_group_spawn(%g, %fp, %child, %cls32) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> ()
          scf.yield %mid : i64
        } else {
          // No memory for a record: keep the range, run a grain here.
          %step = arith.addi %lo, %grain : i64
          func.call @run_body(%body, %env, %lo, %step) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          scf.yield %hi : i64
        }
        %nlo = scf.if %ok -> (i64) {
          scf.yield %lo : i64
        } else {
          %step = arith.addi %lo, %grain : i64
          scf.yield %step : i64
        }
        scf.yield %nlo, %nhi : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %has = arith.cmpi slt, %end#0, %end#1 : i64
    scf.if %has {
      func.call @run_body(%body, %env, %end#0, %end#1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // A split-off half (task entry): run it, release its record.
  func.func private @pfor_child(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    func.call @run_range(%rec) : (!llvm.ptr) -> ()
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Grain for n iterations of `per` ns each on p CPUs (header).
  func.func private @grain_for(%n: i64, %per: i64, %p: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %chunk = layout.constant @PFOR_CHUNK_NS
    %g0 = arith.divui %chunk, %per : i64
    %g1 = arith.maxsi %g0, %c1 : i64
    %units = arith.muli %p, %c8 : i64
    %nu = arith.addi %n, %units : i64
    %nu1 = arith.subi %nu, %c1 : i64
    %gmin0 = arith.divui %nu1, %units : i64
    %gmin = arith.maxsi %gmin0, %c1 : i64
    %ga = arith.maxsi %g1, %gmin : i64
    return %ga : i64
  }

  func.func @work_parallel_for(%body: !llvm.ptr, %env: !llvm.ptr, %lb: i64, %ub: i64, %grain0: i64, %cost: i64, %cls0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %chunk = layout.constant @PFOR_CHUNK_NS
    %n0 = arith.subi %ub, %lb : i64
    // The loop's iterations are its job's planned units.
    %nplan = arith.maxsi %n0, %c0 : i64
    llvm.call @sched_job_progress(%c0, %nplan) : (i64, i64) -> ()
    %p = llvm.call @sched_online_count() : () -> i64
    %solo = arith.cmpi sle, %p, %c1 : i64
    %auto = arith.cmpi eq, %grain0, %c0 : i64
    // Sample the time per iteration on a first sequential chunk.
    %est = arith.maxsi %cost, %c1 : i64
    %k0 = arith.divui %chunk, %est : i64
    %k1 = arith.maxsi %k0, %c1 : i64
    // At most the grain floor ceil(n / (8 P)): the static estimate does not
    // see the work inside calls, so coarse iterations (a call per band or
    // segment) would otherwise put the whole loop into the sample.
    %c8s = arith.constant 8 : i64
    %units = arith.muli %p, %c8s : i64
    %nu = arith.addi %n0, %units : i64
    %nu1 = arith.subi %nu, %c1 : i64
    %kf0 = arith.divui %nu1, %units : i64
    %kf = arith.maxsi %kf0, %c1 : i64
    %k2 = arith.minsi %k1, %kf : i64
    %k = arith.minsi %k2, %n0 : i64
    %ks = arith.select %auto, %k, %c0 : i64
    %sample = arith.cmpi sgt, %ks, %c0 : i64
    %per = scf.if %sample -> (i64) {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %e = arith.addi %lb, %ks : i64
      func.call @run_body(%body, %env, %lb, %e) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %q = arith.divui %dt, %ks : i64
      %q1 = arith.maxsi %q, %c1 : i64
      scf.yield %q1 : i64
    } else {
      scf.yield %c1 : i64
    }
    %lo = arith.addi %lb, %ks : i64
    %n = arith.subi %ub, %lo : i64
    %ga = func.call @grain_for(%n, %per, %p) : (i64, i64, i64) -> i64
    %grain = arith.select %auto, %ga, %grain0 : i64
    %small = arith.cmpi sle, %n, %grain : i64
    %seq = arith.ori %solo, %small : i1
    %left = arith.cmpi sgt, %n, %c0 : i64
    scf.if %left {
      scf.if %seq {
        func.call @run_body(%body, %env, %lo, %ub) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      } else {
        // Without memory for the group every split runs inline.
        %g = llvm.call @work_group_new() : () -> !llvm.ptr
        %rsz = layout.size @pfor_range
        %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        // Children: the requested class, else I/O class (batch for a
        // batch caller).
        %self = llvm.call @sched_current() : () -> !llvm.ptr
        %scls = layout.load %self, @task::@class : !llvm.ptr -> i64
        %isbatch = arith.cmpi eq, %scls, %c2 : i64
        %dcls = arith.select %isbatch, %c2, %c1 : i64
        %given = arith.cmpi sge, %cls0, %c0 : i64
        %cls = arith.select %given, %cls0, %dcls : i64
        layout.store %body, %rec, @pfor_range::@body : !llvm.ptr, !llvm.ptr
        layout.store %env, %rec, @pfor_range::@env : !llvm.ptr, !llvm.ptr
        layout.store %grain, %rec, @pfor_range::@grain : i64, !llvm.ptr
        layout.store %g, %rec, @pfor_range::@group : !llvm.ptr, !llvm.ptr
        layout.store %cls, %rec, @pfor_range::@class : i64, !llvm.ptr
        layout.store %lo, %rec, @pfor_range::@lo : i64, !llvm.ptr
        layout.store %ub, %rec, @pfor_range::@hi : i64, !llvm.ptr
        func.call @run_range(%rec) : (!llvm.ptr) -> ()
        llvm.call @work_group_wait(%g) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- blocking loops (work.parallel_for ... blocking) -------------------===//

  // A worker of a blocking loop: claims grains from rec's shared @lo (one
  // atomic add per grain) and runs them until the range is exhausted.
  func.func private @claim_run(%rec: !llvm.ptr) {
    %body = layout.load %rec, @pfor_range::@body : !llvm.ptr -> !llvm.ptr
    %env = layout.load %rec, @pfor_range::@env : !llvm.ptr -> !llvm.ptr
    %grain = layout.load %rec, @pfor_range::@grain : !llvm.ptr -> i64
    %hi = layout.load %rec, @pfor_range::@hi : !llvm.ptr -> i64
    %lp = layout.addr %rec, @pfor_range::@lo : !llvm.ptr
    scf.while : () -> () {
      %lo = llvm.atomicrmw add %lp, %grain acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %go = arith.cmpi slt, %lo, %hi : i64
      scf.if %go {
        %e0 = arith.addi %lo, %grain : i64
        %e = arith.minsi %e0, %hi : i64
        func.call @run_body(%body, %env, %lo, %e) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
      scf.condition(%go)
    } do {
      scf.yield
    }
    return
  }

  // A worker task of a blocking loop.
  func.func private @pfor_claim_child(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    func.call @claim_run(%rec) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @work_parallel_for_blocking(%body: !llvm.ptr, %env: !llvm.ptr, %lb: i64, %ub: i64, %grain0: i64, %cls0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.subi %ub, %lb : i64
    %nplan = arith.maxsi %n, %c0 : i64
    llvm.call @sched_job_progress(%c0, %nplan) : (i64, i64) -> ()
    %grain = arith.maxsi %grain0, %c1 : i64
    %gm1 = arith.subi %grain, %c1 : i64
    %nr = arith.addi %nplan, %gm1 : i64
    %units = arith.divui %nr, %grain : i64
    %one = arith.cmpi sle, %units, %c1 : i64
    %left = arith.cmpi sgt, %n, %c0 : i64
    scf.if %left {
      scf.if %one {
        func.call @run_body(%body, %env, %lb, %ub) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      } else {
        // Without memory for the group every worker runs inline (the
        // first one then claims every grain).
        %g = llvm.call @work_group_new() : () -> !llvm.ptr
        %rsz = layout.size @pfor_range
        %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %self = llvm.call @sched_current() : () -> !llvm.ptr
        %scls = layout.load %self, @task::@class : !llvm.ptr -> i64
        %isbatch = arith.cmpi eq, %scls, %c2 : i64
        %dcls = arith.select %isbatch, %c2, %c1 : i64
        %given = arith.cmpi sge, %cls0, %c0 : i64
        %cls = arith.select %given, %cls0, %dcls : i64
        %cls32 = arith.trunci %cls : i64 to i32
        layout.store %body, %rec, @pfor_range::@body : !llvm.ptr, !llvm.ptr
        layout.store %env, %rec, @pfor_range::@env : !llvm.ptr, !llvm.ptr
        layout.store %grain, %rec, @pfor_range::@grain : i64, !llvm.ptr
        layout.store %g, %rec, @pfor_range::@group : !llvm.ptr, !llvm.ptr
        layout.store %cls, %rec, @pfor_range::@class : i64, !llvm.ptr
        layout.store %lb, %rec, @pfor_range::@lo : i64, !llvm.ptr
        layout.store %ub, %rec, @pfor_range::@hi : i64, !llvm.ptr
        %wmax = layout.constant @PFOR_BLOCKING_WORKERS
        %w = arith.minsi %units, %wmax : i64
        %fp = work.fn_addr @pfor_claim_child
        scf.for %i = %c1 to %w step %c1 : i64 {
          llvm.call @work_group_spawn(%g, %fp, %rec, %cls32) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> ()
        }
        func.call @claim_run(%rec) : (!llvm.ptr) -> ()
        llvm.call @work_group_wait(%g) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- reductions -------------------------------------------------------===//

  // The combiner's identity and its application (header: kind numbers).
  func.func private @red_identity(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %ones = arith.constant -1 : i64
    %smax = arith.constant 9223372036854775807 : i64
    %smin = arith.constant -9223372036854775808 : i64
    %ismul = arith.cmpi eq, %k, %c1 : i64
    %isand = arith.cmpi eq, %k, %c2 : i64
    %isminu = arith.cmpi eq, %k, %c7 : i64
    %isallones = arith.ori %isand, %isminu : i1
    %ismins = arith.cmpi eq, %k, %c5 : i64
    %ismaxs = arith.cmpi eq, %k, %c6 : i64
    %r0 = arith.select %ismul, %c1, %c0 : i64
    %r1 = arith.select %isallones, %ones, %r0 : i64
    %r2 = arith.select %ismins, %smax, %r1 : i64
    %r3 = arith.select %ismaxs, %smin, %r2 : i64
    return %r3 : i64
  }
  func.func private @red_combine(%k: i64, %a: i64, %b: i64) -> i64 {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = arith.addi %a, %b : i64
      scf.yield %x : i64
    }
    case 1 {
      %x = arith.muli %a, %b : i64
      scf.yield %x : i64
    }
    case 2 {
      %x = arith.andi %a, %b : i64
      scf.yield %x : i64
    }
    case 3 {
      %x = arith.ori %a, %b : i64
      scf.yield %x : i64
    }
    case 4 {
      %x = arith.xori %a, %b : i64
      scf.yield %x : i64
    }
    case 5 {
      %x = arith.minsi %a, %b : i64
      scf.yield %x : i64
    }
    case 6 {
      %x = arith.maxsi %a, %b : i64
      scf.yield %x : i64
    }
    case 7 {
      %x = arith.minui %a, %b : i64
      scf.yield %x : i64
    }
    default {
      %x = arith.maxui %a, %b : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Runs [lo, hi) of a reduction body and reports the iterations as done
  // units of the caller's job; the chunk's partial result.
  func.func private @rrun_body(%body: !llvm.ptr, %env: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = llvm.call %body(%env, %lo, %hi) : !llvm.ptr, (!llvm.ptr, i64, i64) -> i64
    %n = arith.subi %hi, %lo : i64
    llvm.call @sched_job_progress(%n, %c0) : (i64, i64) -> ()
    return %r : i64
  }

  // run_range for a reduction: the range's own chunks fold into its
  // @preduce_range::@result; split-off halves go on the list.
  func.func private @rrun_range(%rec: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %body = layout.load %rec, @preduce_range::@body : !llvm.ptr -> !llvm.ptr
    %env = layout.load %rec, @preduce_range::@env : !llvm.ptr -> !llvm.ptr
    %grain = layout.load %rec, @preduce_range::@grain : !llvm.ptr -> i64
    %g = layout.load %rec, @preduce_range::@group : !llvm.ptr -> !llvm.ptr
    %cls = layout.load %rec, @preduce_range::@class : !llvm.ptr -> i64
    %kind = layout.load %rec, @preduce_range::@kind : !llvm.ptr -> i64
    %list = layout.load %rec, @preduce_range::@list : !llvm.ptr -> !llvm.ptr
    %cls32 = arith.trunci %cls : i64 to i32
    %lo0 = layout.load %rec, @preduce_range::@lo : !llvm.ptr -> i64
    %hi0 = layout.load %rec, @preduce_range::@hi : !llvm.ptr -> i64
    %acc0 = layout.load %rec, @preduce_range::@result : !llvm.ptr -> i64
    %rsz = layout.size @preduce_range
    %fp = work.fn_addr @preduce_child
    %end:3 = scf.while (%lo = %lo0, %hi = %hi0, %acc = %acc0) : (i64, i64, i64) -> (i64, i64, i64) {
      %left = arith.subi %hi, %lo : i64
      %more = arith.cmpi sgt, %left, %grain : i64
      scf.condition(%more) %lo, %hi, %acc : i64, i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64, %acc: i64):
      %busy = func.call @crowded() : () -> i1
      %child = scf.if %busy -> (!llvm.ptr) {
        %z = llvm.mlir.zero : !llvm.ptr
        scf.yield %z : !llvm.ptr
      } else {
        %a = llvm.call @alloc(%rsz) : (i64) -> !llvm.ptr
        scf.yield %a : !llvm.ptr
      }
      %z = llvm.mlir.zero : !llvm.ptr
      %split = llvm.icmp "ne" %child, %z : !llvm.ptr
      %r:3 = scf.if %split -> (i64, i64, i64) {
        %left = arith.subi %hi, %lo : i64
        %half = arith.divui %left, %c2 : i64
        %mid = arith.addi %lo, %half : i64
        %id = func.call @red_identity(%kind) : (i64) -> i64
        layout.store %body, %child, @preduce_range::@body : !llvm.ptr, !llvm.ptr
        layout.store %env, %child, @preduce_range::@env : !llvm.ptr, !llvm.ptr
        layout.store %grain, %child, @preduce_range::@grain : i64, !llvm.ptr
        layout.store %g, %child, @preduce_range::@group : !llvm.ptr, !llvm.ptr
        layout.store %cls, %child, @preduce_range::@class : i64, !llvm.ptr
        layout.store %kind, %child, @preduce_range::@kind : i64, !llvm.ptr
        layout.store %id, %child, @preduce_range::@result : i64, !llvm.ptr
        layout.store %list, %child, @preduce_range::@list : !llvm.ptr, !llvm.ptr
        layout.store %mid, %child, @preduce_range::@lo : i64, !llvm.ptr
        layout.store %hi, %child, @preduce_range::@hi : i64, !llvm.ptr
        // Onto the reduction's list (Treiber push), then start it.
        %np = layout.addr %child, @preduce_range::@next : !llvm.ptr
        %h0 = llvm.load %list atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %pushed = scf.while (%h = %h0) : (!llvm.ptr) -> !llvm.ptr {
          llvm.store %h, %np : !llvm.ptr, !llvm.ptr
          %x = llvm.cmpxchg %list, %h, %child release monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
          %lost = arith.xori %won, %true : i1
          %seen = llvm.extractvalue %x[0] : !llvm.struct<(ptr, i1)>
          scf.condition(%lost) %seen : !llvm.ptr
        } do {
        ^bb0(%h2: !llvm.ptr):
          scf.yield %h2 : !llvm.ptr
        }
        llvm.call @work_group_spawn(%g, %fp, %child, %cls32) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> ()
        scf.yield %lo, %mid, %acc : i64, i64, i64
      } else {
        // Crowded, or no memory for a record: one grain here.
        %step = arith.addi %lo, %grain : i64
        %p = func.call @rrun_body(%body, %env, %lo, %step) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %a2 = func.call @red_combine(%kind, %acc, %p) : (i64, i64, i64) -> i64
        scf.yield %step, %hi, %a2 : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    }
    %has = arith.cmpi slt, %end#0, %end#1 : i64
    %fin = scf.if %has -> (i64) {
      %p = func.call @rrun_body(%body, %env, %end#0, %end#1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %a = func.call @red_combine(%kind, %end#2, %p) : (i64, i64, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %end#2 : i64
    }
    layout.store %fin, %rec, @preduce_range::@result : i64, !llvm.ptr
    return
  }

  // A split-off half of a reduction (task entry); its record stays on the
  // list for the caller.
  func.func private @preduce_child(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    func.call @rrun_range(%rec) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @work_parallel_reduce(%body: !llvm.ptr, %env: !llvm.ptr, %lb: i64, %ub: i64, %grain0: i64, %cost: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %chunk = layout.constant @PFOR_CHUNK_NS
    %id = func.call @red_identity(%kind) : (i64) -> i64
    %n0 = arith.subi %ub, %lb : i64
    %nplan = arith.maxsi %n0, %c0 : i64
    llvm.call @sched_job_progress(%c0, %nplan) : (i64, i64) -> ()
    %p = llvm.call @sched_online_count() : () -> i64
    %solo = arith.cmpi sle, %p, %c1 : i64
    %auto = arith.cmpi eq, %grain0, %c0 : i64
    %est = arith.maxsi %cost, %c1 : i64
    %k0 = arith.divui %chunk, %est : i64
    %k1 = arith.maxsi %k0, %c1 : i64
    // At most the grain floor ceil(n / (8 P)): the static estimate does not
    // see the work inside calls, so coarse iterations (a call per band or
    // segment) would otherwise put the whole loop into the sample.
    %c8s = arith.constant 8 : i64
    %units = arith.muli %p, %c8s : i64
    %nu = arith.addi %n0, %units : i64
    %nu1 = arith.subi %nu, %c1 : i64
    %kf0 = arith.divui %nu1, %units : i64
    %kf = arith.maxsi %kf0, %c1 : i64
    %k2 = arith.minsi %k1, %kf : i64
    %k = arith.minsi %k2, %n0 : i64
    %ks = arith.select %auto, %k, %c0 : i64
    %sample = arith.cmpi sgt, %ks, %c0 : i64
    %per, %acc0 = scf.if %sample -> (i64, i64) {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %e = arith.addi %lb, %ks : i64
      %r = func.call @rrun_body(%body, %env, %lb, %e) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %q = arith.divui %dt, %ks : i64
      %q1 = arith.maxsi %q, %c1 : i64
      %a = func.call @red_combine(%kind, %id, %r) : (i64, i64, i64) -> i64
      scf.yield %q1, %a : i64, i64
    } else {
      scf.yield %c1, %id : i64, i64
    }
    %lo = arith.addi %lb, %ks : i64
    %n = arith.subi %ub, %lo : i64
    %ga = func.call @grain_for(%n, %per, %p) : (i64, i64, i64) -> i64
    %grain = arith.select %auto, %ga, %grain0 : i64
    %small = arith.cmpi sle, %n, %grain : i64
    %seq = arith.ori %solo, %small : i1
    %left = arith.cmpi sgt, %n, %c0 : i64
    %res = scf.if %left -> (i64) {
      %r = scf.if %seq -> (i64) {
        %x = func.call @rrun_body(%body, %env, %lo, %ub) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %a = func.call @red_combine(%kind, %acc0, %x) : (i64, i64, i64) -> i64
        scf.yield %a : i64
      } else {
        %g = llvm.call @work_group_new() : () -> !llvm.ptr
        %rsz = layout.size @preduce_range
        %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %headp = llvm.alloca %c1 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %z = llvm.mlir.zero : !llvm.ptr
        llvm.store %z, %headp : !llvm.ptr, !llvm.ptr
        %self = llvm.call @sched_current() : () -> !llvm.ptr
        %scls = layout.load %self, @task::@class : !llvm.ptr -> i64
        %isbatch = arith.cmpi eq, %scls, %c2 : i64
        %cls = arith.select %isbatch, %c2, %c1 : i64
        layout.store %body, %rec, @preduce_range::@body : !llvm.ptr, !llvm.ptr
        layout.store %env, %rec, @preduce_range::@env : !llvm.ptr, !llvm.ptr
        layout.store %grain, %rec, @preduce_range::@grain : i64, !llvm.ptr
        layout.store %g, %rec, @preduce_range::@group : !llvm.ptr, !llvm.ptr
        layout.store %cls, %rec, @preduce_range::@class : i64, !llvm.ptr
        layout.store %kind, %rec, @preduce_range::@kind : i64, !llvm.ptr
        layout.store %acc0, %rec, @preduce_range::@result : i64, !llvm.ptr
        layout.store %headp, %rec, @preduce_range::@list : !llvm.ptr, !llvm.ptr
        layout.store %lo, %rec, @preduce_range::@lo : i64, !llvm.ptr
        layout.store %ub, %rec, @preduce_range::@hi : i64, !llvm.ptr
        func.call @rrun_range(%rec) : (!llvm.ptr) -> ()
        llvm.call @work_group_wait(%g) : (!llvm.ptr) -> ()
        // Every split-off range has finished: combine and free them.
        %mine = layout.load %rec, @preduce_range::@result : !llvm.ptr -> i64
        %h0 = llvm.load %headp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %tot:2 = scf.while (%c = %h0, %a = %mine) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
          %some = llvm.icmp "ne" %c, %z : !llvm.ptr
          scf.condition(%some) %c, %a : !llvm.ptr, i64
        } do {
        ^bb0(%c2p: !llvm.ptr, %a2: i64):
          %cr = layout.load %c2p, @preduce_range::@result : !llvm.ptr -> i64
          %nx = layout.load %c2p, @preduce_range::@next : !llvm.ptr -> !llvm.ptr
          %a3 = func.call @red_combine(%kind, %a2, %cr) : (i64, i64, i64) -> i64
          llvm.call @free(%c2p) : (!llvm.ptr) -> ()
          scf.yield %nx, %a3 : !llvm.ptr, i64
        }
        scf.yield %tot#1 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %acc0 : i64
    }
    return %res : i64
  }
}
