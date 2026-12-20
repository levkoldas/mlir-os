// Continuations (spec 4.2, 23.5): stackless tasks produced by the work
// dialect.  A `work.continuation` function is lowered (ring0-lower-work) to
// an LLVM coroutine whose frame holds only the values live across its
// suspension points, so a suspended continuation costs its frame (tens of
// bytes) instead of a 64 KiB stack.
//
// Execution.  Frames run on executors: one per CPU and class (interactive,
// I/O, batch), created on first use, each an ordinary stackful task of that
// class that resumes the frames queued on it in FIFO order and sleeps on a
// wait object when the queue is empty.  A ready I/O or batch frame is
// published on the scheduler's work-stealing deque of the CPU that readied
// it (sched_publish_frame, sched/distribute.mlir): that CPU's scheduler moves it
// to its own executor for the class, or an idle CPU steals it and moves it
// to the thief's executor (work_frame_run_local).  Interactive frames stay
// on the executor they last ran on.
//
// Frames migrate between executors, so each has a state word (atomic
// transitions; Tokio-style "notified while running"):
//   0 idle (suspended, owned by nobody but its waiter registration)
//   1 queued (on a deque or an executor queue)
//   2 running (being resumed by an executor)
//   3 notified (readied while running: requeued when the resume returns)
// work_frame_ready moves idle -> queued (and publishes the frame) or
// running -> notified; it is a no-op on a queued or notified frame.  The
// executor sets running before the resume and afterwards moves running ->
// idle, or notified -> queued and requeues the frame at its own tail.  A
// frame readied between wait_register and its suspension therefore runs
// again only after it has returned to its executor, and never on two CPUs
// at once.  The CAS chain (release on the executor's running -> idle,
// acquire on the readier's idle -> queued, then the deque or executor lock)
// orders every access to the frame across migrations.
//
// Frame memory: @frame_hdr {link, control, waiter} followed by the
// coroutine frame (16-byte aligned); the frame address is what the
// coroutine intrinsics, deques and executor queues use.  Control word:
// executor address (16-byte aligned) | class << 2 | state, so state changes
// are single-word CASes that keep the executor and class.  The link threads
// a frame through its executor's queue; the waiter record puts it on one
// wait object's waiter list (sched/wait.mlir).  Deque slots hold the frame
// address with bit 0 set.
//
// Executor: @executor (guest/layout/task.mlir): lock, queue head and
// tail, wait object.
//
// Jobs (sched/job.mlir): a frame records the job of the task that created
// it (@frame_hdr::@job, one reference); executors work for no job of their
// own and switch to the frame's around each resume, so deferred
// completion work is charged to the job that started it.
//
//   work_frame_alloc(size) -> frame | null   coroutine ramps
//   work_frame_free(frame)                   coroutine destroy path
//   work_frame_ready(frame)                  wait_wake, work.yield in a
//       continuation
//   work_frame_run_local(frame)              scheduler: queue a frame taken
//       from a deque on this CPU's executor for its class (interrupts
//       disabled)
//   work_frame_yield_wanted(frame) -> i1     work.yield_check (compiler-
//       inserted in continuation loops, ring0-insert-yield-checks): true
//       when another frame is queued on frame's executor or this CPU's
//       work-stealing deque holds work; two loads, no lock (a stale answer
//       only delays or advances one yield)
//   work_frame_enter(ramp, spill, point, class) -> i1  work.handoff (the
//       inline form of a work.run continuation reached a suspension point
//       that suspends, ring0-split-continuations): ramp(spill, point)
//       creates the frame of the resume form, which is then resumed on
//       this task (state running, so a wake-up meanwhile only marks it
//       notified) until it suspends or finishes; afterwards it is parked,
//       requeued (notified) or destroyed (finished), as by an executor.
//       False, with nothing run, when out of memory.  Frames count in
//       @percpu::@frames of the allocating CPU (sched_cpu_stat key 7).
//   sched_spawn_continuation(ramp, arg, class) -> i1   work.start: create
//       the frame (suspended before its body) and publish it from this CPU
//       for `class` (0 interactive, 1 I/O, 2 batch); false when memory
//       runs out.  `arg` must stay valid until the body is done with it.
module {
  // Executor per (CPU, class): 64 CPUs x 3 classes.
  llvm.mlir.global internal @executors(dense<0> : tensor<192xi64>) {alignment = 64 : i64} : !llvm.array<192 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @il_init(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @sched_publish_frame(!llvm.ptr, i1)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_job_get(!llvm.ptr)
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_dq(i64) -> !llvm.ptr
  llvm.func @deque_size(!llvm.ptr) -> i64


  // The @frame_hdr just below frame f.
  func.func private @hdr(%f: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %hsz = layout.size @frame_hdr
    %o = arith.subi %c0, %hsz : i64
    %p = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @link(%f: !llvm.ptr) -> !llvm.ptr {
    %h = func.call @hdr(%f) : (!llvm.ptr) -> !llvm.ptr
    %p = layout.addr %h, @frame_hdr::@link : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @ctl(%f: !llvm.ptr) -> !llvm.ptr {
    %h = func.call @hdr(%f) : (!llvm.ptr) -> !llvm.ptr
    %p = layout.addr %h, @frame_hdr::@ctl : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @ctl_executor(%w: i64) -> !llvm.ptr {
    %m = arith.constant -16 : i64
    %a = arith.andi %w, %m : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @ctl_class(%w: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %s = arith.shrui %w, %c2 : i64
    %c = arith.andi %s, %c3 : i64
    return %c : i64
  }

  func.func @work_frame_alloc(%size: i64) -> !llvm.ptr {
    %hsz = layout.size @frame_hdr
    %n = arith.addi %size, %hsz : i64
    %p = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %p, %none.z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      scf.yield %p : !llvm.ptr
    } else {
      %c0 = arith.constant 0 : i64
      %z = llvm.mlir.zero : !llvm.ptr
      layout.store %z, %p, @frame_hdr::@link : !llvm.ptr, !llvm.ptr
      layout.store %c0, %p, @frame_hdr::@ctl : i64, !llvm.ptr
      %wn = layout.addr %p, @frame_hdr::@waiter : !llvm.ptr
      llvm.call @il_init(%wn) : (!llvm.ptr) -> ()
      %self = llvm.call @sched_current() : () -> !llvm.ptr
      %zs = llvm.mlir.zero : !llvm.ptr
      %hass = llvm.icmp "ne" %self, %zs : !llvm.ptr
      %job = scf.if %hass -> (!llvm.ptr) {
        %j = layout.load %self, @task::@group : !llvm.ptr -> !llvm.ptr
        scf.yield %j : !llvm.ptr
      } else {
        scf.yield %zs : !llvm.ptr
      }
      llvm.call @sched_job_get(%job) : (!llvm.ptr) -> ()
      layout.store %job, %p, @frame_hdr::@job : !llvm.ptr, !llvm.ptr
      %f = llvm.getelementptr %p[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %one = arith.constant 1 : i64
      work.percpu_add @percpu::@frames, %one : i64
      scf.yield %f : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @work_frame_free(%f: !llvm.ptr) {
    %p = func.call @hdr(%f) : (!llvm.ptr) -> !llvm.ptr
    %job = layout.load %p, @frame_hdr::@job : !llvm.ptr -> !llvm.ptr
    llvm.call @sched_job_put(%job) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }

  // Appends frame f to executor ex; wakes the executor when the queue was
  // empty (otherwise it pops again before it sleeps).
  func.func private @push(%ex: !llvm.ptr, %f: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %link = func.call @link(%f) : (!llvm.ptr) -> !llvm.ptr
    llvm.store %z, %link : !llvm.ptr, !llvm.ptr
    %hp = layout.addr %ex, @executor::@head : !llvm.ptr
    %tp = layout.addr %ex, @executor::@tail : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%ex) : (!llvm.ptr) -> ()
    %tail = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %empty.z = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %tail, %empty.z : !llvm.ptr
    scf.if %empty {
      llvm.store %f, %hp : !llvm.ptr, !llvm.ptr
    } else {
      %tl = func.call @link(%tail) : (!llvm.ptr) -> !llvm.ptr
      llvm.store %f, %tl : !llvm.ptr, !llvm.ptr
    }
    llvm.store %f, %tp : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%ex) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    scf.if %empty {
      %w = layout.addr %ex, @executor::@wait : !llvm.ptr
      %c1 = arith.constant 1 : i64
      work.wake %w, %c1
    }
    return
  }

  // Removes the oldest queued frame; null when the queue is empty.
  func.func private @pop(%ex: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %hp = layout.addr %ex, @executor::@head : !llvm.ptr
    %tp = layout.addr %ex, @executor::@tail : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%ex) : (!llvm.ptr) -> ()
    %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %h, %none.z : !llvm.ptr
    scf.if %none {
    } else {
      %link = func.call @link(%h) : (!llvm.ptr) -> !llvm.ptr
      %n = llvm.load %link : !llvm.ptr -> !llvm.ptr
      llvm.store %n, %hp : !llvm.ptr, !llvm.ptr
      %last.z = llvm.mlir.zero : !llvm.ptr
      %last = llvm.icmp "eq" %n, %last.z : !llvm.ptr
      scf.if %last {
        llvm.store %z, %tp : !llvm.ptr, !llvm.ptr
      }
    }
    llvm.call @spin_unlock(%ex) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %h : !llvm.ptr
  }

  // After a resume returned with frame f suspended: running -> idle (true),
  // or, when it was readied while it ran, notified -> queued (false), and
  // the caller queues it again.
  func.func private @park(%f: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %m3 = arith.constant -4 : i64
    %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
    %w0 = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %base = arith.andi %w0, %m3 : i64
    %running = arith.ori %base, %c2 : i64
    %pair = llvm.cmpxchg %sp, %running, %base acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %parked = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    scf.if %parked {
    } else {
      // Notified (3) -> queued (1).
      %n = llvm.atomicrmw sub %sp, %c2 acq_rel : !llvm.ptr, i64
    }
    return %parked : i1
  }

  // Executor task: resume queued frames, release finished ones, requeue
  // frames readied while they ran, sleep when idle.  The wait object is
  // re-armed before the queue is checked again, so a push between the
  // check and the sleep is never missed.
  func.func private @executor_main(%ex: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %w = layout.addr %ex, @executor::@wait : !llvm.ptr
    // No job of its own (it inherited its creator's).
    %nojob = llvm.mlir.zero : !llvm.ptr
    %j0 = llvm.call @sched_job_switch(%nojob) : (!llvm.ptr) -> !llvm.ptr
    scf.while : () -> () {
      %f = func.call @pop(%ex) : (!llvm.ptr) -> !llvm.ptr
      %idle.z = llvm.mlir.zero : !llvm.ptr
      %idle = llvm.icmp "eq" %f, %idle.z : !llvm.ptr
      scf.if %idle {
        %v = work.wait %w
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      } else {
        // Queued -> running (1 -> 2); nothing else changes a queued frame.
        %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
        %q = llvm.atomicrmw add %sp, %c1 acq_rel : !llvm.ptr, i64
        %fh = func.call @hdr(%f) : (!llvm.ptr) -> !llvm.ptr
        %fjob = layout.load %fh, @frame_hdr::@job : !llvm.ptr -> !llvm.ptr
        %injob = llvm.icmp "ne" %fjob, %nojob : !llvm.ptr
        scf.if %injob {
          %jw = llvm.call @sched_job_switch(%fjob) : (!llvm.ptr) -> !llvm.ptr
        }
        work.resume %f
        scf.if %injob {
          %jn = llvm.call @sched_job_switch(%nojob) : (!llvm.ptr) -> !llvm.ptr
        }
        %done = work.is_done %f
        scf.if %done {
          work.destroy %f
        } else {
          // Notified meanwhile: again at this executor's tail.
          %parked = func.call @park(%f) : (!llvm.ptr) -> i1
          %requeue = arith.xori %parked, %true : i1
          scf.if %requeue {
            func.call @push(%ex, %f) : (!llvm.ptr, !llvm.ptr) -> ()
          }
        }
      }
      scf.condition(%true)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // This CPU's executor for `class`, created on first use; null when out
  // of memory.  Concurrent creators race with a CAS on the slot; the loser
  // frees its executor before any task was started for it.
  func.func private @executor(%class: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @executors : !llvm.ptr
    %cpu = llvm.call @cpu_id() : () -> i64
    %c3 = arith.constant 3 : i64
    %row = arith.muli %cpu, %c3 : i64
    %i = arith.addi %row, %class : i64
    %slot = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %cur = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %missing.z = llvm.mlir.zero : !llvm.ptr
    %missing = llvm.icmp "eq" %cur, %missing.z : !llvm.ptr
    %r = scf.if %missing -> (!llvm.ptr) {
      %exsz = layout.size @executor
      %ex = llvm.call @alloc_zeroed(%exsz) : (i64) -> !llvm.ptr
      %oom.z = llvm.mlir.zero : !llvm.ptr
      %oom = llvm.icmp "eq" %ex, %oom.z : !llvm.ptr
      %r2 = scf.if %oom -> (!llvm.ptr) {
        scf.yield %ex : !llvm.ptr
      } else {
        %w = layout.addr %ex, @executor::@wait : !llvm.ptr
        llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
        %z = llvm.mlir.zero : !llvm.ptr
        %pair = llvm.cmpxchg %slot, %z, %ex acq_rel acquire : !llvm.ptr, !llvm.ptr
        %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
        %r3 = scf.if %won -> (!llvm.ptr) {
          %m = work.fn_addr @executor_main
          %cls = arith.trunci %class : i64 to i32
          %t = llvm.call @sched_spawn(%m, %ex, %cls) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
          %not.z = llvm.mlir.zero : !llvm.ptr
          %not = llvm.icmp "eq" %t, %not.z : !llvm.ptr
          %r4 = scf.if %not -> (!llvm.ptr) {
            // No task for it: give the slot back.
            llvm.store %z, %slot atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.call @free(%ex) : (!llvm.ptr) -> ()
            scf.yield %z : !llvm.ptr
          } else {
            // Executors run for good: nobody joins them.
            llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
            scf.yield %ex : !llvm.ptr
          }
          scf.yield %r4 : !llvm.ptr
        } else {
          llvm.call @free(%ex) : (!llvm.ptr) -> ()
          scf.yield %old : !llvm.ptr
        }
        scf.yield %r3 : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    } else {
      scf.yield %cur : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The frame is queued and owned by the caller (taken off a deque), so
  // nothing else writes its control word.
  func.func @work_frame_run_local(%f: !llvm.ptr) {
    %c15 = arith.constant 15 : i64
    %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
    %w = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %cls = func.call @ctl_class(%w) : (i64) -> i64
    %ex0 = func.call @executor(%cls) : (i64) -> !llvm.ptr
    // Without memory for a local executor the frame goes back to the one
    // it last ran on (every queued frame has one).
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %ex0, %none.z : !llvm.ptr
    %ex = scf.if %none -> (!llvm.ptr) {
      %old = func.call @ctl_executor(%w) : (i64) -> !llvm.ptr
      scf.yield %old : !llvm.ptr
    } else {
      %low = arith.andi %w, %c15 : i64
      %ei = llvm.ptrtoint %ex0 : !llvm.ptr to i64
      %nw = arith.ori %ei, %low : i64
      llvm.store %nw, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %ex0 : !llvm.ptr
    }
    func.call @push(%ex, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // A queued frame: interactive frames go to their executor, I/O and batch
  // frames onto this CPU's deque (`resched`: ask this CPU to admit it at
  // its next interrupt).
  func.func private @dispatch(%f: !llvm.ptr, %resched: i1) {
    %c0 = arith.constant 0 : i64
    %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
    %w = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %cls = func.call @ctl_class(%w) : (i64) -> i64
    %interactive = arith.cmpi eq, %cls, %c0 : i64
    scf.if %interactive {
      %ex = func.call @ctl_executor(%w) : (i64) -> !llvm.ptr
      func.call @push(%ex, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      llvm.call @sched_publish_frame(%f, %resched) : (!llvm.ptr, i1) -> ()
    }
    return
  }

  func.func @work_frame_ready(%f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %false = arith.constant false
    %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
    // CAS loop: idle -> queued (publish), running -> notified, else done.
    %go = scf.while (%again = %true) : (i1) -> i1 {
      scf.condition(%again) %again : i1
    } do {
    ^bb0(%u: i1):
      %w = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %s = arith.andi %w, %c3 : i64
      %isidle = arith.cmpi eq, %s, %c0 : i64
      %isrun = arith.cmpi eq, %s, %c2 : i64
      %ns = arith.select %isidle, %c1, %c3 : i64
      %want = arith.ori %w, %ns : i64
      %try = arith.ori %isidle, %isrun : i1
      %retry = scf.if %try -> (i1) {
        %pair = llvm.cmpxchg %sp, %w, %want acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %pub = arith.andi %won, %isidle : i1
        scf.if %pub {
          func.call @dispatch(%f, %true) : (!llvm.ptr, i1) -> ()
        }
        %lost = arith.xori %won, %true : i1
        scf.yield %lost : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %retry : i1
    }
    return
  }

  func.func @sched_spawn_continuation(%ramp: !llvm.ptr, %arg: !llvm.ptr, %class: i32) -> i1 {
    %f = llvm.call %ramp(%arg) : !llvm.ptr, (!llvm.ptr) -> !llvm.ptr
    %false = arith.constant false
    %nof.z = llvm.mlir.zero : !llvm.ptr
    %nof = llvm.icmp "eq" %f, %nof.z : !llvm.ptr
    %r = scf.if %nof -> (i1) {
      scf.yield %false : i1
    } else {
      %cls = arith.extui %class : i32 to i64
      %ex = func.call @executor(%cls) : (i64) -> !llvm.ptr
      %noex.z = llvm.mlir.zero : !llvm.ptr
      %noex = llvm.icmp "eq" %ex, %noex.z : !llvm.ptr
      %ok = scf.if %noex -> (i1) {
        // Suspended before its body: destroying only frees the frame.
        work.destroy %f
        scf.yield %false : i1
      } else {
        // Control word: executor | class << 2 | queued.
        %c1 = arith.constant 1 : i64
        %c2 = arith.constant 2 : i64
        %ei = llvm.ptrtoint %ex : !llvm.ptr to i64
        %cs = arith.shli %cls, %c2 : i64
        %w0 = arith.ori %ei, %cs : i64
        %w = arith.ori %w0, %c1 : i64
        %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
        llvm.store %w, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        func.call @dispatch(%f, %false) : (!llvm.ptr, i1) -> ()
        %true = arith.constant true
        scf.yield %true : i1
      }
      scf.yield %ok : i1
    }
    return %r : i1
  }

  func.func @work_frame_enter(%ramp: !llvm.ptr, %spill: !llvm.ptr, %point: i64, %class: i32) -> i1 {
    %f = llvm.call %ramp(%spill, %point) : !llvm.ptr, (!llvm.ptr, i64) -> !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %nof.z = llvm.mlir.zero : !llvm.ptr
    %nof = llvm.icmp "eq" %f, %nof.z : !llvm.ptr
    %r = scf.if %nof -> (i1) {
      scf.yield %false : i1
    } else {
      %cls = arith.extui %class : i32 to i64
      %ex = func.call @executor(%cls) : (i64) -> !llvm.ptr
      %noex.z = llvm.mlir.zero : !llvm.ptr
      %noex = llvm.icmp "eq" %ex, %noex.z : !llvm.ptr
      %ok = scf.if %noex -> (i1) {
        // Suspended before entering: destroying only frees the frame.
        work.destroy %f
        scf.yield %false : i1
      } else {
        // executor | class << 2 | running: a wake-up during the inline run
        // only marks it notified.
        %c2 = arith.constant 2 : i64
        %ei = llvm.ptrtoint %ex : !llvm.ptr to i64
        %cs = arith.shli %cls, %c2 : i64
        %w0 = arith.ori %ei, %cs : i64
        %w = arith.ori %w0, %c2 : i64
        %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
        llvm.store %w, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        work.resume %f
        %done = work.is_done %f
        scf.if %done {
          work.destroy %f
        } else {
          %parked = func.call @park(%f) : (!llvm.ptr) -> i1
          %requeue = arith.xori %parked, %true : i1
          scf.if %requeue {
            func.call @dispatch(%f, %false) : (!llvm.ptr, i1) -> ()
          }
        }
        scf.yield %true : i1
      }
      scf.yield %ok : i1
    }
    return %r : i1
  }

  func.func @work_frame_yield_wanted(%f: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %sp = func.call @ctl(%f) : (!llvm.ptr) -> !llvm.ptr
    %w = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %ex = func.call @ctl_executor(%w) : (i64) -> !llvm.ptr
    %hp = layout.addr %ex, @executor::@head : !llvm.ptr
    %h = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %queued = llvm.icmp "ne" %h, %z : !llvm.ptr
    %r = scf.if %queued -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %cpu = llvm.call @cpu_id() : () -> i64
      %q = llvm.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
      %n = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
      %more = arith.cmpi ne, %n, %c0 : i64
      scf.yield %more : i1
    }
    return %r : i1
  }
}
