// Wait objects (spec 4.4): one-shot completion with a value, waking every
// waiter.  @wait (guest/layout/wait.mlir): lock, signalled, value, waiter
// list.  A zero-filled object is a valid unsignalled one (wait_init makes
// that explicit).
//
// Waiters are stackful tasks and continuation frames
// (sched/continuation.mlir).  Each owns one @waiter record (@task::@waiter,
// @frame_hdr::@waiter): an @ilist_node on the object's FIFO waiter list
// (lib/container/ilist.mlir) and `who`, the task or the frame address with
// bit 0 set (task and frame addresses are 16-byte aligned), so the waker
// tells them apart with one bit test.  Registration and wake-up are O(1)
// per waiter; waiters wake in arrival order.
//
// No lost wake-up: a waiter registers (a task also marks itself blocked)
// under the object lock; the waker sets `signalled` under the same lock
// and moves the whole list to a local one before it drops the lock, then
// unlinks each record before waking its owner (after the wake-up the
// record may be gone), and sched_wake handles a waiter that has not
// switched out yet.  A frame readied before it has finished suspending is
// marked notified and requeued by its executor once the resume returns
// (work_frame_ready), so it never runs twice at once.
//
//   wait_init(obj), wait_reset(obj), wait_signalled(obj) -> i1
//   wait_block(obj) -> value            block the current task
//   wait_wake(obj, value)               signal and wake every waiter
//   wait_register(obj, frame) -> i1     work.wait in a continuation: true
//       when already signalled (no suspension), else the frame is queued
//       on the object
//   wait_value(obj) -> value            the signalled value
//
// Deadlines (work.await %obj until %deadline, expanded by ring0-expand-work):
// an @wait_deadline record in the waiter's frame holds an exact timer
// (sched/timer.mlir) whose callback wakes the object with 0 at the
// deadline and then marks the record done.
//   wait_deadline_arm(rec, obj, deadline) -> 0 armed | 1 deadline already
//       passed | 2 no timer (the CPU's timer heap could not grow)
//   wait_deadline_disarm(rec) -> i1     true when the timer fired (the
//       wait timed out); returns only once a running callback finished
//       with the record.  O(log n) timers per CPU.
module {
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_block_current()
  llvm.func @sched_wake(!llvm.ptr)
  llvm.func @work_frame_ready(!llvm.ptr)
  llvm.func @il_init(!llvm.ptr)
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_linked(!llvm.ptr) -> i1
  llvm.func @il_splice_back(!llvm.ptr, !llvm.ptr)

  // Appends waiter record w for `who` to o's list (lock held).  A record
  // still listed (a task woken by someone else re-checking) stays put.
  func.func private @enqueue(%o: !llvm.ptr, %w: !llvm.ptr, %who: !llvm.ptr) {
    %n = layout.addr %w, @waiter::@node : !llvm.ptr
    %on = llvm.call @il_linked(%n) : (!llvm.ptr) -> i1
    scf.if %on {
    } else {
      layout.store %who, %w, @waiter::@who : !llvm.ptr, !llvm.ptr
      %l = layout.addr %o, @wait::@waiters : !llvm.ptr
      llvm.call @il_push_back(%l, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func @wait_init(%o: !llvm.ptr) {
    %c0 = arith.constant 0 : i32
    %c0w = arith.constant 0 : i64
    %l = layout.addr %o, @wait::@lock : !llvm.ptr
    llvm.store %c0, %l : i32, !llvm.ptr
    %s = layout.addr %o, @wait::@signalled : !llvm.ptr
    llvm.store %c0, %s : i32, !llvm.ptr
    %v = layout.addr %o, @wait::@value : !llvm.ptr
    llvm.store %c0w, %v : i64, !llvm.ptr
    %w = layout.addr %o, @wait::@waiters : !llvm.ptr
    llvm.call @il_init(%w) : (!llvm.ptr) -> ()
    return
  }

  // Re-arms a signalled object (no waiters may be present).  Sequentially
  // consistent: callers re-arm, re-check their condition and only then
  // block, while the waker updates the condition and then signals under
  // the object lock.  With a release store the re-check's load could pass
  // the re-arm in the store buffer, read the old condition, and the late
  // re-arm would erase a signal sent in between (a lost wake-up).
  func.func @wait_reset(%o: !llvm.ptr) {
    %c0 = arith.constant 0 : i32
    %s = layout.addr %o, @wait::@signalled : !llvm.ptr
    llvm.store %c0, %s atomic seq_cst {alignment = 4 : i64} : i32, !llvm.ptr
    return
  }

  func.func @wait_signalled(%o: !llvm.ptr) -> i1 {
    %s = layout.addr %o, @wait::@signalled : !llvm.ptr
    %v = llvm.load %s atomic acquire {alignment = 4 : i64} : !llvm.ptr -> i32
    %c0 = arith.constant 0 : i32
    %r = arith.cmpi ne, %v, %c0 : i32
    return %r : i1
  }

  // Blocks until the object is signalled; returns its value.
  func.func @wait_block(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i64
    %lk = layout.addr %o, @wait::@lock : !llvm.ptr
    %sp = layout.addr %o, @wait::@signalled : !llvm.ptr
    %vp = layout.addr %o, @wait::@value : !llvm.ptr
    %true = arith.constant true
    %fl = native.irq_save
    %v = scf.while : () -> i64 {
      native.cli
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %s = llvm.load %sp : !llvm.ptr -> i32
      %done = arith.cmpi ne, %s, %c0 : i32
      %val = llvm.load %vp : !llvm.ptr -> i64
      scf.if %done {
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      } else {
        %cur = llvm.call @sched_current() : () -> !llvm.ptr
        %w = layout.addr %cur, @task::@waiter : !llvm.ptr
        func.call @enqueue(%o, %w, %cur) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        layout.store %c2, %cur, @task::@state : i64, !llvm.ptr
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        llvm.call @sched_block_current() : () -> ()
      }
      %again = arith.xori %done, %true : i1
      scf.condition(%again) %val : i64
    } do {
    ^bb0(%u: i64):
      scf.yield
    }
    native.irq_restore %fl
    return %v : i64
  }

  // Signals the object with `value` and wakes every waiter.
  func.func @wait_wake(%o: !llvm.ptr, %value: i64) {
    %c1 = arith.constant 1 : i32
    %c1w = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %o, @wait::@lock : !llvm.ptr
    %sp = layout.addr %o, @wait::@signalled : !llvm.ptr
    %vp = layout.addr %o, @wait::@value : !llvm.ptr
    %wl = layout.addr %o, @wait::@waiters : !llvm.ptr
    %list = llvm.alloca %c1w x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.call @il_init(%list) : (!llvm.ptr) -> ()
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    llvm.store %value, %vp : i64, !llvm.ptr
    llvm.store %c1, %sp atomic release {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.call @il_splice_back(%list, %wl) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %noff = layout.offset @waiter::@node
    %c0w = arith.constant 0 : i64
    %nneg = arith.subi %c0w, %noff : i64
    scf.while : () -> () {
      %n = llvm.call @il_pop(%list) : (!llvm.ptr) -> !llvm.ptr
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.if %more {
        %w = llvm.getelementptr %n[%nneg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %who = layout.load %w, @waiter::@who : !llvm.ptr -> !llvm.ptr
        %wi = llvm.ptrtoint %who : !llvm.ptr to i64
        %tag = arith.andi %wi, %c1w : i64
        %isframe = arith.cmpi ne, %tag, %c0w : i64
        scf.if %isframe {
          %fi = arith.subi %wi, %c1w : i64
          %f = llvm.inttoptr %fi : i64 to !llvm.ptr
          llvm.call @work_frame_ready(%f) : (!llvm.ptr) -> ()
        } else {
          llvm.call @sched_wake(%who) : (!llvm.ptr) -> ()
        }
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    native.irq_restore %fl
    return
  }

  // Registers continuation `frame` as a waiter unless the object is already
  // signalled (then returns true and the frame does not suspend).
  func.func @wait_register(%o: !llvm.ptr, %frame: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i32
    %c0w = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lk = layout.addr %o, @wait::@lock : !llvm.ptr
    %sp = layout.addr %o, @wait::@signalled : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %s = llvm.load %sp : !llvm.ptr -> i32
    %done = arith.cmpi ne, %s, %c0 : i32
    scf.if %done {
    } else {
      %hsz = layout.size @frame_hdr
      %nh = arith.subi %c0w, %hsz : i64
      %h = llvm.getelementptr %frame[%nh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = layout.addr %h, @frame_hdr::@waiter : !llvm.ptr
      %fi = llvm.ptrtoint %frame : !llvm.ptr to i64
      %tagged = arith.ori %fi, %c1 : i64
      %e = llvm.inttoptr %tagged : i64 to !llvm.ptr
      func.call @enqueue(%o, %w, %e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %done : i1
  }

  // Value of a signalled object (the caller observed the signal through
  // the object lock or its executor's queue lock).
  func.func @wait_value(%o: !llvm.ptr) -> i64 {
    %vp = layout.addr %o, @wait::@value : !llvm.ptr
    %v = llvm.load %vp : !llvm.ptr -> i64
    return %v : i64
  }

  // Deadline timer callback (interrupt context): wake, then release the
  // record to wait_deadline_disarm.
  func.func private @deadline_fire(%rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %o = layout.load %rec, @wait_deadline::@obj : !llvm.ptr -> !llvm.ptr
    func.call @wait_wake(%o, %c0) : (!llvm.ptr, i64) -> ()
    layout.store %c1, %rec, @wait_deadline::@fired atomic release : i64, !llvm.ptr
    return
  }

  func.func @wait_deadline_arm(%rec: !llvm.ptr, %o: !llvm.ptr, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %late = arith.cmpi sge, %now, %deadline : i64
    %r = scf.if %late -> (i64) {
      scf.yield %c1 : i64
    } else {
      layout.store %o, %rec, @wait_deadline::@obj : !llvm.ptr, !llvm.ptr
      layout.store %c0, %rec, @wait_deadline::@fired : i64, !llvm.ptr
      %t = layout.addr %rec, @wait_deadline::@timer : !llvm.ptr
      %fn = work.fn_addr @deadline_fire
      llvm.call @timer_init(%t, %fn, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %added = llvm.call @timer_add(%t, %deadline) : (!llvm.ptr, i64) -> i1
      %st = arith.select %added, %c0, %c2 : i64
      scf.yield %st : i64
    }
    return %r : i64
  }

  func.func @wait_deadline_disarm(%rec: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %t = layout.addr %rec, @wait_deadline::@timer : !llvm.ptr
    %removed = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    %fired = arith.xori %removed, %true : i1
    // Taken off the heap by its expiry: the callback may still be on its
    // way to the done mark (it touches the record until then).
    scf.if %fired {
      %fp = layout.addr %rec, @wait_deadline::@fired : !llvm.ptr
      scf.while : () -> () {
        %d = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %pending = arith.cmpi eq, %d, %c0 : i64
        scf.condition(%pending)
      } do {
        native.pause
        scf.yield
      }
    }
    return %fired : i1
  }
}
