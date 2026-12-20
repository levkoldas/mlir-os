// Spinlocks and the per-CPU preempt count (spec 6.2, 39.8).
//
// spin_lock(l) / spin_unlock(l): a test-and-test-and-set lock in one
// 4-byte word, 0 free and 1 held (Rudolph & Segall, ISCA 1984; Anderson,
// IEEE TPDS 1990).  Acquire swaps 1 in (xchg, acquire); a loser spins on
// relaxed loads with PAUSE until the word reads 0, then swaps again, so
// waiters spin in their own cache and the line moves only on a release.
// Release is a release store of 0.  Unfair: the releasing CPU, its line
// still local, may win again; FIFO locks are the ticket and MCS locks.
// spin_trylock(l) makes one attempt (true: held).  spin_lock_irqsave(l)
// disables interrupts first and returns the flags; spin_unlock_irqrestore
// releases the word, restores the flags, then enables preemption (a
// reschedule due meanwhile runs with interrupts as the caller had them,
// as Linux's spin_unlock_irqrestore orders it).
//
// ticket_lock(l) / ticket_unlock(l): Mellor-Crummey & Scott's ticket lock
// (ACM TOCS 1991) in one 8-byte word, the low 32 bits the ticket now
// served (head), the high 32 bits the next ticket to hand out (tail);
// zero is free.  Acquire takes a ticket with one locked add of 2^32 and
// spins reading the head; release is a release store of head + 1 (only
// the holder writes the head; it reads it with a relaxed atomic load, as
// waiters update the word with 64-bit RMWs meanwhile).  Waiters are served
// in arrival order, so a CPU that releases and re-takes the lock in a loop
// cannot starve the others as it can the test-and-set lock (its line stays
// local and it wins every race): for locks contended by remote CPUs, the
// run queues.  O(1) per acquire and release, O(waiters ahead) spinning.
//
// Holding any of these locks disables preemption (preempt_disable before
// the acquire, preempt_enable after the release).  Interrupts stay as
// they are unless the irqsave form is used (locks shared with interrupt
// handlers).
//
// Preempt count (@percpu::@preempt_count): while nonzero the interrupt
// path does not switch tasks (sched_irq_exit).  Each update is one
// GS-relative add (work.percpu_add): a separate load and store could be
// split by an interrupt that, the count still being zero, preempts and
// migrates the task, which would then store the old CPU's count + 1 into
// a block it no longer runs on and continue with preemption enabled.
// preempt_enable is also a preemption point (Linux preempt_schedule): a
// reschedule requested while preemption was off (the tick found the slice
// spent, a wake-up of a more urgent task) is honoured when the count
// returns to zero, not only at the next interrupt exit, so a task looping
// preempt_disable/preempt_enable (spinlock and RCU read-side loops) stays
// preemptible.  Fast path: the decrement plus one GS-relative test of
// @percpu::@need_resched; the slow path (sched_preempt_point,
// sched/idle.mlir) re-checks the count, IF, interrupt depth and that a
// task runs.
module {
  llvm.func @sched_preempt_point()

  func.func @spin_lock(%l: !llvm.ptr) {
    %one = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    func.call @preempt_disable() : () -> ()
    scf.while : () -> () {
      %o = llvm.atomicrmw xchg %l, %one acquire {alignment = 4 : i64} : !llvm.ptr, i32
      %lost = arith.cmpi ne, %o, %zero : i32
      scf.if %lost {
        scf.while : () -> () {
          native.pause
          %v = llvm.load %l atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
          %held = arith.cmpi ne, %v, %zero : i32
          scf.condition(%held)
        } do {
          scf.yield
        }
      }
      scf.condition(%lost)
    } do {
      scf.yield
    }
    return
  }

  func.func @spin_unlock(%l: !llvm.ptr) {
    %zero = arith.constant 0 : i32
    llvm.store %zero, %l atomic release {alignment = 4 : i64} : i32, !llvm.ptr
    func.call @preempt_enable() : () -> ()
    return
  }

  // One attempt at the lock: true when it was free and is now held
  // (preemption disabled, as spin_lock); false leaves preemption as it
  // was.  Transmit queues use it so a sender that finds the queue busy
  // hands its packet to the holder (net/netdrv.mlir).
  func.func @spin_trylock(%l: !llvm.ptr) -> i1 {
    %one = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    %v = llvm.load %l atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %free = arith.cmpi eq, %v, %zero : i32
    %got = scf.if %free -> (i1) {
      func.call @preempt_disable() : () -> ()
      %o = llvm.atomicrmw xchg %l, %one acquire {alignment = 4 : i64} : !llvm.ptr, i32
      %won = arith.cmpi eq, %o, %zero : i32
      scf.if %won {
      } else {
        func.call @preempt_enable() : () -> ()
      }
      scf.yield %won : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %got : i1
  }

  func.func @spin_lock_irqsave(%l: !llvm.ptr) -> i64 {
    %fl = native.irq_save
    func.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return %fl : i64
  }

  func.func @spin_unlock_irqrestore(%l: !llvm.ptr, %fl: i64) {
    %z = arith.constant 0 : i32
    llvm.store %z, %l atomic release {alignment = 4 : i64} : i32, !llvm.ptr
    native.irq_restore %fl
    func.call @preempt_enable() : () -> ()
    return
  }

  func.func @ticket_lock(%l: !llvm.ptr) {
    %inc = arith.constant 4294967296 : i64
    %c32 = arith.constant 32 : i64
    func.call @preempt_disable() : () -> ()
    %old = llvm.atomicrmw add %l, %inc acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %t64 = arith.shrui %old, %c32 : i64
    %my = arith.trunci %t64 : i64 to i32
    %h0 = arith.trunci %old : i64 to i32
    %mine0 = arith.cmpi eq, %h0, %my : i32
    scf.if %mine0 {
    } else {
      scf.while : () -> () {
        native.pause
        %h = llvm.load %l atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i32
        %wait = arith.cmpi ne, %h, %my : i32
        scf.condition(%wait)
      } do {
        scf.yield
      }
    }
    return
  }

  func.func @ticket_unlock(%l: !llvm.ptr) {
    %c1 = arith.constant 1 : i32
    %h = llvm.load %l atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i32
    %n = arith.addi %h, %c1 : i32
    llvm.store %n, %l atomic release {alignment = 8 : i64} : i32, !llvm.ptr
    func.call @preempt_enable() : () -> ()
    return
  }

  func.func @preempt_disable() {
    %d = arith.constant 1 : i64
    work.percpu_add @percpu::@preempt_count, %d : i64
    return
  }

  func.func @preempt_enable() {
    %d = arith.constant -1 : i64
    %z = arith.constant 0 : i64
    work.percpu_add @percpu::@preempt_count, %d : i64
    %nrp = work.percpu_ref @percpu::@need_resched
    %nr = llvm.load %nrp : !llvm.ptr -> i64
    %want = arith.cmpi ne, %nr, %z : i64
    scf.if %want {
      llvm.call @sched_preempt_point() : () -> ()
    }
    return
  }
}
