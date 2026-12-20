// Running-callback protocol shared by the exact timers (sched/timer.mlir)
// and the timing wheel (sched/wheel.mlir).  Each timer has one i64 state
// word: >= 0 while pending (its heap slot or owning CPU), -1 idle, and
// -2 - cpu while its callback runs on `cpu`.  The expiry path moves a
// timer from pending to running under its owner's lock (timer_fire_begin),
// calls the callback unlocked, then makes it idle unless the callback
// re-armed it (timer_fire_end, one CAS).  A cancel that found the timer
// not pending waits for a callback running on another CPU
// (timer_fire_wait), so the caller may free the timer and its argument;
// on the callback's own CPU the wait returns at once (the caller is the
// callback, or the code it interrupted, which must not spin on it).
// Every operation is O(1) except the wait, bounded by the callback.
//
//   timer_fire_begin(state, cpu)   pending -> running on cpu (owner lock)
//   timer_fire_end(state, cpu)     running on cpu -> idle, unless re-armed
//   timer_fire_wait(state)         spin while running on another CPU
module {
  llvm.func @cpu_id() -> i64

  func.func @timer_fire_begin(%state: !llvm.ptr, %cpu: i64) {
    %m2 = arith.constant -2 : i64
    %run = arith.subi %m2, %cpu : i64
    llvm.store %run, %state atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @timer_fire_end(%state: !llvm.ptr, %cpu: i64) {
    %m2 = arith.constant -2 : i64
    %idle = arith.constant -1 : i64
    %run = arith.subi %m2, %cpu : i64
    %x = llvm.cmpxchg %state, %run, %idle acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @timer_fire_wait(%state: !llvm.ptr) {
    %m2 = arith.constant -2 : i64
    %me = llvm.call @cpu_id() : () -> i64
    %mine = arith.subi %m2, %me : i64
    scf.while : () -> () {
      %v = llvm.load %state atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %running = arith.cmpi sle, %v, %m2 : i64
      %remote = arith.cmpi ne, %v, %mine : i64
      %wait = arith.andi %running, %remote : i1
      scf.condition(%wait)
    } do {
      native.pause
      scf.yield
    }
    return
  }
}
