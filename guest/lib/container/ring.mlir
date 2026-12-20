// Bounded FIFO ring of fixed-size records, safe against producers in
// interrupt context: every operation runs under the ring's lock taken with
// spin_lock_irqsave (interrupts off on this CPU, so an interrupt handler
// on the same CPU cannot spin on a lock its own CPU holds).  Free-running
// head/tail counters over a power-of-two slot array (index = counter &
// (cap - 1)); full when head - tail = cap (the classic circular buffer,
// Knuth TAOCP vol. 1 §2.2.2).  A push into a full ring is refused and
// counted, so the order of what was accepted is kept (typed characters,
// io/input.mlir).
//
// The caller owns the @ring header (guest/layout/ring.mlir) and the slot
// storage (cap * slot_size bytes) and calls ring_init once before any
// other operation.
//
//   ring_init(r, slots, slot_size, cap)   cap a power of two
//   ring_push(r, src) -> i1     copies slot_size bytes in; false when the
//                               ring was full (the record is dropped)
//   ring_pop(r, dst) -> i1      copies the oldest record out; false empty
//   ring_dropped(r) -> i64      records refused
//
// Complexity: O(slot_size) push and pop, O(1) otherwise; no allocation.
module {
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)

  func.func @ring_init(%r: !llvm.ptr, %slots: !llvm.ptr, %size: i64, %cap: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i32
    %mask = arith.subi %cap, %c1 : i64
    layout.store %z, %r, @ring::@lock : i32, !llvm.ptr
    layout.store %slots, %r, @ring::@slots : !llvm.ptr, !llvm.ptr
    layout.store %size, %r, @ring::@slot_size : i64, !llvm.ptr
    layout.store %mask, %r, @ring::@mask : i64, !llvm.ptr
    layout.store %c0, %r, @ring::@head : i64, !llvm.ptr
    layout.store %c0, %r, @ring::@tail : i64, !llvm.ptr
    layout.store %c0, %r, @ring::@dropped : i64, !llvm.ptr
    return
  }

  // Slot of counter value n.
  func.func private @slot(%r: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %mask = layout.load %r, @ring::@mask : !llvm.ptr -> i64
    %size = layout.load %r, @ring::@slot_size : !llvm.ptr -> i64
    %slots = layout.load %r, @ring::@slots : !llvm.ptr -> !llvm.ptr
    %i = arith.andi %n, %mask : i64
    %o = arith.muli %i, %size : i64
    %p = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @ring_push(%r: !llvm.ptr, %src: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %fl = func.call @spin_lock_irqsave(%r) : (!llvm.ptr) -> i64
    %h = layout.load %r, @ring::@head : !llvm.ptr -> i64
    %t = layout.load %r, @ring::@tail : !llvm.ptr -> i64
    %mask = layout.load %r, @ring::@mask : !llvm.ptr -> i64
    %used = arith.subi %h, %t : i64
    %full = arith.cmpi ugt, %used, %mask : i64
    scf.if %full {
      %d = layout.load %r, @ring::@dropped : !llvm.ptr -> i64
      %d1 = arith.addi %d, %c1 : i64
      layout.store %d1, %r, @ring::@dropped atomic monotonic : i64, !llvm.ptr
    } else {
      %p = func.call @slot(%r, %h) : (!llvm.ptr, i64) -> !llvm.ptr
      %size = layout.load %r, @ring::@slot_size : !llvm.ptr -> i64
      "llvm.intr.memcpy"(%p, %src, %size) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %h1 = arith.addi %h, %c1 : i64
      layout.store %h1, %r, @ring::@head : i64, !llvm.ptr
    }
    func.call @spin_unlock_irqrestore(%r, %fl) : (!llvm.ptr, i64) -> ()
    %stored = arith.xori %full, %true : i1
    return %stored : i1
  }

  func.func @ring_pop(%r: !llvm.ptr, %dst: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %fl = func.call @spin_lock_irqsave(%r) : (!llvm.ptr) -> i64
    %h = layout.load %r, @ring::@head : !llvm.ptr -> i64
    %t = layout.load %r, @ring::@tail : !llvm.ptr -> i64
    %some = arith.cmpi ne, %h, %t : i64
    scf.if %some {
      %p = func.call @slot(%r, %t) : (!llvm.ptr, i64) -> !llvm.ptr
      %size = layout.load %r, @ring::@slot_size : !llvm.ptr -> i64
      "llvm.intr.memcpy"(%dst, %p, %size) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %t1 = arith.addi %t, %c1 : i64
      layout.store %t1, %r, @ring::@tail : i64, !llvm.ptr
    }
    func.call @spin_unlock_irqrestore(%r, %fl) : (!llvm.ptr, i64) -> ()
    return %some : i1
  }

  func.func @ring_dropped(%r: !llvm.ptr) -> i64 {
    %d = layout.load %r, @ring::@dropped atomic monotonic : !llvm.ptr -> i64
    return %d : i64
  }
}
