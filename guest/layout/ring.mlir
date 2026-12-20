// Bounded ring of fixed-size records (lib/container/ring.mlir).
module {
  layout.struct @ring expect_size 64 {
    layout.field @lock : i32            // spin_lock_irqsave
    layout.field @pad0 : i32
    layout.field @slots : !llvm.ptr     // cap * slot_size bytes, caller-owned
    layout.field @slot_size : i64
    layout.field @mask : i64            // cap - 1, cap a power of two
    layout.field @head : i64            // records pushed (free-running)
    layout.field @tail : i64            // records popped
    layout.field @dropped : i64         // records refused (ring full)
    layout.field @pad1 : i64
  }
}
