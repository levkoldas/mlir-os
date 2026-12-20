// Ring queues (guest/core/queue.mlir).  Producer- and consumer-side words
// sit on separate cache lines.
module {
  // Single-producer single-consumer ring of fixed-size elements.
  layout.struct @spsc align 64 expect_size 192 {
    layout.field @head : i64            // next push index (producer)
    layout.field @tail_cache : i64      // producer's copy of tail
    layout.field @pad0 : i64 count 6
    layout.field @tail : i64            // next pop index (consumer)
    layout.field @head_cache : i64      // consumer's copy of head
    layout.field @pad1 : i64 count 6
    layout.field @mask : i64            // capacity - 1 (power of two)
    layout.field @esize : i64
    layout.field @buf : !llvm.ptr
    layout.field @pad2 : i64 count 5
  }
  // Bounded multi-producer single-consumer ring (Vyukov).
  layout.struct @mpsc align 64 expect_size 192 {
    layout.field @enq : i64             // next ticket to claim (producers)
    layout.field @pad0 : i64 count 7
    layout.field @deq : i64             // next ticket to take (consumer)
    layout.field @pad1 : i64 count 7
    layout.field @mask : i64            // capacity - 1 (power of two)
    layout.field @esize : i64
    layout.field @stride : i64          // slot header + element, 8-aligned
    layout.field @slots : !llvm.ptr
    layout.field @pad2 : i64 count 4
  }
  // Slot header; the element follows.
  layout.struct @mpsc_slot expect_size 8 {
    layout.field @seq : i64             // ticket the slot is ready for
  }
}
