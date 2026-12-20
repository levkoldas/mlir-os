// Scalable Circular Queue of indices (guest/core/scq.mlir).  The header
// counters sit on separate cache lines; the ring of 2 << order 64-bit
// entries follows the header in the same allocation.  All-zero memory is
// an empty queue (see the entry encoding in core/scq.mlir).
module {
  layout.struct @scq align 64 expect_size 192 {
    layout.field @head : i64            // dequeue ticket counter
    layout.field @pad0 : i64 count 7
    layout.field @tail : i64            // enqueue ticket counter
    layout.field @pad1 : i64 count 7
    layout.field @threshold : i64       // SCQ threshold + 1 (0: empty)
    layout.field @pad2 : i64 count 7
  }
}
