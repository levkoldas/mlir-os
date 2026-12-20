// Wait object (guest/sched/wait.mlir): one-shot completion with a value.
module {
  layout.struct @wait expect_size 32 {
    layout.field @lock : i32
    layout.field @signalled : i32
    layout.field @value : i64
    layout.field @waiters : @ilist_node // @waiter records, FIFO
  }
  // A blocked task's or suspended continuation frame's entry on a waiter
  // list (@task::@waiter, @frame_hdr::@waiter).
  layout.struct @waiter expect_size 24 {
    layout.field @node : @ilist_node
    layout.field @who : !llvm.ptr       // task, or frame with bit 0 set
  }
  // Deadline of a work.await (sched/wait.mlir wait_deadline_*): an exact
  // timer that wakes `obj` at the deadline, in the waiter's frame.
  layout.struct @wait_deadline expect_size 64 {
    layout.field @timer : @timer
    layout.field @obj : !llvm.ptr
    layout.field @fired : i64           // 1 once the callback is done
  }
}
