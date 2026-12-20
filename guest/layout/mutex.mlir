// Scheduler-aware mutex (guest/sync/mutex.mlir) and urgency donation
// (guest/sched/urgency.mlir).
module {
  layout.const @MUTEX_SPIN_NS = 20000   // optimistic spin bound
  layout.const @BOOST_BUDGET_NS = 10000000  // CPU time one loan lasts
  layout.const @URGENCY_DEADLINE = 4096 // urgency a deadline task lends
  layout.const @DONATE_DEPTH = 8        // dependency steps one loan follows
  layout.struct @mutex expect_size 56 {
    layout.field @lock : i64            // spinlock: waiters, urgency, held
    layout.field @owner : !llvm.ptr     // owner task | WAITERS 1 | HANDOFF 2 | WOKEN 4
    layout.field @waiters : @ilist_node // @waiter records, FIFO
    layout.field @urgency : i64         // most urgent waiter's urgency
    layout.field @held : @ilist_node    // on the owner's @task::@held
  }
}
