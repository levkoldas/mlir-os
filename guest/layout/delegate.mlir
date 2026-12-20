// Flat-combining object and request record (guest/core/delegate.mlir).
module {
  layout.struct @fc expect_size 128 {
    layout.field @lock : i64            // 0 free, else the holder task
                                        // (1 before the scheduler runs)
    layout.field @head : !llvm.ptr      // publication list, newest first
    layout.field @fn : !llvm.ptr        // fn(ctx, batch)
    layout.field @ctx : !llvm.ptr
    layout.field @passes : i64          // non-empty combining passes
    layout.field @served : i64          // operation records served
    layout.field @lqhead : !llvm.ptr    // lock requests awaiting handoff
    layout.field @lqtail : !llvm.ptr
    layout.field @mode : i64            // FC_DIRECT, FC_LOCK or FC_COMBINE
    layout.field @miss : i64            // EWMA x 256 of arrivals finding it held
    layout.field @batch : i64           // EWMA x 256 of records per pass
    layout.field @over_since : i64      // monotonic ns the queue EWMA reached
                                        // FC_OVER_QUEUE (0: calm)
    layout.field @commute : i64         // ops (bit op & 63) that commute
    layout.field @directs : i64         // requests run directly (no publication)
    layout.field @waiting : i64         // requesters waiting (lost the lock)
    layout.field @queue : i64           // EWMA x 256 of the waiting ones an
                                        // arriving or leaving waiter sees
  }
  layout.const @FC_DIRECT = 0           // run by the caller after a try-lock
  layout.const @FC_LOCK = 1             // caller spins up to FC_SPIN_NS, then runs it
  layout.const @FC_COMBINE = 2          // publish and let the holder combine
  layout.const @FC_SPIN_NS = 20000
  layout.const @FC_OVER_QUEUE = 512     // 2 requesters waiting (x 256)
  layout.const @FC_CALM_QUEUE = 128     // 1/2 requester waiting (x 256)
  layout.const @FC_CALM_MISS = 64       // 1 in 4 arrivals finding it held (x 256)
  layout.const @FC_OVER_NS = 100000000  // persistent overload: 100 ms
  layout.struct @fc_rec expect_size 112 {
    layout.field @next : !llvm.ptr      // list link; links the batch too
    layout.field @op : i64              // -1 reserved for lock requests
    layout.field @a : i64 count 3       // arguments a0..a2
    layout.field @result : i64
    layout.field @status : i64          // 0 pending, 1 done, 2 granted
    layout.field @wait : @wait
    layout.field @task : !llvm.ptr      // requester (lock requests)
    layout.field @job : !llvm.ptr       // requester's job (sched/job.mlir)
    layout.field @cost : i64            // share of the batch's work (fn may set it)
  }
}
