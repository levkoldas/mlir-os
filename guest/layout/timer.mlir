// Exact timers (guest/sched/timer.mlir): per-CPU binary min-heaps.
module {
  layout.struct @timer expect_size 48 {
    layout.field @deadline : i64        // monotonic ns; the heap key
    layout.field @fn : !llvm.ptr
    layout.field @arg : !llvm.ptr
    layout.field @slot : i64            // heap index; -1 idle, -2 - cpu
                                        // running (sched/timerfire.mlir)
    layout.field @cpu : i64
    layout.field @pad : i64
  }
  // Heap entry: the key next to its timer.
  layout.struct @timer_ent expect_size 16 {
    layout.field @deadline : i64
    layout.field @timer : !llvm.ptr
  }
  layout.const @TIMER_HEAP_MIN = 64     // entries in a CPU's first array
  layout.const @TIMER_KICK_VECTOR = 242 // 0xF2: re-arm after a remote insert
  // Per-CPU heap header, one cache line.
  layout.struct @timer_heap expect_size 64 {
    layout.field @lock : i64
    layout.field @count : i64
    layout.field @cap : i64             // entries the array holds
    layout.field @slots : !llvm.ptr     // @timer_ent array
    layout.field @armed : i64           // programmed deadline; INT64_MAX
                                        // none, -1 while being computed
    layout.field @kick : i64            // 1 while a timer-kick IPI is sent
    layout.field @pad : i64 count 2
  }
}
