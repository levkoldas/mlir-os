// Scheduler test records (guest/test/sched/*.mlir).
module {
  // timer_test: timer plus the lateness it fired with, net of the host
  // steal after its deadline (-1 until fired; test/sched/hoststeal.mlir
  // t_late_net), and the raw lateness.
  layout.struct @tt_rec expect_size 64 {
    layout.field @timer : @timer
    layout.field @late : i64
    layout.field @raw : i64
  }
  // timer_test fire log.
  layout.struct @tt_log expect_size 24 {
    layout.field @count : i64
    layout.field @last : i64            // last deadline
    layout.field @ooo : i64             // out-of-order fires
  }
  // timer_test re-arm of a running timer: the timer and its callback's
  // record (flags written by one side, read by the other).
  layout.struct @tt_rearm expect_size 104 {
    layout.field @timer : @timer
    layout.field @started : i64         // the first callback is running
    layout.field @release : i64         // the arming task let it finish
    layout.field @timed_out : i64       // ... not within 2 s
    layout.field @inside : i64          // a callback is running
    layout.field @overlap : i64         // callbacks that overlapped one
    layout.field @fires : i64
    layout.field @cpus : i64            // mask of the CPUs that fired it
  }
  // wheel_test: wheel timer plus a per-test tag (record index, fired flag
  // or due ns) and a cancelled flag.
  layout.struct @wt_rec expect_size 64 {
    layout.field @timer : @wheel_timer
    layout.field @tag : i64
    layout.field @cancelled : i64
  }
  // deque_test owner and thief records.
  layout.struct @dq_rec expect_size 24 {
    layout.field @count : i64           // items taken or stolen
    layout.field @violations : i64      // order violations
    layout.field @aux : i64             // owner: push failures; thief: last item
  }
  // forkjoin_test quicksort task argument.
  layout.struct @qs_arg expect_size 16 {
    layout.field @base : !llvm.ptr
    layout.field @n : i64
  }
}
