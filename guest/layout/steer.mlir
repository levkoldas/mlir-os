// Receive steering records (guest/net/steer.mlir, spec §10.2, §26.5,
// §39.9): the flow-group table with its load accounting, and the receive
// tasks' handoff rings.
module {
  // Flow groups: RSS indirection-table entries, or software groups.
  layout.const @STEER_ENTRIES = 128
  // Receive tasks (owners): queue pairs with RSS, CPUs with RPS.
  layout.const @STEER_TASKS = 64

  // The flow-group table and controller state (steer_ctl_*).  @drain[e]:
  // 0, or (old owner + 1) | ready << 32 while group e's packets still go
  // through its old owner.  The allocation continues (at size(@steer_ctl),
  // a multiple of 64) with the per-CPU counter block of the groups' byte
  // counts (core/pcpuctr.mlir, @STEER_ENTRIES counters).
  layout.struct @steer_ctl align 64 expect_size 9792 {
    layout.field @n : i64               // groups (power of two)
    layout.field @owners : i64
    layout.field @streak : i64          // consecutive skewed ticks
    layout.field @moves : i64
    layout.field @owner : i64 count @STEER_ENTRIES
    layout.field @drain : i64 count @STEER_ENTRIES
    layout.field @seen : i64 count @STEER_ENTRIES    // bytes at the last tick
    layout.field @load : i64 count @STEER_ENTRIES    // EWMA bytes per tick
    layout.field @moved_at : i64 count @STEER_ENTRIES
    // EWMA queue delay (ns) of task o at index 8 o: one cache line per
    // task, each written per packet by its own task only.
    layout.field @qdelay : i64 count 512
    layout.field @oload : i64 count @STEER_TASKS     // tick scratch
  }

  // One receive task: its handoff ring (MPSC of pkt pointers) and, for a
  // software-steering task, its wait object.
  layout.struct @steer_task expect_size 64 {
    layout.field @ring : !llvm.ptr
    layout.field @waitp : !llvm.ptr     // wait object woken on handoff
    layout.field @wait : i8 count 32
    layout.field @pad0 : i64 count 2
  }

  layout.struct @steer_tasks expect_size 4096 {
    layout.field @task : @steer_task count @STEER_TASKS
  }
}
