// Coarse timers (guest/sched/wheel.mlir): hierarchical timing wheel.
module {
  layout.const @WHEEL_LEVELS = 4
  layout.const @WHEEL_SLOTS = 64
  layout.const @WHEEL_BUDGET = 64       // callbacks per wheel_advance call
  layout.const @WHEEL_CONT_NS = 50000   // gap before the next batch
  // Caller-owned timer node.
  layout.struct @wheel_timer expect_size 48 {
    layout.field @node : @ilist_node    // slot or ready list
    layout.field @expiry : i64          // tick
    layout.field @fn : !llvm.ptr
    layout.field @arg : !llvm.ptr
    layout.field @owner : i64           // -1 idle, cpu pending, -2-cpu firing
  }
  // Wheel per CPU.
  layout.struct @wheel align 64 expect_size 4224 {
    layout.field @lock : !llvm.ptr      // MCS tail (core/sync.mlir)
    layout.field @tick : i64            // current tick
    // Per level: bit i set when slot i may hold timers (set on filing,
    // cleared when the slot drains; a cancel leaves it for next_tick to
    // clear).
    layout.field @occupied : i64 count 4
    layout.field @slots : @ilist_node count 256   // [level][64] list heads
    layout.field @ready : @ilist_node   // expired, not yet called
    layout.field @pending : i64         // timers filed or ready
  }
}
