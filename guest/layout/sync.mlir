// Lock records (guest/core/sync.mlir).
module {
  // MCS queue-lock node, one per acquirer (caller-owned, on its stack).
  layout.struct @mcs_node expect_size 16 {
    layout.field @next : !llvm.ptr
    layout.field @locked : i64          // 1 while waiting for the handoff
  }
}
