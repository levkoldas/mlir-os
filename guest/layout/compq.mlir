// Completion record queue (io/compq.mlir).
module {
  // Header; @compq_rec slot[mask + 1] follows.
  layout.struct @compq expect_size 24 {
    layout.field @head : i64            // producer reservation counter (atomic)
    layout.field @tail : i64            // consumer
    layout.field @mask : i64
  }

  // Slot, and compq_pop's output record.
  layout.struct @compq_rec expect_size 24 {
    layout.field @token : i64           // release-published, 0 empty
    layout.field @len : i64
    layout.field @aux : i64
  }
}
