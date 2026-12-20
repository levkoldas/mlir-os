// Device interrupt vector table entry (io/msix.mlir): one per (CPU, vector).
module {
  layout.struct @irq_slot expect_size 16 {
    layout.field @fn : i64              // handler, 0 free, 1 reserved
    layout.field @ctx : !llvm.ptr
  }
}
