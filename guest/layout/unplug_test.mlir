// Records of the surprise-removal test (test/io/unplug_test.mlir).
module {
  // Context of inflight_done (the request left in flight).
  layout.struct @unplug_rec expect_size 32 {
    layout.field @vdev : !llvm.ptr
    layout.field @pci : !llvm.ptr
    layout.field @seen : i64            // bit 0 device FAILED, bit 1 still translated; -1 none
    layout.field @calls : i64           // completions
  }
}
