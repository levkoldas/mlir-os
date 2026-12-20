// Records of the virtio transport tests (test/io/virtio_test.mlir).
module {
  // Context of vt_nested_cb (test_virtio_reset_nested).
  layout.struct @vt_nested expect_size 40 {
    layout.field @q : !llvm.ptr         // the rng queue
    layout.field @calls : i64           // completions delivered
    layout.field @token : i64           // last token
    layout.field @len : i64             // last length
    layout.field @nested : i64          // nested vq_call's result, 1 until it ran
  }
}
