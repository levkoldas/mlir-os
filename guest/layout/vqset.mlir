// Per-CPU request queue set of one virtio device (io/vqset.mlir).
module {
  layout.struct @vqset expect_size 520 {
    layout.field @n : i64                       // queues, 1 .. MAX_CPUS
    layout.field @vq : !llvm.ptr count @MAX_CPUS // request queue k (vq_create)
  }
}
