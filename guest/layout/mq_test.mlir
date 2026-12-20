// Records of the per-CPU queue test harness (test/virtio/mq.mlir).
module {
  // One t_mq_run: the work, and what its tasks report.
  layout.struct @mq_run expect_size 32 {
    layout.field @fn : !llvm.ptr        // fn(arg, k) -> failures
    layout.field @arg : !llvm.ptr
    layout.field @mask : i64            // bit min(cpu, 63) per CPU that ran a task
    layout.field @failures : i64
  }

  // One task's argument.
  layout.struct @mq_task expect_size 16 {
    layout.field @run : !llvm.ptr       // @mq_run
    layout.field @k : i64               // task index
  }
}
