// Virtio PCI device object (io/virtio.mlir), one per bound function.
module {
  layout.const @VDEV_RUNNING = 0
  layout.const @VDEV_RESETTING = 1
  layout.const @VDEV_FAILED = 2
  layout.const @VDEV_QRESET = 3         // one queue being reset (vq_reset)

  layout.struct @vdev expect_size 168 {
    layout.field @state : i64           // RUNNING / RESETTING / FAILED / QRESET
    layout.field @pci : !llvm.ptr       // PCI record (io/pci.mlir)
    layout.field @common : !llvm.ptr    // common configuration (MMIO)
    layout.field @notify : i64          // notify base address
    layout.field @notify_mult : i64     // notify_off_multiplier
    layout.field @isr : i64             // ISR status address
    layout.field @device_cfg : !llvm.ptr  // device configuration (MMIO)
    layout.field @features : i64        // negotiated feature bits
    layout.field @type : i64            // virtio device id
    layout.field @nq : i64              // queue count
    layout.field @queues : !llvm.ptr    // vq[nq], null until vq_create
    layout.field @msix : i64            // MSI-X table size (at least 1)
    layout.field @driver_ok : i64       // DRIVER_OK set
    layout.field @resets : i64          // resets started
    layout.field @reset_wait : i64 count 4  // wait object (sched/wait.mlir)
    layout.field @vecs : !llvm.ptr      // @vq_vec[msix], one per MSI-X entry
    layout.field @cfg_cb : !llvm.ptr    // configuration-change callback, null none
    layout.field @cfg_ctx : !llvm.ptr
  }

  // Common configuration structure (virtio 1.2 §4.1.4.3), MMIO.  64-bit
  // registers are accessed as two 32-bit halves, low first.
  layout.struct @virtio_common_cfg expect_size 64 {
    layout.field @device_feature_select : i32
    layout.field @device_feature : i32
    layout.field @driver_feature_select : i32
    layout.field @driver_feature : i32
    layout.field @config_msix_vector : i16
    layout.field @num_queues : i16
    layout.field @device_status : i8
    layout.field @config_generation : i8
    layout.field @queue_select : i16
    layout.field @queue_size : i16
    layout.field @queue_msix_vector : i16
    layout.field @queue_enable : i16
    layout.field @queue_notify_off : i16
    layout.field @queue_desc : i64
    layout.field @queue_driver : i64
    layout.field @queue_device : i64
    layout.field @queue_notify_data : i16
    layout.field @queue_reset : i16
  }
}
