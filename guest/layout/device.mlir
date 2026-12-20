// Device binding (io/device.mlir).
module {
  // Virtio device types with a probe/remove mutex (ids 0..63; the highest
  // driven id is 45, SPI).
  layout.const @DRV_TYPES = 64
  // One probe lane of device_init, run as one task; lanes run in
  // parallel.  A single-instance type has one lane probing all its
  // functions in PCI order (fn -1); a multi-instance type (virtio-blk,
  // virtio-input) one lane per function (fn = its PCI index).
  layout.struct @probe_lane align 64 expect_size 64 {
    layout.field @type : i64            // virtio device id of the lane
    layout.field @iommu : i64           // 1: the IOMMU phase (type 23), 0: the rest
    layout.field @bound : i64           // functions the lane bound (out)
    layout.field @fn : i64              // PCI index of its one function, -1: all
    layout.field @pad : i64 count 4
  }
  // Publication turn of one boot function of a multi-instance type
  // (device_turn): done is signalled once its probe returned and every
  // earlier function of its type (prev, in PCI order) is done.
  layout.struct @probe_turn align 64 expect_size 64 {
    layout.field @pci : !llvm.ptr
    layout.field @prev : !llvm.ptr      // previous function's turn, null: first
    layout.field @done : @wait
    layout.field @pad : i64 count 2
  }
}
