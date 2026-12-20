// virtio-iommu records (virtio/iommu.mlir), virtio 1.2 §5.13; device
// structures little-endian.  Every request starts with the head
// {type, reserved[3]} and ends in the device-writable tail
// {status, reserved[3]} (@viommu_req_tail).
module {
  // Device configuration (§5.13.4).
  layout.struct @viommu_config expect_size 40 {
    layout.field @page_size_mask : i64
    layout.field @input_start : i64
    layout.field @input_end : i64
    layout.field @domain_start : i32
    layout.field @domain_end : i32
    layout.field @probe_size : i32
    layout.field @bypass : i8
    layout.field @reserved : i8 count 3
  }

  layout.struct @viommu_req_tail expect_size 4 {
    layout.field @status : i8
    layout.field @reserved : i8 count 3
  }

  // ATTACH (type 1).
  layout.struct @viommu_attach expect_size 24 {
    layout.field @type : i8
    layout.field @head_reserved : i8 count 3
    layout.field @domain : i32
    layout.field @endpoint : i32
    layout.field @flags : i32           // ATTACH_F_BYPASS 1
    layout.field @reserved : i8 count 4
    layout.field @status : i8           // tail
    layout.field @tail_reserved : i8 count 3
  }

  // DETACH (type 2).
  layout.struct @viommu_detach expect_size 24 {
    layout.field @type : i8
    layout.field @head_reserved : i8 count 3
    layout.field @domain : i32
    layout.field @endpoint : i32
    layout.field @reserved : i8 count 8
    layout.field @status : i8
    layout.field @tail_reserved : i8 count 3
  }

  // MAP (type 3).
  layout.struct @viommu_map expect_size 40 {
    layout.field @type : i8
    layout.field @head_reserved : i8 count 3
    layout.field @domain : i32
    layout.field @virt_start : i64
    layout.field @virt_end : i64        // inclusive
    layout.field @phys_start : i64
    layout.field @flags : i32           // READ 1, WRITE 2, MMIO 4
    layout.field @status : i8
    layout.field @tail_reserved : i8 count 3
  }

  // UNMAP (type 4).
  layout.struct @viommu_unmap expect_size 32 {
    layout.field @type : i8
    layout.field @head_reserved : i8 count 3
    layout.field @domain : i32
    layout.field @virt_start : i64
    layout.field @virt_end : i64
    layout.field @reserved : i8 count 4
    layout.field @status : i8
    layout.field @tail_reserved : i8 count 3
  }

  // PROBE (type 5), device-readable part; probe_size bytes of properties
  // and the tail follow.
  layout.struct @viommu_probe expect_size 72 {
    layout.field @type : i8
    layout.field @head_reserved : i8 count 3
    layout.field @endpoint : i32
    layout.field @reserved : i8 count 64
  }

  // Probe property head; `length` value bytes follow.
  layout.struct @viommu_prop_head expect_size 4 {
    layout.field @type : i16            // NONE 0, RESV_MEM 1 (low 12 bits)
    layout.field @length : i16
  }

  // PROBE_T_RESV_MEM property, head included.
  layout.struct @viommu_probe_resv_mem expect_size 24 {
    layout.field @type : i16
    layout.field @length : i16
    layout.field @subtype : i8
    layout.field @reserved : i8 count 3
    layout.field @start : i64
    layout.field @end : i64             // inclusive
  }

  // Fault report on the event queue (§5.13.6.9).
  layout.struct @viommu_fault expect_size 24 {
    layout.field @reason : i8
    layout.field @reserved : i8 count 3
    layout.field @flags : i32
    layout.field @endpoint : i32
    layout.field @reserved2 : i8 count 4
    layout.field @address : i64
  }

  // viommu_probe_ep output element.
  layout.struct @viommu_resv expect_size 24 {
    layout.field @subtype : i64
    layout.field @start : i64
    layout.field @end : i64
  }

  // viommu_input_range output.
  layout.struct @viommu_range expect_size 16 {
    layout.field @first : i64
    layout.field @last : i64
  }

  // viommu_last_fault: the latest fault report.
  layout.struct @viommu_fault_rec expect_size 32 {
    layout.field @reason : i64
    layout.field @flags : i64
    layout.field @endpoint : i64
    layout.field @address : i64
  }

  // One range of a viommu_map_batch.
  layout.struct @viommu_run expect_size 24 {
    layout.field @iova : i64
    layout.field @pa : i64
    layout.field @len : i64
  }
  // A batch of requests in flight (virtio/iommu.mlir): its waiter and the
  // requests not yet completed (+1 while posting).
  layout.struct @viommu_batch expect_size 104 {
    layout.field @waiter : @vq_waiter
    layout.field @pending : i64
  }
}
