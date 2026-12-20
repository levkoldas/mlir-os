// virtio-pmem device configuration space (virtio/pmem.mlir).
module {
  layout.struct @pmem_cfg expect_size 16 {
    layout.field @start : i64           // region guest-physical start
    layout.field @size : i64            // region length in bytes
  }
  // pmem_writeback (virtio/pmem.mlir): ranges from PMEM_PERSIST_PAR_MIN
  // bytes are written back by a work.parallel_for over PMEM_STRIPE stripes
  // (CLWB of each line, SFENCE per stripe) when the caller may block and
  // another CPU is free; smaller ones by one CLWB loop.  Measured cutoff:
  // see the pmem module header.
  layout.const @PMEM_PERSIST_PAR_MIN = 1048576
  layout.const @PMEM_STRIPE = 65536
}
