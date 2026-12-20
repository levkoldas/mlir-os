# VT-d (intel-iommu with interrupt remapping) translating every device's
# DMA (device_list --iommu); MSI-X messages and the UART's I/O APIC pin go
# through remapping table entries (guest/test/io/vtd_test.mlir,
# dma_test.mlir).  Eight pci-testdev functions (no guest driver; QEMU's
# DMAR lists every function it translates) give test_dma_attach_parallel
# eight IOMMU groups of its own.
suite=full
requires_tests=(test_vtd_enabled test_vtd_domains test_dma_isolation test_blk_rw test_vtd_qi_parallel test_vtd_init_parallel test_vtd_attach_parallel test_dma_attach_parallel test_dma_cache_parallel test_dma_sg_batch test_dma_bounce_keep)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split; }
qemu_args() {
  printf '%s\n' -device intel-iommu,intremap=on; device_list --iommu
  local i; for i in {1..8}; do printf '%s\n' -device pci-testdev; done
}
helper() { python3 tools/vserial_echo.py "$W/vserial.sock" "$W/vserial.txt"; }
check() {
  helper_wait &&
    [[ $(<"$W/vconsole.txt") == "RING0 virtio-console ok" ]] &&
    [[ $(<"$W/vserial.txt") == "ECHO RING0 HOST INPUT" ]]
}
