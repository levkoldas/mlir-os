# Every device behind virtio-iommu (device_list --iommu), translating its
# DMA through it.
suite=full
requires_tests=(test_viommu_dma test_viommu_requests test_dma_isolation test_dma_attach_parallel test_dma_cache_parallel test_dma_sg_batch test_dma_bounce_keep)
qemu_args() { printf '%s\n' -device virtio-iommu-pci; device_list --iommu; }
helper() { python3 tools/vserial_echo.py "$W/vserial.sock" "$W/vserial.txt"; }
check() {
  helper_wait &&
    [[ $(<"$W/vconsole.txt") == "RING0 virtio-console ok" ]] &&
    [[ $(<"$W/vserial.txt") == "ECHO RING0 HOST INPUT" ]]
}
