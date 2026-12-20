# Removal of the virtio-iommu: a virtio-iommu translating a single
# virtio-rng.  guest/test/io/fence_test.mlir test_viommu_fence: closed
# under its driver (pciehp's path) with the rng attached, the IOMMU is
# removed and the rng failed; both bind again and the rng gives entropy.
# guest/test/io/rebind_test.mlir test_viommu_rebind: the IOMMU's remove
# hook refuses while the rng's endpoint is attached; once the rng is
# unbound it unbinds, binds again, and the rng binds behind it and gives
# entropy.
requires_tests=(test_viommu_fence test_viommu_rebind)
qemu_args() {
  printf '%s\n' -device virtio-iommu-pci -device virtio-rng-pci,iommu_platform=on,disable-legacy=on
}
check() {
  grep -aqx 'viommu: removed' "$LOG" && grep -aqx 'rng: virtio-rng removed' "$LOG" &&
    grep -aqx 'viommu: device gone with endpoints attached, failing them' "$LOG"
}
