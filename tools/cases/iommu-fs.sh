# The iommu case on the scalable-mode unit with first-stage translation
# only (FSTS, no SSTS).
suite=full
requires_tests=(test_vtd_enabled test_vtd_domains test_dma_isolation test_blk_rw)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split; }
qemu_args() {
  printf '%s\n' -device intel-iommu,intremap=on,scalable-mode=on,fsts=on
  device_list --iommu
}
helper() { python3 tools/vserial_echo.py "$W/vserial.sock" "$W/vserial.txt"; }
check() {
  helper_wait &&
    [[ $(<"$W/vconsole.txt") == "RING0 virtio-console ok" ]] &&
    [[ $(<"$W/vserial.txt") == "ECHO RING0 HOST INPUT" ]]
}
