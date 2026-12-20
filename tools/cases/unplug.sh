# Surprise removal behind VT-d (guest/test/io/unplug_test.mlir): a
# translated virtio-blk disk (serial r0unplug) in the hot-plug slot of a
# pcie-root-port with native PCIe hot-plug (io/pciehp.mlir; ACPI bridge
# hot-plug off), next to the store disk on bus 0.  When the guest is ready
# tools/hotplug_ctl.py issues device_del over QMP; the slot's hot-plug
# interrupt reports the attention button and the kernel starts its 5 s
# abort interval, the test powers the slot off at once (`pci eject`) and
# resets the vanished device (failure, dma_detach, domain freed), the
# kernel closes it 1 s later; the helper requires DEVICE_DELETED and the
# disk gone from query-pci.
requires_tests=(test_unplug_reset_detach)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split; }
qemu_args() {
  truncate -s 64M "$W/store.img"; truncate -s 4M "$W/unplug.img"
  local vio=iommu_platform=on,disable-legacy=on
  printf '%s\n' -global ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off \
    -device intel-iommu,intremap=on -device "virtio-rng-pci,$vio"
  disk_drive "$W/store.img" d0
  disk_drive "$W/unplug.img" du
  printf '%s\n' -device "virtio-blk-pci,drive=d0,num-queues=1,$vio" \
    -device pcie-root-port,id=rp1,chassis=1,slot=1 \
    -device "virtio-blk-pci,bus=rp1,id=unplug0,drive=du,serial=r0unplug,$vio" \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() { python3 tools/hotplug_ctl.py unplug "$W/qmp.sock" "$LOG"; }
check() {
  helper_wait; cat "$HLOG"
  grep -q '^hotplug_ctl: ok$' "$HLOG" && grep -aq '^virtio: device failed 2' "$LOG"
}
