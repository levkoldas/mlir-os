# Native PCIe hot-plug of new devices (guest/test/io/hotplug_test.mlir,
# io/pciehp.mlir) behind VT-d with interrupt remapping: empty
# pcie-root-ports `rp1`, `rp3` .. `rp8` (their hot-plug interrupts are
# MSI-X) and an empty ioh3420 root port `rp2` (MSI), native hot-plug only
# (ACPI bridge hot-plug off), next to the store disk on bus 0.
# tools/hotplug_ctl.py writes the hot-plug disk's image, then device_adds
# a virtio-rng into rp2, the disk into rp1 and into rp3 .. rp8 a virtio-net
# on the user network, a virtio-serial with a virtconsole on the file
# chardev hc0, a virtio-scsi with a 1 MiB scsi-hd (target 2), a
# virtio-sound, a virtio-9p export (fsdev `hp9`, the directory hp9share
# holding hot.txt) and a virtio-rtc, removes all eight with device_del and
# adds them again (DEVICE_DELETED and query-pci checked, the guest's write
# found in the image and both bindings' console lines in the file).  The
# machine boots without a NIC: the IP stack attaches the hot-added
# virtio-net (net/stack.mlir), so DHCP binds a lease, the gateway answers
# ICMP echo and the helper's UDP echo service (port "echo", reached as the
# gateway) echoes the guest's datagrams; the removal drops the lease and
# the address and what IPv6 learned on the link while static IPv6
# configuration stays, the re-add binds a new lease, gets a link-local
# address again, re-reports the joined multicast groups and both work
# again (the helper requires echoes from both bindings, the log two
# attaches, one detach and two bound leases).  The guest log must show
# the slots' interrupts (MSI-X and MSI), the events the interrupt handler
# latched (Attention Button Pressed | Presence Detect Changed for an
# insertion, the button alone for the removal),
# sixteen slot enables, the button's abort interval, the removals and every
# driver releasing its device (device_remove).  QEMU 11.1 aborts (free():
# invalid pointer) when a hot-plugged virtio-nsm-pci leaves its slot, so
# the NSM driver's removal is tested on its boot-attached device
# (test_reprobe_nsm, case devices).
requires_tests=(test_pciehp_hot_add)
ports=(udp:echo)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split; }
qemu_args() {
  truncate -s 64M "$W/store.img"
  mkdir -p "$W/hp9share"
  python3 -c 'import sys; open(sys.argv[1], "wb").write(bytes((11 * i + 5) & 255 for i in range(4096)))' \
    "$W/hp9share/hot.txt"
  rm -f "$W/hotscsi.img" "$W/hotcon.txt"
  truncate -s 1M "$W/hotscsi.img"
  local vio=iommu_platform=on,disable-legacy=on
  printf '%s\n' -global ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off \
    -device intel-iommu,intremap=on
  disk_drive "$W/store.img" d0
  disk_blockdev "$W/hot.img" hotfile
  disk_blockdev "$W/hotscsi.img" hsfile
  printf '%s\n' -device "virtio-blk-pci,drive=d0,num-queues=1,$vio" \
    -device pcie-root-port,id=rp1,chassis=1,slot=1 \
    -device ioh3420,id=rp2,chassis=2,slot=2 \
    -device pcie-root-port,id=rp3,chassis=3,slot=3 \
    -device pcie-root-port,id=rp4,chassis=4,slot=4 \
    -device pcie-root-port,id=rp5,chassis=5,slot=5 \
    -device pcie-root-port,id=rp6,chassis=6,slot=6 \
    -device pcie-root-port,id=rp7,chassis=7,slot=7 \
    -device pcie-root-port,id=rp8,chassis=8,slot=8 \
    -fsdev "local,id=hp9,path=$W/hp9share,security_model=none" \
    -blockdev driver=raw,file=hotfile,node-name=hotdisk \
    -blockdev driver=raw,file=hsfile,node-name=hotsd \
    -netdev user,id=hn0 \
    -chardev "file,id=hc0,path=$W/hotcon.txt" \
    -audiodev none,id=ha0 \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() {
  python3 tools/hotplug_ctl.py hotplug "$W/qmp.sock" "$LOG" "$W/hot.img" "$W/hotcon.txt" "${PORT[echo]}"
}
check() {
  helper_wait; cat "$HLOG"
  grep -q '^hotplug_ctl: ok$' "$HLOG" || return 1
  local p='^pciehp [0-9a-f]{2}:[0-9a-f]{2}\.[0-7]: ' l n
  for l in 'interrupt vector [0-9]+ MSI-X, slot off' 'interrupt vector [0-9]+ MSI, slot off' \
    'events 0x0009' 'events 0x0001' 'attention button: slot off in 5 s' \
    'function [0-9a-f:.]+ added' 'function [0-9a-f:.]+ removed' 'slot off'; do
    grep -aqE "$p$l\$" "$LOG" || { echo "missing log line: $l"; return 1; }
  done
  n=$(grep -acE "${p}slot on, functions 1\$" "$LOG")
  (( n == 16 )) || { echo "slot enables: $n, want 16"; return 1; }
  n=$(grep -acE "${p}function [0-9a-f:.]+ removed\$" "$LOG")
  (( n == 8 )) || { echo "removals: $n, want 8"; return 1; }
  for l in 'rng: virtio-rng removed' 'net: removed' 'virtio-console: removed' \
    'scsi: virtio-scsi removed' 'snd: removed' 'p9: removed' 'virtio-rtc: removed'; do
    grep -aqx "$l" "$LOG" || { echo "not released: $l"; return 1; }
  done
  n=$(grep -acx 'net: interface up' "$LOG")
  (( n == 2 )) || { echo "stack attaches: $n, want 2"; return 1; }
  n=$(grep -acx 'net: interface down' "$LOG")
  (( n == 1 )) || { echo "stack detaches: $n, want 1"; return 1; }
  n=$(grep -acE '^dhcp: bound [0-9.]+$' "$LOG")
  (( n == 2 )) || { echo "DHCP leases bound: $n, want 2"; return 1; }
}
