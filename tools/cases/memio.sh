# virtio-mem: 256 MiB region in 2 MiB blocks (128, so test_vmem_range's
# range bench and range check reach ranges of 64 and more blocks), 8 MiB
# requested.  The backing file is sparse: only plugged blocks the guest
# touches take host memory.
# tools/vmem_ctl.py changes the requested size over QMP when the guest asks
# ("vmem: test requested N"): test_vmem_range raises it to the whole
# region for the range bench and the range check, grows to 16 MiB and
# shrinks to 4 MiB through vmem_resize, then restores 8 MiB.
# test_vmem_readd: seven unbind / bind cycles, other regions taking every
# hot-add slot while the device is unbound.  test_vmem_fence: the device
# closed under its driver (pciehp's path) with a block plugged; movable
# data moves out, a pinned page keeps its block reserved until freed.
# test_vmem_rebind: the remove hook refuses with a block plugged, then
# unbinds; the device binds again.
requires_tests=(test_vmem_range test_vmem_plug_unplug test_vmem_hotplug_migrate test_vmem_rebind test_vmem_readd test_vmem_fence)
case_env() { printf '%s\n' MEM=1G,maxmem=4G; }
qemu_args() {
  truncate -s 256M "$W/memio.img"
  printf '%s\n' -object "memory-backend-file,id=vmem0,mem-path=$W/memio.img,size=256M,share=on" \
    -device virtio-mem-pci,id=vmem0dev,memdev=vmem0,memaddr=0x100000000,block-size=2M,requested-size=8M \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() { python3 tools/vmem_ctl.py "$W/qmp.sock" "$LOG"; }
