# The store case plus a 2 MiB virtio-pmem device (the size test_pmem_region
# expects) whose second MiB holds the store metadata.
requires_tests=(test_store_pmem test_pmem_region test_store_pmem_fence)
# Every test runs here too, the store benches among them: the store
# case's limit (its whole boot took 575 s at host load about 100).
timeout=900
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split MEM=1G,maxmem=4G; }
qemu_args() {
  rm -f "$W/r0store.img"; truncate -s 64M "$W/r0store.img"
  truncate -s 2M "$W/store-pmem.img"
  printf '%s\n' -device virtio-rng-pci
  store_disk 4
  disk_drive "$W/r0store.img" d1
  printf '%s\n' -device "virtio-blk-pci,drive=d1,serial=r0store,num-queues=4" \
    -object "memory-backend-file,id=pmem0,share=on,mem-path=$W/store-pmem.img,size=2M" \
    -device virtio-pmem-pci,memdev=pmem0,memaddr=4294967296
}
