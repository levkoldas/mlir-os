# A 2 MiB virtio-pmem device backed by a fresh file; tools/pmem_verify.py
# checks what the guest wrote through it.  test_pmem_remove_refs: a removal
# waits for a held pmem_get reference, then unmaps the region.  test_pmem_persist_par:
# a 1984 KiB range persisted by the striped parallel path, and its bench.
requires_tests=(test_pmem_region test_pmem_persist_par test_pmem_remove_refs)
case_env() { printf '%s\n' MACHINE=q35,accel=kvm,kernel-irqchip=split MEM=1G,maxmem=4G; }
qemu_args() {
  rm -f "$W/pmem.img"; truncate -s 2M "$W/pmem.img"
  printf '%s\n' -object "memory-backend-file,id=pmem0,share=on,mem-path=$W/pmem.img,size=2M" \
    -device virtio-pmem-pci,memdev=pmem0,memaddr=4294967296
}
check() { python3 tools/pmem_verify.py "$W/pmem.img"; }
