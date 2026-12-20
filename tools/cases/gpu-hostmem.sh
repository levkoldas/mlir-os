# virtio-gpu with a 64 MiB host-visible shared memory region (virtio 1.2
# §4.1.4.7, shmid 1): the driver maps it write-combining at probe
# (test_gpu_hostmem_wc walks the page tables) and logs its size.
requires_tests=(test_gpu_hostmem_wc)
qemu_args() { printf '%s\n' -vga none -device virtio-gpu-pci,hostmem=64M; }
check() {
  grep -aqx 'gpu: host-visible window 67108864 WC' "$LOG" || { echo "no WC host-visible window"; return 1; }
}
