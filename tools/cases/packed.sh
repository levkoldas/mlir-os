# virtio-rng offering VIRTIO_F_RING_PACKED: every queue uses the packed ring.
suite=full
requires_tests=(test_rng_dev_read)
qemu_args() { printf '%s\n' -device virtio-rng-pci,packed=on; }
check() { grep -aq '^virtio-rng ring: packed' "$LOG"; }
