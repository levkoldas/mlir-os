# The storage case's disks with four request queues each; r0test's queues
# are spread over two IOThreads (iothread-vq-mapping without explicit vqs
# assigns them round-robin), so completions arrive from two host threads.
# The transport's per-queue reset (test_virtio_qreset_mq) must have logged
# its resets of queue 1 of the r0test disk (virtio-blk, device id 2).
requires_tests=(test_blk_rw test_blk_mq test_blk_shell test_blk_merge test_blk_pool test_virtio_qreset_mq test_blk_ra_parallel)
qemu_args() {
  store_disk 4
  rm -f "$W/test.img"; truncate -s 16M "$W/test.img"
  disk_drive "$W/test.img" d1 discard=unmap
  printf '%s\n' -object iothread,id=blkio0 -object iothread,id=blkio1 \
    -device '{"driver":"virtio-blk-pci","drive":"d1","serial":"r0test","num-queues":4,"iothread-vq-mapping":[{"iothread":"blkio0"},{"iothread":"blkio1"}]}'
}
check() {
  grep -aqx 'virtio: resetting queue 1 of device 2' "$LOG" || { echo "no queue reset logged"; return 1; }
}
