# Block tests: the store disk first (blk_main: the production store,
# formatted by store_boot when blank) and the 16 MiB scratch disk "r0test"
# the block tests write to (discard=unmap makes DISCARD reach the image);
# one request queue each.  r0test reports CHS geometry 32/16/64, 4 KiB
# physical blocks, min_io 8 KiB and opt_io 64 KiB (TOPOLOGY) and a write
# cache the driver may switch (config-wce); its queue is served by an
# IOThread (iothread-vq-mapping).
requires_tests=(test_blk_rw test_blk_split test_blk_zeroes_discard_flush test_blk_shell
  test_blk_topology test_blk_cache test_blk_merge test_blk_pool test_blk_write_cache test_blk_ra_parallel test_blk_ra_writers)
qemu_args() {
  store_disk 1
  rm -f "$W/test.img"; truncate -s 16M "$W/test.img"
  disk_drive "$W/test.img" d1 discard=unmap
  printf '%s\n' -object iothread,id=blkio0 \
    -device '{"driver":"virtio-blk-pci","drive":"d1","serial":"r0test","num-queues":1,"iothread-vq-mapping":[{"iothread":"blkio0"}],"cyls":32,"heads":16,"secs":64,"physical_block_size":4096,"min_io_size":8192,"opt_io_size":65536,"config-wce":true,"write-cache":"on"}'
}
