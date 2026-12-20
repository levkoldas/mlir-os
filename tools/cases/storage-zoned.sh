# Zoned, secure-erase, lifetime and topology paths of the virtio-blk driver
# (guest/test/io/blkzone_test.mlir) against tools/vhost/blk_backend.py: a
# host-managed zoned disk "r0zoned" on the generic
# vhost-user-test-device-pci (virtio-id 2, two queues, 96-byte
# configuration), after the store disk.  The back-end's log must show
# what only the driver's handling explains: the topology-aligned split
# (first command ends at sector 16, not 18), the secure-erase pieces cut at
# the 8-sector alignment, appends answered with the written sector, every
# zone status code the tests provoke, the write across a zone boundary
# never reaching the device, exactly one ZONE_UNALIGNED_WP (the deliberate
# one: the 16 concurrent writes into zone 8 stayed ordered although the
# back-end processes each batch last-first) and merged writes there.  The
# probe's zone scan reports the 64 zones with one report (a range is at
# least one report's 64 zones, BLK_ZONES_PER_RANGE; test_blkz_scan_split
# prints the data: one report of k <= 64 zones against two concurrent
# halves).
requires_tests=(test_blkz_limits test_blkz_split test_blkz_secure_erase test_blkz_zone_ops
  test_blkz_order test_blkz_shell test_blkz_scan_split)
qemu_args() {
  vhost_mem
  store_disk 1
  printf '%s\n' -chardev "socket,id=vblk,path=$W/blk.sock" \
    -device vhost-user-test-device-pci,chardev=vblk,virtio-id=2,num_vqs=2,config_size=96
}
helper() {
  rm -f "$W/zoned.img"; truncate -s 64M "$W/zoned.img"
  start_vhost "$W/blk.sock" python3 tools/vhost/blk_backend.py "$W/blk.sock" "$W/zoned.img"
}
check() {
  helper_wait
  local h=$HLOG p='^blk_backend: req' q='q=[01]' l
  for l in \
    "OUT $q sector=2 sectors=14 segs=7 status=OK" \
    "OUT $q sector=16 sectors=16 segs=8 status=OK" \
    "SECURE_ERASE $q sector=1003 sectors=61 segs=1 status=OK" \
    "SECURE_ERASE $q sector=1064 sectors=64 segs=1 status=OK" \
    "SECURE_ERASE $q sector=1128 sectors=25 segs=1 status=OK" \
    "GET_LIFETIME $q sector=0 sectors=0 segs=0 status=OK" \
    "ZONE_REPORT $q sector=0 sectors=0 segs=0 status=OK zones=8" \
    "OUT $q sector=8192 sectors=8 segs=1 status=ZONE_UNALIGNED_WP" \
    "ZONE_APPEND $q sector=10240 sectors=2 segs=1 status=OK lba=10242" \
    "ZONE_OPEN $q sector=12288 sectors=0 segs=0 status=OK" \
    "ZONE_OPEN $q sector=14336 sectors=0 segs=0 status=ZONE_ACTIVE_RESOURCE" \
    "ZONE_OPEN $q sector=8192 sectors=0 segs=0 status=ZONE_OPEN_RESOURCE" \
    "ZONE_CLOSE $q sector=12288 sectors=0 segs=0 status=OK" \
    "ZONE_FINISH $q sector=10240 sectors=0 segs=0 status=OK" \
    "OUT $q sector=10244 sectors=2 segs=1 status=ZONE_INVALID_CMD" \
    "ZONE_RESET $q sector=8192 sectors=0 segs=0 status=OK" \
    "ZONE_OPEN $q sector=0 sectors=0 segs=0 status=ZONE_INVALID_CMD" \
    "ZONE_RESET_ALL $q sector=0 sectors=0 segs=0 status=OK" \
    "OUT $q sector=16[345][0-9]{2} sectors=[0-9]+ segs=[2-8] status=OK" \
    "ZONE_APPEND $q sector=12288 sectors=1 segs=1 status=OK lba=12288"; do
    grep -Eq "$p $l\$" "$h" || { echo "missing: $l"; return 1; }
  done
  ! grep -Eq "$p [A-Z_]+ $q sector=1023[2-9] " "$h" || { echo "cross-zone write reached the device"; return 1; }
  # The probe's scan, the first report: all 64 zones at once.
  [[ $(grep -Em1 "$p ZONE_REPORT " "$h") =~ \ sector=0\ sectors=0\ segs=0\ status=OK\ zones=64$ ]] ||
    { echo "probe zone scan not one report"; return 1; }
  [[ $(grep -c 'status=ZONE_UNALIGNED_WP' "$h") == 1 ]] || { echo "unaligned writes"; return 1; }
  ! grep -Eq "$p OUT $q sector=18 " "$h" || { echo "unaligned split"; return 1; }
  grep -q '^blk_backend: summary requests=' "$h"
}
