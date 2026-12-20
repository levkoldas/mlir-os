# virtio-fs with the notification queue and a 4 MiB DAX window (2 slots of
# 2 MiB): tools/vhost/fs_backend.py on vhost-user-test-device-pci
# (virtio-id 26; QEMU's vhost-user-fs-pci + virtiofsd offer neither), the
# window being the back-end's VIRTIO Shared Memory Region 0 on BAR 4.
# The export holds the case fs files plus dax.bin (5244114 bytes of
# (7 i + 1) & 0xff), notes.txt (64 bytes), gone.txt and swap.txt.  When
# test_fs_notify prints "fs_test: host change <what>", the helper changes
# the export from the host (append 100 bytes to notes.txt, unlink gone.txt,
# replace swap.txt by a new file) and the back-end's scan must notify the
# guest.  The back-end log must show INIT granting FUSE_MAP_ALIGNMENT with
# notifications, dax.bin mapped read-only and READ only from its last
# whole page on (offset 5242880: the page straddling end of file), rw.bin
# mapped writable and never WRITTEN (the guest stores through the window),
# mappings removed for eviction, the three notifications and none dropped.
requires_tests=(test_fs_fuse_ops test_fs_mq test_fs_shell test_fs_dax test_fs_notify)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vfs,path=$W/vfs.sock" \
    -device vhost-user-test-device-pci,chardev=vfs,virtio-id=26,num_vqs=3,config_size=44
}
# wait_line TEXT: until the serial log holds TEXT (at most 60 s).
wait_line() {
  local i
  for ((i = 0; i < 3000; i++)); do
    grep -aqF "$1" "$LOG" && return 0
    sleep 0.02
  done
  return 1
}
host_changes() {
  local d=$W/fsshare
  wait_line 'fs_test: host change append' && head -c 100 /dev/zero >> "$d/notes.txt" &&
    echo "host: appended 100 bytes to notes.txt" &&
    wait_line 'fs_test: host change unlink' && rm "$d/gone.txt" &&
    echo "host: unlinked gone.txt" &&
    wait_line 'fs_test: host change replace' && printf 'new\n' > "$d/swap.new" &&
    mv -f "$d/swap.new" "$d/swap.txt" && echo "host: replaced swap.txt"
}
helper() {
  mkdir -p "$W/fsshare"
  python3 -c '
import sys
d = sys.argv[1]
open(d + "/data.bin", "wb").write(bytes((13 * i + 7) & 255 for i in range(20000)))
open(d + "/rw.bin", "wb").write(bytes(4096))
period = bytes((7 * i + 1) & 255 for i in range(256))
n = 5244114
open(d + "/dax.bin", "wb").write((period * (n // 256 + 1))[:n])
open(d + "/notes.txt", "wb").write(b"n" * 63 + b"\n")
open(d + "/gone.txt", "wb").write(b"gone\n")
open(d + "/swap.txt", "wb").write(b"old\n")
' "$W/fsshare"
  host_changes &
  start_vhost "$W/vfs.sock" python3 tools/vhost/fs_backend.py "$W/vfs.sock" "$W/fsshare" \
    --dax-window $((4 << 20))
}
check() {
  helper_wait
  python3 -c 'import sys; sys.exit(open(sys.argv[1], "rb").read() != bytes((5 * i + 3) & 255 for i in range(4096)))' \
    "$W/fsshare/rw.bin" &&
    grep -aq '^fs: DAX window slots 2' "$LOG" &&
    grep -q '^fs_backend: INIT 7\.38 flags=0x4000000 -> flags=0x4000000 window=4194304 notifications=1' "$HLOG" &&
    grep -q '^fs_backend: SETUPMAPPING node=[0-9]* (dax\.bin) foff=0x400000 .* ro$' "$HLOG" &&
    grep -q '^fs_backend: SETUPMAPPING node=[0-9]* (rw\.bin) foff=0x0 .* rw$' "$HLOG" &&
    grep -q '^fs_backend: REMOVEMAPPING moff=' "$HLOG" &&
    awk '/^fs_backend: READ node=[0-9]* \(dax\.bin\)/ { split($0, a, " off="); if (a[2] + 0 < 5242880) bad = 1 } END { exit bad }' "$HLOG" &&
    ! grep -q '^fs_backend: WRITE node=[0-9]* (rw\.bin)' "$HLOG" &&
    grep -q '^fs_backend: notify INVAL_INODE node=[0-9]* (notes\.txt) size=164' "$HLOG" &&
    grep -q '^fs_backend: notify DELETE parent=1 child=[0-9]* name=gone\.txt' "$HLOG" &&
    grep -q '^fs_backend: notify INVAL_ENTRY parent=1 name=swap\.txt' "$HLOG" &&
    grep -q '^host: replaced swap\.txt' "$HLOG" &&
    grep -Eq '^fs_backend: summary .* dropped=0 ' "$HLOG"
}
