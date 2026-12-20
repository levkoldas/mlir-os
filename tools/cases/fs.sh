# virtio-fs through virtiofsd ($VIRTIOFSD, default the one on PATH or
# /usr/lib/virtiofsd) sharing data.bin (as p9) and a 4096-byte rw.bin the
# guest fills with (5 i + 3) & 0xff, and big.bin, 3 MiB of zeros the guest
# overwrites with (11 i + 5) & 0xff in parallel chunks
# (test_fs_parallel_rw).  virtiofsd serves a single request
# queue (src/vhost_user.rs REQUEST_QUEUES = 1 up to at least 1.14), so the
# device keeps num-request-queues=1 and test_fs_mq checks that every CPU's
# requests complete on it.  The blank store disk receives `fs import`
# (test_fs_import).
requires_tests=(test_fs_fuse_ops test_fs_mq test_fs_shell test_fs_import test_fs_parallel_rw)
VIRTIOFSD=${VIRTIOFSD:-$(command -v virtiofsd || echo /usr/lib/virtiofsd)}
qemu_args() {
  vhost_mem
  store_disk
  printf '%s\n' -chardev "socket,id=vfs,path=$W/vfs.sock" -device vhost-user-fs-pci,chardev=vfs,tag=r0fs
}
helper() {
  mkdir -p "$W/fsshare"
  python3 -c 'import sys; open(sys.argv[1], "wb").write(bytes((13 * i + 7) & 255 for i in range(20000))); open(sys.argv[2], "wb").write(bytes(4096)); open(sys.argv[3], "wb").write(bytes(3 << 20))' \
    "$W/fsshare/data.bin" "$W/fsshare/rw.bin" "$W/fsshare/big.bin"
  [[ -x $VIRTIOFSD ]] || { echo "virtiofsd not found (set VIRTIOFSD)"; return 1; }
  start_vhost "$W/vfs.sock" "$VIRTIOFSD" --socket-path="$W/vfs.sock" \
    --shared-dir="$W/fsshare" --sandbox=none
}
check() {
  python3 -c 'import sys; sys.exit(open(sys.argv[1], "rb").read() != bytes((5 * i + 3) & 255 for i in range(4096)))' \
    "$W/fsshare/rw.bin" || { echo "rw.bin differs"; return 1; }
  python3 -c 'import sys; sys.exit(open(sys.argv[1], "rb").read() != bytes((11 * i + 5) & 255 for i in range(3 << 20)))' \
    "$W/fsshare/big.bin" || { echo "big.bin differs"; return 1; }
}
