# 9P export tagged r0 holding data.bin (20000 bytes of (13 i + 7) & 0xff)
# and big.bin (16 MiB + 1234 bytes of the same pattern).
requires_tests=(test_p9_read_host_file test_p9_read_big test_p9_shell)
qemu_args() {
  mkdir -p "$W/p9share"
  python3 -c 'import sys; open(sys.argv[1], "wb").write(bytes((13 * i + 7) & 255 for i in range(20000)))' \
    "$W/p9share/data.bin"
  python3 -c 'import sys; p = bytes((13 * i + 7) & 255 for i in range(256)); n = 16 * 1048576 + 1234
open(sys.argv[1], "wb").write((p * (n // 256 + 1))[:n])' "$W/p9share/big.bin"
  printf '%s\n' -fsdev "local,id=fs0,path=$W/p9share,security_model=none" \
    -device virtio-9p-pci,fsdev=fs0,mount_tag=r0
}
