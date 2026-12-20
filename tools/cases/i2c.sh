# virtio-i2c served by tools/vhost/i2c_backend.py: an AT24C02 EEPROM at
# 0x50, image saved to $W/i2c.eeprom.  The back-end exits when QEMU
# disconnects and prints its counters: the image test_i2c_at24 leaves,
# (7 i + 3) & 0xff with the rolled-over page write at 0x38; NACKs of 0x51
# and a group message failed through FAIL_NEXT.
requires_tests=(test_i2c_at24 test_i2c_shell)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vi2c,path=$W/i2c.sock" -device vhost-user-i2c-pci,chardev=vi2c
}
helper() { start_vhost "$W/i2c.sock" python3 tools/vhost/i2c_backend.py "$W/i2c.sock" "$W/i2c.eeprom"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -aq '^i2c: at24 ok' "$LOG" && grep -q '^i2c_backend: ok$' "$HLOG" &&
    grep -Eq '^i2c_backend: requests [0-9]+ failed [1-9][0-9]* skipped [1-9][0-9]* refused 0$' "$HLOG" &&
    grep -Eq '^i2c_backend: nacked (.* )?0x51x[1-9]' "$HLOG" &&
    grep -Eq '^i2c_backend: at24 write_cycles 33 ' "$HLOG" &&
    python3 -c 'import sys; m = bytearray((7 * i + 3) & 255 for i in range(256)); m[0x38:0x40] = bytes([0xa4, 0xa5, 0xa6, 0xa7, 0xa0, 0xa1, 0xa2, 0xa3]); sys.exit(open(sys.argv[1], "rb").read() != bytes(m))' \
      "$W/i2c.eeprom"
}
