# virtio-spi served by tools/vhost/spi_backend.py: chip select 0 MOSI->MISO
# loopback, 1 a W25Q80DV NOR flash saved to $W/spi.flash.  Checks the
# loopback byte count, six PARAM_ERR heads, flash instruction counts, and
# the image test_spi_device leaves in sector 0x1000.
requires_tests=(test_spi_device test_spi_shell)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vspi,path=$W/spi.sock" -device vhost-user-spi-pci,chardev=vspi
}
helper() { start_vhost "$W/spi.sock" python3 tools/vhost/spi_backend.py "$W/spi.sock" "$W/spi.flash"; }
check() {
  helper_wait && cat "$HLOG" &&
    grep -aq '^spi: loopback and w25q80 ok' "$LOG" && grep -q '^spi_backend: ok$' "$HLOG" &&
    grep -Eq '^spi_backend: transfers [0-9]+ param_err 6$' "$HLOG" &&
    grep -q '^spi_backend: loopback bytes 104$' "$HLOG" &&
    grep -Eq '^spi_backend: w25q80 rdid [0-9]+ rdsr [0-9]+ read [0-9]+ program 4 erase 2 ignored [1-9][0-9]* unexecuted 1$' "$HLOG" &&
    python3 -c 'import sys; m = bytearray(b"\xff" * (1 << 20)); m[0x1000:0x1008] = bytes(range(0x38, 0x40)); m[0x10f8:0x1100] = bytes(range(0x30, 0x38)); m[0x1200] = 0; sys.exit(open(sys.argv[1], "rb").read() != bytes(m))' \
      "$W/spi.flash"
}
