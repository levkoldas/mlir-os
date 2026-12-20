# COM1 input from a FIFO and a keyboard tagged RING0MERGE, both fed by
# tools/input_feed.py (see test_input_merge).
requires_tests=(test_input_merge)
case_env() { printf '%s\n' "SERIAL_IN=$W/uart.fifo"; }
qemu_args() {
  printf '%s\n' -device virtio-keyboard-pci,serial=RING0MERGE \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() {
  mkfifo "$W/uart.fifo"
  python3 tools/input_feed.py "$W/uart.fifo" "$W/qmp.sock" "$LOG"
}
check() {
  helper_wait && cat "$HLOG" &&
    grep -aq '^input: merged serial and keyboard characters in order' "$LOG"
}
