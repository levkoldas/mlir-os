# virtio-console emergency output (VIRTIO_CONSOLE_F_EMERG_WRITE, virtio 1.2
# §5.3.6): QEMU's virtio-serial-pci offers it and writes every emerg_wr
# character to the console port, here a host file.  Boot 1 runs
# test_cons_emerg_write (a marker line through cons_emerg_write) next to
# the port tests of the devices case (data port echoed by
# tools/vserial_echo.py); boot 2 runs as case cons-emerg-panic, whose test
# panics, and is killed once the report is on the serial line.  The check
# finds the marker in the first console file and the panic report (from
# serial_panic_write) in the second, and no failed test in boot 2's log
# (killed at the panic, that boot has no exit status to report one).  The
# two boots share nothing (own console files and logs; only boot 1 uses
# the vserial socket) and run at once (boots=2): 44.6 s and 51.4 s wall
# against 62.4 s and 63.4 s one after the other (2026-12-18, --jobs 2, two
# alternating rounds on the loaded 20-CPU host).
requires_tests=(test_cons_emerg_write test_cons_data_port)
logs=("$LOG" "$OUT/cons-emerg-panic.log")
boots=2
console() {
  printf '%s\n' -chardev "file,id=vc0,path=$1" -device virtio-serial-pci \
    -device virtconsole,chardev=vc0,name=org.ring0.port0
}
helper() { python3 tools/vserial_echo.py "$W/vserial.sock" "$W/vserial.txt"; }
run() {
  local args panic first second
  mapfile -t args < <(console "$W/vconsole.txt")
  mapfile -t panic < <(console "$W/vconsole-panic.txt")
  boot "$LOG" "$timeout" "$IMAGE" "${args[@]}" \
    -chardev "socket,id=vs1,path=$W/vserial.sock,server=on,wait=off" \
    -device virtserialport,chardev=vs1,name=org.ring0.data &
  first=$!
  BOOT_APPEND="case=cons-emerg-panic suite=own" boot --kill-at '^PANIC cons-emerg: panic path test' 1 \
    "$OUT/cons-emerg-panic.log" "$timeout" "$IMAGE" "${panic[@]}" &
  second=$!
  wait "$first"
  first=$?
  wait "$second" && return "$first"
}
check() {
  helper_wait &&
    grep -aqx 'RING0 EMERG WRITE ok' "$W/vconsole.txt" &&
    grep -aq '^PANIC cons-emerg: panic path test 000000000000002a' "$W/vconsole-panic.txt" &&
    ! grep -a '^TEST .* FAIL' "$OUT/cons-emerg-panic.log"
}
