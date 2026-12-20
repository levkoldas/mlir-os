# The system monitor in the production image (no test runner): a virtio
# keyboard and tablet, virtio-gpu, a blank store disk and COM1 read from a
# FIFO.  tools/monitor_drive.py waits for the desktop's first report,
# opens the monitor with Super + M over QMP, waits for the monitor's report
# of its first view (live data from desktop/sysstat.mlir and the metrics
# history), checks a QMP screendump's size against it and the log for
# monitor failures, then powers off through the shell; QEMU must exit
# with status 0.
case_env() { printf '%s\n' "SERIAL_IN=$W/shell.fifo"; }
qemu_args() {
  printf '%s\n' -device virtio-rng-pci
  store_disk 1
  printf '%s\n' -device virtio-keyboard-pci,serial=RING0VINPUT \
    -device virtio-tablet-pci,serial=RING0TABLET \
    -vga none -device virtio-gpu-pci,id=gpu0 \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() {
  mkfifo "$W/shell.fifo"
  python3 tools/monitor_drive.py "$W/qmp.sock" "$LOG" "$W/screen.ppm" "$W/shell.fifo"
}
timeout=300
run() {
  [[ -f $PROD_IMAGE ]] || { echo "missing $PROD_IMAGE; run build/build.sh image" >> "$LOG"; return 1; }
  local args
  mapfile -t args < <(qemu_args)
  boot --exit "$LOG" "$timeout" "$PROD_IMAGE" "${args[@]}"
}
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
