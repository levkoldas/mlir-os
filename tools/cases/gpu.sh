# virtio-gpu (2D only) as the only display; tools/screendump_check.py dumps
# scanout 0 through the HMP monitor and matches the driver test's pattern.
# Without VIRTIO_GPU_F_VIRGL there is no GPU renderer: test_gpu3d_fallback
# checks gpur_new fails and the compositor reports its CPU renderer.
requires_tests=(test_gpu_scanout test_gpu_cursor test_gpu3d_fallback)
qemu_args() {
  printf '%s\n' -vga none -device virtio-gpu-pci,id=gpu0 \
    -monitor "unix:$W/monitor.sock,server=on,wait=off"
}
helper() { python3 tools/screendump_check.py pattern "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0; }
check() {
  helper_wait
  local st=$?
  cat "$HLOG"
  grep -aqx 'render: cpu renderer' "$LOG" || { echo "the compositor did not report its CPU renderer"; st=1; }
  return $st
}
