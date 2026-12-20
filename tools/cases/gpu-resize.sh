# virtio-gpu display change: QEMU's VNC server (on a unix socket, bound to
# gpu0's console) takes tools/vnc_resize.py's RFB SetDesktopSize once
# test_render_resize prints "DISPLAY RESIZE 800x600"; QEMU passes it to
# virtio-gpu as the console's UI info, which becomes scanout 0's preferred
# mode with VIRTIO_GPU_EVENT_DISPLAY.  The guest driver re-reads the
# display layout and the compositor rebuilds its surfaces at 800x600; the
# helper waits for the VNC server to announce the 800x600 desktop (the
# guest's new surface on scanout 0); test_render_resize also checks that
# the compositor's display listeners (compositor_display_listen) were
# called with 800x600 and the display scale.
requires_tests=(test_render_resize)
qemu_args() {
  printf '%s\n' -vga none -device virtio-gpu-pci,id=gpu0 \
    -vnc "unix:$W/vnc.sock,display=gpu0"
}
helper() { python3 tools/vnc_resize.py "$W/vnc.sock" "$LOG"; }
check() {
  helper_wait
  local st=$?
  cat "$HLOG"
  grep -aqx 'virtio-gpu: display 0 800x600' "$LOG" || { echo "no virtio-gpu display change to 800x600"; st=1; }
  grep -aqx 'compositor: display 800x600' "$LOG" || { echo "the compositor did not take 800x600"; st=1; }
  return $st
}
