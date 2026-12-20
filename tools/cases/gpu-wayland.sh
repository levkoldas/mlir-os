# virtio-gpu-rutabaga with the cross-domain context as the only display:
# the guest's Wayland client (wl_compositor v4, wl_shm, xdg_wm_base)
# presents the compositor's frames into an xdg toplevel on a host Wayland
# compositor.  QEMU/rutabaga connects to wayland-socket-path when the
# guest's cross-domain context opens its Wayland channel and forwards the
# guest's Wayland bytes verbatim, its shm buffers as memfds (rutabaga's
# system gralloc).  The host compositor is tools/wayland_peer.py: it
# serves that protocol subset, checks the xdg configure/ack rules, pings
# the client, snapshots every committed buffer and releases it only once
# a later commit replaces it (failing when the guest wrote a buffer it
# held), and matches the guest's "scene: presented" (test_render_scene's
# showcase layer) and "screen: presented" digests against the frames
# committed to it, the view also
# against the 96x64 test pattern centered on black (test_render_view).
# The compositor renders on the CPU ("render: cpu renderer").
requires_host() {
  "$QEMU" -device help 2>/dev/null | grep -q '"virtio-gpu-rutabaga-pci"' ||
    { echo "$QEMU has no virtio-gpu-rutabaga-pci device"; return 1; }
}
# exclusive=1: runs alone on the host (tools/verify.sh),
# test_render_pacing's frame timing being timing-sensitive.
exclusive=1
requires_tests=(test_render_scene test_render_pacing test_render_view)
qemu_args() {
  printf '%s\n' -vga none \
    -device "virtio-gpu-rutabaga-pci,id=gpu0,cross-domain=on,blob=true,hostmem=256M,wayland-socket-path=$W/wayland.sock"
}
helper() { python3 tools/wayland_peer.py "$W/wayland.sock" "$LOG" --view-pattern 96x64; }
check() {
  helper_wait
  local st=$?
  cat "$HLOG"
  grep -aEq '^wayland: output [0-9]+x[0-9]+ xdg toplevel on the host compositor' "$LOG" ||
    { echo "the guest did not report its xdg toplevel on the host compositor"; st=1; }
  grep -aqx 'render: cpu renderer' "$LOG" || { echo "the compositor did not report its CPU renderer"; st=1; }
  return $st
}
