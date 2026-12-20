# virtio keyboard, tablet and mouse fed by tools/qmp_input.py over QMP on
# the guest's requests, with a virtio-gpu showing the pointer cursor; the
# helper's cursor check (QEMU's trace of the cursor queue's commands)
# must pass.  The mouse is attached last,
# so its handler is the most recently activated one for buttons.  With
# the GPU the compositor tests run here too: a longer boot limit.
requires_tests=(test_vinputio_keys test_vinputio_tablet test_vinputio_mouse
  test_vinputio_compose test_vinputio_focus test_vinputio_state test_vinputio_repeat
  test_vinputio_cursor)
qemu_args() {
  printf '%s\n' -device virtio-keyboard-pci,serial=RING0VINPUT \
    -device virtio-tablet-pci,serial=RING0TABLET \
    -device virtio-mouse-pci,serial=RING0MOUSE \
    -vga none -device virtio-gpu-pci,id=gpu0 \
    -qmp "unix:$W/qmp.sock,server=on,wait=off" \
    -trace "virtio_gpu_update_cursor,file=$W/cursor.trace"
}
helper() { python3 tools/qmp_input.py "$W/qmp.sock" "$LOG" "$W/cursor.trace"; }
timeout=420
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
