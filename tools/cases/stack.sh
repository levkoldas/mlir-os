# The compositor's layers on virtio-gpu with the CPU renderer: three
# layers over a wallpaper scaled to cover the display (test_render_stack,
# guest/test/render/compositor_test.mlir): a frosted panel (the
# wallpaper blurred once at quarter resolution and tinted, render/
# frost.mlir; rounded corners, the overlay shadow, a TH_ACCENT border)
# whose window-open animation (ease-out-quint, render/anim.mlir) must
# land and complete once; an opaque window with the floating shadow
# whose border colour changes (compositor_layer_border); a popover drawn
# at 1.5 times its buffer's size.  tools/screendump_check.py matches the
# held frame against the "stack: presented" digest the guest printed
# once it prints "render: stack held" (the frame is held 3 s), then the
# frame after a commit to the window's producer ("commit: presented",
# "render: commit held"), whose digest must differ from the stack's.
# test_render_layers checks the layer API (errors, hide on landing,
# superseded animations, swap, hide while animating) and
# test_render_image_layer image layers (errors, word and planar images
# swapped while shown, hide on landing, free); the pure tests of
# render/anim.mlir, layer.mlir, frost.mlir and displayscale.mlir run in
# `base`.
requires_tests=(test_render_stack test_render_layers test_render_image_layer test_frost_uniform test_frost_bench test_layer_determinism)
qemu_args() {
  printf '%s\n' -vga none -device virtio-gpu-pci,id=gpu0 \
    -monitor "unix:$W/monitor.sock,server=on,wait=off"
}
helper() {
  python3 tools/screendump_check.py stack "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: stack held$' &&
  python3 tools/screendump_check.py commit "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: commit held$' --differs stack
}
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
