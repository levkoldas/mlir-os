# Non-ASCII text on virtio-gpu with subpixel rendering: the boot argument
# display.subpixel=rgb makes the renderer draw text with RGB subpixel
# masks (render/glyphrun.mlir); the compositor tests' showcase scene
# (test/render/showcase.mlir, shown as a layer by test_render_scene)
# holds wrapped multilingual text (Latin-1, Greek, Cyrillic, joined
# right-to-left Arabic, Hebrew with points, Han/kana/Hangul from the CJK
# fallback font, combining marks, a ligature, kerned capitals) with a
# selection across the right-to-left words.  tools/screendump_check.py
# matches a screendump of the held frame against the "scene: presented"
# digest the guest printed, once the test prints "render: scene held"
# (it holds the frame for 3 s).
requires_tests=(test_render_scene)
boot_args=(display.subpixel=rgb)
qemu_args() {
  printf '%s\n' -vga none -device virtio-gpu-pci,id=gpu0 \
    -monitor "unix:$W/monitor.sock,server=on,wait=off"
}
helper() {
  python3 tools/screendump_check.py scene "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: scene held$'
}
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
