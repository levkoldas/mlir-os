# virtio-gpu as the only display; tools/screendump_check.py matches the
# compositor tests' showcase scene shown as a layer (test_render_scene:
# shapes, multilingual text, shadow, clip, transform, effect groups;
# "scene: presented ...") against the digest the guest printed, then the
# view test's image frame (the screen presenter, render/screen.mlir:
# "screen: presented ...") against its printed digest and the expected
# frame (the 96x64 test pattern centered on black), then the view fixture
# (tools/fixtures/test.jpg decoded by media/codec/jpeg.mlir and scaled to
# the display, test_view_fixture) against its printed digest.  A
# screendump stalls the guest's vCPUs: each frame is dumped only once the
# test holding it printed its marker ("render: scene held", then the
# end of test_render_stack for the view, "view: fixture held"), each
# held 3 s; the frame-pacing test runs before all of them.
# test_surface_buffers checks the producer surfaces' buffer protocol and
# damage through scene commits (render/surface.mlir); test_surface_scene
# a surface's buffers drawn from their scene snapshots on the CPU.
requires_tests=(test_render_scene test_render_view test_view_fixture test_surface_buffers test_surface_scene)
qemu_args() {
  printf '%s\n' -vga none -device virtio-gpu-pci,id=gpu0 \
    -monitor "unix:$W/monitor.sock,server=on,wait=off"
}
helper() {
  python3 tools/screendump_check.py scene "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: scene held$' &&
  python3 tools/screendump_check.py screen "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^TEST test_render_stack ' --view-pattern 96x64 &&
  python3 tools/screendump_check.py screen "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^view: fixture held$'
}
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
