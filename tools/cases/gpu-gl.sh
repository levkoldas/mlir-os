# virtio-gpu with virgl 3D: virtio-gpu-gl-pci rendering through
# virglrenderer on the host's render node, shown by egl-headless, with
# blob resources in a 256 MiB host-visible region and CONTEXT_INIT
# (venus=on offers it).  The test_gpu3d_* tests compare the GPU renderer
# (render/gpurender.mlir: shapes, nested clips, subpixel text, Y'CbCr
# conversion and scaling, producer surfaces composed at an opacity) with
# the CPU renderer within tolerance; test_gpu3d_build_parallel checks the
# parallel frame build (fill ranges pixel-identical to one range) and
# prints its bench line; test_gpu3d_texture_retry checks that an image
# beyond the host's 2D texture limit fails every frame showing it (the
# CPU draws it; no record is left without its texture);
# test_video_planar plays MJPEG and MPEG-1 through the GPU's Y'CbCr path;
# test_render_image_layer draws a planar image layer with it;
# the compositor renders with the GPU ("render: gpu renderer virgl, ...") and
# tools/screendump_check.py matches the showcase scene layer
# (test_render_scene), then the layer stack with decoration, frost and an
# animation (test_render_stack), then that stack after a commit to one
# of its producers reported at once ("commit", whose digest must also
# differ from the "stack" one: --differs), then the view fixture
# (test_view_fixture: tools/fixtures/test.jpg as Y'CbCr planes converted
# and scaled on the GPU), against the digests the guest printed, taking
# the frames from QEMU's VNC server (a GL scanout has no surface for HMP
# screendump; egl-headless reads every frame back for VNC).  Each frame
# is dumped once the test holding it prints its marker ("render: scene
# held", "render: stack held", "render: commit held", "view: fixture
# held").  Between them test_video_fullscreen
# plays the MJPEG AVI fullscreen (each planar picture drawn by pipeline 7
# straight into the back render target) and holds its last frame
# ("video: fullscreen held"), which must match the compositor's
# "fullscreen: presented" digest (a read-back of the flipped surface).
requires_tests=(test_gpu3d_matches_cpu test_gpu3d_texture_retry test_gpu3d_build_parallel test_gpu3d_nested_clips test_gpu3d_vector test_gpu3d_lcd_text test_gpu3d_ycbcr test_gpu3d_surfaces test_gpu3d_scene_surface test_gpu_cursor test_render_scene test_render_stack
  test_view_fixture test_video_planar test_video_fullscreen test_render_image_layer)
qemu_args() {
  printf '%s\n' -vga none \
    -device virtio-gpu-gl-pci,id=gpu0,blob=true,hostmem=256M,venus=on \
    -display egl-headless,rendernode=/dev/dri/renderD128 \
    -vnc "unix:$W/vnc.sock" \
    -monitor "unix:$W/monitor.sock,server=on,wait=off"
}
helper() {
  python3 tools/screendump_check.py scene "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: scene held$' --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py stack "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: stack held$' --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py commit "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: commit held$' --differs stack --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py fullscreen "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^video: fullscreen held$' --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py screen "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^view: fixture held$' --vnc "$W/vnc.sock"
}
check() {
  helper_wait
  local st=$?
  cat "$HLOG"
  ! grep -a '^compositor: gpu frame failed' "$LOG" ||
    { echo "a compositor frame fell back to the CPU renderer"; st=1; }
  grep -aq '^render: gpu renderer virgl, pipelines 13 prebuilt, vertices in a mapped host blob$' "$LOG" ||
    { echo "the compositor did not use the GPU renderer with blob vertices"; st=1; }
  return $st
}
