# virtio-gpu with Venus: the same virtio-gpu-gl-pci as gpu-gl (blob
# resources in a 256 MiB host-visible region, CONTEXT_INIT, venus=on:
# virglrenderer's render server runs Vulkan on the host's render node),
# with the boot argument render=venus selecting the GPU renderer's Venus
# backend (render/vkrender.mlir: SPIR-V pipelines generated at build time
# by r0-gen spirv, frames as Vulkan command buffers, scanout from
# host-visible dma-buf blobs with SET_SCANOUT_BLOB).  The test_venus_*
# tests compare the Venus backend with the CPU renderer within the
# tolerance of the test_gpu3d_* tests (shapes, copy-forward of a partial
# frame, nested clips, subpixel text, Y'CbCr conversion and scaling,
# vector paths, transforms and effect groups, producer surfaces drawn
# from their scenes); the
# showcase scene's corner badge (two paths in a drop-shadow group inside a
# rotated transform) is drawn by Venus too, so no frame falls back;
# test_video_planar plays MJPEG and MPEG-1 through the compositor's GPU
# Y'CbCr path; the compositor renders with Venus ("render: gpu renderer
# venus, ...") and tools/screendump_check.py matches the showcase scene
# layer, then the layer stack (decoration, frost, an animation), then that
# stack after a commit reported at once (its digest differing from the
# stack's, as in gpu-gl), then the view fixture, against the digests the
# guest printed, taking the frames
# from QEMU's VNC server as gpu-gl does.  test_venus_tcol_decode runs the
# typed-column decode kernel (render/vkcompute.mlir) on a second Venus
# context against columns on a scratch disk of its own ("r0tcolgpu", so
# the store tests looking for "r0store" still skip here) and compares its
# scans and sums with the CPU's (spec §41.4); test_venus_vkc_concurrent
# runs that context from eight tasks at once across its run slots.
# test_venus_texture_retry checks that an image beyond the device's 2D
# image limit fails every frame showing it (the CPU draws it).
# test_venus_build_parallel checks the parallel frame build (fill ranges
# pixel-identical to one range) and prints its bench line.
requires_tests=(test_venus_texture_retry test_venus_tcol_decode test_venus_tcol_fallback test_venus_gpu_reset test_venus_vkc_concurrent test_venus_matches_cpu test_venus_build_parallel test_venus_nested_clips test_venus_lcd_text test_venus_ycbcr test_venus_vector test_venus_surfaces test_venus_scene_surface
  test_gpu_cursor test_render_scene test_render_stack test_view_fixture test_video_planar)
boot_args=(render=venus)
qemu_args() {
  printf '%s\n' -vga none \
    -device virtio-gpu-gl-pci,id=gpu0,blob=true,hostmem=256M,venus=on \
    -display egl-headless,rendernode=/dev/dri/renderD128 \
    -vnc "unix:$W/vnc.sock" \
    -monitor "unix:$W/monitor.sock,server=on,wait=off"
  rm -f "$W/r0tcolgpu.img"; truncate -s 64M "$W/r0tcolgpu.img"
  disk_drive "$W/r0tcolgpu.img" d1
  printf '%s\n' -device "virtio-blk-pci,drive=d1,serial=r0tcolgpu,num-queues=1"
}
helper() {
  python3 tools/screendump_check.py scene "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: scene held$' --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py stack "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: stack held$' --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py commit "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^render: commit held$' --differs stack --vnc "$W/vnc.sock" &&
  python3 tools/screendump_check.py screen "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^view: fixture held$' --vnc "$W/vnc.sock"
}
check() {
  helper_wait
  local st=$?
  cat "$HLOG"
  ! grep -a '^compositor: gpu frame failed' "$LOG" ||
    { echo "a compositor frame fell back to the CPU renderer"; st=1; }
  grep -aq '^render: venus device .*, Vulkan 1\.[3-9]' "$LOG" ||
    { echo "no Vulkan 1.3 device behind the Venus context"; st=1; }
  grep -aq '^render: gpu renderer venus, SPIR-V pipelines prebuilt, vertices in a mapped host blob$' "$LOG" ||
    { echo "the compositor did not use the Venus renderer"; st=1; }
  return $st
}
