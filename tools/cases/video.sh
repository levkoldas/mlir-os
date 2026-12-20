# Video playback (media/player.mlir: AVI/MJPEG, GIF, MPEG-1, r0mv) with
# virtio-gpu as the display, a
# blank store disk holding the fixtures as objects and virtio-sound
# recording into a WAV file (the AVI's PCM audio drives the timeline).
# tools/screendump_check.py matches the frame test_video_command leaves on
# scanout 0 (the `video` shell command's last GIF frame, scaled to fit,
# on the image layer centered on the display: no desktop runs here,
# media/videowin.mlir) against the compositor's printed "video: presented"
# digest (reported after each playback); the dump is
# taken only after "video: held" (playback over: a screendump stalls the
# vCPUs), and the test holds the frame for 3 s more.  Then
# test_video_fullscreen plays the GIF fullscreen (frames scaled straight
# into the presentation surface, no composition) and holds its last
# frame: the screendump must match the compositor's "fullscreen:
# presented" digest and the test's own expected frame.
requires_tests=(test_video_play test_video_overload test_video_seek_audio test_video_command test_video_mpeg1 test_r0mv_remux test_r0mv_write_par
  test_video_fullscreen)
qemu_args() {
  printf '%s\n' -device virtio-rng-pci
  store_disk 1
  printf '%s\n' -vga none -device virtio-gpu-pci,id=gpu0 \
    -monitor "unix:$W/monitor.sock,server=on,wait=off" \
    -audiodev "wav,id=snd0,path=$W/video.wav" -device virtio-sound-pci,audiodev=snd0
}
helper() {
  python3 tools/screendump_check.py video "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^video: held$' &&
  python3 tools/screendump_check.py fullscreen "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
    --after '^video: fullscreen held$' --expect
}
check() { helper_wait; local st=$?; cat "$HLOG"; return $st; }
