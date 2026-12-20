# The production image (no test runner) on QEMU's user network with a blank
# store disk, virtio-rtc (the civil time `time` prints), virtio-gpu and
# virtio-sound recording into a WAV file, driven over COM1 by
# tools/shell_drive.py; QEMU must exit with status 0 through
# the shell's ACPI poweroff.  Before the poweroff the driver waits for the
# boot chime (the SDF audio graph, media_boot) to report 100 periods played
# without a guest underrun (an underrun in an interval in which the host
# stole a 20 ms period or more from some vCPU is a host underrun,
# reported apart and not checked: media/mediasched.mlir) and for tools/screendump_check.py to match the desktop's
# first settled frame on scanout 0 (the boot greeter, desktop/lock.mlir,
# over the default "Still Water" wallpaper; "desktop: presented ...",
# desktop_ready) against the digest the guest printed (dumped only after
# the chime: a screendump stalls the vCPUs).  The greeter's clock is
# frozen by the boot arguments desktop.time= and tz= so the frame is
# reproducible; the greeter stays up (the drive types on the serial
# console, which the lock does not capture);
# afterwards tools/wav_check.py --mode mix finds the chime's 1 kHz + 440 Hz
# mix in the recording.  The bar's live values (CPU, network, clock) stay
# under the greeter's opaque full-display layer, so the held frame's
# pixels do not change while the drive runs.
CHIME='audio: boot chime played 100 periods, device completed 100, guest underruns 0,'
case_env() { printf '%s\n' "SERIAL_IN=$W/shell.fifo"; }
qemu_args() {
  printf '%s\n' -device virtio-rng-pci -device virtio-rtc-pci
  store_disk 1
  printf '%s\n' -netdev user,id=n0 -device virtio-net-pci,netdev=n0 \
    -vga none -device virtio-gpu-pci,id=gpu0 \
    -monitor "unix:$W/monitor.sock,server=on,wait=off" \
    -audiodev "wav,id=snd0,path=$W/shell.wav" -device virtio-sound-pci,audiodev=snd0
}
helper() {
  mkfifo "$W/shell.fifo"
  { python3 tools/screendump_check.py desktop "$W/monitor.sock" "$LOG" "$W/screen.ppm" gpu0 \
      --after "$CHIME"
    echo $? > "$W/splash.tmp"; mv "$W/splash.tmp" "$W/splash"; } > "$W/screendump.log" 2>&1 &
  python3 tools/shell_drive.py "$W/shell.fifo" "$LOG" "${CPUS:-4}" --hold "$W/splash" --expect-log "$CHIME"
}
run() {
  [[ -f $PROD_IMAGE ]] || { echo "missing $PROD_IMAGE; run build/build.sh image" >> "$LOG"; return 1; }
  local args
  mapfile -t args < <(qemu_args)
  BOOT_APPEND="${BOOT_APPEND:-} desktop.time=1798761600 tz=CET-1CEST,M3.5.0,M10.5.0/3" \
    boot --exit "$LOG" "$timeout" "$PROD_IMAGE" "${args[@]}"
}
check() {
  helper_wait
  local st=$?
  cat "$W/screendump.log" "$HLOG"
  (( st == 0 )) && [[ $(<"$W/splash") == 0 ]] && python3 tools/wav_check.py --mode mix "$W/shell.wav"
}
