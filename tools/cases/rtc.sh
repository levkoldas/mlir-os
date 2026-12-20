# virtio-rtc with VIRTIO_RTC_F_ALARM: QEMU's vhost-user-rtc-pci (its
# built-in virtio-rtc-pci, in the devices case, offers no alarm) served by
# tools/vhost/rtc_backend.py (one UTC clock: the host's CLOCK_REALTIME).
# The guest sets an alarm 200 ms ahead and one already due, then disables
# the alarm; the shell's `rtc alarm 1` (test_cmd_rtc) sets a third one.
# The back-end's log must show the negotiated alarm feature, a first
# expiration less than 2 ms after its time, the device test's refused
# clock id, the disable, and the three expirations delivered with none
# left.
requires_tests=(test_rtc_alarm test_rtcio_device test_rtcio_slew test_cmd_rtc)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vrtc,path=$W/rtc.sock" \
    -device vhost-user-rtc-pci,chardev=vrtc
}
helper() { start_vhost "$W/rtc.sock" python3 tools/vhost/rtc_backend.py "$W/rtc.sock"; }
check() {
  helper_wait
  local late
  late=$(sed -n 's/^rtc_backend: alarm fired clock=0 at=[0-9]* late_ns=\([0-9]*\)$/\1/p' "$HLOG" | head -n 1)
  grep -aq '^virtio-rtc: clocks 1, utc clock 0, alarm' "$LOG" &&
    grep -aq '^rtc: alarm ok' "$LOG" &&
    grep -q '^rtc_backend: features alarm=1' "$HLOG" &&
    [[ -n $late ]] && ((late < 2000000)) &&
    grep -q '^rtc_backend: req READ clock=1 status=ENODEV' "$HLOG" &&
    grep -q '^rtc_backend: alarm enabled clock=0 on=0' "$HLOG" &&
    grep -Eq '^rtc_backend: summary requests=[0-9]+ errors=[0-9]+ fired=3 notified=3 pending=0$' "$HLOG"
}
