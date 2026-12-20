# Fixed-memory configuration: boot argument balloon=off (guest/virtio/
# balloon.mlir).  tools/balloon_ctl.py --off asks for a 768 MiB target
# over QMP; test_balloon_off checks that the bound driver does not follow it
# while it still answers the statistics requests, and the host records that
# query-balloon still reports the full 1 GiB.
requires_tests=(test_balloon_off test_balloon_stats)
boot_args=(balloon=off)
qemu_args() {
  printf '%s\n' -device virtio-balloon-pci,id=bal0,deflate-on-oom=on,guest-stats-polling-interval=1,free-page-reporting=on \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() { python3 tools/balloon_ctl.py --off "$W/qmp.sock" "$LOG" "$W/balloon.json"; }
check() {
  helper_wait && python3 tools/balloon_ctl.py --check-off "$W/balloon.json" &&
    grep -aqx 'virtio-balloon: routine activity off (balloon=off)' "$LOG" &&
    ! grep -aq '^virtio-balloon: reported ' "$LOG"
}
