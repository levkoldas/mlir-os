# tools/balloon_ctl.py drives the target over QMP and migrates the VM to a
# file once to trigger free page hinting (see balloon_test.mlir); the
# guest must report free pages (FREE_PAGE_REPORTING) and answer the hint
# request (FREE_PAGE_HINT, which needs an iothread).  test_balloon_bind_cycle
# runs first: it unbinds the inflated balloon (device_remove) and binds it
# again, so the host-driven tests run on the new binding.
requires_tests=(test_balloon_bind_cycle test_balloon_host test_balloon_free_pages)
# The migration writes up to 1 GiB at the default 128 MiB/s.
timeout=420
qemu_args() {
  printf '%s\n' -object iothread,id=bal_io \
    -device virtio-balloon-pci,id=bal0,deflate-on-oom=on,guest-stats-polling-interval=1,free-page-reporting=on,free-page-hint=on,iothread=bal_io \
    -qmp "unix:$W/qmp.sock,server=on,wait=off"
}
helper() { python3 tools/balloon_ctl.py "$W/qmp.sock" "$LOG" "$W/balloon.json" "$W/migration.bin"; }
check() {
  helper_wait && python3 tools/balloon_ctl.py --check "$W/balloon.json" &&
    grep -aq '^virtio-balloon: reported [1-9][0-9]* pages, total ' "$LOG" &&
    grep -aq '^virtio-balloon: hinted [1-9][0-9]* pages, cmd id ' "$LOG"
}
