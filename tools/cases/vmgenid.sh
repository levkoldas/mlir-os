# VM generation events reseed the random generator (crypto/rng.mlir) across
# a real snapshot restore: the first QEMU runs the suite until
# test_rng_vm_events prints "rng: vm events wait", tools/vmgenid_ctl.py
# saves the VM to a file and quits it; a second QEMU restores the file with
# QEMU's vmgenid device set to guid=auto (a new generation ID, found by the
# guest through its ACPI SSDT, acpi/acpi.mlir) and resumes it
# (PVCLOCK_GUEST_STOPPED), then stops and resumes it once more.  The test
# must see both events and a reseed; the rest of the suite finishes in the
# restored VM.
requires_tests=(test_rng_vm_events)
logs=("$OUT/vmgenid-save.log" "$OUT/vmgenid-restore.log")
vm_args() {
  printf '%s\n' -device virtio-rng-pci -device vmgenid,id=vgid,guid=auto \
    -qmp "unix:$1,server=on,wait=off"
}
run() {
  local a1 a2 h1 h2 st=0
  rm -f "$W/vm.mig" "$W/vmgenid.json"
  mapfile -t a1 < <(vm_args "$W/qmp1.sock")
  mapfile -t a2 < <(vm_args "$W/qmp2.sock")
  python3 tools/vmgenid_ctl.py save "$W/qmp1.sock" "${logs[0]}" "$W/vm.mig" "$W/vmgenid.json" >> "$HLOG" 2>&1 &
  h1=$!
  boot --exit "${logs[0]}" "$timeout" "$IMAGE" "${a1[@]}" || st=1
  wait "$h1" || st=1
  (( st == 0 )) || { echo "vmgenid: save failed" >> "$LOG"; return 1; }
  python3 tools/vmgenid_ctl.py resume "$W/qmp2.sock" "${logs[1]}" "$W/vmgenid.json" >> "$HLOG" 2>&1 &
  h2=$!
  boot "${logs[1]}" "$timeout" "$IMAGE" "${a2[@]}" -incoming "file:$W/vm.mig" || st=1
  wait "$h2" || st=1
  cat "${logs[@]}" > "$LOG"
  (( st == 0 )) && python3 tools/vmgenid_ctl.py --check "$W/vmgenid.json" &&
    grep -aq '^rng: vm generation id at 0x' "${logs[0]}"
}
