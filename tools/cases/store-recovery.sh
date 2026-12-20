# Boot 1 finds the 256 MiB disk "r0recov" blank and writes 10000 objects, a
# shard snapshot and 100 object snapshots each followed by an overwrite;
# boot 2 verifies every id and byte, every snapshot's bytes and the extent
# refcounts, then deletes and sweeps the snapshots (the guest test reads
# its phase from the disk).
requires_tests=(test_store_recovery)
timeout=600
logs=("$OUT/store-recovery-1.log" "$OUT/store-recovery-2.log")
qemu_args() {
  printf '%s\n' -device virtio-rng-pci
  store_disk 4
  disk_drive "$W/recov.img" d1
  printf '%s\n' -device "virtio-blk-pci,drive=d1,serial=r0recov,num-queues=4"
}
run() {
  truncate -s 256M "$W/recov.img"
  local args
  mapfile -t args < <(qemu_args)
  boot "${logs[0]}" "$timeout" "$IMAGE" "${args[@]}" &&
    grep -aq '^STORE RECOVERY PHASE1 n=10000' "${logs[0]}" &&
    grep -aq '^STORE RECOVERY SNAPSHOTS taken=101' "${logs[0]}" &&
    boot "${logs[1]}" "$timeout" "$IMAGE" "${args[@]}" &&
    grep -aq '^STORE RECOVERY PHASE2 verified=10000' "${logs[1]}" &&
    grep -aq '^STORE RECOVERY SNAPSHOTS verified=101 refs=ok' "${logs[1]}"
}
