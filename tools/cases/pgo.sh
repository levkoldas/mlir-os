# The profile-guided, BOLT-rewritten test image of `build/build.sh pgo`
# (build/out/pgo/test/os.elf) boots the base test set, sharded like base
# (shard=1: concurrent boots, LOG their concatenation), and the pipeline
# really ran: a merged profile with counts, and BOLT applied to the copy
# that was sampled (its .note.bolt_info, and the profile it reports).
# Without that image (build.sh pgo not run: a plain build makes no PGO
# image) the case is SKIPPED with that reason, like a missing host
# prerequisite: an ordinary verify run reports it as not run, never as a
# pass; run `build/build.sh pgo` first to check the pipeline.  The same case
# definition on the plain test image (2026-12-18, loaded 20-CPU host):
# 78.9-97.5 s wall in K = 2 shards (--jobs 2) against 124.6-153.2 s
# unsharded (--jobs 1), two rounds each.
suite=full
pgo_dir=build/out/pgo
image=$pgo_dir/test/os.elf
tests_of=base
shard=1
requires_host() {
  [[ -f $image ]] || { echo "no PGO image $image: run build/build.sh pgo first"; return 1; }
}
requires_tests=(test_rng_dev_read test_serial_irq_putc test_irq_shell test_cmd_dev_absent test_serial_stress)
timeout=300
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() {
  local tc=toolchain/mlir/bin v sampled elf
  grep -q 'Total functions: [1-9]' "$pgo_dir/profile.summary" || { echo "no profile summary"; return 1; }
  grep -q 'Maximum function count: [1-9]' "$pgo_dir/profile.summary" || { echo "profile has no counts"; return 1; }
  for elf in "$pgo_dir/test/os.elf" "$pgo_dir/os.elf"; do
    sampled=0
    for v in x86-64 x86-64-v3; do
      [[ -s $elf.$v.fdata ]] || continue
      sampled=1
      "$tc/llvm-readelf" -S "$elf.$v" | grep '\.note\.bolt_info' > /dev/null || { echo "$elf.$v not rewritten by BOLT"; return 1; }
      grep -Eq '^BOLT-INFO: [1-9][0-9]* out of .* have non-empty execution profile' "$elf.$v.bolt.log" || { echo "$elf.$v: BOLT saw no profile"; return 1; }
    done
    (( sampled )) || { echo "$elf: no variant was sampled"; return 1; }
  done
  python3 tools/frame_verify.py "$LOG" || return 1
  python3 tools/serial_stress_check.py "$LOG" || return 1
}
