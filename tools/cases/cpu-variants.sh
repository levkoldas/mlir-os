# The fat image picks its CPU-variant copy at boot (build.sh, ring0-lower-
# native boot entry): with every x86-64-v3 feature the x86-64-v3 copy runs,
# without AVX2 the x86-64 baseline copy.  Each copy runs the whole test set
# to its verdict; the verdict itself is the base case's job (its timing
# tests are not what this case checks), so a boot counts when it reached a
# TESTS line, and requires_tests must pass in both.  The first boot uses
# the host CPU, which must have the v3 features.  The two boots share
# nothing (own logs, no disks) and run at once (boots=2: tools/verify.sh
# reserves two VMs for the case).
suite=full
requires_tests=(test_rng_dev_read test_aes_fips197_128 test_tls_hs_x25519 test_zstd_roundtrip)
logs=("$W/v3.log" "$W/baseline.log")
boots=2
run() {
  local f v3 base
  for f in avx2 bmi1 bmi2 fma movbe f16c abm xsave; do
    grep -qw "$f" /proc/cpuinfo || { echo "host CPU lacks $f (x86-64-v3)" >> "$W/v3.log"; return 1; }
  done
  CPU=host boot "$W/v3.log" "$timeout" "$IMAGE" -device virtio-rng-pci &
  v3=$!
  CPU=host,-avx2 boot "$W/baseline.log" "$timeout" "$IMAGE" -device virtio-rng-pci &
  base=$!
  # The boots' own verdicts are not this case's (above): wait for both,
  # then require that each reached one.
  wait "$v3"
  wait "$base"
  grep -aq '^TESTS ' "$W/v3.log" && grep -aq '^TESTS ' "$W/baseline.log"
}
check() {
  grep -aqx 'r0: cpu x86-64-v3' "$W/v3.log" || { echo "host boot did not run the v3 copy"; return 1; }
  grep -aqx 'r0: cpu x86-64' "$W/baseline.log" || { echo "boot without AVX2 did not run the baseline copy"; return 1; }
  local t
  for t in "${requires_tests[@]}"; do
    grep -aqx "TEST $t ok" "$W/v3.log" || { echo "$t did not pass on the v3 copy"; return 1; }
    grep -aqx "TEST $t ok" "$W/baseline.log" || { echo "$t did not pass on the baseline copy"; return 1; }
  done
}
