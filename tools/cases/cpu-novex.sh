# The test suite on a CPU with AES-NI, PCLMULQDQ and SHA but without the
# VEX-encoded vector sets (AVX, AVX2, VAES, VPCLMULQDQ): the 128-bit
# AES-NI/PCLMULQDQ paths and the SSE/scalar fallbacks selected by
# core/cpufeat.mlir must pass the known-answer tests.
suite=full
requires_tests=(test_aes_fips197_128 test_gcm_nist_aes128_block test_gcm_long_roundtrip
  test_gcm_batch_matches_single test_sha256_cavp test_chacha_encrypt test_blake3_hash)
case_env() {
  printf '%s\n' CPU=host,-avx,-avx2,-vaes,-vpclmulqdq,-avx512f
}
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() {
  # CPUF_AVX|AVX2|VAES|VPCLMUL = 0xc18 clear, AESNI|PCLMUL = 0x6 set
  local m
  m=$(grep -aoE '^cpufeat: 0x[0-9a-f]+' "$LOG" | head -1 | awk '{print $2}')
  [[ -n $m ]] || { echo "missing 'cpufeat: <mask>'"; return 1; }
  (( (m & 0xc18) == 0 && (m & 0x6) == 0x6 )) || { echo "cpufeat mask $m"; return 1; }
}
