# The same test suite on a CPU model without the optional instruction sets
# (AES-NI, PCLMULQDQ, AVX/AVX2, VAES, VPCLMULQDQ, SHA, BMI2/ADX, ERMS/FSRM
# cleared from CPUID): core/cpufeat.mlir must report none of them and every
# implementation selected by it (crypto/aes.mlir bitsliced AES,
# crypto/clmul.mlir software GHASH/POLYVAL, the scalar SHA-256, ChaCha20,
# BLAKE3 and field arithmetic, the word-at-a-time memory primitives) must
# pass the known-answer tests instead of panicking.
suite=full
requires_tests=(test_aes_fips197_128 test_aes_fips197_256 test_gcm_nist_aes128_block
  test_gcm_nist_aes256_partial test_gcm_long_roundtrip test_gcm_batch_matches_single
  test_gcmsiv_vectors test_sha256_cavp test_chacha_encrypt test_blake3_hash
  test_x25519_rfc7748_vectors test_ed25519_rfc8032_1)
case_env() {
  printf '%s\n' CPU=host,-aes,-pclmulqdq,-avx,-avx2,-vaes,-vpclmulqdq,-sha-ni,-bmi2,-adx,-erms,-fsrm,-avx512f
}
qemu_args() { printf '%s\n' -device virtio-rng-pci; }
check() {
  # CPUF_AESNI|PCLMUL|AVX|AVX2|BMI2|ADX|SHA|ERMS|FSRM|VAES|VPCLMUL = 0xffe
  local m
  m=$(grep -aoE '^cpufeat: 0x[0-9a-f]+' "$LOG" | head -1 | awk '{print $2}')
  [[ -n $m ]] || { echo "missing 'cpufeat: <mask>'"; return 1; }
  (( (m & 0xffe) == 0 )) || { echo "cpufeat mask $m still lists a cleared feature"; return 1; }
}
