# QEMU's virtio-crypto with the builtin back-end: CIPHER only in practice,
# no AEAD, one data queue (the builtin back-end supports no more; the
# vcrypto-aead case's back-end has four).  The back-end advertises HASH
# (SHA-1) and MAC (no algorithm), which QEMU's front end refuses, and
# AKCIPHER only when QEMU has an RSA implementation (this one has none).
# test_vcrypto_rebind unbinds the device (device_remove) and binds it again.
requires_tests=(test_vcrypto_rebind test_vcrypto_aes_cbc test_vcrypto_capabilities test_vcrypto_mq
  test_vcrypto_hash test_vcrypto_mac test_vcrypto_akcipher test_cmd_vcrypto_refused)
qemu_args() {
  printf '%s\n' -object cryptodev-backend-builtin,id=crypto0 \
    -device virtio-crypto-pci,cryptodev=crypto0
}
check() {
  grep -aq '^vcrypto: ok' "$LOG" && grep -aq '^vcrypto: no aead service' "$LOG" &&
    grep -aq '^vcrypto mq: queues 1 ' "$LOG" &&
    grep -aq '^vcrypto: hash refused by device' "$LOG" &&
    grep -aq '^vcrypto: no mac algorithms' "$LOG" &&
    grep -aq '^vcrypto: no akcipher service' "$LOG"
}
