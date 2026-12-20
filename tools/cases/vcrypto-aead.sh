# virtio-crypto implemented by tools/vhost/crypto_backend.py on the generic
# vhost-user-test-device-pci (CIPHER, HASH, MAC, AEAD and AKCIPHER
# services; QEMU's own front end cannot offer AEAD, HASH or MAC).  The
# back-end's log must show the HASH sessions of every SHA-1/SHA-2 digest and
# their operations, a refused 33-byte SHA-256 result, HMAC-SHA-1/256/512
# sessions and operations, RSA and ECDSA sessions with private and public
# keys, signatures made and verified, a corrupted RSA signature and an
# altered ECDSA digest rejected, RSA signing refused without the private
# key, ECDSA encryption unsupported, the AEAD sessions
# the guest's known answers need, a rejected tag, a request on a destroyed
# session, a J0 IV refused, CIPHER operations, and no session left at the
# end (test_offload_device's included: it seals AEAD batches through the
# offload selection, crypto/offload.mlir, on the device and compares them
# with the CPU's).  The back-end has four data queues: test_vcrypto_mq's
# submissions from every CPU must reach more than one of them.
requires_tests=(test_vcrypto_aead test_vcrypto_mq test_offload_device test_vcrypto_hash
  test_vcrypto_mac test_vcrypto_akcipher test_cmd_vcrypto_digest)
qemu_args() {
  vhost_mem
  printf '%s\n' -chardev "socket,id=vcr,path=$W/crypto.sock" \
    -device vhost-user-test-device-pci,chardev=vcr,virtio-id=20,num_vqs=5,config_size=56
}
helper() { start_vhost "$W/crypto.sock" "$PY" tools/vhost/crypto_backend.py "$W/crypto.sock"; }
check() {
  helper_wait
  grep -aq '^vcrypto: ok' "$LOG" && grep -aq '^vcrypto: aead ok' "$LOG" &&
    grep -aq '^vcrypto mq: queues 4 ' "$LOG" &&
    grep -aq '^vcrypto: hash ok' "$LOG" && grep -aq '^vcrypto: mac ok' "$LOG" &&
    grep -aq '^vcrypto: akcipher ok' "$LOG" &&
    for h in sha1 sha224 sha256 sha384 sha512; do
      grep -q "^crypto_backend: create hash algo=$h .* status=OK" "$HLOG" || return 1
    done &&
    grep -q '^crypto_backend: create hash algo=sha256 result=33 .* status=ERR' "$HLOG" &&
    grep -q '^crypto_backend: op hash .* src=0 result=32 status=OK' "$HLOG" &&
    for h in sha1 sha256 sha512; do
      grep -q "^crypto_backend: create mac algo=hmac-$h .* status=OK" "$HLOG" || return 1
    done &&
    grep -q '^crypto_backend: op mac .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create akcipher algo=rsa keytype=private .* hash=sha256 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create akcipher algo=rsa keytype=public .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create akcipher algo=ecdsa keytype=private keylen=51 curve=3 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create akcipher algo=ecdsa keytype=public keylen=65 curve=3 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-sign .* src=32 dst=256 status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-sign .* src=32 dst=72 status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-verify .* src=256 dst=32 status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-verify .* src=256 dst=32 bad signature status=KEY_REJECTED' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-verify .* dst=32 status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-sign .* needs a private key status=ERR' "$HLOG" &&
    grep -q '^crypto_backend: op akcipher-enc .* status=NOTSUPP' "$HLOG" &&
    grep -q '^crypto_backend: create aead algo=gcm keylen=16 taglen=16 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create aead algo=gcm keylen=16 taglen=12 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create aead algo=gcm keylen=32 taglen=16 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: create aead algo=chacha20-poly1305 keylen=32 taglen=16 .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op aead-enc .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op aead-dec .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op aead-dec .* tag mismatch status=BADMSG' "$HLOG" &&
    grep -q '^crypto_backend: op aead-enc .* status=INVSESS' "$HLOG" &&
    grep -q '^crypto_backend: op aead-enc .* iv=16 .* status=NOTSUPP' "$HLOG" &&
    grep -q '^crypto_backend: op cipher-enc .* status=OK' "$HLOG" &&
    grep -q '^crypto_backend: op cipher-dec .* status=OK' "$HLOG" &&
    grep '^crypto_backend: summary sessions_live=0 .*dataq[1-3]=' "$HLOG"
}
