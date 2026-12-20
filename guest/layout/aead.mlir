// AEAD context of crypto/aead.mlir (algo.aead_init) and the batch
// records of crypto/offload.mlir.
module {
  // crypto/gcm.mlir context: AES key object (248 B) and GHASH H^1..H^8.
  layout.const @GCM_CTX_BYTES = 376
  layout.const @CHACHA_KEY_BYTES = 32
  // Records from this length on skip crypto/gcm.mlir's multi-buffer lanes.
  layout.const @GCM_MB_MAX = 512

  layout.struct @aead_ctx expect_size 440 {
    layout.field @kind : i64            // AeadKind: 0 aes128gcm, 1 aes256gcm, 2 chacha20poly1305
    layout.field @key_len : i64
    // The raw key, for a virtio-crypto session (crypto/offload.mlir).
    layout.field @key : i8 count 32
    // virtio-crypto AEAD sessions (index 0 encrypt, 1 decrypt); -1 none,
    // -2 being created.  Two words keep @state 16-byte aligned.
    layout.field @dev_sess : i64 count 2
    // GCM context, or the ChaCha20-Poly1305 key (the allocation is sized
    // to the kind).
    layout.field @state : i8 count @GCM_CTX_BYTES
  }

  // One message of a batch under nonce and aad; in may equal out.
  //   aead_seal_batch  out = ciphertext || tag of in[0, len)
  //   aead_open_batch  in[0, len) = ciphertext || tag (len >= 16), out =
  //                    the len - 16 plaintext bytes; @status 0 authentic,
  //                    -1 rejected (out not written by the CPU paths,
  //                    wiped by the device path), else the device's errno
  layout.struct @aead_job expect_size 64 {
    layout.field @nonce : i8 count 12
    layout.field @pad0 : i8 count 4
    layout.field @aad : !llvm.ptr
    layout.field @aad_len : i64
    layout.field @in : !llvm.ptr
    layout.field @len : i64
    layout.field @out : !llvm.ptr
    layout.field @status : i64
  }

  // AEAD operations of the cost model: index op * 3 + kind.
  layout.const @AEAD_SEAL = 0
  layout.const @AEAD_OPEN = 1

  // Cost model of crypto/offload.mlir: per path, operation (seal, open)
  // and AEAD kind, the time of one message t = a + b * len / 1024 (a in
  // ns, b in ns per KiB), indexed op * 3 + kind; the device also has a
  // per-request issue cost (an asynchronous batch costs a + n * issue +
  // b * S / queues).  States (per kind, covering both operations): 0 not
  // calibrated, 1 being calibrated, 2 calibrated, 3 path unavailable.
  layout.struct @aead_model expect_size 304 {
    layout.field @cpu_state : i64 count 3
    layout.field @cpu_a : i64 count 6
    layout.field @cpu_b : i64 count 6
    layout.field @dev_state : i64 count 3
    layout.field @dev_a : i64 count 6
    layout.field @dev_b : i64 count 6
    layout.field @dev_issue : i64 count 3   // ns per extra request of a batch
    layout.field @spawn_state : i64
    layout.field @spawn_ns : i64        // one extra task: spawn, start elsewhere, join
    layout.field @workers : i64         // CPUs for the parallel path (cpu_count)
    layout.field @dev_sess_ns : i64     // creating a device session
    layout.field @dev_queues : i64      // virtio-crypto data queues
  }
}
