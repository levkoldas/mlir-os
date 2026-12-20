// AES-GCM-SIV context of crypto/gcmsiv.mlir: the expanded key-generating
// key, an aes.mlir key object (round keys 240 B + Nr 8 B), and the
// parallel chunk size.
module {
  layout.const @GCMSIV_CTX_BYTES = 248
  // Parallel chunk of gcmsiv_seal / gcmsiv_open (bytes, a multiple of 16):
  // the parallel audit's threshold (A10) for a stealable unit.
  layout.const @GCMSIV_CHUNK = 131072
}
