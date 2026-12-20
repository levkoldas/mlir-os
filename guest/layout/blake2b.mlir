// BLAKE2b hashing state of crypto/blake2b.mlir (RFC 7693 §3.3): the
// chaining value, the byte counter, the held-back block and the digest
// length.
module {
  layout.struct @blake2b_ctx expect_size 216 {
    layout.field @h : i64 count 8        // chaining value
    layout.field @t : i64                // bytes compressed (RFC t, low word)
    layout.field @buf : i8 count 128     // pending bytes; the last block stays here until final
    layout.field @n : i64                // bytes in @buf (0..128)
    layout.field @outlen : i64           // digest bytes (1..64)
  }
}
