// The subtree job of crypto/blake3.mlir: one half of a subtree hashed by a
// stealable task (b3_subtree_task).
module {
  // Chunks (1 KiB each) a top subtree needs before it is hashed as a tree
  // of tasks (B3_PAR_MIN, measured in crypto/blake3.mlir's header); also
  // ring0-expand-work's cutoff for algo.hash blake3 in a continuation.
  layout.const @B3_PAR_MIN = 256
  layout.struct @b3_job expect_size 48 {
    layout.field @key : !llvm.ptr        // 8 key words
    layout.field @data : !llvm.ptr       // nchunks * 1024 bytes
    layout.field @nchunks : i64          // a power of two >= 2
    layout.field @counter : i64          // chunk counter of the first chunk
    layout.field @mode : i64             // mode flags (KEYED_HASH, DERIVE_KEY_*)
    layout.field @out : !llvm.ptr        // 32-byte chaining value
  }
}
