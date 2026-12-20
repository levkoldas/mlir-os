// Approximate membership filters: the blocked Bloom filter instance
// (guest/lib/container/bloom.mlir) and the Xor8 filter instance
// (guest/lib/container/xor8filter.mlir).
module {
  // One block is one 64-byte cache line of 512 bits.
  layout.const @BLOOM_BLOCK_BITS = 512
  layout.const @BLOOM_BLOCK_BYTES = 64
  // Smallest block array: one page (the heap returns page-aligned memory
  // for page-sized and larger requests, so every block is line-aligned).
  layout.const @BLOOM_MIN_BLOCKS = 64
  layout.const @BLOOM_MAX_K = 16

  layout.struct @bloom expect_size 40 {
    layout.field @blocks : !llvm.ptr    // nblocks * 64 bytes, page-aligned
    layout.field @nblocks : i64
    layout.field @k : i64               // bits set per key, 1..@BLOOM_MAX_K
    layout.field @n : i64               // bloom_add calls since bloom_new
    layout.field @cap : i64             // keys the filter was sized for
  }

  // Xor8 filter, emitted by r0-gen dnsblock as struct<(i64, i64, ptr)>.
  layout.struct @xor8 expect_size 24 {
    layout.field @seed : i64
    layout.field @block : i64             // fingerprints per third
    layout.field @fp : !llvm.ptr          // 3 * block fingerprint bytes
  }
}
