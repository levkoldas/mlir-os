// Codec workspace pool records (guest/lib/compress/codecws.mlir).
module {
  // Workspace kinds: one cached workspace per CPU and kind.
  layout.const @CWS_LZ4 = 0                   // LZ4 match tables (lz4.mlir)
  layout.const @CWS_ZENC = 1                  // Zstandard encoder context and tables (zstdenc.mlir)
  layout.const @CWS_ZDEC = 2                  // Zstandard decoder work area (zstd.mlir)
  layout.const @CWS_DEFLATE = 3
  layout.const @CWS_KINDS = 4
  // Workspaces larger than this go back to the heap instead of the cache.
  layout.const @CWS_KEEP_MAX = 8388608
  // Header in front of every workspace's bytes.
  layout.struct @cws_hdr expect_size 16 {
    layout.field @cap : i64                   // usable bytes after the header
    layout.field @pad : i64
  }
}
