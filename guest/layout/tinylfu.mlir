// TinyLFU frequency sketch records (guest/lib/container/tinylfu.mlir).
module {
  layout.struct @tlfu expect_size 64 {
    layout.field @table : !llvm.ptr     // 64-byte blocks of 8 words of 16 4-bit counters
    layout.field @bmask : i64           // counter blocks - 1 (2^k)
    layout.field @door : !llvm.ptr      // doorkeeper: 512-bit Bloom blocks
    layout.field @dbmask : i64          // doorkeeper blocks - 1 (2^k)
    layout.field @adds : i64            // accesses recorded since the last aging
    layout.field @sample : i64          // aging period W (accesses)
    layout.field @resets : i64          // agings done
    layout.field @words : i64           // u64 words of @table
  }
  // Count-min rows and doorkeeper hash functions.
  layout.const @TLFU_ROWS = 4
  layout.const @TLFU_DOOR_K = 4
  // Saturation value of a 4-bit counter.
  layout.const @TLFU_MAX = 15
}
