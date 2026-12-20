// Segment accounting and allocation records (guest/store/segacct.mlir,
// guest/store/segalloc.mlir, guest/store/mres.mlir).
module {
  // Per-store segment accounting (@store::@segacct), under the segment lock.
  layout.struct @segacct expect_size 24 {
    layout.field @roots : !llvm.ptr     // @SEG_BINS pairing-heap roots (segment, -1 none)
    layout.field @binned : i64          // segments in the victim bins
    layout.field @free_bytes : i64      // free bytes of the binned segments (read without the lock)
  }
  // Victim bins: by free bytes f of a sealed segment, 4 per octave:
  // bin = 4 floor(log2 f) + the two bits below the leading one.
  layout.const @SEG_BINS = 92
  // @seg::@bin: bin + 1 (0: not binned) in bits 0-7.
  layout.const @SEGB_BIN_MASK = 255

  // Segment allocation (@store::@segalloc), under the segment lock.  Free
  // segments sit either in the shared pool (a set bit of @map) or in one
  // shard's cache (@shard::@segcache, at most @SEG_BATCH); @store::
  // @free_segs counts both.
  layout.const @SEG_BATCH = 4
  layout.struct @segalloc expect_size 48 {
    layout.field @map : !llvm.ptr       // bit i: segment i free in the pool
    layout.field @words : i64           // 64-bit words of @map
    layout.field @cached : i64          // free segments held in shard caches
    layout.field @reserve : i64         // free segments writers leave for relocation
    layout.field @refills : i64         // batched refills of a shard cache
    layout.field @steals : i64          // segments taken from another shard's cache
  }

  // Memory reserve of the cleaner (@store::@mres, store/mres.mlir): at
  // most @MRES_MAX stored-extent buffers of @CHUNK_MAX + @SEAL_OVERHEAD
  // bytes, the buffers of every relocation read.
  layout.const @MRES_MAX = 32
  layout.struct @mres expect_size 592 {
    layout.field @lock : i64
    layout.field @cap : i64             // buffers owned by the reserve
    layout.field @nfree : i64           // buffers in @free[0, nfree)
    layout.field @bsize : i64           // bytes per buffer
    layout.field @uses : i64            // buffers handed out
    layout.field @waits : i64           // takers that waited for a buffer
    layout.field @free : !llvm.ptr count @MRES_MAX
    layout.field @all : !llvm.ptr count @MRES_MAX   // every buffer (ownership test)
    layout.field @wait : @wait          // signalled when a buffer returns
  }
}
