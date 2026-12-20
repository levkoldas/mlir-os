// Decoded image cache records (guest/media/imgcache.mlir).
module {
  layout.const @IMGC_BYTES = 33554432    // pixels kept (32 MiB)
  layout.const @IMGC_FIFO = 256          // a power of two
  // Entry: a GRP_ASSET block, the pixels after the header.
  layout.struct @imgc_ent expect_size 128 {
    layout.field @node : @lfh_node      // key: hash of (id, w, h)
    layout.field @refs : i64            // the set's + every holder's
    layout.field @id : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @bytes : i64           // pixel bytes
    layout.field @pad : i64 count 3
  }
  layout.struct @imgc expect_size 4160 {
    layout.field @set : !llvm.ptr       // lib/container/lfhash.mlir
    layout.field @lock : i32            // fifo, listed, set creation
    layout.field @pad0 : i32
    layout.field @listed : i64          // pixel bytes of listed entries
    layout.field @hits : i64
    layout.field @misses : i64
    layout.field @evicted : i64
    layout.field @head : i64            // fifo: insertion order
    layout.field @tail : i64
    layout.field @fifo : i64 count 512  // (key, bytes) pairs
  }
}
