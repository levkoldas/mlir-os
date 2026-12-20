// IOVA arena records (guest/mm/iova.mlir).
module {
  layout.const @IOVA_LISTS = 64       // power-of-two free lists
  layout.const @IOVA_CLASSES = 6      // cached sizes 2^0 .. 2^5 units
  layout.const @IOVA_MAG = 63         // ranges per magazine
  layout.const @IOVA_DEPOT = 32       // full magazines per depot
  layout.struct @iova_arena expect_size 608 {
    layout.field @lock : i32
    layout.field @base : i64
    layout.field @end : i64
    layout.field @first : !llvm.ptr     // first segment, address order
    layout.field @free_units : i64
    layout.field @hash : !llvm.ptr      // bucket array
    layout.field @hash_mask : i64
    layout.field @hashed : i64          // segments in the hash
    layout.field @caches : !llvm.ptr    // @iova_cache per CPU
    layout.field @depot : !llvm.ptr     // @iova_depot per class
    layout.field @free_segs : i64
    layout.field @lists : !llvm.ptr count 64
    layout.field @pad : i64
  }
  layout.struct @iova_seg expect_size 56 {
    layout.field @start : i64
    layout.field @size : i64
    layout.field @kind : i64            // 0 free, 1 allocated, 2 reserved
    layout.field @aprev : !llvm.ptr     // address order
    layout.field @anext : !llvm.ptr
    layout.field @fprev : !llvm.ptr     // free list
    layout.field @fnext : !llvm.ptr     // free list; hash chain if allocated
  }
  layout.struct @iova_cache expect_size 104 {
    layout.field @lock : i32
    layout.field @mags : @mag_pair count 6
  }
}
