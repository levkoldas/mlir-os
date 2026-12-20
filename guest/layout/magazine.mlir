// Magazine layer (guest/mm/magazine.mlir).
module {
  // Magazine header; `rounds` 8-byte rounds follow it.
  layout.struct @magazine expect_size 16 {
    layout.field @next : !llvm.ptr      // depot list link
    layout.field @count : i64           // rounds held
  }
  // A CPU's loaded and previous magazines for one cache.
  layout.struct @mag_pair expect_size 16 {
    layout.field @loaded : !llvm.ptr
    layout.field @prev : !llvm.ptr
  }
  // Depot of one cache: full and empty magazines, and the backing layer.
  layout.struct @mag_depot align 64 expect_size 128 {
    layout.field @lock : i32
    layout.field @rounds : i64          // magazine capacity
    layout.field @full : !llvm.ptr      // full magazines
    layout.field @empty : !llvm.ptr     // empty magazines
    layout.field @nfull : i64
    layout.field @max_full : i64        // 0: unbounded
    layout.field @refill_n : i64        // rounds per refill; 0: none
    layout.field @ctx : !llvm.ptr       // first two callback arguments
    layout.field @arg : i64
    layout.field @refill : !llvm.ptr    // (ctx, arg, out, n) -> got
    layout.field @spill : !llvm.ptr     // (ctx, arg, rounds, n)
    layout.field @mnew : !llvm.ptr      // (ctx, arg) -> magazine | null
    layout.field @mfree : !llvm.ptr     // (ctx, arg, magazine)
  }
}
