// Inline tiny map (guest/lib/container/tinymap.mlir).
module {
  layout.const @TM_INLINE = 8    // entries held inside the instance
  layout.const @TM_SCAN = 32     // above this many entries a Swiss index answers lookups

  // u64 -> u64 map.  A zeroed instance is an empty map.  keys/vals are
  // null while the entries fit ikeys/ivals; index is null while lookups
  // scan the keys.
  layout.struct @tinymap expect_size 168 {
    layout.field @n : i64
    layout.field @cap : i64            // heap capacity (0 while inline)
    layout.field @keys : !llvm.ptr
    layout.field @vals : !llvm.ptr
    layout.field @index : !llvm.ptr    // hm: key -> position
    layout.field @ikeys : i64 count @TM_INLINE
    layout.field @ivals : i64 count @TM_INLINE
  }
}
