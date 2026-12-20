// Roaring bitmaps of 64-bit keys (guest/lib/container/roaring.mlir).
module {
  // Container kinds (0: empty, dropped from a bitmap).
  layout.const @ROAR_ARRAY = 1
  layout.const @ROAR_BITMAP = 2
  layout.const @ROAR_RUN = 3
  // An array container holds at most this many values, more become a
  // bitmap container of 1024 words (8 KiB).
  layout.const @ROAR_ARRAY_MAX = 4096
  layout.const @ROAR_WORDS = 1024

  // A bitmap: n containers in ascending key order; keys[i] holds bits
  // 63..16 of container i's values (shifted down by 16).
  layout.struct @roaring expect_size 24 {
    layout.field @n : i64
    layout.field @keys : !llvm.ptr
    layout.field @conts : !llvm.ptr
  }
  // One container of the low 16 bits: an array (sorted u16[card]), a
  // bitmap (u64[1024]) or runs (u16 pairs start, length - 1, ascending,
  // separated by gaps; len = number of runs).
  layout.struct @rcont expect_size 32 {
    layout.field @kind : i64
    layout.field @card : i64
    layout.field @len : i64
    layout.field @data : !llvm.ptr
  }
}
