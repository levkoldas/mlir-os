// Lanczos-3 cover resampler (guest/media/lanczos.mlir): the filter's
// fixed-point precision and one axis's coefficient table.
module {
  // Fractional bits of the integer coefficients (Pillow's PRECISION_BITS
  // = 32 - 8 - 2): taps sum to exactly 1 << LZ_PREC.
  layout.const @LZ_PREC = 22
  layout.const @LZ_LOBES = 3            // Lanczos-a, a = 3
  // Largest image side accepted (keeps every index product in 64 bits
  // and the tables small).
  layout.const @LZ_MAX_SIDE = 32768

  // Coefficients of one axis: destination index i reads count[i]
  // consecutive source samples from start[i] with weights coef[i * k ..].
  layout.struct @lz_axis expect_size 32 {
    layout.field @start : !llvm.ptr     // i64 per destination index
    layout.field @count : !llvm.ptr     // i64 per destination index
    layout.field @coef : !llvm.ptr      // i32, k per destination index
    layout.field @k : i64               // table stride (taps at most)
  }
}
