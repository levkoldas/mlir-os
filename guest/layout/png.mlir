module {
  // Rows per block of the unfilter / conversion pipeline (@emit): small
  // enough that the conversion of the last block, the only part not
  // overlapped with unfiltering, is short; large enough that a block's
  // parallel conversion amortises its fork and join.
  layout.const @PNG_PIPE_ROWS = 32

  layout.struct @png_idat expect_size 40 {
    layout.field @data : !llvm.ptr
    layout.field @len : i64
    layout.field @raw : i64
    layout.field @adler : i32
    layout.field @crc : i32
    layout.field @at : i64
  }
}
