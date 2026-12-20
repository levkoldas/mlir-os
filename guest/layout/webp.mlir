// WebP lossless decoder state (guest/media/codec/webp.mlir).
module {
  // Skewed tile size of the parallel inverse predictor (webp.mlir
  // @undo_predict): rows and columns per tile.
  layout.const @WEBP_PRED_ROWS = 32
  layout.const @WEBP_PRED_COLS = 512
  // LSB-first bit reader over the VP8L bitstream (RFC 9649 3.3): `bits`
  // holds `nbits` unread bits in its low end; `eof` is set once a read
  // needed bytes past the end.
  layout.struct @vp8l_dec expect_size 48 {
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @pos : i64
    layout.field @bits : i64
    layout.field @nbits : i64
    layout.field @eof : i64
  }

  // Canonical prefix code (RFC 9649 3.7.2.1): `single` >= 0 is the symbol of
  // a zero-length code; otherwise count[l] codes of length l (1..15) and
  // the symbols sorted by (length, value).
  layout.struct @vp8l_code expect_size 80 {
    layout.field @single : i64
    layout.field @count : i32 count 16
    layout.field @syms : !llvm.ptr
  }
}
