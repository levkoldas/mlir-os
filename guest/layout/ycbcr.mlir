// A Y'CbCr picture's planes (media/yuv.mlir): 8-bit samples, the chroma
// planes subsampled by sx horizontally and sy vertically (1 or 2 each;
// cw = ceil(w / sx) x ch = ceil(h / sy) samples), each chroma sample
// sited at the centre of its sx x sy luma block (JFIF / ITU-T T.871 and
// MPEG-1, ISO/IEC 11172-2 2.4.1).  Rows are ys (luma) and cs (chroma)
// bytes apart.  @range names the quantisation and matrix: YCBCR_FULL
// (JFIF: BT.601 coefficients over the full 0..255 range, T.871 7) or
// YCBCR_STUDIO (BT.601-7 limited range: Y' 16..235, Cb/Cr 16..240; the
// MPEG-1 decoder's).
module {
  layout.const @YCBCR_FULL = 0
  layout.const @YCBCR_STUDIO = 1
  layout.struct @ycbcr expect_size 96 {
    layout.field @y : !llvm.ptr
    layout.field @cb : !llvm.ptr
    layout.field @cr : !llvm.ptr
    layout.field @ys : i64
    layout.field @cs : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @cw : i64
    layout.field @ch : i64
    layout.field @sx : i64
    layout.field @sy : i64
    layout.field @range : i64
  }
}
