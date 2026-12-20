// JPEG decoder state (guest/media/codec/jpeg.mlir): one heap allocation per
// decode call holding the tables of ITU-T T.81 Annex B, the frame's
// components, the calling task's entropy decoder (@jpeg_rd,
// guest/layout/jpegpar.mlir) and the output.  Band tasks only read it.
module {
  // Huffman table (T.81 Annex C; decoding tables of F.2.2.3): maxcode[l]
  // (-1 when no code has length l; maxcode[17] is a sentinel above every
  // code), valptr[l] and mincode[l] for code lengths 1..16, the HUFFVAL
  // symbols in code order and the 8-bit lookahead table (entry p: code
  // length << 8 | symbol of the code the bits p start with, 0 when longer
  // than 8 bits).  `present` is 1 once a DHT has defined it.
  layout.struct @jpeg_huff expect_size 984 {
    layout.field @maxcode : i32 count 18
    layout.field @valptr : i32 count 17
    layout.field @mincode : i32 count 17
    layout.field @vals : i8 count 256
    layout.field @look : i16 count 256
    layout.field @present : i64
  }

  // Frame component (B.2.2) and its scan tables.  Coefficients are i16,
  // 64 per block in natural (row-major) order, for a bw x bh block grid that
  // covers whole MCUs, allocated (zeroed) by the first scan that stores
  // them (progressive frames, and sequential ones reconstructed after the
  // scans); cw x ch is the component's sample size (ceil(X * h / hmax) x
  // ceil(Y * v / vmax), A.1.1); plane holds the inverse-transformed samples,
  // bw * 8 per row.
  layout.struct @jpeg_comp expect_size 128 {
    layout.field @id : i64
    layout.field @h : i64
    layout.field @v : i64
    layout.field @tq : i64
    layout.field @td : i64
    layout.field @ta : i64
    layout.field @bw : i64
    layout.field @bh : i64
    layout.field @cw : i64
    layout.field @ch : i64
    layout.field @coef : !llvm.ptr
    layout.field @plane : !llvm.ptr
    layout.field @pad : i64 count 4
  }

  // Private to its module (allocated by layout.size, accessed only by
  // field), so its field order is the one ring0-lower-layout prices
  // cheapest against the access plan (repr "auto", spec 23.4).
  layout.struct @jpeg_dec repr "auto" {
    // Input and the marker parser's position; `rd` decodes the scans on
    // the calling task (band tasks have their own, jpeg_band::@rd).
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @pos : i64
    layout.field @rd : @jpeg_rd
    // Frame header (B.2.2).
    layout.field @frame : i64
    layout.field @progressive : i64
    layout.field @width : i64
    layout.field @height : i64
    layout.field @ncomp : i64
    layout.field @hmax : i64
    layout.field @vmax : i64
    layout.field @mcux : i64
    layout.field @mcuy : i64
    layout.field @restart : i64
    // Current scan (B.2.3): component indices, spectral selection and
    // successive approximation.
    layout.field @ns : i64
    layout.field @scomp : i64 count 4
    layout.field @ss : i64
    layout.field @se : i64
    layout.field @ah : i64
    layout.field @al : i64
    // JFIF APP0 (T.871 10.1) and Adobe APP14 colour transform.
    layout.field @jfif : i64
    layout.field @units : i64
    layout.field @xdensity : i64
    layout.field @ydensity : i64
    layout.field @adobe : i64
    // Output (jpeg.mlir "Pipeline"): the destination, its size dw x dh
    // (area-scaled when it differs from the frame's), the task limit (0:
    // one per CPU), and `done` once the whole frame has been emitted.
    // `planar` (an @ycbcr, layout/ycbcr.mlir) receives the visible
    // component samples instead of colour-converted words (dst unused).
    layout.field @dst : !llvm.ptr
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @tasks : i64
    layout.field @done : i64
    // Progress (jpeg_decode_hook): hook(ctx, y0, y1) after a band's own
    // destination rows [y0, y1) are final; nonzero sets `cancelled`, and
    // bands not yet started then end with -ECANCELED.
    layout.field @hook : !llvm.ptr
    layout.field @hook_ctx : !llvm.ptr
    layout.field @cancelled : i64
    layout.field @planar : !llvm.ptr
    // Progressive scans (jpeg.mlir "Pipeline"): `swidth` the scan
    // decoding width chosen at the frame's first scan (0 before it; 1
    // decodes every scan at its SOS), `sdag` the pending scans when wider
    // (an @jpeg_sdag, layout/jpegpar.mlir; null until the first).
    layout.field @swidth : i64
    layout.field @sdag : !llvm.ptr
    // Tables: quantisation in natural order (B.2.4.1), DC then AC Huffman
    // tables 0..3 (B.2.4.2), components.
    layout.field @qt : i32 count 256
    layout.field @huff : @jpeg_huff count 8
    layout.field @comps : @jpeg_comp count 4
  }
}
