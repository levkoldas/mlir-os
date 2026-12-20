// MPEG-1 video decoder state (guest/media/codec/mpeg1v.mlir and its parts
// mpeg1vlc, mpeg1mb, mpeg1dsp, mpeg1cc): one decoder record, one lookup
// table block per decoder and one slice context per worker group.
module {
  // Pictures with fewer macroblocks than this decode their slices on the
  // calling task only (mpeg1v.mlir, "Slice-parallel decode").
  layout.const @M1V_PAR_MIN_MBS = 96
  // Consecutive B pictures decoded concurrently (mpeg1v.mlir, "B-picture
  // frame threading"), and the frame slots that needs: the two
  // references plus one per batched B picture.
  layout.const @M1V_B_BATCH = 3
  layout.const @M1V_FRAMES = 5

  // Decoded picture: 4:2:0 planes covering whole macroblocks, Y with a
  // stride of mb_width * 16 bytes, Cb and Cr with mb_width * 8.
  layout.struct @m1v_frame expect_size 24 {
    layout.field @y : !llvm.ptr
    layout.field @cb : !llvm.ptr
    layout.field @cr : !llvm.ptr
  }

  // Direct lookup tables for the variable-length codes of ISO/IEC 11172-2
  // Annex B (built by m1v_vlc_build, mpeg1vlc.mlir).  Each entry is
  // len | value << 8 for the code that is a prefix of the table's index
  // (the next L bits of the stream), 0 when no code is.  mbt holds four
  // 64-entry tables, one per picture_coding_type 1..4.  The DCT
  // coefficient table B.5c is two-level: dct1 is indexed by the next 8
  // bits, dct2 by bits 6..15 of the next 16 when the first 6 are zero.
  layout.struct @m1v_vlc expect_size 22016 {
    layout.field @mba : i32 count 2048
    layout.field @mbt : i32 count 256
    layout.field @cbp : i32 count 512
    layout.field @mv : i32 count 1024
    layout.field @dcl : i32 count 128
    layout.field @dcc : i32 count 256
    layout.field @dct1 : i32 count 256
    layout.field @dct2 : i32 count 1024
  }

  // Slice decoding context of one worker group (mpeg1mb.mlir): it decodes
  // the picture's slices first .. last - 1.  The bit reader reads `buf`
  // (len bytes) at bit position `bit`; past `len` it reads zeros.  `err`
  // is sticky: an invalid code or out-of-range value sets it, and the
  // macroblock loop stops at the next macroblock boundary.
  layout.struct @m1v_sctx align 32 {
    // Coefficients of the current block (i32, natural order) and the
    // edge-extended reference patch for motion vectors that reach outside
    // the reference picture (17 x 17 bytes).
    layout.field @blk : i32 count 64
    layout.field @patch : i8 count 289
    layout.field @dec : !llvm.ptr
    layout.field @task : !llvm.ptr
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @bit : i64
    layout.field @end : i64
    layout.field @err : i64
    layout.field @first : i64
    layout.field @last : i64
    // Slice state (2.4.3.4 - 2.4.4): quantiser_scale, the intra DC
    // predictors of Y, Cb and Cr (x 8), past_intra_address, the motion
    // vector predictors (forward x, y, backward x, y, in f_code units
    // before the full_pel shift), the last reconstructed vectors in
    // half-pels and the previous macroblock's type flags.
    layout.field @qs : i64
    layout.field @dc : i64 count 3
    layout.field @pia : i64
    layout.field @pred : i64 count 4
    layout.field @mv : i64 count 4
    layout.field @lastfl : i64
  }

  layout.struct @m1v_dec {
    // Video elementary stream: the input itself, or `own`, the payload of
    // the first video stream demultiplexed from an ISO/IEC 11172-1 system
    // stream.  `pos` is the byte offset of the next start code to parse;
    // `eos` is 1 once the stream is exhausted.
    layout.field @es : !llvm.ptr
    layout.field @es_len : i64
    layout.field @own : !llvm.ptr
    layout.field @pos : i64
    layout.field @eos : i64
    // Sequence header (2.4.2.3).
    layout.field @width : i64
    layout.field @height : i64
    layout.field @mbw : i64
    layout.field @mbh : i64
    layout.field @period_ns : i64
    layout.field @iq : i32 count 64
    layout.field @nq : i32 count 64
    // Group of pictures: display index of temporal_reference 0 of the
    // current GOP and the largest temporal_reference seen in it.
    layout.field @gop_base : i64
    layout.field @gop_max : i64
    // broken_link handling (2.4.3.5): 1 after a GOP header with
    // broken_link set, 2 once that GOP's first reference picture is
    // decoded (B pictures are then dropped: their forward reference is
    // missing), 0 again after the next reference picture.
    layout.field @broken : i64
    // Current picture header (2.4.2.5): picture_coding_type, display
    // index, full_pel and f_code of the forward and backward vectors,
    // and the destination and reference frame slots (-1: none).
    layout.field @ptype : i64
    layout.field @pidx : i64
    layout.field @fpf : i64
    layout.field @ffc : i64
    layout.field @fpb : i64
    layout.field @bfc : i64
    layout.field @cur : i64
    layout.field @rf : i64
    layout.field @rb : i64
    // Reference management: slots of the older (fwd) and newer (bwd)
    // reference pictures; the newer one is `held` (decoded, not yet
    // displayed) with display index held_idx.
    layout.field @fwd : i64
    layout.field @bwd : i64
    layout.field @held : i64
    layout.field @held_idx : i64
    layout.field @frames : @m1v_frame count 5
    // Slices of the current picture: byte offsets of their start codes
    // (at most one per macroblock), and the offset where the picture's
    // data ends.
    layout.field @slices : !llvm.ptr
    layout.field @nslices : i64
    layout.field @pic_end : i64
    // Lookup tables, worker contexts and the colour-conversion scratch
    // row (mpeg1cc.mlir).
    layout.field @vlc : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @nctx : i64
    layout.field @par_mbs : i64
    layout.field @scratch : !llvm.ptr
    // B-picture frame threading: M1V_B_BATCH picture records (copies of
    // this record made at parse time, each with its own contexts from
    // bctx and slice list from bslices), the batch size in use (1: no
    // lookahead; tests set it for a serial reference) and the queue of
    // decoded B pictures not yet returned (records bq_i .. bq_n - 1).
    layout.field @bdec : !llvm.ptr
    layout.field @bctx : !llvm.ptr
    layout.field @bslices : !llvm.ptr
    layout.field @bbatch : i64
    layout.field @bq_i : i64
    layout.field @bq_n : i64
  }
}
