// FLAC decoder and encoder state (guest/media/codec/flac.mlir,
// flacframe.mlir, flacenc.mlir; RFC 9639).
module {
  // Streaming decoder over a complete in-memory FLAC stream.  STREAMINFO
  // values: rate, channels, bps, total (0 = unknown), minblk, maxblk.
  // pos: byte offset of the next frame; done: frames decoded so far;
  // samples: channels x maxblk i64 (channel c at c * maxblk) holding the
  // current block of blen frames, of which boff were returned; pack:
  // maxblk * channels * 4 bytes for the MD5 input.  state: 0 decoding,
  // 1 at the end, or the -errno every further read returns.  md5state:
  // 0 pending, 1 verified, 2 STREAMINFO holds no MD5, -1 mismatch.
  layout.struct @flac_dec {
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @pos : i64
    layout.field @rate : i64
    layout.field @channels : i64
    layout.field @bps : i64
    layout.field @total : i64
    layout.field @minblk : i64
    layout.field @maxblk : i64
    layout.field @done : i64
    layout.field @samples : !llvm.ptr
    layout.field @blen : i64
    layout.field @boff : i64
    layout.field @pack : !llvm.ptr
    layout.field @state : i64
    layout.field @md5state : i64
    layout.field @md5want : i8 count 16
    layout.field @md5 : @md5_ctx
  }

  // One encoded subframe candidate (flacenc.mlir).  bits: exact size in
  // bits; type 0 CONSTANT, 1 VERBATIM, 2 FIXED, 3 LPC; wasted: wasted bits;
  // sbps: sample size after removing them; order, prec (coefficient
  // precision), shift and coef: the predictor; porder and rice2 (0: 4-bit
  // Rice parameters, 1: 5-bit) the residual coding, param[p] the Rice
  // parameter of partition p or 64 + raw width for an escaped partition.
  // res: block-size i32 values written for the subframe: the constant
  // (CONSTANT), the samples (VERBATIM), or the warm-up samples followed by
  // the residual (FIXED, LPC).
  layout.struct @fe_sub {
    layout.field @bits : i64
    layout.field @type : i64
    layout.field @wasted : i64
    layout.field @sbps : i64
    layout.field @order : i64
    layout.field @prec : i64
    layout.field @shift : i64
    layout.field @porder : i64
    layout.field @rice2 : i64
    layout.field @res : !llvm.ptr
    layout.field @coef : i32 count 32
    layout.field @param : i16 count 256
  }

  // FLAC encoder state for one flac_encode call.  Level parameters: bs
  // (block size), maxlpc, maxporder, nwin (apodization windows), exh
  // (exhaustive model search), psearch (coefficient precision search),
  // ms (stereo decorrelation search).  sig: up to 8 signals of bs i32
  // (channels, or L, R, M, S for stereo); xs: one signal without its
  // wasted bits; win: nwin windows of wlen f64; wd: windowed signal; autoc,
  // lp (row o: the order o + 1 predictor), err (Levinson prediction error
  // per order): LPC analysis; sums / maxu: per-partition sum and maximum of
  // the folded residual; tparam: parameters of the partition order being
  // costed; subs[0..8): the best subframe per signal, subs[8] the
  // candidate.  Bit writer: out[pos..) up to cap (pos keeps counting past
  // cap; the caller then fails), acc holding nacc < 8 pending bits.
  layout.struct @flac_enc {
    layout.field @bs : i64
    layout.field @maxlpc : i64
    layout.field @maxporder : i64
    layout.field @nwin : i64
    layout.field @exh : i64
    layout.field @psearch : i64
    layout.field @ms : i64
    layout.field @channels : i64
    layout.field @rate : i64
    layout.field @wlen : i64
    layout.field @sig : !llvm.ptr
    layout.field @xs : !llvm.ptr
    layout.field @win : !llvm.ptr
    layout.field @wd : !llvm.ptr
    layout.field @autoc : f64 count 33
    layout.field @lp : f64 count 1024
    layout.field @err : f64 count 32
    layout.field @sums : i64 count 256
    layout.field @maxu : i64 count 256
    layout.field @tparam : i16 count 256
    layout.field @subs : !llvm.ptr count 9
    layout.field @out : !llvm.ptr
    layout.field @cap : i64
    layout.field @pos : i64
    layout.field @acc : i64
    layout.field @nacc : i64
  }
}
