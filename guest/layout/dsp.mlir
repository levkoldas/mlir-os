// Signal-processing state records: the drift estimator
// (guest/media/drift.mlir), the lookahead limiter (guest/media/limiter.mlir),
// partitioned convolution (guest/media/convolve.mlir), the sparse FIR
// (guest/media/sparsefir.mlir) and the deadline
// player's drift control (guest/media/mediasched.mlir).
module {
  // Drift estimator: nominal frame period (ns), the last ratio estimate,
  // the first observation's monotonic time (base), the device frames
  // counted so far, the window's point count and the ring slot of its
  // oldest point, and the x span (frames) an estimate needs (5 s of
  // nominal frames).  The ring of
  // DRIFT_WINDOW points (x frames f64, then t ns since base f64) and the
  // hull's DRIFT_WINDOW slot indices follow the header.
  layout.const @DRIFT_WINDOW = 384
  layout.const @DRIFT_MIN_SPAN_S = 5
  layout.struct @au_drift expect_size 64 {
    layout.field @nominal : f64
    layout.field @ratio : f64
    layout.field @base : i64
    layout.field @frames : i64
    layout.field @count : i64
    layout.field @head : i64
    layout.field @min_span : i64
    layout.field @started : i64
  }

  // Limiter: lookahead L frames, ceiling, release step 1 - exp(-1/release),
  // smoothed gain s, Q30 sum of the last L values of s, frames processed,
  // and the monotonic deque's head slot and length.
  layout.struct @au_limiter expect_size 80 {
    layout.field @channels : i64
    layout.field @look : i64
    layout.field @ceiling : f64
    layout.field @release : f64
    layout.field @smooth : f64
    layout.field @sum : i64
    layout.field @frame : i64
    layout.field @dq_head : i64
    layout.field @dq_len : i64
    layout.field @pad : i64
  }

  // Partitioned convolution tail: block size B, partitions P, channels,
  // frames into the current block, delay-line slot of the newest spectrum.
  layout.struct @au_conv expect_size 64 {
    layout.field @block : i64
    layout.field @parts : i64
    layout.field @channels : i64
    layout.field @pos : i64
    layout.field @newest : i64
    layout.field @pad : i64 count 3
  }

  // Sparse FIR: nz taps at flat sample offsets (i32, ascending) with their
  // values (f32) and the sparse positions {0, nz} (i32); the window of
  // span history samples starts at sample `at` of a buffer of span + chunk
  // samples.  pos, crd, val and win are byte offsets from the record.
  layout.struct @au_sfir expect_size 64 {
    layout.field @nz : i64
    layout.field @span : i64
    layout.field @chunk : i64
    layout.field @at : i64
    layout.field @pos : i64
    layout.field @crd : i64
    layout.field @val : i64
    layout.field @win : i64
  }

  // media/mediasched.mlir: the deadline player's drift control.  est is
  // the @au_drift estimator; done the device completions seen; rendered
  // and clip the rendered device frames at the last update and the clip
  // frames consumed at the first; expect the clip frames guest time asked
  // for since then; ppm the last estimate (audio_play_stat 6).
  layout.struct @audio_drift expect_size 64 {
    layout.field @est : !llvm.ptr
    layout.field @done : i64
    layout.field @rendered : i64
    layout.field @clip : i64
    layout.field @expect : f64
    layout.field @ppm : i64
    layout.field @started : i64
    layout.field @pad : i64
  }
}
