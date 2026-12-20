// media/mediasched.mlir: graph swap records and the boot chime's queue
// depth.
module {
  // Device periods (20 ms) the boot chime keeps queued (media/
  // mediasched.mlir header: host stalls up to 320 ms do not run it dry).
  layout.const @CHIME_DEPTH = 16
  // A clip replacement prepared by audio_graph_set_clip: the clip, its
  // resampler and the audio.sdf mode it needs.  The period step that
  // installs it swaps in these nodes and leaves the replaced ones here,
  // pushed on the graph's @retired list through @next, for the next
  // audio_graph_set_clip or audio_graph_free to release.
  // @carry: the new clip continues the old one's material (state carried
  // at install); @hist: its resampler's history buffer for that.
  layout.struct @audio_swap expect_size 48 {
    layout.field @clip : !llvm.ptr
    layout.field @resampler : !llvm.ptr
    layout.field @mode : i64
    layout.field @next : !llvm.ptr
    layout.field @carry : i64
    layout.field @hist : !llvm.ptr
  }
}
