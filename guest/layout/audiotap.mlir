// media/sink.mlir: the output tap the audio meter reads (one instance,
// made on first use).  The history follows the header: the mono S16 ring
// of 8192 samples, then the segment tree of the per-frame peaks
// (16384 i64 words, lib/container/segmax.mlir).  @scratch is the
// per-frame peak buffer of one sink period (@scratch_cap frames).  The
// wait object (sched/wait.mlir, 32 B) is opaque storage here.
module {
  layout.struct @audio_tap expect_size 80 {
    layout.field @lock : i64
    layout.field @total : i64
    layout.field @pos : i64
    layout.field @scratch : !llvm.ptr
    layout.field @scratch_cap : i64
    layout.field @wait : i64 count 4
    layout.field @pad : i64
  }
}
