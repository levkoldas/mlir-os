// render/meter.mlir: the audio meter's state (one instance, allocated by
// meter_start).  @ids are the command ids in the meter's own scene of the
// peak bar and the 31 spectrum segments; the buffers are 512 S16 samples,
// 512 Hann weights (f64) and 512 f32 FFT values followed by the
// transform's work area (fft_r32: 256 complex f32); then the meter's
// scene surface (render/surface.mlir), its scene and the display scale it
// was made at.
module {
  layout.struct @meter expect_size 304 {
    layout.field @ids : i64 count 32
    layout.field @pcm : !llvm.ptr
    layout.field @hann : !llvm.ptr
    layout.field @fft : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @scene : !llvm.ptr
    layout.field @scale : i64
  }
}
