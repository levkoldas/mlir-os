// Master output gain (guest/media/volume.mlir): the ramp state of one
// playback stream (@snd_stream::@gain, guest/layout/snd.mlir).  Gains are
// Q30 fixed point: AU_UNITY is 1.0.
module {
  layout.const @AU_UNITY = 1073741824
  layout.const @AU_RAMP_DIV = 100       // ramp length: rate / 100 frames (10 ms)

  layout.struct @au_gain expect_size 40 {
    layout.field @cur : i64             // gain of the last frame written
    layout.field @target : i64          // gain the ramp ends at
    layout.field @step : i64            // added per frame while ramping
    layout.field @left : i64            // frames left in the ramp
    layout.field @ramp : i64            // ramp length in frames
  }
}
