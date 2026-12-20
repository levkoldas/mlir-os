// Wallpaper (guest/desktop/wallpaper.mlir): the procedural "Still Water"
// image's parameters and the module's state.
module {
  // The height field is computed at 1 / WALL_FIELD_DIV of the display in
  // each axis, then upsampled bilinearly: its finest detail, the ripple
  // rings where they crowd toward the horizon, is still about 7 field
  // pixels per period at 4.
  layout.const @WALL_FIELD_DIV = 4
  // Height to colour: h / 128 times 2^(15 - shift) of the step from
  // TH_GROUND to TH_RAISED (h = 0 is TH_GROUND).  Dark, shift 14: twice
  // the step at h = 128, extrapolated below 0 the same way.  Light, 13:
  // the paper scheme's step is about half the graphite one's (#e8e8ed to
  // #f5f5f7 against #141416 to #2a2a2d) and a step reads smaller on a
  // bright ground, so its gain doubles to keep the forms as legible.
  layout.const @WALL_GAIN_SHIFT = 14
  layout.const @WALL_GAIN_SHIFT_LIGHT = 13
  // R2 ordered dither (Roberts 2018): threshold frac(x a1 + y a2), a1 =
  // 1 / g, a2 = 1 / g^2 for the plastic number g, in 16-bit fixed point.
  layout.const @WALL_R2_X = 49472
  layout.const @WALL_R2_Y = 37345
  // Display rows per iteration of the tone pass (one row buffer each).
  layout.const @WALL_BAND = 16

  // Pending work of the wallpaper task (bits).
  layout.const @WALL_PEND_DISPLAY = 1
  layout.const @WALL_PEND_SCHEME = 2

  layout.struct @wall_state expect_size 128 {
    layout.field @mu : @mutex           // serialises building and installing
    layout.field @wake : @wait          // the task's wake-up
    layout.field @pending : i64         // WALL_PEND_* bits
    layout.field @task : !llvm.ptr
    layout.field @started : i64
    layout.field @dflt : i64            // 1 while the default is installed (under @mu)
    layout.field @pad : i64
  }

  // Tone mapping of one image: TH_GROUND's channels, the signed steps to
  // TH_RAISED's and the gain shift of the scheme.
  layout.struct @wall_tone expect_size 56 {
    layout.field @g : i64 count 3       // r, g, b
    layout.field @d : i64 count 3
    layout.field @shift : i64
  }
}
