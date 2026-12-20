// The on-screen display (guest/desktop/osd.mlir): volume steps and the
// OSD's state.
module {
  layout.const @OSD_STEP = 5            // volume step of a key press
  layout.const @OSD_ICONS = 4           // volume, volume-1, volume-2, volume-mute
  layout.const @OSD_TEXT = 16
  // Work requests (@req bits).
  layout.const @OSD_R_SHOW = 1
  layout.const @OSD_R_REBUILD = 2

  // @req is set by other contexts (atomic or); the rest belongs to the
  // chrome task.  @hide_at: monotonic ns the OSD fades (0 while hidden);
  // @vol / @muted / @text what it shows.
  layout.struct @osd {
    layout.field @slot : i64
    layout.field @req : i64
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @scale : i64
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @shown : i64
    layout.field @hide_at : i64
    layout.field @icon : i64 count @OSD_ICONS
    layout.field @text_id : i64
    layout.field @fill_id : i64
    layout.field @vol : i64
    layout.field @muted : i64
    layout.field @tlen : i64
    layout.field @text : i8 count @OSD_TEXT
  }
}
