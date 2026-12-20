// Background image view records (guest/media/view.mlir).
module {
  layout.const @VIEW_BANDS = 16          // JPEG bands: partial results
  layout.const @VIEW_FRAME_NS = 16666667 // partial presents at most per frame
  layout.const @VIEW_MAX_PIXELS = 400000000
  // One view's decode, shared by the viewing task and the decode task.
  layout.struct @view_job expect_size 112 {
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @fmt : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @fw : i64              // fitted size: the destination
    layout.field @fh : i64
    layout.field @dst : !llvm.ptr
    layout.field @rows : i64            // destination rows final so far
    layout.field @cancelled : i64       // set by the viewer
    layout.field @status : i64
    layout.field @done : i64            // the decode task finished
    layout.field @pad : i64 count 2
  }
}
