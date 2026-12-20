// Image viewer core of guest/desktop/viewer.mlir: the decoded image, its
// fitted copy and the view (zoom, pan) inside a box.
module {
  // Zoom levels.
  layout.const @VIEWER_FIT = 0          // contain, never above 100 %
  layout.const @VIEWER_ACTUAL = 1       // 100 %: one source pixel per pixel

  layout.struct @viewer {
    layout.field @src : !llvm.ptr       // @scene_image at the source size
    layout.field @sw : i64
    layout.field @sh : i64
    layout.field @format : i64          // image_probe code
    layout.field @planar : i64          // 1: @src is planar Y'CbCr
    layout.field @fit : !llvm.ptr       // area-scaled fw x fh copy, or null
    layout.field @fw : i64              // fitted size (0: not laid out)
    layout.field @fh : i64
    layout.field @bw : i64              // box
    layout.field @bh : i64
    layout.field @zoom : i64            // VIEWER_FIT or VIEWER_ACTUAL
    layout.field @px : i64              // 100 %: source pixel at the box's
    layout.field @py : i64              // top left (source larger than box)
  }

  // The viewer window (guest/desktop/viewerwin.mlir).
  layout.const @VWIN_TITLE = 64         // title bytes kept
  layout.const @VWIN_FIT_PM = 800       // the first size: fit in 80 % of the work area
  // Requests for the window's task (@vwin::@need).
  layout.const @VWIN_N_DRAW = 1         // view changed: the content image again
  layout.const @VWIN_N_STYLE = 2        // scheme changed: background
  layout.const @VWIN_N_CLOSE = 4        // the window is gone: free all

  // A viewer window.  @lock guards everything below it but @wake; the
  // hub task's callbacks take it only for O(1) work.  @layer is the
  // window's content (a compositor image layer), @surf / @scene its
  // TH_WINDOW backdrop (16 x 16, drawn scaled), @sw x @sh the window size
  // size was called with, @bw x @bh the box (the window less its border),
  // @cw x @ch the content size attached last; @busy 1 while the task
  // works outside the lock.
  layout.struct @vwin {
    layout.field @lock : i64
    layout.field @need : i64
    layout.field @v : !llvm.ptr
    layout.field @win : i64
    layout.field @layer : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @scene : !llvm.ptr
    layout.field @sw : i64
    layout.field @sh : i64
    layout.field @bw : i64
    layout.field @bh : i64
    layout.field @cw : i64
    layout.field @ch : i64
    layout.field @busy : i64
    layout.field @opening : i64         // 1 until the opener's last access
    layout.field @tlen : i64
    layout.field @title : i8 count @VWIN_TITLE
    layout.field @wake : @wait
    layout.field @client : @desk_client
  }
}
