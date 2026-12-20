// render/wayland.mlir: the Wayland output's state (one instance per
// wlo_open).  Object ids of the client's protocol objects (0: not made),
// the globals the registry advertised (name, version; name 0: absent),
// the output's protocol state, its images and statistics; @ev is the
// wait object the receive task signals after every batch of events.
module {
  // Host images the output rotates (triple buffering: a present needs
  // only an image the host released after the commit before last).
  layout.const @WLO_IMAGES = 3
  // Bytes of events kept for a message split across two receives.
  layout.const @WLO_RBUF = 8192
  // A request batch (open: the binds and the toplevel; present: attach,
  // up to DIRTY_RECTS damage rectangles, commit).
  layout.const @WLO_MSG = 768

  // A host image shown through a wl_buffer: its blob surface (null: none;
  // render/crossdomain.mlir xd_surface), the wl_buffer and its
  // wl_shm_pool, whether the host holds it (committed, no
  // wl_buffer.release since), the present that last wrote it, and the
  // region in which it is older than the newest frame.
  layout.struct @wlo_img expect_size 600 {
    layout.field @surf : !llvm.ptr
    layout.field @buffer : i64
    layout.field @pool : i64
    layout.field @busy : i64
    layout.field @seq : i64
    layout.field @stale : @dirty
  }

  layout.struct @wlo expect_size 2088 {
    layout.field @xd : !llvm.ptr
    layout.field @task : !llvm.ptr
    layout.field @lock : i64
    layout.field @next_id : i64
    layout.field @registry : i64
    layout.field @sync : i64
    layout.field @compositor : i64
    layout.field @shm : i64
    layout.field @wm_base : i64
    layout.field @surface : i64
    layout.field @xsurf : i64
    layout.field @toplevel : i64
    layout.field @g_compositor : i64
    layout.field @v_compositor : i64
    layout.field @g_shm : i64
    layout.field @g_wm_base : i64
    layout.field @synced : i64
    layout.field @configured : i64
    layout.field @cfg_w : i64
    layout.field @cfg_h : i64
    layout.field @error : i64          // 0, or why the output stopped (-errno)
    layout.field @closes : i64         // xdg_toplevel.close events
    layout.field @commits : i64
    layout.field @releases : i64
    layout.field @pings : i64
    layout.field @width : i64
    layout.field @height : i64
    layout.field @rbuf : !llvm.ptr
    layout.field @rlen : i64
    layout.field @img_w : i64
    layout.field @img_h : i64
    layout.field @seq : i64
    layout.field @imgs : @wlo_img count @WLO_IMAGES
    layout.field @ev : i64 count 4
  }
}
