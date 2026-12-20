// Image viewer windows: the app "viewer" (icon "image") of the desktop,
// opened by the `view <id>` shell command (apps/cmd_media.mlir) and on a
// `resize` result while the desktop runs.  The image model is the viewer
// core (desktop/viewer.mlir: decoded once, fit without enlarging, area
// averaged once per size, 100 % zoom, pan, planar Y'CbCr for the GPU).
//
// A window is floating, first sized so its box (the window less its
// border) holds the image's fit in VWIN_FIT_PM / 1000 of the work area
// (so it opens without a margin).  The image is the window's content
// layer (desk_window_content with DESK_WIN_CONTENT, guest/desktop/wm.mlir):
// a compositor image layer (render/compositor.mlir) whose image is what
// the view shows, so nothing is ever rendered through a producer surface
// for it: at fit the fitted copy (area-averaged once per box size, drawn
// 1:1) or a planar source (drawn scaled by the GPU), at 100 % the source
// itself when it fits the box, else the box-sized crop of it at the pan
// offset (a row copy of the visible pixels; a planar source's from its
// cached conversion).  The content's size is the drawn size, so the hub
// draws it centred in the box, never enlarged, and moves, animates and
// hides it with the window; zoom and pan swap the layer's image
// (compositor_image_layer_set: one command edit) and update the content
// size.  The window's own surface is a 16 x 16 TH_WINDOW backdrop
// committed once (again on a scheme change), drawn scaled.  Keys (down
// or repeat): f fit, 1 actual size (about the box's centre), arrows pan
// by TH_SP_XL x scale, Escape or q close (desk_window_close).  The wheel
// zooms about the pointer: up to 100 %, down back to fit.
//
// Tasks: the opener (a shell job) decodes and makes the first fitted copy
// before the window opens, and holds the record (@opening) until its last
// access: a close meanwhile (Super + Q on the just focused window) waits
// for it, so the task never frees the record under the opener.  The hub task's callbacks take the window's
// spin lock for O(1) work only: size lays the view out for the new box
// and returns the same backdrop; keys change the view.  Each window's
// own task (interactive) does the rest outside the lock: the area-
// averaged copy for a new box (viewer_fit_make), a crop, the image swap
// and content size, the backdrop's commit, and the cleanup after close.
// Idle windows cost nothing: the task sleeps on its wait object.
// A window is reported once its first content is attached
// (compositor_report "viewer": "viewer: presented WxH sha256 <hex>"
// after the first settled frame that holds it).
//
// API (errors negative errno):
//   viewer_start() -> 0 | -ENODEV (no desktop) | desk_app_register's
//       error: registers the app; its launch focuses the newest open
//       viewer window (-ENOENT when there is none: an image is opened by
//       `view <id>`)
//   viewer_window_open_buf(buf, len, title, tlen, info) -> window handle |
//       -ENODEV (no desktop) | viewer_load_buf's error | -ENOMEM |
//       desk_window_open's error: decodes buf (the caller keeps it) and
//       opens a window titled title (at most VWIN_TITLE bytes kept); info
//       (3 x i64, may be null) = {format, width, height} on success.
//       Blocks for the decode and the first downscale: not for the hub task
//   viewer_window_info(out) -> 0 | -ENOENT (no window): the newest
//       window's {handle, pending work (0: drawn), zoom, fitted w, h,
//       layer animating} (6 x i64), for tests
// State: @vwin per window (guest/layout/viewer.mlir).
module {
  // The newest window (for the app's launch and viewer_window_info),
  // under @vw_glock.
  llvm.mlir.global internal @vw_last() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @vw_glock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @vw_app("viewer\00")
  llvm.mlir.global internal constant @vw_name("Image Viewer\00")
  llvm.mlir.global internal constant @vw_icon("image\00")

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_set_background(!llvm.ptr, i64)
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @compositor_ycbcr_gpu() -> i1
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_new(!llvm.ptr) -> !llvm.ptr
  llvm.func @compositor_image_layer_set(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_free(!llvm.ptr)
  func.func private @theme_color(i64) -> i64
  llvm.func @desk_hub_state() -> !llvm.ptr
  llvm.func @desk_work_area(!llvm.ptr) -> i64
  llvm.func @desk_window_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @desk_window_close(i64) -> i64
  llvm.func @desk_window_content(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @desk_window_focus(i64) -> i64
  llvm.func @desk_app_register(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @viewer_new() -> !llvm.ptr
  func.func private @viewer_free(!llvm.ptr)
  func.func private @viewer_load_buf(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @viewer_layout(!llvm.ptr, i64, i64) -> i64
  func.func private @viewer_fit(!llvm.ptr) -> i64
  func.func private @viewer_fit_need(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @viewer_source(!llvm.ptr) -> !llvm.ptr
  func.func private @viewer_fit_make(!llvm.ptr, i64, i64) -> !llvm.ptr
  func.func private @viewer_fit_install(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @viewer_zoom(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @viewer_pan(!llvm.ptr, i64, i64) -> i64
  func.func private @viewer_place(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @viewer_info(!llvm.ptr, !llvm.ptr)

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @lock(%vw: !llvm.ptr) {
    %l = layout.addr %vw, @vwin::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @unlock(%vw: !llvm.ptr) {
    %l = layout.addr %vw, @vwin::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  // Adds need bits (lock held) and wakes the task.
  func.func private @ask(%vw: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %n = layout.load %vw, @vwin::@need : !llvm.ptr -> i64
    %n1 = arith.ori %n, %bits : i64
    layout.store %n1, %vw, @vwin::@need : i64, !llvm.ptr
    %w = layout.addr %vw, @vwin::@wake : !llvm.ptr
    work.wake %w, %c0
    return
  }

  //===-- the content -------------------------------------------------------===//

  // The image the view shows and its drawn size (a reference held): the
  // placed image when it lies inside the box (bw x bh), else the crop of
  // its visible part (100 %, drawn 1:1).  Null when not laid out or out
  // of memory.  Lock not held: img holds its own reference.
  func.func private @content(%img: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %bw: i64, %bh: i64) -> (!llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %o1 = arith.cmpi slt, %x, %c0 : i64
    %o2 = arith.cmpi slt, %y, %c0 : i64
    %o3 = arith.cmpi sgt, %xe, %bw : i64
    %o4 = arith.cmpi sgt, %ye, %bh : i64
    %o12 = arith.ori %o1, %o2 : i1
    %o34 = arith.ori %o3, %o4 : i1
    %out = arith.ori %o12, %o34 : i1
    cf.cond_br %out, ^crop, ^whole
  ^whole:
    llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
    return %img, %w, %h : !llvm.ptr, i64, i64
  ^crop:
    %vx0 = arith.maxsi %x, %c0 : i64
    %vy0 = arith.maxsi %y, %c0 : i64
    %vx1 = arith.minsi %xe, %bw : i64
    %vy1 = arith.minsi %ye, %bh : i64
    %cw = arith.subi %vx1, %vx0 : i64
    %ch = arith.subi %vy1, %vy0 : i64
    %sx = arith.subi %vx0, %x : i64
    %sy = arith.subi %vy0, %y : i64
    %iw = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %src = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %dimg = llvm.call @scene_image_blank(%cw, %ch, %c1) : (i64, i64, i64) -> !llvm.ptr
    %nos = llvm.icmp "eq" %src, %null : !llvm.ptr
    %nod = llvm.icmp "eq" %dimg, %null : !llvm.ptr
    %bad = arith.ori %nos, %nod : i1
    cf.cond_br %bad, ^nomem(%dimg : !llvm.ptr), ^rows
  ^nomem(%d: !llvm.ptr):
    llvm.call @scene_image_release(%d) : (!llvm.ptr) -> ()
    return %null, %c0, %c0 : !llvm.ptr, i64, i64
  ^rows:
    %dst = llvm.call @scene_image_pixels(%dimg) : (!llvm.ptr) -> !llvm.ptr
    %rowb = arith.muli %cw, %c4 : i64
    scf.for %r = %c0 to %ch step %c1 : i64 {
      %srow = arith.addi %sy, %r : i64
      %si0 = arith.muli %srow, %iw : i64
      %si = arith.addi %si0, %sx : i64
      %di = arith.muli %r, %cw : i64
      %sp = llvm.getelementptr %src[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %dp = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %m = llvm.call @memcpy(%dp, %sp, %rowb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %dimg, %cw, %ch : !llvm.ptr, i64, i64
  }

  // The content for the current view: the layer's image swapped and, when
  // its size changed, the window's content size (outside the lock: the
  // hub and the compositor take their own locks).  0 or -errno.
  func.func private @draw(%vw: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pl = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
    %img0 = func.call @viewer_place(%v, %pl) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %img0, %null : !llvm.ptr
    scf.if %has {
      llvm.call @scene_image_retain(%img0) : (!llvm.ptr) -> ()
    }
    %bw = layout.load %vw, @vwin::@bw : !llvm.ptr -> i64
    %bh = layout.load %vw, @vwin::@bh : !llvm.ptr -> i64
    %layer = layout.load %vw, @vwin::@layer : !llvm.ptr -> !llvm.ptr
    %win = layout.load %vw, @vwin::@win : !llvm.ptr -> i64
    %ocw = layout.load %vw, @vwin::@cw : !llvm.ptr -> i64
    %och = layout.load %vw, @vwin::@ch : !llvm.ptr -> i64
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    cf.cond_br %has, ^place, ^out(%c0 : i64)
  ^place:
    %x = func.call @ld(%pl, %c0) : (!llvm.ptr, i64) -> i64
    %y = func.call @ld(%pl, %c1) : (!llvm.ptr, i64) -> i64
    %iw = func.call @ld(%pl, %c2) : (!llvm.ptr, i64) -> i64
    %ih = func.call @ld(%pl, %c3) : (!llvm.ptr, i64) -> i64
    %img, %cw, %ch = func.call @content(%img0, %x, %y, %iw, %ih, %bw, %bh) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (!llvm.ptr, i64, i64)
    llvm.call @scene_image_release(%img0) : (!llvm.ptr) -> ()
    %none = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enomem : i64), ^set
  ^set:
    %rs = llvm.call @compositor_image_layer_set(%layer, %img) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    %e1 = arith.cmpi ne, %cw, %ocw : i64
    %e2 = arith.cmpi ne, %ch, %och : i64
    %resized = arith.ori %e1, %e2 : i1
    %sok = arith.cmpi eq, %rs, %c0 : i64
    %go = arith.andi %resized, %sok : i1
    %rc = scf.if %go -> (i64) {
      func.call @lock(%vw) : (!llvm.ptr) -> ()
      layout.store %cw, %vw, @vwin::@cw : i64, !llvm.ptr
      layout.store %ch, %vw, @vwin::@ch : i64, !llvm.ptr
      func.call @unlock(%vw) : (!llvm.ptr) -> ()
      %r = llvm.call @desk_window_content(%win, %layer, %cw, %ch) : (i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %rs : i64
    }
    cf.br ^out(%rc : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The backdrop in the current scheme's TH_WINDOW, committed (may wait a
  // frame for a buffer: the window's task, outside the lock).
  func.func private @backdrop(%vw: !llvm.ptr) {
    %role = layout.constant @TH_WINDOW
    %bgc = func.call @theme_color(%role) : (i64) -> i64
    %sc = layout.load %vw, @vwin::@scene : !llvm.ptr -> !llvm.ptr
    %sf = layout.load %vw, @vwin::@surf : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_set_background(%sc, %bgc) : (!llvm.ptr, i64) -> ()
    %cm = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    return
  }

  //===-- the window's task -----------------------------------------------------===//

  // After close: everything freed (the hub calls nothing more).
  func.func private @teardown(%vw: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %gl = llvm.mlir.addressof @vw_glock : !llvm.ptr
    %g = llvm.mlir.addressof @vw_last : !llvm.ptr
    llvm.call @spin_lock(%gl) : (!llvm.ptr) -> ()
    %last = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %me = llvm.icmp "eq" %last, %vw : !llvm.ptr
    scf.if %me {
      llvm.store %null, %g : !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock(%gl) : (!llvm.ptr) -> ()
    %layer = layout.load %vw, @vwin::@layer : !llvm.ptr -> !llvm.ptr
    %sc = layout.load %vw, @vwin::@scene : !llvm.ptr -> !llvm.ptr
    %sf = layout.load %vw, @vwin::@surf : !llvm.ptr -> !llvm.ptr
    %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
    llvm.call @compositor_image_layer_free(%layer) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    func.call @viewer_free(%v) : (!llvm.ptr) -> ()
    llvm.call @free(%vw) : (!llvm.ptr) -> ()
    return
  }

  func.func private @vw_main(%vw: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %wk = layout.addr %vw, @vwin::@wake : !llvm.ptr
    %want = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    cf.br ^loop
  ^loop:
    llvm.call @wait_reset(%wk) : (!llvm.ptr) -> ()
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    %need = layout.load %vw, @vwin::@need : !llvm.ptr -> i64
    // While the opener still uses the record a close stays pending (the
    // opener's end wakes the task again).
    %opening = layout.load %vw, @vwin::@opening : !llvm.ptr -> i64
    %held = arith.cmpi ne, %opening, %c0 : i64
    %closef = layout.constant @VWIN_N_CLOSE
    %ncl = arith.andi %need, %closef : i64
    %keep = arith.select %held, %ncl, %c0 : i64
    layout.store %keep, %vw, @vwin::@need : i64, !llvm.ptr
    %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
    %fit = func.call @viewer_fit_need(%v, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    %src = func.call @viewer_source(%v) : (!llvm.ptr) -> !llvm.ptr
    layout.store %c1, %vw, @vwin::@busy : i64, !llvm.ptr
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    %cl = arith.andi %need, %closef : i64
    %asked = arith.cmpi ne, %cl, %c0 : i64
    %t1 = arith.constant true
    %free = arith.xori %held, %t1 : i1
    %closing = arith.andi %asked, %free : i1
    cf.cond_br %closing, ^close, ^work
  ^close:
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    func.call @teardown(%vw) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^work:
    // The fitted copy for the current box, made outside the lock.
    scf.if %fit {
      %fw = func.call @ld(%want, %c0) : (!llvm.ptr, i64) -> i64
      %fh = func.call @ld(%want, %c1) : (!llvm.ptr, i64) -> i64
      %img = func.call @viewer_fit_make(%src, %fw, %fh) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %made = llvm.icmp "ne" %img, %null : !llvm.ptr
      scf.if %made {
        func.call @lock(%vw) : (!llvm.ptr) -> ()
        %r = func.call @viewer_fit_install(%v, %img) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @unlock(%vw) : (!llvm.ptr) -> ()
        %stale = arith.cmpi ne, %r, %c0 : i64
        scf.if %stale {
          llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
        }
      }
    }
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    %stf = layout.constant @VWIN_N_STYLE
    %stb = arith.andi %need, %stf : i64
    %restyle = arith.cmpi ne, %stb, %c0 : i64
    scf.if %restyle {
      func.call @backdrop(%vw) : (!llvm.ptr) -> ()
    }
    %drf = layout.constant @VWIN_N_DRAW
    %drb = arith.andi %need, %drf : i64
    %dr = arith.cmpi ne, %drb, %c0 : i64
    %draw = arith.ori %dr, %fit : i1
    scf.if %draw {
      %r = func.call @draw(%vw) : (!llvm.ptr) -> i64
    }
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    layout.store %c0, %vw, @vwin::@busy : i64, !llvm.ptr
    %more0 = layout.load %vw, @vwin::@need : !llvm.ptr -> i64
    %op2 = layout.load %vw, @vwin::@opening : !llvm.ptr -> i64
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    // A close held for the opener is no work yet.
    %held2 = arith.cmpi ne, %op2, %c0 : i64
    %cf2 = layout.constant @VWIN_N_CLOSE
    %all = arith.constant -1 : i64
    %ncf = arith.xori %cf2, %all : i64
    %mask = arith.select %held2, %ncf, %all : i64
    %more = arith.andi %more0, %mask : i64
    %again = arith.cmpi ne, %more, %c0 : i64
    cf.cond_br %again, ^loop, ^sleep
  ^sleep:
    %x = work.wait %wk
    cf.br ^loop
  }

  //===-- client operations (hub task) ----------------------------------------===//

  // The window less its border (the content layer's box, wm.mlir).
  func.func private @box_of(%w: i64, %h: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %bord = layout.constant @TH_BORDER
    %s = llvm.call @compositor_scale() : () -> i64
    %b = arith.muli %bord, %s : i64
    %b2 = arith.muli %b, %c2 : i64
    %bw0 = arith.subi %w, %b2 : i64
    %bh0 = arith.subi %h, %b2 : i64
    %bw = arith.maxsi %bw0, %c1 : i64
    %bh = arith.maxsi %bh0, %c1 : i64
    return %bw, %bh : i64, i64
  }

  // size: the view laid out for the new box (the task draws it); the
  // backdrop is the surface at any size.
  func.func private @vw_size(%vw: !llvm.ptr, %w: i64, %h: i64, %scale: i64) -> !llvm.ptr {
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    %sw = layout.load %vw, @vwin::@sw : !llvm.ptr -> i64
    %sh = layout.load %vw, @vwin::@sh : !llvm.ptr -> i64
    %ew = arith.cmpi eq, %sw, %w : i64
    %eh = arith.cmpi eq, %sh, %h : i64
    %same = arith.andi %ew, %eh : i1
    scf.if %same {
    } else {
      %bw, %bh = func.call @box_of(%w, %h) : (i64, i64) -> (i64, i64)
      layout.store %w, %vw, @vwin::@sw : i64, !llvm.ptr
      layout.store %h, %vw, @vwin::@sh : i64, !llvm.ptr
      layout.store %bw, %vw, @vwin::@bw : i64, !llvm.ptr
      layout.store %bh, %vw, @vwin::@bh : i64, !llvm.ptr
      %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
      %l = func.call @viewer_layout(%v, %bw, %bh) : (!llvm.ptr, i64, i64) -> i64
      %draw = layout.constant @VWIN_N_DRAW
      func.call @ask(%vw, %draw) : (!llvm.ptr, i64) -> ()
    }
    %sf = layout.load %vw, @vwin::@surf : !llvm.ptr -> !llvm.ptr
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    return %sf : !llvm.ptr
  }

  func.func private @vw_key(%vw: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %val = arith.extsi %v32 : i32 to i64
    %down = arith.cmpi ne, %val, %c0 : i64
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extui %code32 : i32 to i64
    %m16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %mods = arith.extui %m16 : i16 to i64
    %mm = layout.constant @UI_MOD_META
    %mc = layout.constant @UI_MOD_CTRL
    %ma = layout.constant @UI_MOD_ALT
    %m0 = arith.ori %mm, %mc : i64
    %m1 = arith.ori %m0, %ma : i64
    %chord0 = arith.andi %mods, %m1 : i64
    %plain = arith.cmpi eq, %chord0, %c0 : i64
    %go = arith.andi %down, %plain : i1
    cf.cond_br %go, ^keys, ^out(%c0 : i64)
  ^keys:
    %kesc = layout.constant @KEY_ESC
    %kq = layout.constant @KEY_Q
    %kf = layout.constant @KEY_F
    %k1 = layout.constant @KEY_1
    %kl = layout.constant @KEY_LEFT
    %kr = layout.constant @KEY_RIGHT
    %ku = layout.constant @KEY_UP
    %kd = layout.constant @KEY_DOWN
    %isesc = arith.cmpi eq, %code, %kesc : i64
    %isq = arith.cmpi eq, %code, %kq : i64
    %isclose = arith.ori %isesc, %isq : i1
    cf.cond_br %isclose, ^close, ^view
  ^close:
    %win = layout.load %vw, @vwin::@win : !llvm.ptr -> i64
    %r = llvm.call @desk_window_close(%win) : (i64) -> i64
    cf.br ^out(%c1 : i64)
  ^view:
    %isf = arith.cmpi eq, %code, %kf : i64
    %is1 = arith.cmpi eq, %code, %k1 : i64
    %isl = arith.cmpi eq, %code, %kl : i64
    %isr = arith.cmpi eq, %code, %kr : i64
    %isu = arith.cmpi eq, %code, %ku : i64
    %isd = arith.cmpi eq, %code, %kd : i64
    %zoom = arith.ori %isf, %is1 : i1
    %h0 = arith.ori %isl, %isr : i1
    %v0 = arith.ori %isu, %isd : i1
    %pan = arith.ori %h0, %v0 : i1
    %any = arith.ori %zoom, %pan : i1
    cf.cond_br %any, ^apply, ^out(%c0 : i64)
  ^apply:
    %xl = layout.constant @TH_SP_XL
    %s = llvm.call @compositor_scale() : () -> i64
    %step = arith.muli %xl, %s : i64
    %nstep = arith.subi %c0, %step : i64
    %dx0 = arith.select %isl, %nstep, %c0 : i64
    %dx = arith.select %isr, %step, %dx0 : i64
    %dy0 = arith.select %isu, %nstep, %c0 : i64
    %dy = arith.select %isd, %step, %dy0 : i64
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
    %bw = layout.load %vw, @vwin::@bw : !llvm.ptr -> i64
    %bh = layout.load %vw, @vwin::@bh : !llvm.ptr -> i64
    %cx = arith.divsi %bw, %c2 : i64
    %cy = arith.divsi %bh, %c2 : i64
    scf.if %zoom {
      %fitm = layout.constant @VIEWER_FIT
      %act = layout.constant @VIEWER_ACTUAL
      %mode = arith.select %isf, %fitm, %act : i64
      %z = func.call @viewer_zoom(%v, %mode, %cx, %cy) : (!llvm.ptr, i64, i64, i64) -> i64
    } else {
      %p = func.call @viewer_pan(%v, %dx, %dy) : (!llvm.ptr, i64, i64) -> i64
    }
    %draw = layout.constant @VWIN_N_DRAW
    func.call @ask(%vw, %draw) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    cf.br ^out(%c1 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The wheel zooms about the pointer: up to 100 %, down to fit.
  func.func private @vw_pointer(%vw: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %type = arith.extui %t8 : i8 to i64
    %twhl = layout.constant @UI_EV_WHEEL
    %iswhl = arith.cmpi eq, %type, %twhl : i64
    %dy32 = layout.load %ev, @ui_event::@dy : !llvm.ptr -> i32
    %dy = arith.extsi %dy32 : i32 to i64
    %moved = arith.cmpi ne, %dy, %c0 : i64
    %go = arith.andi %iswhl, %moved : i1
    scf.if %go {
      %up = arith.cmpi sgt, %dy, %c0 : i64
      %fitm = layout.constant @VIEWER_FIT
      %act = layout.constant @VIEWER_ACTUAL
      %mode = arith.select %up, %act, %fitm : i64
      func.call @lock(%vw) : (!llvm.ptr) -> ()
      %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
      // Window coordinates to box coordinates.
      %bord = layout.constant @TH_BORDER
      %sc = llvm.call @compositor_scale() : () -> i64
      %b = arith.muli %bord, %sc : i64
      %ax = arith.subi %x, %b : i64
      %ay = arith.subi %y, %b : i64
      %z = func.call @viewer_zoom(%v, %mode, %ax, %ay) : (!llvm.ptr, i64, i64, i64) -> i64
      %draw = layout.constant @VWIN_N_DRAW
      func.call @ask(%vw, %draw) : (!llvm.ptr, i64) -> ()
      func.call @unlock(%vw) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @vw_scheme(%vw: !llvm.ptr, %scheme: i64) {
    %b = layout.constant @VWIN_N_STYLE
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    func.call @ask(%vw, %b) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    return
  }

  func.func private @vw_close(%vw: !llvm.ptr) {
    %b = layout.constant @VWIN_N_CLOSE
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    func.call @ask(%vw, %b) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    return
  }

  //===-- opening ---------------------------------------------------------------===//

  // The opener is done with the record (its last access): a close that
  // arrived meanwhile proceeds now.
  func.func private @opened(%vw: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    layout.store %c0, %vw, @vwin::@opening : i64, !llvm.ptr
    func.call @ask(%vw, %c0) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    return
  }

  func.func @viewer_window_open_buf(%buf: !llvm.ptr, %len: i64, %title: !llvm.ptr, %tlen: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c1000 = arith.constant 1000 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nohub = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nohub, ^out(%enodev : i64), ^new
  ^new:
    %v = func.call @viewer_new() : () -> !llvm.ptr
    %nov = llvm.icmp "eq" %v, %null : !llvm.ptr
    cf.cond_br %nov, ^out(%enomem : i64), ^load
  ^load:
    %gpu = llvm.call @compositor_ycbcr_gpu() : () -> i1
    %pl = arith.extui %gpu : i1 to i64
    %r = func.call @viewer_load_buf(%v, %buf, %len, %pl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^size, ^fail(%r : i64)
  ^fail(%e: i64):
    func.call @viewer_free(%v) : (!llvm.ptr) -> ()
    cf.br ^out(%e : i64)
  ^size:
    // The first box: the fit in VWIN_FIT_PM of the work area; the window
    // is that plus its border.
    %wa = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %wr = llvm.call @desk_work_area(%wa) : (!llvm.ptr) -> i64
    %aw = func.call @ld(%wa, %c2) : (!llvm.ptr, i64) -> i64
    %ah = func.call @ld(%wa, %c3) : (!llvm.ptr, i64) -> i64
    %pm = layout.constant @VWIN_FIT_PM
    %bw0 = arith.muli %aw, %pm : i64
    %bh0 = arith.muli %ah, %pm : i64
    %bw1 = arith.divsi %bw0, %c1000 : i64
    %bh1 = arith.divsi %bh0, %c1000 : i64
    %bw = arith.maxsi %bw1, %c1 : i64
    %bh = arith.maxsi %bh1, %c1 : i64
    %l0 = func.call @viewer_layout(%v, %bw, %bh) : (!llvm.ptr, i64, i64) -> i64
    %vi = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    func.call @viewer_info(%v, %vi) : (!llvm.ptr, !llvm.ptr) -> ()
    %fw = func.call @ld(%vi, %c5) : (!llvm.ptr, i64) -> i64
    %fh = func.call @ld(%vi, %c6) : (!llvm.ptr, i64) -> i64
    %l1 = func.call @viewer_layout(%v, %fw, %fh) : (!llvm.ptr, i64, i64) -> i64
    %fr = func.call @viewer_fit(%v) : (!llvm.ptr) -> i64
    %fok = arith.cmpi eq, %fr, %c0 : i64
    cf.cond_br %fok, ^win, ^fail(%fr : i64)
  ^win:
    %vsz = layout.size @vwin
    %vw = llvm.call @alloc_zeroed(%vsz) : (i64) -> !llvm.ptr
    %novw = llvm.icmp "eq" %vw, %null : !llvm.ptr
    cf.cond_br %novw, ^fail(%enomem : i64), ^init
  ^init:
    %wk = layout.addr %vw, @vwin::@wake : !llvm.ptr
    llvm.call @wait_init(%wk) : (!llvm.ptr) -> ()
    layout.store %v, %vw, @vwin::@v : !llvm.ptr, !llvm.ptr
    %cm1 = arith.constant -1 : i64
    layout.store %cm1, %vw, @vwin::@win : i64, !llvm.ptr
    layout.store %c1, %vw, @vwin::@opening : i64, !llvm.ptr
    %tmax = layout.constant @VWIN_TITLE
    %tl0 = arith.minsi %tlen, %tmax : i64
    %tl = arith.maxsi %tl0, %c0 : i64
    %td = layout.addr %vw, @vwin::@title : !llvm.ptr
    %tc = llvm.call @memcpy(%td, %title, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %tl, %vw, @vwin::@tlen : i64, !llvm.ptr
    %cl = layout.addr %vw, @vwin::@client : !llvm.ptr
    %fs = work.fn_addr @vw_size
    %fk = work.fn_addr @vw_key
    %fp = work.fn_addr @vw_pointer
    %fsch = work.fn_addr @vw_scheme
    %fc = work.fn_addr @vw_close
    layout.store %fs, %cl, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %fk, %cl, @desk_client::@key : !llvm.ptr, !llvm.ptr
    layout.store %null, %cl, @desk_client::@text : !llvm.ptr, !llvm.ptr
    layout.store %fp, %cl, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    layout.store %null, %cl, @desk_client::@focus : !llvm.ptr, !llvm.ptr
    layout.store %fsch, %cl, @desk_client::@scheme : !llvm.ptr, !llvm.ptr
    layout.store %fc, %cl, @desk_client::@close : !llvm.ptr, !llvm.ptr
    // The window size whose box is the fit.
    %bord = layout.constant @TH_BORDER
    %s = llvm.call @compositor_scale() : () -> i64
    %b = arith.muli %bord, %s : i64
    %b2 = arith.muli %b, %c2 : i64
    %ww = arith.addi %fw, %b2 : i64
    %wh = arith.addi %fh, %b2 : i64
    layout.store %ww, %vw, @vwin::@sw : i64, !llvm.ptr
    layout.store %wh, %vw, @vwin::@sh : i64, !llvm.ptr
    layout.store %fw, %vw, @vwin::@bw : i64, !llvm.ptr
    layout.store %fh, %vw, @vwin::@bh : i64, !llvm.ptr
    // The first content (the fitted image) and the backdrop, before
    // anyone else sees the window.
    %pl4 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %img0 = func.call @viewer_place(%v, %pl4) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cw = func.call @ld(%pl4, %c2) : (!llvm.ptr, i64) -> i64
    %ch = func.call @ld(%pl4, %c3) : (!llvm.ptr, i64) -> i64
    layout.store %cw, %vw, @vwin::@cw : i64, !llvm.ptr
    layout.store %ch, %vw, @vwin::@ch : i64, !llvm.ptr
    %layer = llvm.call @compositor_image_layer_new(%img0) : (!llvm.ptr) -> !llvm.ptr
    %role = layout.constant @TH_WINDOW
    %bgc = func.call @theme_color(%role) : (i64) -> i64
    %sc = llvm.call @scene_new(%c16, %c16, %c1, %bgc) : (i64, i64, i64, i64) -> !llvm.ptr
    %hsc = llvm.icmp "ne" %sc, %null : !llvm.ptr
    %sf = scf.if %hsc -> (!llvm.ptr) {
      %x = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    layout.store %layer, %vw, @vwin::@layer : !llvm.ptr, !llvm.ptr
    layout.store %sc, %vw, @vwin::@scene : !llvm.ptr, !llvm.ptr
    layout.store %sf, %vw, @vwin::@surf : !llvm.ptr, !llvm.ptr
    %hl = llvm.icmp "ne" %layer, %null : !llvm.ptr
    %hsf = llvm.icmp "ne" %sf, %null : !llvm.ptr
    %made = arith.andi %hl, %hsf : i1
    cf.cond_br %made, ^commit, ^unmade(%enomem : i64)
  ^unmade(%me: i64):
    llvm.call @compositor_image_layer_free(%layer) : (!llvm.ptr) -> ()
    %hs2 = llvm.icmp "ne" %sf, %null : !llvm.ptr
    scf.if %hs2 {
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    %hc2 = llvm.icmp "ne" %sc, %null : !llvm.ptr
    scf.if %hc2 {
      llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%vw) : (!llvm.ptr) -> ()
    cf.br ^fail(%me : i64)
  ^commit:
    // A new surface has free buffers: the commit does not wait.
    %cm = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    %cok = arith.cmpi eq, %cm, %c0 : i64
    cf.cond_br %cok, ^spawn, ^unmade(%cm : i64)
  ^spawn:
    %task = work.spawn @vw_main(%vw) interactive
    %notask = llvm.icmp "eq" %task, %null : !llvm.ptr
    cf.cond_br %notask, ^unmade(%enomem : i64), ^open
  ^open:
    // The task frees everything once the window is gone.
    llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
    %app = llvm.mlir.addressof @vw_app : !llvm.ptr
    %ff = layout.constant @DESK_WIN_FLOAT
    %fcn = layout.constant @DESK_WIN_CONTENT
    %fl = arith.ori %ff, %fcn : i64
    %win = llvm.call @desk_window_open(%cl, %vw, %app, %td, %tl, %fl, %ww, %wh) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    layout.store %win, %vw, @vwin::@win : i64, !llvm.ptr
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    %opened = arith.cmpi sge, %win, %c0 : i64
    cf.cond_br %opened, ^content, ^never
  ^never:
    // Never shown: the task frees the window.
    func.call @vw_close(%vw) : (!llvm.ptr) -> ()
    func.call @opened(%vw) : (!llvm.ptr) -> ()
    cf.br ^out(%win : i64)
  ^content:
    // The content releases the window's opening (DESK_WIN_CONTENT).
    %rt = llvm.call @desk_window_content(%win, %layer, %cw, %ch) : (i64, !llvm.ptr, i64, i64) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^listed, ^drop
  ^drop:
    // Its close frees the window (a window closed meanwhile: -ENOENT).
    %rc = llvm.call @desk_window_close(%win) : (i64) -> i64
    func.call @opened(%vw) : (!llvm.ptr) -> ()
    cf.br ^out(%rt : i64)
  ^listed:
    // The window with its first content is reported once.
    %tag = llvm.mlir.addressof @vw_app : !llvm.ptr
    %rr = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %gl = llvm.mlir.addressof @vw_glock : !llvm.ptr
    %g = llvm.mlir.addressof @vw_last : !llvm.ptr
    llvm.call @spin_lock(%gl) : (!llvm.ptr) -> ()
    llvm.store %vw, %g : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%gl) : (!llvm.ptr) -> ()
    %hasinfo = llvm.icmp "ne" %info, %null : !llvm.ptr
    scf.if %hasinfo {
      %vi2 = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      func.call @viewer_info(%v, %vi2) : (!llvm.ptr, !llvm.ptr) -> ()
      %f = func.call @ld(%vi2, %c0) : (!llvm.ptr, i64) -> i64
      %w = func.call @ld(%vi2, %c1) : (!llvm.ptr, i64) -> i64
      %h = func.call @ld(%vi2, %c2) : (!llvm.ptr, i64) -> i64
      func.call @st(%info, %c0, %f) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%info, %c1, %w) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%info, %c2, %h) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @opened(%vw) : (!llvm.ptr) -> ()
    cf.br ^out(%win : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The app's launch: the newest open viewer window to the front.
  func.func private @vw_launch(%ctx: !llvm.ptr) -> i64 {
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gl = llvm.mlir.addressof @vw_glock : !llvm.ptr
    %g = llvm.mlir.addressof @vw_last : !llvm.ptr
    llvm.call @spin_lock(%gl) : (!llvm.ptr) -> ()
    %vw = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %vw, %null : !llvm.ptr
    %win = scf.if %none -> (i64) {
      scf.yield %enoent : i64
    } else {
      %w = layout.load %vw, @vwin::@win : !llvm.ptr -> i64
      scf.yield %w : i64
    }
    llvm.call @spin_unlock(%gl) : (!llvm.ptr) -> ()
    %r = scf.if %none -> (i64) {
      scf.yield %enoent : i64
    } else {
      %f = llvm.call @desk_window_focus(%win) : (i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  func.func @viewer_start() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nohub = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %nohub -> (i64) {
      scf.yield %enodev : i64
    } else {
      %app = llvm.mlir.addressof @vw_app : !llvm.ptr
      %name = llvm.mlir.addressof @vw_name : !llvm.ptr
      %icon = llvm.mlir.addressof @vw_icon : !llvm.ptr
      %fn = work.fn_addr @vw_launch
      %x = llvm.call @desk_app_register(%app, %name, %icon, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @viewer_window_info(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gl = llvm.mlir.addressof @vw_glock : !llvm.ptr
    %g = llvm.mlir.addressof @vw_last : !llvm.ptr
    llvm.call @spin_lock(%gl) : (!llvm.ptr) -> ()
    %vw = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %vw, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enoent : i64
    } else {
      func.call @lock(%vw) : (!llvm.ptr) -> ()
      %win = layout.load %vw, @vwin::@win : !llvm.ptr -> i64
      %need = layout.load %vw, @vwin::@need : !llvm.ptr -> i64
      %busy = layout.load %vw, @vwin::@busy : !llvm.ptr -> i64
      %v = layout.load %vw, @vwin::@v : !llvm.ptr -> !llvm.ptr
      %sf = layout.load %vw, @vwin::@surf : !llvm.ptr -> !llvm.ptr
      %want = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %fit = func.call @viewer_fit_need(%v, %want) : (!llvm.ptr, !llvm.ptr) -> i1
      %vi = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      func.call @viewer_info(%v, %vi) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @unlock(%vw) : (!llvm.ptr) -> ()
      %fiti = arith.extui %fit : i1 to i64
      %p0 = arith.ori %need, %fiti : i64
      %pending = arith.ori %p0, %busy : i64
      %ls = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
      %lr = llvm.call @compositor_layer_state(%sf, %ls) : (!llvm.ptr, !llvm.ptr) -> i64
      %lok = arith.cmpi eq, %lr, %c0 : i64
      %anim0 = func.call @ld(%ls, %c5) : (!llvm.ptr, i64) -> i64
      %anim = arith.select %lok, %anim0, %c1 : i64
      %zoom = func.call @ld(%vi, %c4) : (!llvm.ptr, i64) -> i64
      %fw = func.call @ld(%vi, %c5) : (!llvm.ptr, i64) -> i64
      %fh = func.call @ld(%vi, %c6) : (!llvm.ptr, i64) -> i64
      func.call @st(%out, %c0, %win) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%out, %c1, %pending) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%out, %c2, %zoom) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%out, %c3, %fw) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%out, %c4, %fh) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%out, %c5, %anim) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock(%gl) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
