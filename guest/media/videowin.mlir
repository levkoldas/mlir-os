// Video output (media/player.mlir's display presenter for windowed
// playback, spec 18.3): an image layer (render/compositor.mlir
// compositor_image_layer_*) whose image each presented frame replaces, so
// a frame costs one scene command edit and the redraw of the layer's
// rect; nothing is rendered by a producer per frame.  A planar Y'CbCr
// frame stays planar (the GPU renderer converts and scales it in its
// shader; a CPU frame draws its cached conversion).
//
// With the desktop (guest/desktop/wm.mlir) the first frame opens a
// floating window (app id "video", title "Video", preferred size the
// output size, clamped to the work area) with DESK_WIN_CONTENT and the
// layer as its content at the output size (desk_window_content: the
// layer is placed inside the window, scaled down to fit and centred, and moves,
// animates and hides with it, Wayland subsurface style).  The window's
// own surface is a 16 x 16 opaque COMP_LETTERBOX scene committed once,
// drawn scaled to the window (a constant colour scales exactly), so a
// resize renders nothing either.  The window stays after the playback
// with the last frame until the user closes it; closing it ends a
// playback still running (the next present answers -ECANCELED).
// Without the desktop (desktop=off, the test image: desk_window_open
// answers -ENODEV) the frames go to the screen presenter
// (render/screen.mlir screen_show: centred at the output size over a
// black letterbox); it keeps the last frame until the next picture.
//
//   vwin_new(w, h) -> vw | null (no memory): an output for frames of
//       aspect w : h (the player's output size), one reference
//   vwin_present(vw, img) -> 0 | -ECANCELED (the window was closed) |
//       -ENOMEM | the hub's or the compositor's error: img (a scene
//       image, ARGB or planar; a reference is taken) is the frame shown;
//       the first one opens the window (or goes to the screen presenter)
//   vwin_release(vw)   drops the player's reference; the window holds its
//       own until it closes, the last one frees the layer, the surface
//       and the record
// Concurrency: one presenter task per output; the window's close (the
// hub task) and the presenter meet under @lock, taken before the
// compositor's (never the other way round).  O(1) per call besides the
// compositor's O(COMP_LAYERS) layer edit.
// State: @video_win (guest/layout/player.mlir), one per playback; the
// @vw_client global.
module {
  // The window's client ops (@desk_client: size, key, text, pointer,
  // focus, scheme, close), filled in before each open.
  llvm.mlir.global internal @vw_client(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @vw_app("video\00")
  llvm.mlir.global internal constant @vw_title("Video")

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @screen_show(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_new(!llvm.ptr) -> !llvm.ptr
  llvm.func @compositor_image_layer_set(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_free(!llvm.ptr)
  func.func private @desk_window_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @desk_window_content(i64, !llvm.ptr, i64, i64) -> i64
  func.func private @desk_window_close(i64) -> i64

  func.func private @lock(%vw: !llvm.ptr) {
    %l = layout.addr %vw, @video_win::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }

  func.func private @unlock(%vw: !llvm.ptr) {
    %l = layout.addr %vw, @video_win::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  func.func @vwin_new(%w: i64, %h: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @video_win
    %vw = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %vw, %z : !llvm.ptr
    scf.if %ok {
      layout.store %c1, %vw, @video_win::@refs : i64, !llvm.ptr
      layout.store %cm1, %vw, @video_win::@win : i64, !llvm.ptr
      layout.store %w, %vw, @video_win::@w : i64, !llvm.ptr
      layout.store %h, %vw, @video_win::@h : i64, !llvm.ptr
    }
    return %vw : !llvm.ptr
  }

  func.func @vwin_release(%vw: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %vw, @video_win::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %layer = layout.load %vw, @video_win::@layer : !llvm.ptr -> !llvm.ptr
      %hasl = llvm.icmp "ne" %layer, %z : !llvm.ptr
      scf.if %hasl {
        llvm.call @compositor_image_layer_free(%layer) : (!llvm.ptr) -> ()
      }
      %sf = layout.load %vw, @video_win::@surf : !llvm.ptr -> !llvm.ptr
      %hass = llvm.icmp "ne" %sf, %z : !llvm.ptr
      scf.if %hass {
        llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
      }
      %sc = layout.load %vw, @video_win::@scene : !llvm.ptr -> !llvm.ptr
      %hasc = llvm.icmp "ne" %sc, %z : !llvm.ptr
      scf.if %hasc {
        llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%vw) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- the window's client ------------------------------------------------===//

  // size: the letterbox surface at any size (drawn scaled).
  func.func private @vw_size(%vw: !llvm.ptr, %w: i64, %h: i64, %scale: i64) -> !llvm.ptr {
    %sf = layout.load %vw, @video_win::@surf : !llvm.ptr -> !llvm.ptr
    return %sf : !llvm.ptr
  }

  // close: the layer goes now (a running playback sees @closed), then the
  // window's reference.
  func.func private @vw_close(%vw: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    layout.store %c1, %vw, @video_win::@closed : i64, !llvm.ptr
    %layer = layout.load %vw, @video_win::@layer : !llvm.ptr -> !llvm.ptr
    layout.store %z, %vw, @video_win::@layer : !llvm.ptr, !llvm.ptr
    llvm.call @compositor_image_layer_free(%layer) : (!llvm.ptr) -> ()
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    func.call @vwin_release(%vw) : (!llvm.ptr) -> ()
    return
  }

  //===-- presenting ---------------------------------------------------------===//

  // The first frame with the desktop: the window (waiting for its
  // content), the layer, the letterbox surface, then the content.  0,
  // -ENODEV (no desktop: nothing made) or -errno (a window opened is
  // closed again; its close frees what was made).
  func.func private @window_open(%vw: !llvm.ptr, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cl = llvm.mlir.addressof @vw_client : !llvm.ptr
    %fsize = work.fn_addr @vw_size
    %fclose = work.fn_addr @vw_close
    layout.store %fsize, %cl, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %fclose, %cl, @desk_client::@close : !llvm.ptr, !llvm.ptr
    %app = llvm.mlir.addressof @vw_app : !llvm.ptr
    %title = llvm.mlir.addressof @vw_title : !llvm.ptr
    %ff = layout.constant @DESK_WIN_FLOAT
    %fc = layout.constant @DESK_WIN_CONTENT
    %flags = arith.ori %ff, %fc : i64
    %w = layout.load %vw, @video_win::@w : !llvm.ptr -> i64
    %h = layout.load %vw, @video_win::@h : !llvm.ptr -> i64
    // The window's reference, given back by its close.
    %rp = layout.addr %vw, @video_win::@refs : !llvm.ptr
    %o1 = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    %id = func.call @desk_window_open(%cl, %vw, %app, %title, %c5, %flags, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %opened = arith.cmpi sge, %id, %c0 : i64
    cf.cond_br %opened, ^layer, ^unopened
  ^unopened:
    %o2 = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    cf.br ^out(%id : i64)
  ^layer:
    layout.store %id, %vw, @video_win::@win : i64, !llvm.ptr
    %layer = llvm.call @compositor_image_layer_new(%img) : (!llvm.ptr) -> !llvm.ptr
    %bg = layout.constant @COMP_LETTERBOX
    %sc = llvm.call @scene_new(%c16, %c16, %c1, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %hsc = llvm.icmp "ne" %sc, %z : !llvm.ptr
    %sf = scf.if %hsc -> (!llvm.ptr) {
      %x = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    // The record owns what was made (vwin_release frees it).
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    layout.store %layer, %vw, @video_win::@layer : !llvm.ptr, !llvm.ptr
    layout.store %sf, %vw, @video_win::@surf : !llvm.ptr, !llvm.ptr
    layout.store %sc, %vw, @video_win::@scene : !llvm.ptr, !llvm.ptr
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    %hl = llvm.icmp "ne" %layer, %z : !llvm.ptr
    %hsf = llvm.icmp "ne" %sf, %z : !llvm.ptr
    %made = arith.andi %hl, %hsf : i1
    cf.cond_br %made, ^commit, ^drop(%enomem : i64)
  ^commit:
    %rc = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^content, ^drop(%rc : i64)
  ^content:
    %rt = func.call @desk_window_content(%id, %layer, %w, %h) : (i64, !llvm.ptr, i64, i64) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^out(%c0 : i64), ^drop(%rt : i64)
  ^drop(%e: i64):
    // A window the user closed meanwhile answers -ENOENT here.
    %rcl = func.call @desk_window_close(%id) : (i64) -> i64
    cf.br ^out(%e : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @vwin_present(%vw: !llvm.ptr, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %ecanceled = arith.constant -125 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %scr = layout.load %vw, @video_win::@screen : !llvm.ptr -> i64
    %noscr = arith.cmpi eq, %scr, %c0 : i64
    %wid = layout.load %vw, @video_win::@win : !llvm.ptr -> i64
    %nowin = arith.cmpi slt, %wid, %c0 : i64
    %first = arith.andi %noscr, %nowin : i1
    cf.cond_br %first, ^open, ^frame
  ^open:
    %ro = func.call @window_open(%vw, %img) : (!llvm.ptr, !llvm.ptr) -> i64
    %nodesk = arith.cmpi eq, %ro, %enodev : i64
    cf.cond_br %nodesk, ^screen, ^out(%ro : i64)
  ^screen:
    %c1s = arith.constant 1 : i64
    layout.store %c1s, %vw, @video_win::@screen : i64, !llvm.ptr
    cf.br ^shared
  ^frame:
    %isscr = arith.cmpi ne, %scr, %c0 : i64
    cf.cond_br %isscr, ^shared, ^window
  ^shared:
    %sw = layout.load %vw, @video_win::@w : !llvm.ptr -> i64
    %sh = layout.load %vw, @video_win::@h : !llvm.ptr -> i64
    %rsh = llvm.call @screen_show(%img, %sw, %sh, %z) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^out(%rsh : i64)
  ^window:
    func.call @lock(%vw) : (!llvm.ptr) -> ()
    %closed = layout.load %vw, @video_win::@closed : !llvm.ptr -> i64
    %isc = arith.cmpi ne, %closed, %c0 : i64
    %r = scf.if %isc -> (i64) {
      scf.yield %ecanceled : i64
    } else {
      %layer = layout.load %vw, @video_win::@layer : !llvm.ptr -> !llvm.ptr
      %x = llvm.call @compositor_image_layer_set(%layer, %img) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    func.call @unlock(%vw) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }
}
