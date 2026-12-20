// The screen presenter: a picture over the whole display without the
// desktop (spec 16.1, 17.5): the `view` command and the `resize` preview
// with desktop=off and in the test image, the video player's windowed
// output without the desktop (media/videowin.mlir), the compositor and
// media tests.  It is two compositor layers (render/compositor.mlir) at
// z COMP_Z_SCREEN (below every other layer): a letterbox, a 16 x 16
// opaque black producer surface committed once and drawn scaled over the
// whole display (COMP_STYLE_FILL: the compositor keeps it at the display's
// size, a rebuild's first frame included) (a constant colour scales exactly), and above it an image
// layer showing the picture unscaled or scaled to w x h, centred (offset
// floor((W - w) / 2), floor((H - h) / 2)).  A new picture swaps the image
// layer's image (compositor_image_layer_set): one command edit and the
// redraw of the picture's rect; planar Y'CbCr pictures are converted and
// scaled by the GPU renderer's shader, or drawn from their cached
// conversion on the CPU.  Made on first use and kept: the last picture
// stays until the next one.  A display change places both layers again
// for the new size (compositor_display_listen).
//
//   screen_show(img, w, h, tag) -> 0 | -EINVAL (img null, w or h <= 0 or
//       larger than the display) | -ENODEV (no compositor) | -ENOMEM |
//       the compositor's error: img (a scene image, ARGB or planar; a
//       reference is taken) is drawn at w x h; tag (null: none) is then
//       reported (compositor_report: "<tag>: presented WxH sha256 <hex>"
//       once a frame shows it)
//   screen_show_words(px, w, h, tag) -> the same for a copy of w x h
//       premultiplied 0xAARRGGBB words (stride w * 4) drawn unscaled
// Concurrency: any task; @scr_lock (a spin lock: nothing here blocks)
// serialises the callers and the display listener and is taken before
// the compositor's lock.  O(COMP_LAYERS) per picture besides the copy of
// screen_show_words (O(w h)).
// State: the @scr_* globals below, one screen.
module {
  llvm.mlir.global internal @scr_lock(0 : i64) {alignment = 8 : i64} : i64
  // The image layer's handle (null: not made yet), the letterbox surface
  // and its scene, the picture's size.
  llvm.mlir.global internal @scr_layer() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scr_surf() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scr_scene() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scr_size(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>

  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_display_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_new(!llvm.ptr) -> !llvm.ptr
  llvm.func @compositor_image_layer_set(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  // Lock held: the letterbox over dw x dh and the picture centred.  0 or
  // the compositor's error.
  func.func private @place(%dw: i64, %dh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %zs = layout.constant @COMP_Z_SCREEN
    %gs = llvm.mlir.addressof @scr_surf : !llvm.ptr
    %gl = llvm.mlir.addressof @scr_layer : !llvm.ptr
    %gz = llvm.mlir.addressof @scr_size : !llvm.ptr
    %sf = llvm.load %gs : !llvm.ptr -> !llvm.ptr
    %layer = llvm.load %gl : !llvm.ptr -> !llvm.ptr
    %gz1 = llvm.getelementptr %gz[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %w = llvm.load %gz : !llvm.ptr -> i64
    %h = llvm.load %gz1 : !llvm.ptr -> i64
    // The letterbox is a fill layer: the compositor keeps it over the
    // whole display, also in a rebuild's first frame.
    %ssz = layout.size @comp_style
    %fsty = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %zb = arith.constant 0 : i8
    %m = llvm.call @memset(%fsty, %zb, %ssz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %fill = layout.constant @COMP_STYLE_FILL
    layout.store %fill, %fsty, @comp_style::@flags : i64, !llvm.ptr
    %r0 = llvm.call @compositor_layer_show(%sf, %c0, %c0, %dw, %dh, %zs, %c255, %fsty) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r0, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %dx = arith.subi %dw, %w : i64
      %dy = arith.subi %dh, %h : i64
      %x = arith.divsi %dx, %c2 : i64
      %y = arith.divsi %dy, %c2 : i64
      %r1 = llvm.call @compositor_layer_show(%layer, %x, %y, %w, %h, %zs, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %r1 : i64
    } else {
      scf.yield %r0 : i64
    }
    return %r : i64
  }

  // The display listener (compositor loop task, outside its lock).
  func.func private @scr_display(%ctx: !llvm.ptr, %dw: i64, %dh: i64, %scale: i64) {
    %l = llvm.mlir.addressof @scr_lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %r = func.call @place(%dw, %dh) : (i64, i64) -> i64
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  // Lock held, first use: the letterbox surface and the image layer of
  // img, and the display listener.  0, -ENOMEM or the listener's error.
  func.func private @make(%img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %black = layout.constant @COMP_LETTERBOX
    %sc = llvm.call @scene_new(%c16, %c16, %c1, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %nosc = llvm.icmp "eq" %sc, %z : !llvm.ptr
    cf.cond_br %nosc, ^out(%enomem : i64), ^surf
  ^surf:
    %sf = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosf = llvm.icmp "eq" %sf, %z : !llvm.ptr
    cf.cond_br %nosf, ^nosurf, ^commit
  ^nosurf:
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    cf.br ^out(%enomem : i64)
  ^commit:
    %rc = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    %layer = llvm.call @compositor_image_layer_new(%img) : (!llvm.ptr) -> !llvm.ptr
    %nol = llvm.icmp "eq" %layer, %z : !llvm.ptr
    %cok = arith.cmpi eq, %rc, %c0 : i64
    %t = arith.constant true
    %cbad = arith.xori %cok, %t : i1
    %bad = arith.ori %cbad, %nol : i1
    cf.cond_br %bad, ^undo(%sf, %sc, %layer, %rc : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64), ^listen
  ^undo(%usf: !llvm.ptr, %usc: !llvm.ptr, %ul: !llvm.ptr, %ue: i64):
    llvm.call @compositor_image_layer_free(%ul) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%usf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%usc) : (!llvm.ptr) -> ()
    %e = arith.select %cbad, %ue, %enomem : i64
    cf.br ^out(%e : i64)
  ^listen:
    %fn = work.fn_addr @scr_display
    %rl = llvm.call @compositor_display_listen(%fn, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %rl, %c0 : i64
    cf.cond_br %lok, ^keep, ^undo(%sf, %sc, %layer, %rl : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  ^keep:
    %gs = llvm.mlir.addressof @scr_surf : !llvm.ptr
    %gc = llvm.mlir.addressof @scr_scene : !llvm.ptr
    %gl = llvm.mlir.addressof @scr_layer : !llvm.ptr
    llvm.store %sf, %gs : !llvm.ptr, !llvm.ptr
    llvm.store %sc, %gc : !llvm.ptr, !llvm.ptr
    llvm.store %layer, %gl : !llvm.ptr, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func private @show(%src: !llvm.ptr, %w: i64, %h: i64, %tag: !llvm.ptr, %copy: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %noimg = llvm.icmp "eq" %src, %z : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %sz = arith.andi %wp, %hp : i1
    %t = arith.constant true
    %nosz = arith.xori %sz, %t : i1
    %bad = arith.ori %noimg, %nosz : i1
    cf.cond_br %bad, ^out(%einval : i64), ^display
  ^display:
    %size = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %hp1 = llvm.getelementptr %size[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rs = llvm.call @compositor_surface_size(%size, %hp1) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^fits, ^out(%rs : i64)
  ^fits:
    %dw = llvm.load %size : !llvm.ptr -> i64
    %dh = llvm.load %hp1 : !llvm.ptr -> i64
    %w1 = arith.cmpi sle, %w, %dw : i64
    %h1 = arith.cmpi sle, %h, %dh : i64
    %in = arith.andi %w1, %h1 : i1
    cf.cond_br %in, ^prepare, ^out(%einval : i64)
  ^prepare:
    cf.cond_br %copy, ^copy, ^show(%src : !llvm.ptr)
  ^copy:
    %owned = llvm.call @scene_image_new(%src, %w, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %owned, %z : !llvm.ptr
    %enomem = arith.constant -12 : i64
    cf.cond_br %none, ^out(%enomem : i64), ^show(%owned : !llvm.ptr)
  ^show(%img: !llvm.ptr):
    %l = llvm.mlir.addressof @scr_lock : !llvm.ptr
    %gl = llvm.mlir.addressof @scr_layer : !llvm.ptr
    %gz = llvm.mlir.addressof @scr_size : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %layer = llvm.load %gl : !llvm.ptr -> !llvm.ptr
    %fresh = llvm.icmp "eq" %layer, %z : !llvm.ptr
    %r0 = scf.if %fresh -> (i64) {
      %x = func.call @make(%img) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @compositor_image_layer_set(%layer, %img) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %ok0 = arith.cmpi eq, %r0, %c0 : i64
    %r1 = scf.if %ok0 -> (i64) {
      %gz1 = llvm.getelementptr %gz[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %w, %gz : i64, !llvm.ptr
      llvm.store %h, %gz1 : i64, !llvm.ptr
      %x = func.call @place(%dw, %dh) : (i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %r0 : i64
    }
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %hastag = llvm.icmp "ne" %tag, %z : !llvm.ptr
    %rep = arith.andi %ok1, %hastag : i1
    %r2 = scf.if %rep -> (i64) {
      %x = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    scf.if %copy {
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%r2 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @screen_show(%img: !llvm.ptr, %w: i64, %h: i64, %tag: !llvm.ptr) -> i64 {
    %copy = arith.constant false
    %r = func.call @show(%img, %w, %h, %tag, %copy) : (!llvm.ptr, i64, i64, !llvm.ptr, i1) -> i64
    return %r : i64
  }

  func.func @screen_show_words(%px: !llvm.ptr, %w: i64, %h: i64, %tag: !llvm.ptr) -> i64 {
    %copy = arith.constant true
    %r = func.call @show(%px, %w, %h, %tag, %copy) : (!llvm.ptr, i64, i64, !llvm.ptr, i1) -> i64
    return %r : i64
  }
}
