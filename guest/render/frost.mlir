// Wallpaper and frost images of the compositor (render/compositor.mlir;
// docs/DESIGN.md Elevation & Depth, The Blur Once Rule).
//
// The wallpaper is shown as one display-size opaque image, drawn by an
// exact copy (render/canvas.mlir canvas_draw_image at its own size):
// frost_wall makes it from the image given, scaled to cover the display
// (the larger of the two axis ratios, rounded up, so no band of the
// ground shows; CSS background-size: cover) and centred, bilinearly
// (render/texsample.mlir), over the ground colour; an opaque image of the
// display's size is used as it is.
//
// Frost is the wallpaper blurred once into one opaque display-size image
// that a frosted layer draws clipped to its shape by an exact copy, so no
// frame blurs anything (Apple's vibrancy and Hyprland's blur-behind
// sample live content each frame; here the source is the static
// wallpaper, so the blur is computed once per wallpaper, display size
// and colour scheme).  frost_make:
//   1 quarter    the wallpaper reduced to ceil(w / 4) x ceil(h / 4) by
//                4 x 4 box averages (the pixels of each block inside the
//                image, rounded to nearest): the reduction of the
//                compositor's drop shadows (render/frame.mlir, two 2 x 2
//                mip levels) in one pass, no aliasing before the blur
//   2 extend     the quarter image framed by P = 3 TH_FROST_R pixels on
//                every side, each a copy of the nearest edge pixel
//                (clamp to edge: SVG feGaussianBlur edgeMode="duplicate",
//                CSS backdrop-filter's edge handling): the blur's reach,
//                so the blur near the display's edges averages the
//                wallpaper's own edge colours, never transparency (no
//                darkened rim, and a uniform wallpaper stays exactly
//                uniform)
//   3 blur       three box passes of radius TH_FROST_R over the framed
//                image (lib/math/boxblur.mlir boxblur_argb: an almost-
//                Gaussian blur, sigma = sqrt(3 r (r + 1)) quarter pixels,
//                about 73 display pixels at r = 10; Kovesi, "Fast Almost-
//                Gaussian Filtering", DICTA 2010); its interior is the
//                quarter image blurred with clamped edges
//   4 upscale    the interior, bilinear to w x h (canvas_draw_image)
//   5 tint       the scheme's TH_VIBRANCY colour composited over it
//                (canvas_fill_rect: source-over in linear light)
// Without a wallpaper the frost is the tint over the ground colour,
// uniform.  Steps 1, 2 and the interior's copy are row-parallel loops
// (work.parallel_for, one row per iteration), the blur, upscale and tint
// parallel inside their modules; every pixel is computed by one iteration with the serial
// arithmetic, so the result does not depend on the CPUs.
//
//   frost_wall(src, w, h, ground) -> image | null: the display-size
//       wallpaper (a new reference; src itself, retained, when it is
//       opaque and w x h); null when out of memory or src has no pixels
//   frost_make(wall, w, h, ground, tint) -> image | null: the frost image
//       (opaque, w x h, one reference) of display-size wallpaper wall
//       (null: none); null when out of memory
// Cost (w x h display, n = w h): frost_wall O(n), frost_make O(n) work
// (the quarter pass reads n pixels, the blur O(n / 16 + perimeter), the
// upscale and tint write n), O(n / 16) extra memory; measured in
// test_frost_bench.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @boxblur_argb(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64

  // A canvas over ARGB image img's w x h pixels into cv.
  func.func private @canvas_on(%cv: !llvm.ptr, %img: !llvm.ptr, %w: i64, %h: i64) {
    %c4 = arith.constant 4 : i64
    %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %stride = arith.muli %w, %c4 : i64
    llvm.call @canvas_init(%cv, %px, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func @frost_wall(%src: !llvm.ptr, %w: i64, %h: i64, %ground: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sw = layout.load %src, @scene_image::@width : !llvm.ptr -> i64
    %sh = layout.load %src, @scene_image::@height : !llvm.ptr -> i64
    %op = layout.load %src, @scene_image::@opaque : !llvm.ptr -> i64
    %ew = arith.cmpi eq, %sw, %w : i64
    %eh = arith.cmpi eq, %sh, %h : i64
    %opq = arith.cmpi eq, %op, %c1 : i64
    %e0 = arith.andi %ew, %eh : i1
    %as_is = arith.andi %e0, %opq : i1
    cf.cond_br %as_is, ^share, ^make
  ^share:
    llvm.call @scene_image_retain(%src) : (!llvm.ptr) -> ()
    return %src : !llvm.ptr
  ^make:
    %spx = llvm.call @scene_image_pixels(%src) : (!llvm.ptr) -> !llvm.ptr
    %nospx = llvm.icmp "eq" %spx, %z : !llvm.ptr
    cf.cond_br %nospx, ^none, ^blank
  ^blank:
    %img = llvm.call @scene_image_blank(%w, %h, %c1) : (i64, i64, i64) -> !llvm.ptr
    %noimg = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %noimg, ^none, ^draw
  ^draw:
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @canvas_on(%cv, %img, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    // Cover: the display's width when it is relatively wider (w sh >= h
    // sw), else its height; the other side rounded up.
    %a = arith.muli %w, %sh : i64
    %b = arith.muli %h, %sw : i64
    %wide = arith.cmpi sge, %a, %b : i64
    %swm = arith.subi %sw, %c1 : i64
    %shm = arith.subi %sh, %c1 : i64
    %chw0 = arith.addi %a, %swm : i64
    %chw = arith.divsi %chw0, %sw : i64
    %cwh0 = arith.addi %b, %shm : i64
    %cwh = arith.divsi %cwh0, %sh : i64
    %cw = arith.select %wide, %w, %cwh : i64
    %ch = arith.select %wide, %chw, %h : i64
    %dx0 = arith.subi %w, %cw : i64
    %dy0 = arith.subi %h, %ch : i64
    %dx = arith.divsi %dx0, %c2 : i64
    %dy = arith.divsi %dy0, %c2 : i64
    llvm.call @canvas_fill_rect(%cv, %c0, %c0, %w, %h, %ground) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_draw_image(%cv, %spx, %sw, %sh, %dx, %dy, %cw, %ch, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    return %img : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  // Quarter row qy of the w x h image src into dst (qw pixels, rows
  // stride words apart): each pixel the rounded mean of the source
  // pixels of its 4 x 4 block.
  func.func private @quarter_row(%src: !llvm.ptr, %w: i64, %h: i64, %dst: !llvm.ptr, %qw: i64, %stride: i64, %qy: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %y0 = arith.muli %qy, %c4 : i64
    %y4 = arith.addi %y0, %c4 : i64
    %y1 = arith.minsi %y4, %h : i64
    %ny = arith.subi %y1, %y0 : i64
    scf.for %qx = %c0 to %qw step %c1 : i64 {
      %x0 = arith.muli %qx, %c4 : i64
      %x4 = arith.addi %x0, %c4 : i64
      %x1 = arith.minsi %x4, %w : i64
      %nx = arith.subi %x1, %x0 : i64
      %s:4 = scf.for %y = %y0 to %y1 step %c1 iter_args(%sa = %c0, %sr = %c0, %sg = %c0, %sb = %c0) -> (i64, i64, i64, i64) : i64 {
        %row = arith.muli %y, %w : i64
        %t:4 = scf.for %x = %x0 to %x1 step %c1 iter_args(%ta = %sa, %tr = %sr, %tg = %sg, %tb = %sb) -> (i64, i64, i64, i64) : i64 {
          %i = arith.addi %row, %x : i64
          %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %v32 = llvm.load %p : !llvm.ptr -> i32
          %v = arith.extui %v32 : i32 to i64
          %va = arith.shrui %v, %c24 : i64
          %vr0 = arith.shrui %v, %c16 : i64
          %vr = arith.andi %vr0, %c255 : i64
          %vg0 = arith.shrui %v, %c8 : i64
          %vg = arith.andi %vg0, %c255 : i64
          %vb = arith.andi %v, %c255 : i64
          %na = arith.addi %ta, %va : i64
          %nr = arith.addi %tr, %vr : i64
          %ng = arith.addi %tg, %vg : i64
          %nb = arith.addi %tb, %vb : i64
          scf.yield %na, %nr, %ng, %nb : i64, i64, i64, i64
        }
        scf.yield %t#0, %t#1, %t#2, %t#3 : i64, i64, i64, i64
      }
      %n = arith.muli %nx, %ny : i64
      %hn = arith.divui %n, %c2 : i64
      %a0 = arith.addi %s#0, %hn : i64
      %r0 = arith.addi %s#1, %hn : i64
      %g0 = arith.addi %s#2, %hn : i64
      %b0 = arith.addi %s#3, %hn : i64
      %a = arith.divui %a0, %n : i64
      %r = arith.divui %r0, %n : i64
      %g = arith.divui %g0, %n : i64
      %b = arith.divui %b0, %n : i64
      %as = arith.shli %a, %c24 : i64
      %rs = arith.shli %r, %c16 : i64
      %gs = arith.shli %g, %c8 : i64
      %v0 = arith.ori %as, %rs : i64
      %v1 = arith.ori %v0, %gs : i64
      %v2 = arith.ori %v1, %b : i64
      %v = arith.trunci %v2 : i64 to i32
      %qrow = arith.muli %qy, %stride : i64
      %qi = arith.addi %qrow, %qx : i64
      %qp = llvm.getelementptr %dst[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v, %qp : i32, !llvm.ptr
    }
    return
  }

  // Row y (0 .. ph) of the framed image f (pw x ph, the quarter image's
  // qw x qh at (p, p)): the padding of interior rows (p <= y < p + qh)
  // copies their edge pixels; a frame row copies the nearest interior
  // row whole.
  func.func private @extend_row(%f: !llvm.ptr, %pw: i64, %qw: i64, %qh: i64, %p: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %row = arith.muli %y, %pw : i64
    %ylo = arith.cmpi slt, %y, %p : i64
    %pq = arith.addi %p, %qh : i64
    %yhi = arith.cmpi sge, %y, %pq : i64
    %frame = arith.ori %ylo, %yhi : i1
    scf.if %frame {
      // The nearest interior row, padded first (it is: interior rows
      // pad in the loop before the frame rows, below).
      %last = arith.subi %pq, %c1 : i64
      %src = arith.select %ylo, %p, %last : i64
      %srow = arith.muli %src, %pw : i64
      %sp = llvm.getelementptr %f[%srow] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %dp = llvm.getelementptr %f[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %bytes = arith.muli %pw, %c4 : i64
      %cp = llvm.call @memcpy(%dp, %sp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      %li = arith.addi %row, %p : i64
      %qm = arith.subi %qw, %c1 : i64
      %ri0 = arith.addi %row, %p : i64
      %ri = arith.addi %ri0, %qm : i64
      %lp = llvm.getelementptr %f[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %rp = llvm.getelementptr %f[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %lv = llvm.load %lp : !llvm.ptr -> i32
      %rv = llvm.load %rp : !llvm.ptr -> i32
      %ro0 = arith.addi %ri, %c1 : i64
      scf.for %x = %c0 to %p step %c1 : i64 {
        %a = arith.addi %row, %x : i64
        %b = arith.addi %ro0, %x : i64
        %ap = llvm.getelementptr %f[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %bp = llvm.getelementptr %f[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %lv, %ap : i32, !llvm.ptr
        llvm.store %rv, %bp : i32, !llvm.ptr
      }
    }
    return
  }

  // Interior row y of the framed image f into row y of q (qw words).
  func.func private @interior_row(%f: !llvm.ptr, %pw: i64, %q: !llvm.ptr, %qw: i64, %p: i64, %y: i64) {
    %c4 = arith.constant 4 : i64
    %fy = arith.addi %y, %p : i64
    %fr = arith.muli %fy, %pw : i64
    %fo = arith.addi %fr, %p : i64
    %qo = arith.muli %y, %qw : i64
    %sp = llvm.getelementptr %f[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %dp = llvm.getelementptr %q[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %bytes = arith.muli %qw, %c4 : i64
    %cp = llvm.call @memcpy(%dp, %sp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func @frost_make(%wall: !llvm.ptr, %w: i64, %h: i64, %ground: i64, %tint: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img = llvm.call @scene_image_blank(%w, %h, %c1) : (i64, i64, i64) -> !llvm.ptr
    %noimg = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %noimg, ^none, ^canvas
  ^canvas:
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @canvas_on(%cv, %img, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %nowall = llvm.icmp "eq" %wall, %z : !llvm.ptr
    cf.cond_br %nowall, ^solid, ^blur
  ^solid:
    llvm.call @canvas_fill_rect(%cv, %c0, %c0, %w, %h, %ground) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    cf.br ^tint
  ^blur:
    %wpx = llvm.call @scene_image_pixels(%wall) : (!llvm.ptr) -> !llvm.ptr
    %w3 = arith.addi %w, %c3 : i64
    %h3 = arith.addi %h, %c3 : i64
    %qw = arith.divui %w3, %c4 : i64
    %qh = arith.divui %h3, %c4 : i64
    %r = layout.constant @TH_FROST_R
    %p = arith.muli %r, %c3 : i64
    %p2 = arith.addi %p, %p : i64
    %pw = arith.addi %qw, %p2 : i64
    %ph = arith.addi %qh, %p2 : i64
    %pn = arith.muli %pw, %ph : i64
    %pb = arith.muli %pn, %c4 : i64
    %f = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %nf = llvm.icmp "eq" %f, %z : !llvm.ptr
    %nt = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    %nw = llvm.icmp "eq" %wpx, %z : !llvm.ptr
    %b0 = arith.ori %nf, %nt : i1
    %bad = arith.ori %b0, %nw : i1
    cf.cond_br %bad, ^fail(%f, %tmp : !llvm.ptr, !llvm.ptr), ^reduce
  ^reduce:
    // The quarter image into the frame's interior, then its padding:
    // interior rows' sides, then the frame rows above and below.
    %prow = arith.muli %p, %pw : i64
    %porg = arith.addi %prow, %p : i64
    %fin = llvm.getelementptr %f[%porg] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    work.parallel_for %c0 to %qh {
    ^bb0(%qy: i64):
      func.call @quarter_row(%wpx, %w, %h, %fin, %qw, %pw, %qy) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> ()
      work.parallel_yield
    }
    %pq = arith.addi %p, %qh : i64
    work.parallel_for %p to %pq {
    ^bb0(%y: i64):
      func.call @extend_row(%f, %pw, %qw, %qh, %p, %y) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      work.parallel_yield
    }
    work.parallel_for %c0 to %p {
    ^bb0(%k: i64):
      func.call @extend_row(%f, %pw, %qw, %qh, %p, %k) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %kb = arith.addi %pq, %k : i64
      func.call @extend_row(%f, %pw, %qw, %qh, %p, %kb) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      work.parallel_yield
    }
    %rb = llvm.call @boxblur_argb(%f, %tmp, %pw, %ph, %r, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %blurred = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %blurred, ^upscale, ^fail(%f, %tmp : !llvm.ptr, !llvm.ptr)
  ^upscale:
    // The interior, contiguous (into tmp), scaled up.
    work.parallel_for %c0 to %qh {
    ^bb0(%y: i64):
      func.call @interior_row(%f, %pw, %tmp, %qw, %p, %y) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
      work.parallel_yield
    }
    llvm.call @canvas_draw_image(%cv, %tmp, %qw, %qh, %c0, %c0, %w, %h, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    cf.br ^tint
  ^tint:
    llvm.call @canvas_fill_rect(%cv, %c0, %c0, %w, %h, %tint) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return %img : !llvm.ptr
  ^fail(%fq: !llvm.ptr, %ft: !llvm.ptr):
    llvm.call @free(%fq) : (!llvm.ptr) -> ()
    llvm.call @free(%ft) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    cf.br ^none
  ^none:
    return %z : !llvm.ptr
  }
}
