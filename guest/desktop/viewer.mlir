// Image viewer core (the viewer window's model): one decoded image, its
// copy fitted to the window's box, and the view's zoom and pan.
//
// Decoding.  viewer_load_buf decodes an image file's bytes with every format media/view.mlir
// image_decode supports (PNG, GIF, JPEG, BMP, QOI, WebP, PPM/PGM, TGA;
// alpha composited over black, so pixels are opaque).  The image is kept
// once, as a scene image (render/scene.mlir scene_image_new: one copy of
// the decoder's words, the decoder's buffer freed at once), which a scene
// draws exactly at 100 % with no further copy.  When planar is requested
// (the viewer window asks for it when the compositor converts Y'CbCr on
// the GPU, compositor_ycbcr_gpu) and jpeg_ycbcr_info accepts a JPEG, its planes
// are decoded unconverted into a planar scene image instead
// (scene_ycbcr_new, jpeg_decode_ycbcr): no colour conversion or scaling
// on the CPU at all, the GPU converts and scales it when drawing (the
// footprint-sampling ycbcr shader, render/gpurender.mlir), as `view` and
// video playback do (spec 18.3).
//
// Fit.  VIEWER_FIT shows the whole image in the box, centred, at the
// largest size with its aspect ratio that fits (media/scale.mlir
// scale_fit) but never above the source size (CSS object-fit:
// scale-down, the "best fit" of GNOME Loupe and Eye of GNOME: enlarging
// adds no detail, only blur).  A smaller fit is made once per box size by
// area averaging (media/scale.mlir scale_area: each destination pixel the
// exact overlap-weighted mean of the source pixels it covers, integer
// weights, rounded; parallel bands, bit-identical however split) into a
// fitted scene image drawn 1:1, so a frame never resamples.  Chosen over:
//   * Lanczos-3 (Pillow Image.resize LANCZOS, libvips vips_reduce): its
//     support grows with the shrink factor s to 6 s taps per axis, about
//     3x the reads of area averaging's s + 1 per axis at large factors,
//     and it rings (overshoot clamped at edges); for a one-time downscale
//     the sharpness gain is confined to factors near 1, where libvips
//     itself (vips_resize) does the integer part of the shrink as a box
//     average (vips_shrink) and only the residual under 2x with Lanczos.
//   * Bilinear on mipmaps (GPU texture sampling; Skia's medium filter
//     quality): 4/3 the memory for the pyramid, and blur or aliasing at
//     ratios between levels; it pays off for continuous zoom redrawn
//     every frame, which this view (two zoom levels, a box that changes
//     only on layout) does not do.
// Averaging is done on the stored sRGB-encoded values, as libvips,
// Pillow and Skia downscale by default; a gamma-correct (linear-light)
// average would need 16-bit intermediates and a per-sample conversion.
//
// View.  VIEWER_ACTUAL shows the source 1:1: centred on an axis where it
// is smaller than the box, else from the pan offset (px, py) (the source
// pixel at the box's top left), clamped to [0, source - box].  Switching
// to 100 % keeps the source point under the anchor (ax, ay) fixed (zoom
// about the pointer, as Loupe and macOS Preview do).
//
// API (v: viewer_new's record; box coordinates are device pixels with the
// box's top left at 0, 0; errors negative errno):
//   viewer_new() -> v | null
//   viewer_free(v)                    releases the images
//   viewer_load_buf(v, buf, len, planar) -> 0 | -EINVAL (not an image,
//       malformed or truncated) | -ENOMEM: decodes buf (len bytes);
//       planar != 0 asks for planar Y'CbCr (JPEG only, else words).  On
//       success the image replaces the old one, the zoom is VIEWER_FIT
//       and the view is not laid out; on failure the viewer is unchanged.
//       O(decoder + w h)
//   viewer_layout(v, w, h) -> 0 | -EINVAL (w or h <= 0) | -ENODATA (no
//       image): the box is w x h and the fitted size follows; a fitted
//       copy of another size is dropped.  O(1)
//   viewer_fit_need(v, out) -> i1: a word image's fitted copy is smaller
//       than the source and not made yet; out = {fw, fh}.  O(1)
//   viewer_source(v) -> image | null: the source image, retained for the
//       caller (release it)
//   viewer_fit_make(src, fw, fh) -> image | null (no memory): the area
//       average of src at fw x fh; touches no viewer, so it runs outside
//       the caller's lock.  O(sw sh + fw fh), parallel bands
//   viewer_fit_install(v, img) -> 0 | -ESTALE (the layout changed since:
//       the caller releases img): img becomes the fitted copy (the viewer
//       takes the caller's reference)
//   viewer_fit(v) -> 0 | -ENOMEM: the three above in one call
//   viewer_zoom(v, mode, ax, ay) -> 0 | -EINVAL (mode not VIEWER_FIT or
//       VIEWER_ACTUAL) | -ENODATA (not laid out).  O(1)
//   viewer_pan(v, dx, dy) -> 0 | -ENODATA: at 100 % moves the view dx, dy
//       source pixels (right, down), clamped; nothing at fit.  O(1)
//   viewer_place(v, out) -> image | null (not laid out): the scene image
//       to draw and out = {x, y, w, h}, its rectangle in box coordinates
//       (it extends past the box at 100 %: the caller clips to the box).
//       A word image is drawn at its own size; a planar one at fit, and
//       a word image whose fitted copy is not made yet, scaled to w x h.  The image stays valid until the next
//       viewer_load_buf, viewer_layout, viewer_fit* or viewer_free; retain it
//       to keep it.
//   viewer_info(v, out)   out = {format (image_probe code), source w, h,
//       planar, zoom, fitted w, h} (7 x i64)
// One task uses a viewer at a time (a lock of the caller's around every
// call but viewer_fit_make).  The area averaging runs as parallel bands
// (work.parallel_for): call viewer_fit_make / viewer_fit from a task
// that may block (the viewer window's own task, not the desktop task).
// State: @viewer (guest/layout/viewer.mlir).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @image_decode(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @jpeg_ycbcr_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_ycbcr(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_ycbcr_new(i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scale_fit(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64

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

  func.func @viewer_new() -> !llvm.ptr {
    %sz = layout.size @viewer
    %v = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %v : !llvm.ptr
  }

  func.func @viewer_free(%v: !llvm.ptr) {
    %src = layout.load %v, @viewer::@src : !llvm.ptr -> !llvm.ptr
    %fit = layout.load %v, @viewer::@fit : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%fit) : (!llvm.ptr) -> ()
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    return
  }

  // Planar Y'CbCr image of a JPEG jpeg_ycbcr_info accepted (yi: {w, h,
  // sx, sy}); *err set when null.
  func.func private @decode_planar(%buf: !llvm.ptr, %len: i64, %yi: !llvm.ptr, %err: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = func.call @ld(%yi, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%yi, %c1) : (!llvm.ptr, i64) -> i64
    %sx = func.call @ld(%yi, %c2) : (!llvm.ptr, i64) -> i64
    %sy = func.call @ld(%yi, %c3) : (!llvm.ptr, i64) -> i64
    %full = layout.constant @YCBCR_FULL
    %fsz = layout.size @ycbcr
    %frame = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %img = llvm.call @scene_ycbcr_new(%w, %h, %sx, %sy, %full, %frame) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %none, ^fail(%enomem : i64), ^planes
  ^planes:
    %r = llvm.call @jpeg_decode_ycbcr(%buf, %len, %frame, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^done, ^bad
  ^bad:
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    %nm = arith.cmpi eq, %r, %enomem : i64
    %e = arith.select %nm, %enomem, %einval : i64
    cf.br ^fail(%e : i64)
  ^done:
    return %img : !llvm.ptr
  ^fail(%x: i64):
    llvm.store %x, %err : i64, !llvm.ptr
    return %null : !llvm.ptr
  }

  // Word image of any format (info: {format, w, h}); *err set when null.
  func.func private @decode_words(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr, %err: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = llvm.call @image_decode(%buf, %len, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^copy, ^fail(%r : i64)
  ^copy:
    %px = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
    %w = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %img = llvm.call @scene_image_new(%px, %w, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %none = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %none, ^fail(%enomem : i64), ^done
  ^done:
    return %img : !llvm.ptr
  ^fail(%x: i64):
    llvm.store %x, %err : i64, !llvm.ptr
    return %null : !llvm.ptr
  }

  func.func @viewer_load_buf(%v: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %planar: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %neg = arith.cmpi slt, %len, %c0 : i64
    cf.cond_br %neg, ^out(%einval : i64), ^probe
  ^probe:
    %err = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %yi = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %want = arith.cmpi ne, %planar, %c0 : i64
    %yok = scf.if %want -> (i1) {
      %r = llvm.call @jpeg_ycbcr_info(%buf, %len, %yi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %img = scf.if %yok -> (!llvm.ptr) {
      %x = func.call @decode_planar(%buf, %len, %yi, %err) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      %x = func.call @decode_words(%buf, %len, %info, %err) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %none = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %none, ^failed, ^take
  ^failed:
    %e = llvm.load %err : !llvm.ptr -> i64
    cf.br ^out(%e : i64)
  ^take:
    %jpeg = arith.constant 3 : i64
    %fmt0 = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %fmt = arith.select %yok, %jpeg, %fmt0 : i64
    %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    %pl = arith.extui %yok : i1 to i64
    %osrc = layout.load %v, @viewer::@src : !llvm.ptr -> !llvm.ptr
    %ofit = layout.load %v, @viewer::@fit : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_image_release(%osrc) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%ofit) : (!llvm.ptr) -> ()
    %fitm = layout.constant @VIEWER_FIT
    layout.store %img, %v, @viewer::@src : !llvm.ptr, !llvm.ptr
    layout.store %w, %v, @viewer::@sw : i64, !llvm.ptr
    layout.store %h, %v, @viewer::@sh : i64, !llvm.ptr
    layout.store %fmt, %v, @viewer::@format : i64, !llvm.ptr
    layout.store %pl, %v, @viewer::@planar : i64, !llvm.ptr
    layout.store %null, %v, @viewer::@fit : !llvm.ptr, !llvm.ptr
    layout.store %c0, %v, @viewer::@fw : i64, !llvm.ptr
    layout.store %c0, %v, @viewer::@fh : i64, !llvm.ptr
    layout.store %c0, %v, @viewer::@bw : i64, !llvm.ptr
    layout.store %c0, %v, @viewer::@bh : i64, !llvm.ptr
    layout.store %fitm, %v, @viewer::@zoom : i64, !llvm.ptr
    layout.store %c0, %v, @viewer::@px : i64, !llvm.ptr
    layout.store %c0, %v, @viewer::@py : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }



  // Clamps the pan offsets to the source minus the box (0 when it fits).
  func.func private @clamp_pan(%v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %sw = layout.load %v, @viewer::@sw : !llvm.ptr -> i64
    %sh = layout.load %v, @viewer::@sh : !llvm.ptr -> i64
    %bw = layout.load %v, @viewer::@bw : !llvm.ptr -> i64
    %bh = layout.load %v, @viewer::@bh : !llvm.ptr -> i64
    %px = layout.load %v, @viewer::@px : !llvm.ptr -> i64
    %py = layout.load %v, @viewer::@py : !llvm.ptr -> i64
    %mx0 = arith.subi %sw, %bw : i64
    %my0 = arith.subi %sh, %bh : i64
    %mx = arith.maxsi %mx0, %c0 : i64
    %my = arith.maxsi %my0, %c0 : i64
    %x0 = arith.minsi %px, %mx : i64
    %y0 = arith.minsi %py, %my : i64
    %x = arith.maxsi %x0, %c0 : i64
    %y = arith.maxsi %y0, %c0 : i64
    layout.store %x, %v, @viewer::@px : i64, !llvm.ptr
    layout.store %y, %v, @viewer::@py : i64, !llvm.ptr
    return
  }

  func.func @viewer_layout(%v: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %ok = arith.andi %wp, %hp : i1
    cf.cond_br %ok, ^have, ^out(%einval : i64)
  ^have:
    %src = layout.load %v, @viewer::@src : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %src, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodata : i64), ^fit
  ^fit:
    %sw = layout.load %v, @viewer::@sw : !llvm.ptr -> i64
    %sh = layout.load %v, @viewer::@sh : !llvm.ptr -> i64
    %fx = arith.cmpi sle, %sw, %w : i64
    %fy = arith.cmpi sle, %sh, %h : i64
    %inside = arith.andi %fx, %fy : i1
    %sz = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    scf.if %inside {
      func.call @st(%sz, %c0, %sw) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%sz, %c1, %sh) : (!llvm.ptr, i64, i64) -> ()
    } else {
      // Never fails: every dimension is positive.
      %r = llvm.call @scale_fit(%sw, %sh, %w, %h, %sz) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    }
    %fw = func.call @ld(%sz, %c0) : (!llvm.ptr, i64) -> i64
    %fh = func.call @ld(%sz, %c1) : (!llvm.ptr, i64) -> i64
    // A fitted copy of another size is dropped (viewer_fit makes the new).
    %ofw = layout.load %v, @viewer::@fw : !llvm.ptr -> i64
    %ofh = layout.load %v, @viewer::@fh : !llvm.ptr -> i64
    %sw0 = arith.cmpi eq, %ofw, %fw : i64
    %sh0 = arith.cmpi eq, %ofh, %fh : i64
    %same = arith.andi %sw0, %sh0 : i1
    scf.if %same {
    } else {
      %ofit = layout.load %v, @viewer::@fit : !llvm.ptr -> !llvm.ptr
      llvm.call @scene_image_release(%ofit) : (!llvm.ptr) -> ()
      layout.store %null, %v, @viewer::@fit : !llvm.ptr, !llvm.ptr
    }
    layout.store %fw, %v, @viewer::@fw : i64, !llvm.ptr
    layout.store %fh, %v, @viewer::@fh : i64, !llvm.ptr
    layout.store %w, %v, @viewer::@bw : i64, !llvm.ptr
    layout.store %h, %v, @viewer::@bh : i64, !llvm.ptr
    func.call @clamp_pan(%v) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @viewer_fit_need(%v: !llvm.ptr, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fw = layout.load %v, @viewer::@fw : !llvm.ptr -> i64
    %fh = layout.load %v, @viewer::@fh : !llvm.ptr -> i64
    %sw = layout.load %v, @viewer::@sw : !llvm.ptr -> i64
    %sh = layout.load %v, @viewer::@sh : !llvm.ptr -> i64
    %pl = layout.load %v, @viewer::@planar : !llvm.ptr -> i64
    %fit = layout.load %v, @viewer::@fit : !llvm.ptr -> !llvm.ptr
    %laid = arith.cmpi sgt, %fw, %c0 : i64
    %nw = arith.cmpi ne, %fw, %sw : i64
    %nh = arith.cmpi ne, %fh, %sh : i64
    %smaller = arith.ori %nw, %nh : i1
    %words = arith.cmpi eq, %pl, %c0 : i64
    %missing = llvm.icmp "eq" %fit, %null : !llvm.ptr
    %a = arith.andi %laid, %smaller : i1
    %b = arith.andi %words, %missing : i1
    %need = arith.andi %a, %b : i1
    func.call @st(%out, %c0, %fw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %fh) : (!llvm.ptr, i64, i64) -> ()
    return %need : i1
  }

  func.func @viewer_source(%v: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %src = layout.load %v, @viewer::@src : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %src, %null : !llvm.ptr
    scf.if %some {
      llvm.call @scene_image_retain(%src) : (!llvm.ptr) -> ()
    }
    return %src : !llvm.ptr
  }

  func.func @viewer_fit_make(%src: !llvm.ptr, %fw: i64, %fh: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %img = llvm.call @scene_image_blank(%fw, %fh, %c1) : (i64, i64, i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %oom, ^out(%null : !llvm.ptr), ^area
  ^area:
    %sw = layout.load %src, @scene_image::@width : !llvm.ptr -> i64
    %sh = layout.load %src, @scene_image::@height : !llvm.ptr -> i64
    %spx = llvm.call @scene_image_pixels(%src) : (!llvm.ptr) -> !llvm.ptr
    %dpx = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %stride = arith.muli %fw, %c4 : i64
    %n = llvm.call @scale_area(%spx, %sw, %sh, %dpx, %stride, %fw, %fh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %fail = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %fail, ^drop, ^out(%img : !llvm.ptr)
  ^drop:
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    cf.br ^out(%null : !llvm.ptr)
  ^out(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @viewer_fit_install(%v: !llvm.ptr, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %estale = arith.constant -116 : i64
    %want = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %need = func.call @viewer_fit_need(%v, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    %c1 = arith.constant 1 : i64
    %fw = func.call @ld(%want, %c0) : (!llvm.ptr, i64) -> i64
    %fh = func.call @ld(%want, %c1) : (!llvm.ptr, i64) -> i64
    %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    %ew = arith.cmpi eq, %w, %fw : i64
    %eh = arith.cmpi eq, %h, %fh : i64
    %e = arith.andi %ew, %eh : i1
    %ok = arith.andi %need, %e : i1
    %r = scf.if %ok -> (i64) {
      layout.store %img, %v, @viewer::@fit : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %estale : i64
    }
    return %r : i64
  }

  func.func @viewer_fit(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %want = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %need = func.call @viewer_fit_need(%v, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %need, ^make, ^out(%c0 : i64)
  ^make:
    %fw = func.call @ld(%want, %c0) : (!llvm.ptr, i64) -> i64
    %fh = func.call @ld(%want, %c1) : (!llvm.ptr, i64) -> i64
    %src = layout.load %v, @viewer::@src : !llvm.ptr -> !llvm.ptr
    %img = func.call @viewer_fit_make(%src, %fw, %fh) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enomem : i64), ^set
  ^set:
    layout.store %img, %v, @viewer::@fit : !llvm.ptr, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @viewer_zoom(%v: !llvm.ptr, %mode: i64, %ax: i64, %ay: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %enodata = arith.constant -61 : i64
    %fitm = layout.constant @VIEWER_FIT
    %act = layout.constant @VIEWER_ACTUAL
    %isf = arith.cmpi eq, %mode, %fitm : i64
    %isa = arith.cmpi eq, %mode, %act : i64
    %ok = arith.ori %isf, %isa : i1
    cf.cond_br %ok, ^laid, ^out(%einval : i64)
  ^laid:
    %fw = layout.load %v, @viewer::@fw : !llvm.ptr -> i64
    %ready = arith.cmpi sgt, %fw, %c0 : i64
    cf.cond_br %ready, ^set, ^out(%enodata : i64)
  ^set:
    %cur = layout.load %v, @viewer::@zoom : !llvm.ptr -> i64
    %was = arith.cmpi eq, %cur, %fitm : i64
    %anchor = arith.andi %was, %isa : i1
    scf.if %anchor {
      // The source point under the anchor in the fitted view stays there.
      %sw = layout.load %v, @viewer::@sw : !llvm.ptr -> i64
      %sh = layout.load %v, @viewer::@sh : !llvm.ptr -> i64
      %fh = layout.load %v, @viewer::@fh : !llvm.ptr -> i64
      %bw = layout.load %v, @viewer::@bw : !llvm.ptr -> i64
      %bh = layout.load %v, @viewer::@bh : !llvm.ptr -> i64
      %gx = arith.subi %bw, %fw : i64
      %gy = arith.subi %bh, %fh : i64
      %ox = arith.divsi %gx, %c2 : i64
      %oy = arith.divsi %gy, %c2 : i64
      %rx0 = arith.subi %ax, %ox : i64
      %ry0 = arith.subi %ay, %oy : i64
      %rx1 = arith.maxsi %rx0, %c0 : i64
      %ry1 = arith.maxsi %ry0, %c0 : i64
      %rx = arith.minsi %rx1, %fw : i64
      %ry = arith.minsi %ry1, %fh : i64
      %nx = arith.muli %rx, %sw : i64
      %ny = arith.muli %ry, %sh : i64
      %sx = arith.divsi %nx, %fw : i64
      %sy = arith.divsi %ny, %fh : i64
      %px = arith.subi %sx, %ax : i64
      %py = arith.subi %sy, %ay : i64
      layout.store %px, %v, @viewer::@px : i64, !llvm.ptr
      layout.store %py, %v, @viewer::@py : i64, !llvm.ptr
      func.call @clamp_pan(%v) : (!llvm.ptr) -> ()
    }
    layout.store %mode, %v, @viewer::@zoom : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @viewer_pan(%v: !llvm.ptr, %dx: i64, %dy: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodata = arith.constant -61 : i64
    %fw = layout.load %v, @viewer::@fw : !llvm.ptr -> i64
    %ready = arith.cmpi sgt, %fw, %c0 : i64
    cf.cond_br %ready, ^pan, ^out(%enodata : i64)
  ^pan:
    %act = layout.constant @VIEWER_ACTUAL
    %zoom = layout.load %v, @viewer::@zoom : !llvm.ptr -> i64
    %at100 = arith.cmpi eq, %zoom, %act : i64
    scf.if %at100 {
      %px = layout.load %v, @viewer::@px : !llvm.ptr -> i64
      %py = layout.load %v, @viewer::@py : !llvm.ptr -> i64
      %nx = arith.addi %px, %dx : i64
      %ny = arith.addi %py, %dy : i64
      layout.store %nx, %v, @viewer::@px : i64, !llvm.ptr
      layout.store %ny, %v, @viewer::@py : i64, !llvm.ptr
      func.call @clamp_pan(%v) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Offset of an image extent e on a box axis b at 100 %: centred when
  // it fits, else at -pan.
  func.func private @axis(%e: i64, %b: i64, %pan: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %fits = arith.cmpi sle, %e, %b : i64
    %g = arith.subi %b, %e : i64
    %mid = arith.divsi %g, %c2 : i64
    %neg = arith.subi %c0, %pan : i64
    %r = arith.select %fits, %mid, %neg : i64
    return %r : i64
  }

  func.func @viewer_place(%v: !llvm.ptr, %out: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fw = layout.load %v, @viewer::@fw : !llvm.ptr -> i64
    %ready = arith.cmpi sgt, %fw, %c0 : i64
    cf.cond_br %ready, ^place, ^out(%null : !llvm.ptr)
  ^place:
    %fh = layout.load %v, @viewer::@fh : !llvm.ptr -> i64
    %sw = layout.load %v, @viewer::@sw : !llvm.ptr -> i64
    %sh = layout.load %v, @viewer::@sh : !llvm.ptr -> i64
    %bw = layout.load %v, @viewer::@bw : !llvm.ptr -> i64
    %bh = layout.load %v, @viewer::@bh : !llvm.ptr -> i64
    %px = layout.load %v, @viewer::@px : !llvm.ptr -> i64
    %py = layout.load %v, @viewer::@py : !llvm.ptr -> i64
    %src = layout.load %v, @viewer::@src : !llvm.ptr -> !llvm.ptr
    %fit = layout.load %v, @viewer::@fit : !llvm.ptr -> !llvm.ptr
    %zoom = layout.load %v, @viewer::@zoom : !llvm.ptr -> i64
    %act = layout.constant @VIEWER_ACTUAL
    %at100 = arith.cmpi eq, %zoom, %act : i64
    %hasfit = llvm.icmp "ne" %fit, %null : !llvm.ptr
    %fimg = arith.select %hasfit, %fit, %src : !llvm.ptr
    %img = arith.select %at100, %src, %fimg : !llvm.ptr
    %w = arith.select %at100, %sw, %fw : i64
    %h = arith.select %at100, %sh, %fh : i64
    %zx = arith.constant 0 : i64
    %panx = arith.select %at100, %px, %zx : i64
    %pany = arith.select %at100, %py, %zx : i64
    %x = func.call @axis(%w, %bw, %panx) : (i64, i64, i64) -> i64
    %y = func.call @axis(%h, %bh, %pany) : (i64, i64, i64) -> i64
    func.call @st(%out, %c0, %x) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %y) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %h) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^out(%img : !llvm.ptr)
  ^out(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @viewer_info(%v: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %f = layout.load %v, @viewer::@format : !llvm.ptr -> i64
    %sw = layout.load %v, @viewer::@sw : !llvm.ptr -> i64
    %sh = layout.load %v, @viewer::@sh : !llvm.ptr -> i64
    %pl = layout.load %v, @viewer::@planar : !llvm.ptr -> i64
    %z = layout.load %v, @viewer::@zoom : !llvm.ptr -> i64
    %fw = layout.load %v, @viewer::@fw : !llvm.ptr -> i64
    %fh = layout.load %v, @viewer::@fh : !llvm.ptr -> i64
    func.call @st(%out, %c0, %f) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %sw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %sh) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %pl) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c4, %z) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c5, %fw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c6, %fh) : (!llvm.ptr, i64, i64) -> ()
    return
  }
}
