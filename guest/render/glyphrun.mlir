// Glyph drawing: positioned glyphs through the glyph atlas pages, in
// grayscale or subpixel coverage.
//
// glyph_visit hands one glyph of a font at a pen position to a callback
// as a coverage mask.  Pens are placed to a quarter pixel horizontally
// (subpixel positioning, as Skia's and WebRender's four horizontal glyph
// subpixel offsets): the pen's whole pixel and its phase (0..3 quarters)
// select a mask rasterised for that phase, so text advances keep their
// fractional spacing instead of snapping every glyph to whole pixels.  The
// mask comes from the shared atlas page for its format and size
// (render/glyphatlas.mlir glyph_pages_acquire) and stays
// pinned for the duration of the call, or, when the atlas has no room for
// it (larger than a page, or every evictable shelf pinned), is rasterised
// into a private temporary mask (render/glyphoutline.mlir go_raster from
// the cached outline) freed after the call.  Glyphs whose mask lies
// entirely outside the clip box are skipped before any atlas or outline
// cache access, by the box of their record header
// (render/glyphoutline.mlir go_glyph_bounds: the render workers' tiles
// each draw whole runs, so most visits are culled).  The callback gets the
// glyph's atlas key (glyphatlas.mlir glyph_key: glyph, phase, px,
// unitsPerEm, font id; it names the mask for any consumer that caches it,
// e.g. a GPU texture atlas) and the device position of the mask's pixel
// (0, 0).  Drawing
// into a canvas is the callback glyph_blend (canvas_fill_mask, or
// canvas_fill_mask_lcd for subpixel masks); when allocation fails the
// glyph is not drawn and the next damage of the region redraws it.
//
// Subpixel rendering (spec §16.3) is optional and needs the display's
// subpixel geometry, which virtio-gpu does not report (the EDID base block
// has no subpixel layout and QEMU's EDID carries no DisplayID display
// device block): the compositor sets it from the boot argument
// display.subpixel=rgb|bgr (render/compositor.mlir), the explicit display
// setting; without it masks are grayscale (canvas_fill_mask).  With RGB or
// BGR stripes masks are rendered at three samples per pixel, filtered
// (render/glyphoutline.mlir) and composited per channel
// (canvas_fill_mask_lcd).
//
//   glyph_subpixel_set(order)  0 grayscale, 1 RGB, 2 BGR horizontal stripes
//   glyph_subpixel() -> the order set (the canvas mask format)
//   glyph_visit(font, g, px, x4, base, clip, format, fn, ctx) -> 0 |
//       -errno: glyph g with its pen at x4 / 4 pixels (x4 in quarter
//       pixels) on baseline row base at px pixels per em; clip is {x0, y0, x1,
//       y1} (x1/y1 exclusive) or null; format 0 grayscale, 1 / 2 subpixel;
//       calls fn(ctx, key, mask, dx, dy) with mask a @glyph_mask
//       (guest/layout/glyph.mlir) valid only during the call; 0 also when
//       the glyph is empty or culled; -ENOMEM, -EINVAL (malformed glyph)
//   glyph_blend(ctx, key, mask, dx, dy)  the canvas callback: ctx is a
//       @glyph_blend_ctx {canvas, premultiplied color, format}
// O(pixels drawn) per glyph plus the rasterisation of glyphs missing from
// the atlas.
module {
  // The mask format: 0 grayscale, 1 / 2 subpixel RGB / BGR.
  llvm.mlir.global internal @subpixel(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @canvas_fill_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @canvas_fill_mask_lcd(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @glyph_pages_acquire(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @glyph_pages_release(i64)
  func.func private @go_outline_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @go_outline_release(i64, !llvm.ptr)
  func.func private @go_glyph_bounds(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @go_raster(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @glyph_key(!llvm.ptr, i64, i64, i64, i64) -> i64

  // A mask in format fmt composited at (x, y).
  func.func private @blend(%cv: !llvm.ptr, %fmt: i64, %m: !llvm.ptr, %stride: i64, %w: i64, %h: i64, %x: i64, %y: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %gray = arith.cmpi eq, %fmt, %c0 : i64
    scf.if %gray {
      func.call @canvas_fill_mask(%cv, %m, %stride, %w, %h, %x, %y, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    } else {
      func.call @canvas_fill_mask_lcd(%cv, %m, %stride, %w, %h, %x, %y, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  // The callback for drawing into a canvas: ctx is a @glyph_blend_ctx.
  func.func @glyph_blend(%ctx: !llvm.ptr, %key: i64, %m: !llvm.ptr, %x: i64, %y: i64) {
    %cv = layout.load %ctx, @glyph_blend_ctx::@canvas : !llvm.ptr -> !llvm.ptr
    %color = layout.load %ctx, @glyph_blend_ctx::@color : !llvm.ptr -> i64
    %fmt = layout.load %ctx, @glyph_blend_ctx::@format : !llvm.ptr -> i64
    %mp = layout.load %m, @glyph_mask::@px : !llvm.ptr -> !llvm.ptr
    %ms = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
    %w = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
    %h = layout.load %m, @glyph_mask::@h : !llvm.ptr -> i64
    func.call @blend(%cv, %fmt, %mp, %ms, %w, %h, %x, %y, %color) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  // The glyph rasterised into a temporary mask (b: its bounds) handed to
  // fn at (x, y); 0, or -ENOMEM when no mask could be allocated.
  func.func private @visit_uncached(%o: !llvm.ptr, %num: i64, %den: i64, %fmt: i64, %phase: i64, %b: !llvm.ptr, %key: i64, %x: i64, %y: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %left = llvm.load %b : !llvm.ptr -> i64
    %top = llvm.load %p1 : !llvm.ptr -> i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    %sub = arith.cmpi ne, %fmt, %c0 : i64
    %k = arith.select %sub, %c3, %c1 : i64
    %stride = arith.muli %w, %k : i64
    %n = arith.muli %stride, %h : i64
    %na = arith.addi %n, %c4 : i64
    %nab = arith.muli %na, %c4 : i64
    %mask = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %acc = llvm.call @alloc(%nab) : (i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %mask, %null : !llvm.ptr
    %aok = llvm.icmp "ne" %acc, %null : !llvm.ptr
    %ok = arith.andi %mok, %aok : i1
    scf.if %ok {
      func.call @go_raster(%o, %num, %den, %fmt, %phase, %b, %mask, %stride, %acc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      layout.store %mask, %m, @glyph_mask::@px : !llvm.ptr, !llvm.ptr
      layout.store %stride, %m, @glyph_mask::@stride : i64, !llvm.ptr
      layout.store %w, %m, @glyph_mask::@w : i64, !llvm.ptr
      layout.store %h, %m, @glyph_mask::@h : i64, !llvm.ptr
      layout.store %left, %m, @glyph_mask::@left : i64, !llvm.ptr
      layout.store %top, %m, @glyph_mask::@top : i64, !llvm.ptr
      llvm.call %fn(%ctx, %key, %m, %x, %y) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    }
    scf.if %mok {
      llvm.call @free(%mask) : (!llvm.ptr) -> ()
    }
    scf.if %aok {
      llvm.call @free(%acc) : (!llvm.ptr) -> ()
    }
    %r = arith.select %ok, %c0, %enomem : i64
    return %r : i64
  }

  func.func @glyph_subpixel_set(%order: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %lo = arith.cmpi sge, %order, %c0 : i64
    %hi = arith.cmpi sle, %order, %c2 : i64
    %ok = arith.andi %lo, %hi : i1
    %v = arith.select %ok, %order, %c0 : i64
    %g = llvm.mlir.addressof @subpixel : !llvm.ptr
    llvm.store %v, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @glyph_subpixel() -> i64 {
    %g = llvm.mlir.addressof @subpixel : !llvm.ptr
    %fmt = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %fmt : i64
  }

  func.func @glyph_visit(%f: !llvm.ptr, %g: i64, %size: i64, %x4: i64, %base: i64, %clip: !llvm.ptr, %fmt: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %msz = layout.size @glyph_mask
    %m = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %den = layout.load %f, @font::@upem : !llvm.ptr -> i64
    // The pen's pixel and phase (quarter pixels right of it).
    %px = arith.shrsi %x4, %c2 : i64
    %phase = arith.andi %x4, %c3 : i64
    %key = func.call @glyph_key(%f, %g, %size, %den, %phase) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    // Bounds from the glyph's record header: culling needs neither the
    // outline nor the outline cache's lock.
    %rc = func.call @go_glyph_bounds(%f, %g, %size, %den, %fmt, %phase, %b) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %has = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %has, ^cull, ^noink
  ^noink:
    // An empty glyph has nothing to draw.
    %empty = arith.cmpi eq, %rc, %enoent : i64
    %rn = arith.select %empty, %c0, %rc : i64
    cf.br ^out(%rn : i64)
  ^cull:
    %p1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %left = llvm.load %b : !llvm.ptr -> i64
    %top = llvm.load %p1 : !llvm.ptr -> i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    %x0 = arith.addi %px, %left : i64
    %y0 = arith.addi %base, %top : i64
    %x1 = arith.addi %x0, %w : i64
    %y1 = arith.addi %y0, %h : i64
    %noclip = llvm.icmp "eq" %clip, %null : !llvm.ptr
    %vis = scf.if %noclip -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %q1 = llvm.getelementptr %clip[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q2 = llvm.getelementptr %clip[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q3 = llvm.getelementptr %clip[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cx0 = llvm.load %clip : !llvm.ptr -> i64
      %cy0 = llvm.load %q1 : !llvm.ptr -> i64
      %cx1 = llvm.load %q2 : !llvm.ptr -> i64
      %cy1 = llvm.load %q3 : !llvm.ptr -> i64
      %a1 = arith.cmpi slt, %x0, %cx1 : i64
      %a2 = arith.cmpi sgt, %x1, %cx0 : i64
      %a3 = arith.cmpi slt, %y0, %cy1 : i64
      %a4 = arith.cmpi sgt, %y1, %cy0 : i64
      %a12 = arith.andi %a1, %a2 : i1
      %a34 = arith.andi %a3, %a4 : i1
      %v = arith.andi %a12, %a34 : i1
      scf.yield %v : i1
    }
    cf.cond_br %vis, ^atlas, ^out(%c0 : i64)
  ^atlas:
    %e = func.call @glyph_pages_acquire(%f, %g, %size, %phase, %fmt, %m) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi sge, %e, %c0 : i64
    cf.cond_br %hit, ^call, ^miss
  ^call:
    llvm.call %fn(%ctx, %key, %m, %x0, %y0) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    func.call @glyph_pages_release(%e) : (i64) -> ()
    cf.br ^out(%c0 : i64)
  ^miss:
    // No pixels (an outline without points): nothing to draw.
    %full = arith.cmpi eq, %e, %enospc : i64
    %noent = arith.cmpi eq, %e, %enoent : i64
    %em = arith.select %noent, %c0, %e : i64
    cf.cond_br %full, ^outline, ^out(%em : i64)
  ^outline:
    %slot = func.call @go_outline_get(%f, %g, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %have = arith.cmpi sge, %slot, %cm1 : i64
    %sempty = arith.cmpi eq, %slot, %enoent : i64
    %sr = arith.select %sempty, %c0, %slot : i64
    cf.cond_br %have, ^private, ^out(%sr : i64)
  ^private:
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %ru = func.call @visit_uncached(%o, %size, %den, %fmt, %phase, %b, %key, %x0, %y0, %fn, %ctx, %m) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    func.call @go_outline_release(%slot, %o) : (i64, !llvm.ptr) -> ()
    cf.br ^out(%ru : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
