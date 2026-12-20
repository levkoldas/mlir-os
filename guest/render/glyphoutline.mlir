// Glyph outlines: decoding TrueType glyphs (simple and composite) into
// outlines in font units, the outline cache, and rasterising outlines into
// 8-bit grayscale or subpixel (LCD) coverage masks by exact signed-area
// accumulation.
//
// Decoding (OpenType 1.9.1, 'glyf' table).  A simple glyph
// (numberOfContours > 0) holds its bounding box, endPtsOfContours, the
// instructions (skipped: the fonts are unhinted), then three streams read
// in step: flags (bit 0 on-curve, 1 x short, 2 y short, 3 repeat with a
// count byte, 4 / 5 x / y "same or positive"), x deltas and y deltas; a
// first pass over the flags measures the x stream (so the y stream's start
// is known) and checks that all three streams lie inside the record.  A
// composite glyph (numberOfContours < 0) is a list of components, each a
// glyph index with flags (ARG_1_AND_2_ARE_WORDS 0x1, ARGS_ARE_XY_VALUES
// 0x2, WE_HAVE_A_SCALE 0x8, MORE_COMPONENTS 0x20, WE_HAVE_AN_X_AND_Y_SCALE
// 0x40, WE_HAVE_A_TWO_BY_TWO 0x80, SCALED_COMPONENT_OFFSET 0x800,
// UNSCALED_COMPONENT_OFFSET 0x1000), two arguments and an optional F2Dot14
// matrix: the component's points are mapped by x' = a x + c y + e,
// y' = b x + d y + f.  With ARGS_ARE_XY_VALUES (e, f) are the arguments
// (transformed by the matrix only with SCALED_COMPONENT_OFFSET, the
// Microsoft default being unscaled); otherwise they are point numbers and
// the component is moved so that its point arg2 lands on the composite's
// point arg1 (point matching).  Components may be composites themselves,
// up to 8 levels deep (deeper nesting is -EINVAL, so a cyclic font cannot
// recurse forever) and at most 2048 components over the whole tree with
// at most 65535 points (HarfBuzz's HB_MAX_GRAPH_EDGE_COUNT; TrueType point
// numbers are u16), so a crafted tree of composites referencing composites
// costs no more than that: beyond it the glyph is -EINVAL.  ROUND_XY_TO_GRID changes nothing for unhinted
// outlines in font units.  A first pass counts points and contours over
// the whole component tree; the outline is then filled in one allocation:
// @glyph_outline (guest/layout/glyph.mlir) followed by the points (f32 x, y
// in font units, y up), the contour end indices (i32) and the on-curve
// flags (i8), with the bounding box of the glyph's record.
//
// Outline cache: decoded outlines are cached per (font, glyph) in a
// bounded SIEVE text cache (render/textcache.mlir: 1024 outlines, 1 MiB),
// separately from the rasterised masks, so every pixel size and both mask
// formats share one decoding.
//
// Rasterisation walks the contours: a contour is a quadratic B-spline (two
// consecutive off-curve points imply the on-curve point midway between
// them; a contour starting off-curve starts at its first on-curve point,
// or at the midpoint of its first two off-curve points, and the leading
// off-curve point closes it).  Quadratics are flattened into lines with
// the subdivision count of font-rs: n = 1 + floor(sqrt(sqrt(3 |p0 - 2 p1 +
// p2|^2))) uniform steps, one line when |p0 - 2 p1 + p2|^2 < 1/3.  Lines
// are accumulated by R. Levien's font-rs signed-area scheme ("Inside the
// fastest font renderer in the world", 2016; the same as stb_truetype's v2
// rasteriser): every line adds, to each cell of an f32 accumulation buffer
// it crosses, the signed area it covers to the cell's right edge, so the
// running sum of a row is the exact signed coverage of each pixel.
// Coverage is min(|sum|, 1) (non-zero winding for non-overlapping
// contours, as TrueType outlines are drawn).
//
// Grayscale masks (lcd 0) store coverage * 255 rounded to nearest, one
// byte per pixel.  Subpixel masks (lcd 1: display order R, G, B; lcd 2:
// B, G, R) are rendered at three times the horizontal resolution, one
// sample column per subpixel, and filtered with FreeType's default LCD
// filter (FreeType 2 ftlcdfil.c FT_LCD_FILTER_DEFAULT: the 5-tap FIR
// {0x08, 0x4D, 0x56, 0x4D, 0x08} / 256, which removes colour fringes while
// keeping the total energy): subpixel k's value is sum_j w_j cov[k + j - 2]
// (cov 0 outside), stored as round(255 v / 256) in three bytes per pixel,
// R G B in the display's order.
//
// Coordinates: a font unit is num / den pixels (f32), y points down, and
// the pen sits phase / 4 pixel (phase 0..3) right of a pixel boundary
// (subpixel positioning: render/glyphrun.mlir).  With x(u) = u num / den
// + phase / 4, the grayscale mask of a glyph covers the pixels of its
// shifted, scaled bounding box,
//   left = floor(x(xMin)), right = ceil(x(xMax)),
//   top = floor(-yMax num / den), bottom = ceil(-yMin num / den),
// relative to the pen's pixel on the baseline; a subpixel mask covers the
// pixels holding subpixels floor(3 x(xMin)) - 2 .. ceil(3 x(xMax)) + 2
// (the filter's spread).  Points are clamped to the mask, so a malformed
// outline cannot write outside it.
//
//   go_outline_get(font, g, &outline) -> slot >= 0 (the cached outline,
//       pinned), -1 (a private outline: the cache had no room), -ENOENT
//       (no outline: an empty glyph), -EINVAL (malformed record or
//       nesting), -ENOMEM
//   go_outline_release(slot, outline)  unpins it, or frees a private one
//   go_bounds(outline, num, den, lcd, phase, b) -> 0 and b[0..3] = left,
//       top, w, h (w, h > 0), or -ENOENT when the outline covers no pixel
//   go_glyph_bounds(font, g, num, den, lcd, phase, b) -> the same bounds
//       from glyph g's record header (its box, as the decoded outline's)
//       without decoding or the outline cache: -ENOENT also for a glyph
//       without outline, -EINVAL for a malformed record (O(1))
//   go_raster(outline, num, den, lcd, phase, b, dst, stride, acc) writes
//       the w x h mask of b (go_bounds' result for the same arguments) at dst,
//       stride bytes per row (w or 3 w bytes per row of pixels); acc is
//       scratch of (lcd ? 3 w : w) h + 4 f32 words
// Decoding is O(points + components) time; go_bounds is O(1); go_raster
// is O(points + segments' row crossings + w h) time and O(1) space besides
// acc.
module {
  llvm.mlir.global internal @outline_cache() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @font_glyph_data(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @mix64(i64) -> i64
  func.func private @text_cache_new(i64, i64) -> !llvm.ptr
  func.func private @text_cache_get(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_cache_put(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_cache_release(!llvm.ptr, i64)

  func.func private @u8at(%p: !llvm.ptr, %o: i64) -> i64 {
    %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @u16at(%p: !llvm.ptr, %o: i64) -> i64 {
    %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @s16at(%p: !llvm.ptr, %o: i64) -> i64 {
    %v = func.call @u16at(%p, %o) : (!llvm.ptr, i64) -> i64
    %t = arith.trunci %v : i64 to i16
    %s = arith.extsi %t : i16 to i64
    return %s : i64
  }

  //===-- float helpers (SSE2: no roundss, so floor goes through cvttss2si) ===//

  func.func private @floor(%v: f32) -> i64 {
    %c1 = arith.constant 1 : i64
    %t = arith.fptosi %v : f32 to i64
    %tf = arith.sitofp %t : i64 to f32
    %over = arith.cmpf ogt, %tf, %v : f32
    %t1 = arith.subi %t, %c1 : i64
    %r = arith.select %over, %t1, %t : i64
    return %r : i64
  }
  func.func private @ceil(%v: f32) -> i64 {
    %c1 = arith.constant 1 : i64
    %t = func.call @floor(%v) : (f32) -> i64
    %tf = arith.sitofp %t : i64 to f32
    %under = arith.cmpf olt, %tf, %v : f32
    %t1 = arith.addi %t, %c1 : i64
    %r = arith.select %under, %t1, %t : i64
    return %r : i64
  }
  func.func private @fmin(%a: f32, %b: f32) -> f32 {
    %lt = arith.cmpf olt, %a, %b : f32
    %r = arith.select %lt, %a, %b : f32
    return %r : f32
  }
  func.func private @fmax(%a: f32, %b: f32) -> f32 {
    %gt = arith.cmpf ogt, %a, %b : f32
    %r = arith.select %gt, %a, %b : f32
    return %r : f32
  }
  func.func private @add(%acc: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %acc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %o = llvm.load %p : !llvm.ptr -> f32
    %s = arith.addf %o, %v : f32
    llvm.store %s, %p : f32, !llvm.ptr
    return
  }

  //===-- accumulation (font-rs draw_line / draw_quad) ------------------===//

  // The line (x0, y0)-(x1, y1), inside [0, w] x [0, h].
  func.func private @line(%acc: !llvm.ptr, %w: i64, %h: i64, %x0: f32, %y0: f32, %x1: f32, %y1: f32) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %one = arith.constant 1.0 : f32
    %mone = arith.constant -1.0 : f32
    %half = arith.constant 0.5 : f32
    %onehalf = arith.constant 1.5 : f32
    %flat = arith.cmpf oeq, %y0, %y1 : f32
    scf.if %flat {
    } else {
      %down = arith.cmpf olt, %y0, %y1 : f32
      %dir = arith.select %down, %one, %mone : f32
      %ax = arith.select %down, %x0, %x1 : f32
      %ay = arith.select %down, %y0, %y1 : f32
      %bx = arith.select %down, %x1, %x0 : f32
      %by = arith.select %down, %y1, %y0 : f32
      %ddx = arith.subf %bx, %ax : f32
      %ddy = arith.subf %by, %ay : f32
      %dxdy = arith.divf %ddx, %ddy : f32
      %ys = func.call @floor(%ay) : (f32) -> i64
      %ye0 = func.call @ceil(%by) : (f32) -> i64
      %ye = arith.minsi %ye0, %h : i64
      %xe = scf.for %y = %ys to %ye step %c1 iter_args(%x = %ax) -> (f32) : i64 {
        %yf = arith.sitofp %y : i64 to f32
        %y1f = arith.addf %yf, %one : f32
        %top = func.call @fmax(%yf, %ay) : (f32, f32) -> f32
        %bot = func.call @fmin(%y1f, %by) : (f32, f32) -> f32
        %dy = arith.subf %bot, %top : f32
        %step = arith.mulf %dxdy, %dy : f32
        %xn = arith.addf %x, %step : f32
        %d = arith.mulf %dy, %dir : f32
        %lo = func.call @fmin(%x, %xn) : (f32, f32) -> f32
        %hi = func.call @fmax(%x, %xn) : (f32, f32) -> f32
        %loi = func.call @floor(%lo) : (f32) -> i64
        %hii = func.call @ceil(%hi) : (f32) -> i64
        %lof = arith.sitofp %loi : i64 to f32
        %hic = arith.sitofp %hii : i64 to f32
        %ls = arith.muli %y, %w : i64
        %base = arith.addi %ls, %loi : i64
        %base1 = arith.addi %base, %c1 : i64
        %lo1 = arith.addi %loi, %c1 : i64
        %narrow = arith.cmpi sle, %hii, %lo1 : i64
        scf.if %narrow {
          %mid0 = arith.addf %x, %xn : f32
          %mid = arith.mulf %mid0, %half : f32
          %xmf = arith.subf %mid, %lof : f32
          %dx = arith.mulf %d, %xmf : f32
          %dl = arith.subf %d, %dx : f32
          func.call @add(%acc, %base, %dl) : (!llvm.ptr, i64, f32) -> ()
          func.call @add(%acc, %base1, %dx) : (!llvm.ptr, i64, f32) -> ()
        } else {
          %span = arith.subf %hi, %lo : f32
          %s = arith.divf %one, %span : f32
          %x0f = arith.subf %lo, %lof : f32
          %r0 = arith.subf %one, %x0f : f32
          %r0s = arith.mulf %r0, %r0 : f32
          %hs = arith.mulf %half, %s : f32
          %a0 = arith.mulf %hs, %r0s : f32
          %x1f0 = arith.subf %hi, %hic : f32
          %x1f = arith.addf %x1f0, %one : f32
          %x1s = arith.mulf %x1f, %x1f : f32
          %am = arith.mulf %hs, %x1s : f32
          %da0 = arith.mulf %d, %a0 : f32
          func.call @add(%acc, %base, %da0) : (!llvm.ptr, i64, f32) -> ()
          %lo2 = arith.addi %loi, %c2 : i64
          %two = arith.cmpi eq, %hii, %lo2 : i64
          scf.if %two {
            %m0 = arith.subf %one, %a0 : f32
            %m1 = arith.subf %m0, %am : f32
            %dm = arith.mulf %d, %m1 : f32
            func.call @add(%acc, %base1, %dm) : (!llvm.ptr, i64, f32) -> ()
          } else {
            %t15 = arith.subf %onehalf, %x0f : f32
            %a1 = arith.mulf %s, %t15 : f32
            %a10 = arith.subf %a1, %a0 : f32
            %da1 = arith.mulf %d, %a10 : f32
            func.call @add(%acc, %base1, %da1) : (!llvm.ptr, i64, f32) -> ()
            %ds = arith.mulf %d, %s : f32
            %hm1 = arith.subi %hii, %c1 : i64
            scf.for %xi = %lo2 to %hm1 step %c1 : i64 {
              %ix = arith.addi %ls, %xi : i64
              func.call @add(%acc, %ix, %ds) : (!llvm.ptr, i64, f32) -> ()
            }
            %k0 = arith.subi %hii, %loi : i64
            %k = arith.subi %k0, %c3 : i64
            %kf = arith.sitofp %k : i64 to f32
            %ks = arith.mulf %kf, %s : f32
            %a2 = arith.addf %a1, %ks : f32
            %m0 = arith.subf %one, %a2 : f32
            %m1 = arith.subf %m0, %am : f32
            %dm = arith.mulf %d, %m1 : f32
            %ixl = arith.addi %ls, %hm1 : i64
            func.call @add(%acc, %ixl, %dm) : (!llvm.ptr, i64, f32) -> ()
          }
          %dam = arith.mulf %d, %am : f32
          %ixh = arith.addi %ls, %hii : i64
          func.call @add(%acc, %ixh, %dam) : (!llvm.ptr, i64, f32) -> ()
        }
        scf.yield %xn : f32
      }
    }
    return
  }

  // The quadratic (x0, y0) (cx, cy) (x1, y1), flattened.
  func.func private @quad(%acc: !llvm.ptr, %w: i64, %h: i64, %x0: f32, %y0: f32, %cx: f32, %cy: f32, %x1: f32, %y1: f32) {
    %c1 = arith.constant 1 : i64
    %two = arith.constant 2.0 : f32
    %three = arith.constant 3.0 : f32
    %third = arith.constant 0.333 : f32
    %one = arith.constant 1.0 : f32
    %c2x = arith.mulf %cx, %two : f32
    %c2y = arith.mulf %cy, %two : f32
    %dx0 = arith.subf %x0, %c2x : f32
    %dy0 = arith.subf %y0, %c2y : f32
    %devx = arith.addf %dx0, %x1 : f32
    %devy = arith.addf %dy0, %y1 : f32
    %xx = arith.mulf %devx, %devx : f32
    %yy = arith.mulf %devy, %devy : f32
    %devsq = arith.addf %xx, %yy : f32
    %straight = arith.cmpf olt, %devsq, %third : f32
    scf.if %straight {
      func.call @line(%acc, %w, %h, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, f32, f32, f32, f32) -> ()
    } else {
      %t3 = arith.mulf %devsq, %three : f32
      %r2 = math.sqrt %t3 : f32
      %r4 = math.sqrt %r2 : f32
      %nf = func.call @floor(%r4) : (f32) -> i64
      %n = arith.addi %nf, %c1 : i64
      %nff = arith.sitofp %n : i64 to f32
      %rn = arith.divf %one, %nff : f32
      %end:2 = scf.for %i = %c1 to %n step %c1 iter_args(%px = %x0, %py = %y0) -> (f32, f32) : i64 {
        %if = arith.sitofp %i : i64 to f32
        %t = arith.mulf %if, %rn : f32
        %u = arith.subf %one, %t : f32
        // lerp(t, lerp(t, p0, p1), lerp(t, p1, p2))
        %ax0 = arith.mulf %x0, %u : f32
        %ax1 = arith.mulf %cx, %t : f32
        %ax = arith.addf %ax0, %ax1 : f32
        %ay0 = arith.mulf %y0, %u : f32
        %ay1 = arith.mulf %cy, %t : f32
        %ay = arith.addf %ay0, %ay1 : f32
        %bx0 = arith.mulf %cx, %u : f32
        %bx1 = arith.mulf %x1, %t : f32
        %bx = arith.addf %bx0, %bx1 : f32
        %by0 = arith.mulf %cy, %u : f32
        %by1 = arith.mulf %y1, %t : f32
        %by = arith.addf %by0, %by1 : f32
        %qx0 = arith.mulf %ax, %u : f32
        %qx1 = arith.mulf %bx, %t : f32
        %qx = arith.addf %qx0, %qx1 : f32
        %qy0 = arith.mulf %ay, %u : f32
        %qy1 = arith.mulf %by, %t : f32
        %qy = arith.addf %qy0, %qy1 : f32
        func.call @line(%acc, %w, %h, %px, %py, %qx, %qy) : (!llvm.ptr, i64, i64, f32, f32, f32, f32) -> ()
        scf.yield %qx, %qy : f32, f32
      }
      func.call @line(%acc, %w, %h, %end#0, %end#1, %x1, %y1) : (!llvm.ptr, i64, i64, f32, f32, f32, f32) -> ()
    }
    return
  }

  //===-- contour walking -----------------------------------------------===//
  // st: f32 pen (0, 1), control (2, 3), start (4, 5), lead (6, 7); fl: bit
  // 0 started, bit 1 control pending, bit 2 leading off-curve point held.

  func.func private @get(%st: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @set2(%st: !llvm.ptr, %i: i64, %x: f32, %y: f32) {
    %c1 = arith.constant 1 : i64
    %p = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %q = llvm.getelementptr %p[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %x, %p : f32, !llvm.ptr
    llvm.store %y, %q : f32, !llvm.ptr
    return
  }

  func.func private @emit(%st: !llvm.ptr, %flp: !llvm.ptr, %acc: !llvm.ptr, %w: i64, %h: i64, %x: f32, %y: f32, %on: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %nctrl = arith.constant -3 : i64
    %half = arith.constant 0.5 : f32
    %fl = llvm.load %flp : !llvm.ptr -> i64
    %sb = arith.andi %fl, %c1 : i64
    %started = arith.cmpi ne, %sb, %c0 : i64
    %cb = arith.andi %fl, %c2 : i64
    %hasc = arith.cmpi ne, %cb, %c0 : i64
    %lb = arith.andi %fl, %c4 : i64
    %hasl = arith.cmpi ne, %lb, %c0 : i64
    %nfl = scf.if %started -> (i64) {
      %penx = func.call @get(%st, %c0) : (!llvm.ptr, i64) -> f32
      %peny = func.call @get(%st, %c1) : (!llvm.ptr, i64) -> f32
      %ctlx = func.call @get(%st, %c2) : (!llvm.ptr, i64) -> f32
      %ctly = func.call @get(%st, %c3) : (!llvm.ptr, i64) -> f32
      %r = scf.if %on -> (i64) {
        scf.if %hasc {
          func.call @quad(%acc, %w, %h, %penx, %peny, %ctlx, %ctly, %x, %y) : (!llvm.ptr, i64, i64, f32, f32, f32, f32, f32, f32) -> ()
        } else {
          func.call @line(%acc, %w, %h, %penx, %peny, %x, %y) : (!llvm.ptr, i64, i64, f32, f32, f32, f32) -> ()
        }
        func.call @set2(%st, %c0, %x, %y) : (!llvm.ptr, i64, f32, f32) -> ()
        %f = arith.andi %fl, %nctrl : i64
        scf.yield %f : i64
      } else {
        scf.if %hasc {
          %sx = arith.addf %ctlx, %x : f32
          %sy = arith.addf %ctly, %y : f32
          %mx = arith.mulf %sx, %half : f32
          %my = arith.mulf %sy, %half : f32
          func.call @quad(%acc, %w, %h, %penx, %peny, %ctlx, %ctly, %mx, %my) : (!llvm.ptr, i64, i64, f32, f32, f32, f32, f32, f32) -> ()
          func.call @set2(%st, %c0, %mx, %my) : (!llvm.ptr, i64, f32, f32) -> ()
        }
        func.call @set2(%st, %c2, %x, %y) : (!llvm.ptr, i64, f32, f32) -> ()
        %f = arith.ori %fl, %c2 : i64
        scf.yield %f : i64
      }
      scf.yield %r : i64
    } else {
      %r = scf.if %on -> (i64) {
        func.call @set2(%st, %c0, %x, %y) : (!llvm.ptr, i64, f32, f32) -> ()
        func.call @set2(%st, %c4, %x, %y) : (!llvm.ptr, i64, f32, f32) -> ()
        %f = arith.ori %fl, %c1 : i64
        scf.yield %f : i64
      } else {
        %r2 = scf.if %hasl -> (i64) {
          %lx = func.call @get(%st, %c6) : (!llvm.ptr, i64) -> f32
          %ly = func.call @get(%st, %c7) : (!llvm.ptr, i64) -> f32
          %sx = arith.addf %lx, %x : f32
          %sy = arith.addf %ly, %y : f32
          %mx = arith.mulf %sx, %half : f32
          %my = arith.mulf %sy, %half : f32
          func.call @set2(%st, %c0, %mx, %my) : (!llvm.ptr, i64, f32, f32) -> ()
          func.call @set2(%st, %c4, %mx, %my) : (!llvm.ptr, i64, f32, f32) -> ()
          func.call @set2(%st, %c2, %x, %y) : (!llvm.ptr, i64, f32, f32) -> ()
          %f = arith.ori %fl, %c3 : i64
          scf.yield %f : i64
        } else {
          func.call @set2(%st, %c6, %x, %y) : (!llvm.ptr, i64, f32, f32) -> ()
          %f = arith.ori %fl, %c4 : i64
          scf.yield %f : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r : i64
    }
    llvm.store %nfl, %flp : i64, !llvm.ptr
    return
  }

  // Closes the open contour (back through the leading off-curve point to
  // the start) and resets the walk.
  func.func private @close(%st: !llvm.ptr, %flp: !llvm.ptr, %acc: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %true = arith.constant true
    %false = arith.constant false
    %fl = llvm.load %flp : !llvm.ptr -> i64
    %sb = arith.andi %fl, %c1 : i64
    %started = arith.cmpi ne, %sb, %c0 : i64
    scf.if %started {
      %lb = arith.andi %fl, %c4 : i64
      %hasl = arith.cmpi ne, %lb, %c0 : i64
      %sx = func.call @get(%st, %c4) : (!llvm.ptr, i64) -> f32
      %sy = func.call @get(%st, %c5) : (!llvm.ptr, i64) -> f32
      scf.if %hasl {
        %lx = func.call @get(%st, %c6) : (!llvm.ptr, i64) -> f32
        %ly = func.call @get(%st, %c7) : (!llvm.ptr, i64) -> f32
        func.call @emit(%st, %flp, %acc, %w, %h, %lx, %ly, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, f32, i1) -> ()
      }
      func.call @emit(%st, %flp, %acc, %w, %h, %sx, %sy, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, f32, i1) -> ()
    }
    llvm.store %c0, %flp : i64, !llvm.ptr
    return
  }

  //===-- glyph records -------------------------------------------------===//

  // The next point's flag: (k', flag, repeats left, inside the record).
  func.func private @next_flag(%p: !llvm.ptr, %n: i64, %k: i64, %flag: i64, %rep: i64) -> (i64, i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %again = arith.cmpi sgt, %rep, %c0 : i64
    %r:4 = scf.if %again -> (i64, i64, i64, i1) {
      %r1 = arith.subi %rep, %c1 : i64
      scf.yield %k, %flag, %r1, %true : i64, i64, i64, i1
    } else {
      %ok = arith.cmpi slt, %k, %n : i64
      %f = scf.if %ok -> (i64) {
        %v = func.call @u8at(%p, %k) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %k1 = arith.addi %k, %c1 : i64
      %rb = arith.andi %f, %c8 : i64
      %repeats = arith.cmpi ne, %rb, %c0 : i64
      %ok2 = arith.cmpi slt, %k1, %n : i64
      %rd = arith.andi %repeats, %ok2 : i1
      %cnt = scf.if %rd -> (i64) {
        %v = func.call @u8at(%p, %k1) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %k2 = arith.addi %k1, %c1 : i64
      %kn = arith.select %repeats, %k2, %k1 : i64
      %ok3 = arith.select %repeats, %ok2, %true : i1
      %okall = arith.andi %ok, %ok3 : i1
      scf.yield %kn, %f, %cnt, %okall : i64, i64, i64, i1
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i1
  }

  // Bytes a coordinate stream advances for flag: short 1, same 0, else 2.
  func.func private @coord_bytes(%flag: i64, %short: i64, %same: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s = arith.andi %flag, %short : i64
    %m = arith.andi %flag, %same : i64
    %is_s = arith.cmpi ne, %s, %c0 : i64
    %is_m = arith.cmpi ne, %m, %c0 : i64
    %long = arith.select %is_m, %c0, %c2 : i64
    %r = arith.select %is_s, %c1, %long : i64
    return %r : i64
  }

  // The coordinate delta at stream offset o for flag, and the next offset.
  func.func private @coord(%p: !llvm.ptr, %o: i64, %flag: i64, %short: i64, %same: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s = arith.andi %flag, %short : i64
    %m = arith.andi %flag, %same : i64
    %is_s = arith.cmpi ne, %s, %c0 : i64
    %is_m = arith.cmpi ne, %m, %c0 : i64
    %r:2 = scf.if %is_s -> (i64, i64) {
      %b = func.call @u8at(%p, %o) : (!llvm.ptr, i64) -> i64
      %nb = arith.subi %c0, %b : i64
      %d = arith.select %is_m, %b, %nb : i64
      %o1 = arith.addi %o, %c1 : i64
      scf.yield %d, %o1 : i64, i64
    } else {
      %r2:2 = scf.if %is_m -> (i64, i64) {
        scf.yield %c0, %o : i64, i64
      } else {
        %d = func.call @s16at(%p, %o) : (!llvm.ptr, i64) -> i64
        %o2 = arith.addi %o, %c2 : i64
        scf.yield %d, %o2 : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  //===-- glyph records -------------------------------------------------===//

  // The glyph record of g: (record, length, numberOfContours, status) with
  // status 0, -ENOENT (no record bytes) or -EINVAL.
  func.func private @record(%f: !llvm.ptr, %g: i64) -> (!llvm.ptr, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %lenp : i64, !llvm.ptr
    %p = func.call @font_glyph_data(%f, %g, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %n = llvm.load %lenp : !llvm.ptr -> i64
    %bad = llvm.icmp "eq" %p, %null : !llvm.ptr
    cf.cond_br %bad, ^inval, ^some
  ^some:
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %empty, ^none, ^hdr
  ^hdr:
    %short = arith.cmpi ult, %n, %c10 : i64
    cf.cond_br %short, ^inval, ^ok
  ^ok:
    %nc = func.call @s16at(%p, %c0) : (!llvm.ptr, i64) -> i64
    return %p, %n, %nc, %c0 : !llvm.ptr, i64, i64, i64
  ^none:
    return %p, %n, %c0, %enoent : !llvm.ptr, i64, i64, i64
  ^inval:
    return %p, %c0, %c0, %einval : !llvm.ptr, i64, i64, i64
  }

  // A simple glyph's point count from its last endPtsOfContours entry,
  // and the offset of its flag stream: (points, flags offset, status).
  func.func private @simple_hdr(%p: !llvm.ptr, %n: i64, %nc: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %nc2 = arith.muli %nc, %c2 : i64
    %ilp = arith.addi %nc2, %c10 : i64
    %fo0 = arith.addi %nc2, %c12 : i64
    %hfit = arith.cmpi sle, %fo0, %n : i64
    cf.cond_br %hfit, ^ok, ^bad
  ^ok:
    %lastp = arith.subi %ilp, %c2 : i64
    %last = func.call @u16at(%p, %lastp) : (!llvm.ptr, i64) -> i64
    %npts = arith.addi %last, %c1 : i64
    %ilen = func.call @u16at(%p, %ilp) : (!llvm.ptr, i64) -> i64
    %fo = arith.addi %fo0, %ilen : i64
    return %npts, %fo, %c0 : i64, i64, i64
  ^bad:
    return %c0, %c0, %einval : i64, i64, i64
  }

  // Component at offset o of a composite record p[0..n): (flags, glyph,
  // arg1, arg2, next offset, ok) and the matrix a, b, c, d (f32).
  func.func private @component(%p: !llvm.ptr, %n: i64, %o: i64) -> (i64, i64, i64, i64, i64, i1, f32, f32, f32, f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %x40 = arith.constant 64 : i64
    %x80 = arith.constant 128 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %q14 = arith.constant 6.103515625e-05 : f32
    %false = arith.constant false
    %o4 = arith.addi %o, %c4 : i64
    %hfit = arith.cmpi sle, %o4, %n : i64
    cf.cond_br %hfit, ^hdr, ^bad
  ^hdr:
    %fl = func.call @u16at(%p, %o) : (!llvm.ptr, i64) -> i64
    %o2 = arith.addi %o, %c2 : i64
    %gi = func.call @u16at(%p, %o2) : (!llvm.ptr, i64) -> i64
    %wb = arith.andi %fl, %c1 : i64
    %words = arith.cmpi ne, %wb, %c0 : i64
    %xyb = arith.andi %fl, %c2 : i64
    %xy = arith.cmpi ne, %xyb, %c0 : i64
    %asz = arith.select %words, %c4, %c2 : i64
    %sb = arith.andi %fl, %c8 : i64
    %s1 = arith.cmpi ne, %sb, %c0 : i64
    %s2b = arith.andi %fl, %x40 : i64
    %s2 = arith.cmpi ne, %s2b, %c0 : i64
    %s4b = arith.andi %fl, %x80 : i64
    %s4 = arith.cmpi ne, %s4b, %c0 : i64
    %m4 = arith.select %s4, %c8, %c0 : i64
    %m2 = arith.select %s2, %c4, %m4 : i64
    %msz = arith.select %s1, %c2, %m2 : i64
    %ao = arith.addi %o, %c4 : i64
    %mo = arith.addi %ao, %asz : i64
    %next = arith.addi %mo, %msz : i64
    %fit = arith.cmpi sle, %next, %n : i64
    cf.cond_br %fit, ^args, ^bad
  ^args:
    %a1:2 = scf.if %words -> (i64, i64) {
      %u1 = func.call @u16at(%p, %ao) : (!llvm.ptr, i64) -> i64
      %ao2 = arith.addi %ao, %c2 : i64
      %u2 = func.call @u16at(%p, %ao2) : (!llvm.ptr, i64) -> i64
      %s1v = func.call @s16at(%p, %ao) : (!llvm.ptr, i64) -> i64
      %s2v = func.call @s16at(%p, %ao2) : (!llvm.ptr, i64) -> i64
      %v1 = arith.select %xy, %s1v, %u1 : i64
      %v2 = arith.select %xy, %s2v, %u2 : i64
      scf.yield %v1, %v2 : i64, i64
    } else {
      %u1 = func.call @u8at(%p, %ao) : (!llvm.ptr, i64) -> i64
      %ao1 = arith.addi %ao, %c1 : i64
      %u2 = func.call @u8at(%p, %ao1) : (!llvm.ptr, i64) -> i64
      %t1 = arith.trunci %u1 : i64 to i8
      %t2 = arith.trunci %u2 : i64 to i8
      %s1v = arith.extsi %t1 : i8 to i64
      %s2v = arith.extsi %t2 : i8 to i64
      %v1 = arith.select %xy, %s1v, %u1 : i64
      %v2 = arith.select %xy, %s2v, %u2 : i64
      scf.yield %v1, %v2 : i64, i64
    }
    // F2Dot14 entries in file order: scale; xscale, yscale; or xscale,
    // scale01, scale10, yscale.
    %e0 = func.call @f2dot14(%p, %mo) : (!llvm.ptr, i64) -> f32
    %mo2 = arith.addi %mo, %c2 : i64
    %mo4 = arith.addi %mo, %c4 : i64
    %mo6 = arith.addi %mo, %c6 : i64
    %e1 = func.call @f2dot14(%p, %mo2) : (!llvm.ptr, i64) -> f32
    %e2 = func.call @f2dot14(%p, %mo4) : (!llvm.ptr, i64) -> f32
    %e3 = func.call @f2dot14(%p, %mo6) : (!llvm.ptr, i64) -> f32
    %a4 = arith.select %s4, %e0, %f1 : f32
    %b4 = arith.select %s4, %e1, %f0 : f32
    %c4f = arith.select %s4, %e2, %f0 : f32
    %d4 = arith.select %s4, %e3, %f1 : f32
    %a2 = arith.select %s2, %e0, %a4 : f32
    %d2 = arith.select %s2, %e1, %d4 : f32
    %ma = arith.select %s1, %e0, %a2 : f32
    %md = arith.select %s1, %e0, %d2 : f32
    %true = arith.constant true
    return %fl, %gi, %a1#0, %a1#1, %next, %true, %ma, %b4, %c4f, %md : i64, i64, i64, i64, i64, i1, f32, f32, f32, f32
  ^bad:
    return %c0, %c0, %c0, %c0, %n, %false, %f1, %f0, %f0, %f1 : i64, i64, i64, i64, i64, i1, f32, f32, f32, f32
  }

  // The F2Dot14 at p[o], when it lies in the record (callers check).
  func.func private @f2dot14(%p: !llvm.ptr, %o: i64) -> f32 {
    %q14 = arith.constant 6.103515625e-05 : f32
    %v = func.call @s16at(%p, %o) : (!llvm.ptr, i64) -> i64
    %vf = arith.sitofp %v : i64 to f32
    %r = arith.mulf %vf, %q14 : f32
    return %r : f32
  }

  // Points and contours of glyph g's whole component tree: (points,
  // contours, status).  An empty glyph counts (0, 0).  Every component
  // spends one unit of *budget; a tree that overspends is -EINVAL.
  func.func private @count(%f: !llvm.ptr, %g: i64, %depth: i64, %budget: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %x20 = arith.constant 32 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %deep = arith.cmpi sgt, %depth, %c8 : i64
    cf.cond_br %deep, ^inval, ^rec
  ^rec:
    %rec:4 = func.call @record(%f, %g) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64)
    %none = arith.cmpi eq, %rec#3, %enoent : i64
    %err = arith.cmpi ne, %rec#3, %c0 : i64
    cf.cond_br %none, ^empty, ^chk
  ^chk:
    cf.cond_br %err, ^fail(%rec#3 : i64), ^kind
  ^kind:
    %simple = arith.cmpi sgt, %rec#2, %c0 : i64
    %zero = arith.cmpi eq, %rec#2, %c0 : i64
    cf.cond_br %simple, ^simple, ^notsimple
  ^notsimple:
    cf.cond_br %zero, ^empty, ^comp
  ^simple:
    %sh:3 = func.call @simple_hdr(%rec#0, %rec#1, %rec#2) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    return %sh#0, %rec#2, %sh#2 : i64, i64, i64
  ^comp:
    %d1 = arith.addi %depth, %c1 : i64
    %r:4 = scf.while (%o = %c10, %np = %c0, %nc = %c0, %st = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %ok = arith.cmpi eq, %st, %c0 : i64
      %more = arith.cmpi slt, %o, %rec#1 : i64
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %o, %np, %nc, %st : i64, i64, i64, i64
    } do {
    ^bb0(%o: i64, %np: i64, %nc: i64, %st: i64):
      %cm:10 = func.call @component(%rec#0, %rec#1, %o) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64, i64, i1, f32, f32, f32, f32)
      %left = llvm.load %budget : !llvm.ptr -> i64
      %left1 = arith.subi %left, %c1 : i64
      llvm.store %left1, %budget : i64, !llvm.ptr
      %afford = arith.cmpi sge, %left1, %c0 : i64
      %go = arith.andi %cm#5, %afford : i1
      %sub:3 = scf.if %go -> (i64, i64, i64) {
        %s:3 = func.call @count(%f, %cm#1, %d1, %budget) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64, i64)
        scf.yield %s#0, %s#1, %s#2 : i64, i64, i64
      } else {
        scf.yield %c0, %c0, %einval : i64, i64, i64
      }
      %np1 = arith.addi %np, %sub#0 : i64
      %nc1 = arith.addi %nc, %sub#1 : i64
      %mb = arith.andi %cm#0, %x20 : i64
      %last = arith.cmpi eq, %mb, %c0 : i64
      %end = arith.select %last, %rec#1, %cm#4 : i64
      scf.yield %end, %np1, %nc1, %sub#2 : i64, i64, i64, i64
    }
    return %r#1, %r#2, %r#3 : i64, i64, i64
  ^empty:
    return %c0, %c0, %c0 : i64, i64, i64
  ^inval:
    return %c0, %c0, %einval : i64, i64, i64
  ^fail(%e: i64):
    return %c0, %c0, %e : i64, i64, i64
  }

  // Point i of outline o: (x, y).
  func.func private @pt(%o: !llvm.ptr, %i: i64) -> (f32, f32) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pts = layout.load %o, @glyph_outline::@pts : !llvm.ptr -> !llvm.ptr
    %i2 = arith.muli %i, %c2 : i64
    %px = llvm.getelementptr %pts[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %py = llvm.getelementptr %px[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %x = llvm.load %px : !llvm.ptr -> f32
    %y = llvm.load %py : !llvm.ptr -> f32
    return %x, %y : f32, f32
  }
  func.func private @set_pt(%o: !llvm.ptr, %i: i64, %x: f32, %y: f32) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pts = layout.load %o, @glyph_outline::@pts : !llvm.ptr -> !llvm.ptr
    %i2 = arith.muli %i, %c2 : i64
    %px = llvm.getelementptr %pts[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %py = llvm.getelementptr %px[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %x, %px : f32, !llvm.ptr
    llvm.store %y, %py : f32, !llvm.ptr
    return
  }
  func.func private @tget(%t: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @tset(%t: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }

  // Decodes glyph g into outline o from point bp and contour bc, mapping
  // its points by the transform t (a, b, c, d, e, f): (points, contours,
  // status).  The capacity was counted by @count over the same tree.
  func.func private @fill(%f: !llvm.ptr, %g: i64, %depth: i64, %o: !llvm.ptr, %bp: i64, %bc: i64, %t: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %x800 = arith.constant 2048 : i64
    %x1000 = arith.constant 4096 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %f0 = arith.constant 0.0 : f32
    %deep = arith.cmpi sgt, %depth, %c8 : i64
    cf.cond_br %deep, ^inval, ^rec
  ^rec:
    %rec:4 = func.call @record(%f, %g) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64)
    %none = arith.cmpi eq, %rec#3, %enoent : i64
    %err = arith.cmpi ne, %rec#3, %c0 : i64
    cf.cond_br %none, ^empty, ^chk
  ^chk:
    cf.cond_br %err, ^fail(%rec#3 : i64), ^kind
  ^kind:
    %simple = arith.cmpi sgt, %rec#2, %c0 : i64
    %zero = arith.cmpi eq, %rec#2, %c0 : i64
    cf.cond_br %simple, ^simple, ^notsimple
  ^notsimple:
    cf.cond_br %zero, ^empty, ^comp
  ^simple:
    %sh:3 = func.call @simple_hdr(%rec#0, %rec#1, %rec#2) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %cap = layout.load %o, @glyph_outline::@npts : !llvm.ptr -> i64
    %ccap = layout.load %o, @glyph_outline::@ncont : !llvm.ptr -> i64
    %pend = arith.addi %bp, %sh#0 : i64
    %cend = arith.addi %bc, %rec#2 : i64
    %pfit = arith.cmpi sle, %pend, %cap : i64
    %cfit = arith.cmpi sle, %cend, %ccap : i64
    %hok = arith.cmpi eq, %sh#2, %c0 : i64
    %fit0 = arith.andi %pfit, %cfit : i1
    %fit = arith.andi %fit0, %hok : i1
    cf.cond_br %fit, ^streams, ^inval
  ^streams:
    %npts = arith.addi %sh#0, %c0 : i64
    // First pass: flag stream end and the x / y stream sizes.
    %pre:6 = scf.for %i = %c0 to %npts step %c1 iter_args(%k = %sh#1, %fl = %c0, %rep = %c0, %xb = %c0, %yb = %c0, %ok = %true) -> (i64, i64, i64, i64, i64, i1) : i64 {
      %nf:4 = func.call @next_flag(%rec#0, %rec#1, %k, %fl, %rep) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i1)
      %dx = func.call @coord_bytes(%nf#1, %c2, %c16) : (i64, i64, i64) -> i64
      %dy = func.call @coord_bytes(%nf#1, %c4, %c32) : (i64, i64, i64) -> i64
      %xb1 = arith.addi %xb, %dx : i64
      %yb1 = arith.addi %yb, %dy : i64
      %ok1 = arith.andi %ok, %nf#3 : i1
      scf.yield %nf#0, %nf#1, %nf#2, %xb1, %yb1, %ok1 : i64, i64, i64, i64, i64, i1
    }
    %yo = arith.addi %pre#0, %pre#3 : i64
    %send = arith.addi %yo, %pre#4 : i64
    %sfit = arith.cmpi sle, %send, %rec#1 : i64
    %sok = arith.andi %sfit, %pre#5 : i1
    cf.cond_br %sok, ^decode, ^inval
  ^decode:
    %ta = func.call @tget(%t, %c0) : (!llvm.ptr, i64) -> f32
    %tb = func.call @tget(%t, %c1) : (!llvm.ptr, i64) -> f32
    %tc = func.call @tget(%t, %c2) : (!llvm.ptr, i64) -> f32
    %td = func.call @tget(%t, %c3) : (!llvm.ptr, i64) -> f32
    %te = func.call @tget(%t, %c4) : (!llvm.ptr, i64) -> f32
    %tf = func.call @tget(%t, %c5) : (!llvm.ptr, i64) -> f32
    %flags = layout.load %o, @glyph_outline::@flags : !llvm.ptr -> !llvm.ptr
    %walk:7 = scf.for %i = %c0 to %npts step %c1 iter_args(%k = %sh#1, %fl = %c0, %rep = %c0, %ox = %pre#0, %oy = %yo, %x = %c0, %y = %c0) -> (i64, i64, i64, i64, i64, i64, i64) : i64 {
      %nf:4 = func.call @next_flag(%rec#0, %rec#1, %k, %fl, %rep) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i1)
      %dx:2 = func.call @coord(%rec#0, %ox, %nf#1, %c2, %c16) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
      %dy:2 = func.call @coord(%rec#0, %oy, %nf#1, %c4, %c32) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
      %x1 = arith.addi %x, %dx#0 : i64
      %y1 = arith.addi %y, %dy#0 : i64
      %xf = arith.sitofp %x1 : i64 to f32
      %yf = arith.sitofp %y1 : i64 to f32
      %ax = arith.mulf %ta, %xf : f32
      %cy = arith.mulf %tc, %yf : f32
      %bx = arith.mulf %tb, %xf : f32
      %dyv = arith.mulf %td, %yf : f32
      %px0 = arith.addf %ax, %cy : f32
      %py0 = arith.addf %bx, %dyv : f32
      %px = arith.addf %px0, %te : f32
      %py = arith.addf %py0, %tf : f32
      %pi = arith.addi %bp, %i : i64
      func.call @set_pt(%o, %pi, %px, %py) : (!llvm.ptr, i64, f32, f32) -> ()
      %onb = arith.andi %nf#1, %c1 : i64
      %on8 = arith.trunci %onb : i64 to i8
      %fp = llvm.getelementptr %flags[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %on8, %fp : i8, !llvm.ptr
      scf.yield %nf#0, %nf#1, %nf#2, %dx#1, %dy#1, %x1, %y1 : i64, i64, i64, i64, i64, i64, i64
    }
    %ends = layout.load %o, @glyph_outline::@ends : !llvm.ptr -> !llvm.ptr
    scf.for %ci = %c0 to %rec#2 step %c1 : i64 {
      %e2 = arith.muli %ci, %c2 : i64
      %ep = arith.addi %e2, %c10 : i64
      %e = func.call @u16at(%rec#0, %ep) : (!llvm.ptr, i64) -> i64
      %eb = arith.addi %e, %bp : i64
      %e32 = arith.trunci %eb : i64 to i32
      %cix = arith.addi %bc, %ci : i64
      %epp = llvm.getelementptr %ends[%cix] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %e32, %epp : i32, !llvm.ptr
    }
    return %npts, %rec#2, %c0 : i64, i64, i64
  ^comp:
    %d1 = arith.addi %depth, %c1 : i64
    %ct = llvm.alloca %c1 x !llvm.array<6 x f32> : (i64) -> !llvm.ptr
    %pa = func.call @tget(%t, %c0) : (!llvm.ptr, i64) -> f32
    %pb = func.call @tget(%t, %c1) : (!llvm.ptr, i64) -> f32
    %pc = func.call @tget(%t, %c2) : (!llvm.ptr, i64) -> f32
    %pd = func.call @tget(%t, %c3) : (!llvm.ptr, i64) -> f32
    %pe = func.call @tget(%t, %c4) : (!llvm.ptr, i64) -> f32
    %pf = func.call @tget(%t, %c5) : (!llvm.ptr, i64) -> f32
    %r:4 = scf.while (%off = %c10, %np = %c0, %nc = %c0, %st = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %ok = arith.cmpi eq, %st, %c0 : i64
      %more = arith.cmpi slt, %off, %rec#1 : i64
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %off, %np, %nc, %st : i64, i64, i64, i64
    } do {
    ^bb0(%off: i64, %np: i64, %nc: i64, %st: i64):
      %cm:10 = func.call @component(%rec#0, %rec#1, %off) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64, i64, i1, f32, f32, f32, f32)
      %xyb = arith.andi %cm#0, %c2 : i64
      %xy = arith.cmpi ne, %xyb, %c0 : i64
      %scb = arith.andi %cm#0, %x800 : i64
      %ucb = arith.andi %cm#0, %x1000 : i64
      %sc0 = arith.cmpi ne, %scb, %c0 : i64
      %uc = arith.cmpi ne, %ucb, %c0 : i64
      %nuc = arith.xori %uc, %true : i1
      %scaled = arith.andi %sc0, %nuc : i1
      // Offset (e, f) in the component's frame: the arguments, or 0 for
      // point matching (applied after the component is decoded).
      %a1f = arith.sitofp %cm#2 : i64 to f32
      %a2f = arith.sitofp %cm#3 : i64 to f32
      %ox0 = arith.select %xy, %a1f, %f0 : f32
      %oy0 = arith.select %xy, %a2f, %f0 : f32
      %sxa = arith.mulf %cm#6, %ox0 : f32
      %sxc = arith.mulf %cm#8, %oy0 : f32
      %syb = arith.mulf %cm#7, %ox0 : f32
      %syd = arith.mulf %cm#9, %oy0 : f32
      %sx = arith.addf %sxa, %sxc : f32
      %sy = arith.addf %syb, %syd : f32
      %mx = arith.select %scaled, %sx, %ox0 : f32
      %my = arith.select %scaled, %sy, %oy0 : f32
      // Child transform = parent o (matrix, offset).
      %na0 = arith.mulf %pa, %cm#6 : f32
      %na1 = arith.mulf %pc, %cm#7 : f32
      %na = arith.addf %na0, %na1 : f32
      %nb0 = arith.mulf %pb, %cm#6 : f32
      %nb1 = arith.mulf %pd, %cm#7 : f32
      %nb = arith.addf %nb0, %nb1 : f32
      %nc0 = arith.mulf %pa, %cm#8 : f32
      %nc1v = arith.mulf %pc, %cm#9 : f32
      %ncf = arith.addf %nc0, %nc1v : f32
      %nd0 = arith.mulf %pb, %cm#8 : f32
      %nd1 = arith.mulf %pd, %cm#9 : f32
      %nd = arith.addf %nd0, %nd1 : f32
      %ne0 = arith.mulf %pa, %mx : f32
      %ne1 = arith.mulf %pc, %my : f32
      %ne2 = arith.addf %ne0, %ne1 : f32
      %ne = arith.addf %ne2, %pe : f32
      %nf0 = arith.mulf %pb, %mx : f32
      %nf1 = arith.mulf %pd, %my : f32
      %nf2 = arith.addf %nf0, %nf1 : f32
      %nff = arith.addf %nf2, %pf : f32
      func.call @tset(%ct, %c0, %na) : (!llvm.ptr, i64, f32) -> ()
      func.call @tset(%ct, %c1, %nb) : (!llvm.ptr, i64, f32) -> ()
      func.call @tset(%ct, %c2, %ncf) : (!llvm.ptr, i64, f32) -> ()
      func.call @tset(%ct, %c3, %nd) : (!llvm.ptr, i64, f32) -> ()
      func.call @tset(%ct, %c4, %ne) : (!llvm.ptr, i64, f32) -> ()
      func.call @tset(%ct, %c5, %nff) : (!llvm.ptr, i64, f32) -> ()
      %cbp = arith.addi %bp, %np : i64
      %cbc = arith.addi %bc, %nc : i64
      %sub:3 = scf.if %cm#5 -> (i64, i64, i64) {
        %s:3 = func.call @fill(%f, %cm#1, %d1, %o, %cbp, %cbc, %ct) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64, i64)
        scf.yield %s#0, %s#1, %s#2 : i64, i64, i64
      } else {
        scf.yield %c0, %c0, %einval : i64, i64, i64
      }
      // Point matching: the component's point arg2 onto the composite's
      // point arg1 (both already in the parent's frame).
      %subok = arith.cmpi eq, %sub#2, %c0 : i64
      %nxy = arith.xori %xy, %true : i1
      %pm = arith.andi %subok, %nxy : i1
      %st2 = scf.if %pm -> (i64) {
        %p1ok0 = arith.cmpi sge, %cm#2, %c0 : i64
        %p1ok1 = arith.cmpi slt, %cm#2, %np : i64
        %p2ok0 = arith.cmpi sge, %cm#3, %c0 : i64
        %p2ok1 = arith.cmpi slt, %cm#3, %sub#0 : i64
        %p1ok = arith.andi %p1ok0, %p1ok1 : i1
        %p2ok = arith.andi %p2ok0, %p2ok1 : i1
        %pok = arith.andi %p1ok, %p2ok : i1
        %s = scf.if %pok -> (i64) {
          %i1 = arith.addi %bp, %cm#2 : i64
          %i2 = arith.addi %cbp, %cm#3 : i64
          %q1:2 = func.call @pt(%o, %i1) : (!llvm.ptr, i64) -> (f32, f32)
          %q2:2 = func.call @pt(%o, %i2) : (!llvm.ptr, i64) -> (f32, f32)
          %ddx = arith.subf %q1#0, %q2#0 : f32
          %ddy = arith.subf %q1#1, %q2#1 : f32
          %pmend = arith.addi %cbp, %sub#0 : i64
          scf.for %j = %cbp to %pmend step %c1 : i64 {
            %q:2 = func.call @pt(%o, %j) : (!llvm.ptr, i64) -> (f32, f32)
            %qx = arith.addf %q#0, %ddx : f32
            %qy = arith.addf %q#1, %ddy : f32
            func.call @set_pt(%o, %j, %qx, %qy) : (!llvm.ptr, i64, f32, f32) -> ()
          }
          scf.yield %c0 : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %s : i64
      } else {
        scf.yield %sub#2 : i64
      }
      %np1 = arith.addi %np, %sub#0 : i64
      %nc1 = arith.addi %nc, %sub#1 : i64
      %x20 = arith.constant 32 : i64
      %mb = arith.andi %cm#0, %x20 : i64
      %last = arith.cmpi eq, %mb, %c0 : i64
      %end = arith.select %last, %rec#1, %cm#4 : i64
      scf.yield %end, %np1, %nc1, %st2 : i64, i64, i64, i64
    }
    return %r#1, %r#2, %r#3 : i64, i64, i64
  ^empty:
    return %c0, %c0, %c0 : i64, i64, i64
  ^inval:
    return %c0, %c0, %einval : i64, i64, i64
  ^fail(%e: i64):
    return %c0, %c0, %e : i64, i64, i64
  }

  // A newly allocated outline of glyph g (status 0), or -errno.
  func.func private @decode(%f: !llvm.ptr, %g: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %null = llvm.mlir.zero : !llvm.ptr
    // HarfBuzz's composite graph limit (HB_MAX_GRAPH_EDGE_COUNT, 2048
    // components over the whole tree) and TrueType's point numbering
    // (u16, maxp maxCompositePoints): a crafted tree costs at most that.
    %budget = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %edges = arith.constant 2048 : i64
    %maxpts = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    llvm.store %edges, %budget : i64, !llvm.ptr
    %n:3 = func.call @count(%f, %g, %c0, %budget) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64, i64)
    %ok = arith.cmpi eq, %n#2, %c0 : i64
    cf.cond_br %ok, ^size, ^fail(%n#2 : i64)
  ^size:
    %toomany = arith.cmpi sgt, %n#0, %maxpts : i64
    cf.cond_br %toomany, ^fail(%einval : i64), ^some
  ^some:
    %has = arith.cmpi sgt, %n#0, %c0 : i64
    cf.cond_br %has, ^alloc, ^fail(%enoent : i64)
  ^alloc:
    %hsz = layout.size @glyph_outline
    %pb = arith.muli %n#0, %c8 : i64
    %eb = arith.muli %n#1, %c4 : i64
    %t0 = arith.addi %hsz, %pb : i64
    %t1 = arith.addi %t0, %eb : i64
    %tot = arith.addi %t1, %n#0 : i64
    %o = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %o, %null : !llvm.ptr
    cf.cond_br %got, ^fill, ^fail(%enomem : i64)
  ^fill:
    %pts = llvm.getelementptr %o[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ends = llvm.getelementptr %o[%t0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fls = llvm.getelementptr %o[%t1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %n#0, %o, @glyph_outline::@npts : i64, !llvm.ptr
    layout.store %n#1, %o, @glyph_outline::@ncont : i64, !llvm.ptr
    layout.store %pts, %o, @glyph_outline::@pts : !llvm.ptr, !llvm.ptr
    layout.store %ends, %o, @glyph_outline::@ends : !llvm.ptr, !llvm.ptr
    layout.store %fls, %o, @glyph_outline::@flags : !llvm.ptr, !llvm.ptr
    %rec:4 = func.call @record(%f, %g) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64)
    %c2i = arith.constant 2 : i64
    %xmin = func.call @s16at(%rec#0, %c2i) : (!llvm.ptr, i64) -> i64
    %ymin = func.call @s16at(%rec#0, %c4) : (!llvm.ptr, i64) -> i64
    %xmax = func.call @s16at(%rec#0, %c6) : (!llvm.ptr, i64) -> i64
    %ymax = func.call @s16at(%rec#0, %c8) : (!llvm.ptr, i64) -> i64
    layout.store %xmin, %o, @glyph_outline::@xmin : i64, !llvm.ptr
    layout.store %ymin, %o, @glyph_outline::@ymin : i64, !llvm.ptr
    layout.store %xmax, %o, @glyph_outline::@xmax : i64, !llvm.ptr
    layout.store %ymax, %o, @glyph_outline::@ymax : i64, !llvm.ptr
    %t = llvm.alloca %c1 x !llvm.array<6 x f32> : (i64) -> !llvm.ptr
    func.call @tset(%t, %c0, %f1) : (!llvm.ptr, i64, f32) -> ()
    func.call @tset(%t, %c1, %f0) : (!llvm.ptr, i64, f32) -> ()
    func.call @tset(%t, %c2, %f0) : (!llvm.ptr, i64, f32) -> ()
    func.call @tset(%t, %c3, %f1) : (!llvm.ptr, i64, f32) -> ()
    func.call @tset(%t, %c4, %f0) : (!llvm.ptr, i64, f32) -> ()
    func.call @tset(%t, %c5, %f0) : (!llvm.ptr, i64, f32) -> ()
    %r:3 = func.call @fill(%f, %g, %c0, %o, %c0, %c0, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64, i64)
    %fok = arith.cmpi eq, %r#2, %c0 : i64
    cf.cond_br %fok, ^done, ^undo
  ^done:
    llvm.store %o, %out : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^undo:
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    cf.br ^fail(%r#2 : i64)
  ^fail(%e: i64):
    return %e : i64
  }

  //===-- outline cache -------------------------------------------------===//

  // The shared outline cache (null when out of memory).
  func.func private @cache() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = arith.constant 1024 : i64
    %bytes = arith.constant 1048576 : i64
    %g = llvm.mlir.addressof @outline_cache : !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %null : !llvm.ptr
    cf.cond_br %have, ^done(%cur : !llvm.ptr), ^mk
  ^mk:
    %c = func.call @text_cache_new(%cap, %bytes) : (i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %null : !llvm.ptr
    cf.cond_br %ok, ^pub, ^done(%null : !llvm.ptr)
  ^pub:
    // A cache lost to a racing CPU is never used: it is leaked once
    // rather than freed, as caches have no destructor.
    %pair = llvm.cmpxchg %g, %null, %c acq_rel acquire : !llvm.ptr, !llvm.ptr
    %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    %r = arith.select %won, %c, %old : !llvm.ptr
    cf.br ^done(%r : !llvm.ptr)
  ^done(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  func.func @go_outline_get(%f: !llvm.ptr, %g: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id = layout.load %f, @font::@id : !llvm.ptr -> i64
    %key = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %k1 = llvm.getelementptr %key[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %id, %key : i64, !llvm.ptr
    llvm.store %g, %k1 : i64, !llvm.ptr
    %c32 = arith.constant 32 : i64
    %ids = arith.shli %id, %c32 : i64
    %kv = arith.ori %ids, %g : i64
    %h = func.call @mix64(%kv) : (i64) -> i64
    %c = func.call @cache() : () -> !llvm.ptr
    %hc = llvm.icmp "ne" %c, %null : !llvm.ptr
    cf.cond_br %hc, ^look, ^private
  ^look:
    %s = func.call @text_cache_get(%c, %h, %key, %c16, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi sge, %s, %c0 : i64
    cf.cond_br %hit, ^done(%s : i64), ^miss
  ^miss:
    %rc = func.call @decode(%f, %g, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %dok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %dok, ^put, ^done(%rc : i64)
  ^put:
    %o = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %np = layout.load %o, @glyph_outline::@npts : !llvm.ptr -> i64
    %nc = layout.load %o, @glyph_outline::@ncont : !llvm.ptr -> i64
    %hsz = layout.size @glyph_outline
    %p9 = arith.constant 9 : i64
    %pb = arith.muli %np, %p9 : i64
    %eb = arith.muli %nc, %c4 : i64
    %b0 = arith.addi %hsz, %pb : i64
    %vb = arith.addi %b0, %eb : i64
    %ps = func.call @text_cache_put(%c, %h, %key, %c16, %o, %vb, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %cached = arith.cmpi sge, %ps, %c0 : i64
    %r = arith.select %cached, %ps, %cm1 : i64
    cf.br ^done(%r : i64)
  ^private:
    %rc2 = func.call @decode(%f, %g, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %rc2, %c0 : i64
    %r2 = arith.select %pok, %cm1, %rc2 : i64
    cf.br ^done(%r2 : i64)
  ^done(%res: i64):
    return %res : i64
  }

  func.func @go_outline_release(%slot: i64, %o: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cached = arith.cmpi sge, %slot, %c0 : i64
    scf.if %cached {
      %c = func.call @cache() : () -> !llvm.ptr
      func.call @text_cache_release(%c, %slot) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @free(%o) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- rasterisation -------------------------------------------------===//

  func.func @go_bounds(%o: !llvm.ptr, %num: i64, %den: i64, %lcd: i64, %phase: i64, %b: !llvm.ptr) -> i64 {
    %xmin = layout.load %o, @glyph_outline::@xmin : !llvm.ptr -> i64
    %ymin = layout.load %o, @glyph_outline::@ymin : !llvm.ptr -> i64
    %xmax = layout.load %o, @glyph_outline::@xmax : !llvm.ptr -> i64
    %ymax = layout.load %o, @glyph_outline::@ymax : !llvm.ptr -> i64
    %r = func.call @box_bounds(%xmin, %ymin, %xmax, %ymax, %num, %den, %lcd, %phase, %b) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @go_glyph_bounds(%f: !llvm.ptr, %g: i64, %num: i64, %den: i64, %lcd: i64, %phase: i64, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %enoent = arith.constant -2 : i64
    %rec:4 = func.call @record(%f, %g) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64)
    %ok = arith.cmpi eq, %rec#3, %c0 : i64
    cf.cond_br %ok, ^kind, ^out(%rec#3 : i64)
  ^kind:
    // numberOfContours 0: no outline (as @decode).
    %none = arith.cmpi eq, %rec#2, %c0 : i64
    cf.cond_br %none, ^out(%enoent : i64), ^box
  ^box:
    %xmin = func.call @s16at(%rec#0, %c2) : (!llvm.ptr, i64) -> i64
    %ymin = func.call @s16at(%rec#0, %c4) : (!llvm.ptr, i64) -> i64
    %xmax = func.call @s16at(%rec#0, %c6) : (!llvm.ptr, i64) -> i64
    %ymax = func.call @s16at(%rec#0, %c8) : (!llvm.ptr, i64) -> i64
    %r = func.call @box_bounds(%xmin, %ymin, %xmax, %ymax, %num, %den, %lcd, %phase, %b) : (i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    cf.br ^out(%r : i64)
  ^out(%v: i64):
    return %v : i64
  }

  // The mask bounds of the font-unit box (xmin, ymin)-(xmax, ymax) (see
  // the header); 0 with b set, or -ENOENT when it covers no pixel.
  func.func private @box_bounds(%xmin: i64, %ymin: i64, %xmax: i64, %ymax: i64, %num: i64, %den: i64, %lcd: i64, %phase: i64, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enoent = arith.constant -2 : i64
    %sub = arith.cmpi ne, %lcd, %c0 : i64
    // x in quarter pixels times den: 4 x num + phase den, over 4 den.
    %den4 = arith.muli %den, %c4 : i64
    %pd = arith.muli %phase, %den : i64
    %xl0 = arith.muli %xmin, %num : i64
    %xr0 = arith.muli %xmax, %num : i64
    %xl4 = arith.muli %xl0, %c4 : i64
    %xr4 = arith.muli %xr0, %c4 : i64
    %xl = arith.addi %xl4, %pd : i64
    %xr = arith.addi %xr4, %pd : i64
    %gl = arith.floordivsi %xl, %den4 : i64
    %gr = arith.ceildivsi %xr, %den4 : i64
    // Subpixel: three samples per pixel plus the filter's 2 each side.
    %xl3 = arith.muli %xl, %c3 : i64
    %xr3 = arith.muli %xr, %c3 : i64
    %sl0 = arith.floordivsi %xl3, %den4 : i64
    %sr0 = arith.ceildivsi %xr3, %den4 : i64
    %sl = arith.subi %sl0, %c2 : i64
    %sr = arith.addi %sr0, %c2 : i64
    %ll = arith.floordivsi %sl, %c3 : i64
    %lr = arith.ceildivsi %sr, %c3 : i64
    %left = arith.select %sub, %ll, %gl : i64
    %right = arith.select %sub, %lr, %gr : i64
    %nymax = arith.subi %c0, %ymax : i64
    %nymin = arith.subi %c0, %ymin : i64
    %yt = arith.muli %nymax, %num : i64
    %yb = arith.muli %nymin, %num : i64
    %top = arith.floordivsi %yt, %den : i64
    %bottom = arith.ceildivsi %yb, %den : i64
    %w = arith.subi %right, %left : i64
    %h = arith.subi %bottom, %top : i64
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %area = arith.andi %wp, %hp : i1
    cf.cond_br %area, ^ok, ^none
  ^ok:
    %p1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %left, %b : i64, !llvm.ptr
    llvm.store %top, %p1 : i64, !llvm.ptr
    llvm.store %w, %p2 : i64, !llvm.ptr
    llvm.store %h, %p3 : i64, !llvm.ptr
    return %c0 : i64
  ^none:
    return %enoent : i64
  }

  func.func @go_raster(%o: !llvm.ptr, %num: i64, %den: i64, %lcd: i64, %phase: i64, %b: !llvm.ptr, %dst: !llvm.ptr, %stride: i64, %acc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %z8 = arith.constant 0 : i8
    %fzero = arith.constant 0.0 : f32
    %fone = arith.constant 1.0 : f32
    %f255 = arith.constant 255.0 : f32
    %fhalf = arith.constant 0.5 : f32
    %fq = arith.constant 0.99609375 : f32
    %st = llvm.alloca %c1 x !llvm.array<8 x f32> : (i64) -> !llvm.ptr
    %flp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %left = llvm.load %b : !llvm.ptr -> i64
    %top = llvm.load %p1 : !llvm.ptr -> i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    %sub = arith.cmpi ne, %lcd, %c0 : i64
    %k = arith.select %sub, %c3, %c1 : i64
    // Accumulation grid: W = k w sample columns by h rows.
    %ww = arith.muli %w, %k : i64
    %wh = arith.muli %ww, %h : i64
    %cells = arith.addi %wh, %c4 : i64
    %bytes = arith.muli %cells, %c4 : i64
    %zr = llvm.call @memset(%acc, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    llvm.store %c0, %flp : i64, !llvm.ptr
    %numf = arith.sitofp %num : i64 to f32
    %denf = arith.sitofp %den : i64 to f32
    %kf = arith.divf %numf, %denf : f32
    %kff = arith.sitofp %k : i64 to f32
    %kx = arith.mulf %kf, %kff : f32
    %lk = arith.muli %left, %k : i64
    %leftf = arith.sitofp %lk : i64 to f32
    // The pen's phase: phase / 4 pixel, k sample columns per pixel.
    %pk = arith.muli %phase, %k : i64
    %pkf = arith.sitofp %pk : i64 to f32
    %quarter = arith.constant 0.25 : f32
    %shift = arith.mulf %pkf, %quarter : f32
    %xoff = arith.subf %shift, %leftf : f32
    %topf = arith.sitofp %top : i64 to f32
    %wf = arith.sitofp %ww : i64 to f32
    %hf = arith.sitofp %h : i64 to f32
    %npts = layout.load %o, @glyph_outline::@npts : !llvm.ptr -> i64
    %ncont = layout.load %o, @glyph_outline::@ncont : !llvm.ptr -> i64
    %ends = layout.load %o, @glyph_outline::@ends : !llvm.ptr -> !llvm.ptr
    %flags = layout.load %o, @glyph_outline::@flags : !llvm.ptr -> !llvm.ptr
    %has_c = arith.cmpi sgt, %ncont, %c0 : i64
    %end0 = scf.if %has_c -> (i64) {
      %e = llvm.load %ends : !llvm.ptr -> i32
      %e64 = arith.extsi %e : i32 to i64
      scf.yield %e64 : i64
    } else {
      scf.yield %npts : i64
    }
    %walk:2 = scf.for %i = %c0 to %npts step %c1 iter_args(%ci = %c0, %cend = %end0) -> (i64, i64) : i64 {
      %q:2 = func.call @pt(%o, %i) : (!llvm.ptr, i64) -> (f32, f32)
      %xs = arith.mulf %q#0, %kx : f32
      %ys = arith.mulf %q#1, %kf : f32
      %mx = arith.addf %xs, %xoff : f32
      %nys = arith.negf %ys : f32
      %my = arith.subf %nys, %topf : f32
      %mx0 = func.call @fmax(%mx, %fzero) : (f32, f32) -> f32
      %mxc = func.call @fmin(%mx0, %wf) : (f32, f32) -> f32
      %my0 = func.call @fmax(%my, %fzero) : (f32, f32) -> f32
      %myc = func.call @fmin(%my0, %hf) : (f32, f32) -> f32
      %fp = llvm.getelementptr %flags[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fb = llvm.load %fp : !llvm.ptr -> i8
      %on = arith.cmpi ne, %fb, %z8 : i8
      func.call @emit(%st, %flp, %acc, %ww, %h, %mxc, %myc, %on) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f32, f32, i1) -> ()
      %last_pt = arith.cmpi sge, %i, %cend : i64
      %nx:2 = scf.if %last_pt -> (i64, i64) {
        func.call @close(%st, %flp, %acc, %ww, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %ci1 = arith.addi %ci, %c1 : i64
        %more = arith.cmpi slt, %ci1, %ncont : i64
        %ne = scf.if %more -> (i64) {
          %ep = llvm.getelementptr %ends[%ci1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %e = llvm.load %ep : !llvm.ptr -> i32
          %e64 = arith.extsi %e : i32 to i64
          scf.yield %e64 : i64
        } else {
          scf.yield %npts : i64
        }
        scf.yield %ci1, %ne : i64, i64
      } else {
        scf.yield %ci, %cend : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    func.call @close(%st, %flp, %acc, %ww, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    scf.if %sub {
      // Per row: running sums -> subpixel coverage in place, then the
      // 5-tap filter into R, G, B bytes in display order.
      %bgr = arith.cmpi eq, %lcd, %c2 : i64
      // The running sum continues across rows: a line's area right of
      // the last column lands in the next row's first cell.
      %lsum = scf.for %py = %c0 to %h step %c1 iter_args(%s0 = %fzero) -> (f32) : i64 {
        %row = arith.muli %py, %ww : i64
        %s1 = scf.for %px = %c0 to %ww step %c1 iter_args(%s = %s0) -> (f32) : i64 {
          %ix = arith.addi %row, %px : i64
          %ap = llvm.getelementptr %acc[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %av = llvm.load %ap : !llvm.ptr -> f32
          %sn = arith.addf %s, %av : f32
          %abs = math.absf %sn : f32
          %cl = func.call @fmin(%abs, %fone) : (f32, f32) -> f32
          llvm.store %cl, %ap : f32, !llvm.ptr
          scf.yield %sn : f32
        }
        %drow = arith.muli %py, %stride : i64
        scf.for %kk = %c0 to %ww step %c1 : i64 {
          %v = func.call @lcd_tap(%acc, %row, %ww, %kk) : (!llvm.ptr, i64, i64, i64) -> f32
          %sc = arith.mulf %v, %f255 : f32
          %rd = arith.addf %sc, %fhalf : f32
          %cv = arith.fptosi %rd : f32 to i64
          %cv8 = arith.trunci %cv : i64 to i8
          // Byte of subpixel kk: 3 px + ch, or 3 px + 2 - ch for B, G, R.
          %ch = arith.remui %kk, %c3 : i64
          %base = arith.subi %kk, %ch : i64
          %two = arith.subi %c2, %ch : i64
          %chs = arith.select %bgr, %two, %ch : i64
          %bo = arith.addi %base, %chs : i64
          %di = arith.addi %drow, %bo : i64
          %dp = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %cv8, %dp : i8, !llvm.ptr
        }
        scf.yield %s1 : f32
      }
    } else {
      // Running sums -> coverage.
      %gsum = scf.for %py = %c0 to %h step %c1 iter_args(%s0 = %fzero) -> (f32) : i64 {
        %row = arith.muli %py, %w : i64
        %drow = arith.muli %py, %stride : i64
        %s1 = scf.for %px = %c0 to %w step %c1 iter_args(%s = %s0) -> (f32) : i64 {
          %ix = arith.addi %row, %px : i64
          %ap = llvm.getelementptr %acc[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %av = llvm.load %ap : !llvm.ptr -> f32
          %sn = arith.addf %s, %av : f32
          %abs = math.absf %sn : f32
          %cl = func.call @fmin(%abs, %fone) : (f32, f32) -> f32
          %sc = arith.mulf %cl, %f255 : f32
          %rd = arith.addf %sc, %fhalf : f32
          %cv = arith.fptosi %rd : f32 to i64
          %cv8 = arith.trunci %cv : i64 to i8
          %di = arith.addi %drow, %px : i64
          %dp = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %cv8, %dp : i8, !llvm.ptr
          scf.yield %sn : f32
        }
        scf.yield %s1 : f32
      }
    }
    return
  }

  // FreeType's default LCD filter at subpixel k of the coverage row
  // acc[row .. row + n): sum_j w_j cov[k + j - 2] / 256.
  func.func private @lcd_tap(%acc: !llvm.ptr, %row: i64, %n: i64, %k: i64) -> f32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %w0 = arith.constant 0.03125 : f32
    %w1 = arith.constant 0.30078125 : f32
    %w2 = arith.constant 0.3359375 : f32
    %fzero = arith.constant 0.0 : f32
    %s = scf.for %j = %c0 to %c5 step %c1 iter_args(%a = %fzero) -> (f32) : i64 {
      %kj = arith.addi %k, %j : i64
      %i = arith.subi %kj, %c2 : i64
      %ge = arith.cmpi sge, %i, %c0 : i64
      %lt = arith.cmpi slt, %i, %n : i64
      %in = arith.andi %ge, %lt : i1
      %v = scf.if %in -> (f32) {
        %ix = arith.addi %row, %i : i64
        %p = llvm.getelementptr %acc[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %x = llvm.load %p : !llvm.ptr -> f32
        scf.yield %x : f32
      } else {
        scf.yield %fzero : f32
      }
      // Weights 8, 77, 86, 77, 8 (/ 256) by distance from the centre.
      %d0 = arith.cmpi eq, %j, %c2 : i64
      %dj = arith.subi %j, %c2 : i64
      %da = math.absi %dj : i64
      %d1 = arith.cmpi eq, %da, %c1 : i64
      %wa = arith.select %d1, %w1, %w0 : f32
      %wt = arith.select %d0, %w2, %wa : f32
      %t = arith.mulf %v, %wt : f32
      %a1 = arith.addf %a, %t : f32
      scf.yield %a1 : f32
    }
    return %s : f32
  }
}
