// Text layout: UTF-8 paragraphs laid out into a width, with visual runs
// and the mapping back to the text, and incremental relayout.
//
// A layout holds a private copy of its UTF-8 text, split into paragraphs
// at LF, CR, CR LF and U+2029 (Bidi_Class B, UAX #9 P1).  Each paragraph
// is laid out on its own:
//   1. Bidi (UAX #9, lib/text/bidi.mlir): the paragraph level (auto: P2-P3
//      unless the layout's direction is given) and the resolved level of
//      every code point.
//   2. Script runs: each code point's Script (ucd_props); a script
//      against its level's direction (a right-to-left script on an even
//      level, or the reverse) counts as Common; Common and Inherited take
//      the nearest real script before them on a level of the same parity,
//      else the nearest after it, else stay Common ('DFLT' shaping).
//      Items are maximal runs of equal level and script.
//   3. Line breaking (UAX #14, lib/text/linebreak.mlir): items are shaped
//      (render/shaper.mlir shape_run in the layout's face, cached) to give
//      each cluster its
//      advance; lines take break opportunities greedily, a line ending at
//      the last opportunity before its text without trailing white space
//      exceeds the width (no break opportunity: before the cluster that
//      overflows), and every mandatory break ends a line.  Width 0 never
//      wraps.
//   4. Each line: UAX #9 L1-L2 (bidi_line) give its visual order; the
//      line's pieces of equal level and script are shaped (shape_run with
//      the paragraph as text, so clusters are byte offsets in the
//      paragraph) and placed left to right in visual order.  Lines of a
//      right-to-left paragraph are right-aligned when the width is set.
// The visual runs are the stored layout: per line, runs in visual order,
// per run its glyphs in visual order with their cluster (the visual-to-
// logical map), its logical byte range and level.  Selection rectangles
// are computed from it: the glyphs whose cluster lies in a logical range,
// merged into spans per line, so a range crossing a direction change
// gives one rectangle per visual span.
//
// Lines are lh pixels apart, or the face's natural line height when lh is
// 0: ceil((ascender - descender + lineGap) px / unitsPerEm) of the face's
// first font (guest/layout/text.mlir).  The baseline sits by CSS 2.1
// section 10.8.1's half-leading: the line height less the content height
// (ascender - descender) px / unitsPerEm is split equally above and below
// the content, so a taller line keeps the text vertically centred; the
// baseline offset is rounded to the nearest pixel.
//
// Carets and hit testing (as Pango's pango_layout_get_cursor_pos /
// pango_layout_xy_to_index and Blink's LayoutNG caret positioning) work on
// grapheme clusters (UAX #29) in the stored visual runs: a byte offset
// snaps to the cluster boundary at or before it; the caret stands at the
// leading edge of the cluster starting there (its left edge in a
// left-to-right run, its right edge in a right-to-left one), or, at the
// end of a line, at the trailing edge of the line's logically last run;
// a wrap point belongs to the line it starts.  A glyph cluster of k
// graphemes (a ligature such as "fi") is divided into k equal parts, as
// Blink does without GDEF ligature carets.  A hit test takes the line
// under the point (rows above or below clamp to the first or last line)
// and, as pango_layout_xy_to_index, the grapheme under the point's pixel
// centre: the boundary at its visual edge on the side of the half the
// point is in (in a right-to-left run the left edge is the grapheme's
// logical end); a point left or right of every grapheme takes the
// boundary at the nearest visual edge.
//
// Measuring and ellipsizing shape one line (no paragraph separator)
// without keeping a layout: the items (step 2) are shaped through
// shape_run's cache and summed.  Ellipsizing follows Pango's ellipsize.c
// (PANGO_ELLIPSIZE_END): the longest prefix of whole grapheme clusters
// whose advances, taken from the full line's shaping, leave room for
// U+2026; since kerning and joining at the cut can make the shaped
// prefix with the ellipsis differ from that sum, the estimate is then
// shaped and adjusted one cluster at a time: grown while the result still
// fits, else shortened until it does, so the result is the longest prefix
// whose shaped line with the ellipsis fits.
//
// Incremental relayout: layouts are immutable and reference counted, as
// are their paragraphs; text_layout_edit builds the layout of an edited
// text that shares every paragraph the edit does not touch (the ones
// before it as they are, the ones after it at shifted offsets) and lays
// out only the paragraphs overlapping the edited bytes.  @relaid counts
// the paragraphs a layout laid out itself.
//
//   text_layout_new(text, len, face, px, lh, width, dir, lang) -> layout |
//       null: face a @FACE_* (guest/layout/text.mlir), px pixels per em
//       (> 0), lh the line height in pixels (0: the face's natural one),
//       width in pixels (0: no wrapping), dir -1 auto, 0 LTR, 1 RTL, lang
//       an OpenType language tag (0 default); null when an argument is
//       out of range (len, lh or width < 0) or memory is out
//   text_layout_edit(l, pos, del, ins, ins_len) -> new layout | null: the
//       text with bytes [pos, pos + del) replaced by ins
//   text_layout_retain(l), text_layout_release(l)
//   text_layout_size(l, &w, &h): the extent in pixels (the width when
//       set, else the widest line)
//   text_layout_glyphs(l, x, y, clip, format, fn, ctx) -> 0 | first -errno:
//       every positioned glyph of the layout placed at (x, y), through
//       render/glyphrun.mlir glyph_visit (fn(ctx, key, mask, dx, dy) with
//       the glyph's mask in format 0 grayscale / 1, 2 subpixel, pinned for
//       the call), each pen at its position rounded to the nearest quarter
//       pixel (subpixel positioning; baselines to whole pixels); clip {x0,
//       y0, x1, y1} or null; lines more than one em outside the clip's rows
//       and glyphs outside the clip are skipped
//   text_layout_draw(l, canvas, x, y, color): text_layout_glyphs into the
//       canvas (glyph_blend, the display's mask format, the canvas clip)
//   text_layout_select_rects(l, x, y, start, end, fn, ctx) -> rectangles:
//       calls fn(ctx, x, y, w, h) for each selection rectangle of bytes
//       [start, end) of the layout placed at (x, y), in line order (one
//       per maximal run of selected glyphs in a line's visual order)
//   text_layout_select(l, canvas, x, y, start, end, color): fills the
//       selection rectangles (canvas_fill_rect)
//   text_layout_caret(l, byte, out) -> 0 | -EINVAL (byte < 0 or past the
//       text): out[0..2] = x, top y and height in pixels, from the
//       layout's top left corner, of the caret before byte (snapped to
//       the grapheme boundary at or before it), x rounded to the nearest
//       pixel
//   text_layout_hit(l, x, y) -> the byte offset of the grapheme boundary
//       nearest pixel (x, y) (from the layout's top left corner): the
//       edge of the grapheme under it on the side of the half it is in
//   text_measure(face, px, str, len, out) -> 0 | -EINVAL (face, px or len
//       out of range, or str holds a paragraph separator) | -ENOMEM:
//       out[0..3] = advance width (rounded up), ascent (baseline below
//       the top of a natural line), descent (natural line height less the
//       ascent) and natural line height, in pixels, of str as one line
//   text_ellipsize(face, px, str, len, max_w, buf, cap) -> bytes written
//       to buf | -EINVAL (as text_measure, or max_w or cap < 0) | -ENOSPC
//       (cap too small) | -ENOMEM: str when it is at most max_w pixels
//       wide, else its longest prefix of whole grapheme clusters followed
//       by U+2026 that is (0 bytes when not even the ellipsis fits)
// Layout is O(n) per paragraph of n bytes plus shaping; drawing is
// O(glyphs drawn); a caret or hit test is O(paragraph bytes + glyphs of
// its line); measuring is O(n) plus shaping (cached), ellipsizing O(n) plus
// one shaping of a candidate per cluster of adjustment (typically one or
// two).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  // U+2026 HORIZONTAL ELLIPSIS (text_ellipsize).
  llvm.mlir.global internal constant @ellipsis("\E2\80\A6")
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @ucd_props(i64) -> i64
  func.func private @bidi_levels(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @bidi_line(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @lb_breaks(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @font_face_id(i64, i64) -> i64
  func.func private @font_face_font(i64, i64) -> !llvm.ptr
  func.func private @gc_next(!llvm.ptr, i64, i64) -> i64
  func.func private @shape_run(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @shape_run_release(i64, !llvm.ptr)
  func.func private @glyph_visit(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @glyph_subpixel() -> i64
  func.func private @glyph_blend(!llvm.ptr, i64, !llvm.ptr, i64, i64)
  func.func private @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)

  func.func private @i32at(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @i32set(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }
  func.func private @i64at(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @i64set(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @i8at(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  //===-- scripts -------------------------------------------------------===//

  func.func private @script_of(%cp: i64) -> i64 {
    %s = layout.constant @UCD_SC_SHIFT
    %m = layout.constant @UCD_SC_MASK
    %r = func.call @ucd_props(%cp) : (i64) -> i64
    %v0 = arith.shrui %r, %s : i64
    %v = arith.andi %v0, %m : i64
    return %v : i64
  }
  func.func private @rtl_script(%sc: i64) -> i1 {
    %arab = layout.constant @UCD_SC_Arab
    %hebr = layout.constant @UCD_SC_Hebr
    %syrc = layout.constant @UCD_SC_Syrc
    %thaa = layout.constant @UCD_SC_Thaa
    %nkoo = layout.constant @UCD_SC_Nkoo
    %a = arith.cmpi eq, %sc, %arab : i64
    %b = arith.cmpi eq, %sc, %hebr : i64
    %c = arith.cmpi eq, %sc, %syrc : i64
    %d = arith.cmpi eq, %sc, %thaa : i64
    %e = arith.cmpi eq, %sc, %nkoo : i64
    %ab = arith.ori %a, %b : i1
    %cd = arith.ori %c, %d : i1
    %abcd = arith.ori %ab, %cd : i1
    %r = arith.ori %abcd, %e : i1
    return %r : i1
  }
  func.func private @is_common(%sc: i64) -> i1 {
    %zyyy = layout.constant @UCD_SC_Zyyy
    %zinh = layout.constant @UCD_SC_Zinh
    %zzzz = layout.constant @UCD_SC_Zzzz
    %a = arith.cmpi eq, %sc, %zyyy : i64
    %b = arith.cmpi eq, %sc, %zinh : i64
    %c = arith.cmpi eq, %sc, %zzzz : i64
    %ab = arith.ori %a, %b : i1
    %r = arith.ori %ab, %c : i1
    return %r : i1
  }

  // Resolves sc[0 .. m) in place given the levels (see the header): a
  // script against its level's direction counts as Common; Common takes
  // the nearest real script before it on a level of the same parity, else
  // the nearest after it; what remains is Common (Zyyy).
  func.func private @resolve_scripts(%sc: !llvm.ptr, %lev: !llvm.ptr, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %zyyy = layout.constant @UCD_SC_Zyyy
    scf.for %i = %c0 to %m step %c1 : i64 {
      %s = func.call @i32at(%sc, %i) : (!llvm.ptr, i64) -> i64
      %odd = func.call @odd_at(%lev, %i) : (!llvm.ptr, i64) -> i1
      %r = func.call @rtl_script(%s) : (i64) -> i1
      %mis = arith.cmpi ne, %odd, %r : i1
      %com = func.call @is_common(%s) : (i64) -> i1
      %bad = arith.ori %mis, %com : i1
      scf.if %bad {
        func.call @i32set(%sc, %i, %cm1) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    // Forward, per parity (prev even, prev odd).
    %f:2 = scf.for %i = %c0 to %m step %c1 iter_args(%pe = %cm1, %po = %cm1) -> (i64, i64) : i64 {
      %s = func.call @i32at(%sc, %i) : (!llvm.ptr, i64) -> i64
      %odd = func.call @odd_at(%lev, %i) : (!llvm.ptr, i64) -> i1
      %unres = arith.cmpi slt, %s, %c0 : i64
      %prev = arith.select %odd, %po, %pe : i64
      %hp = arith.cmpi sge, %prev, %c0 : i64
      %take = arith.andi %unres, %hp : i1
      scf.if %take {
        func.call @i32set(%sc, %i, %prev) : (!llvm.ptr, i64, i64) -> ()
      }
      %real = arith.xori %unres, %true : i1
      %even = arith.xori %odd, %true : i1
      %ue = arith.andi %real, %even : i1
      %uo = arith.andi %real, %odd : i1
      %npe = arith.select %ue, %s, %pe : i64
      %npo = arith.select %uo, %s, %po : i64
      scf.yield %npe, %npo : i64, i64
    }
    // Backward for what precedes every real script of its parity.
    %g:2 = scf.for %k = %c0 to %m step %c1 iter_args(%ne = %cm1, %no = %cm1) -> (i64, i64) : i64 {
      %m1 = arith.subi %m, %c1 : i64
      %i = arith.subi %m1, %k : i64
      %s = func.call @i32at(%sc, %i) : (!llvm.ptr, i64) -> i64
      %odd = func.call @odd_at(%lev, %i) : (!llvm.ptr, i64) -> i1
      %unres = arith.cmpi slt, %s, %c0 : i64
      %nxt = arith.select %odd, %no, %ne : i64
      %hn = arith.cmpi sge, %nxt, %c0 : i64
      %take = arith.andi %unres, %hn : i1
      %fill = arith.select %hn, %nxt, %zyyy : i64
      scf.if %unres {
        func.call @i32set(%sc, %i, %fill) : (!llvm.ptr, i64, i64) -> ()
      }
      %real = arith.xori %unres, %true : i1
      %even = arith.xori %odd, %true : i1
      %ue = arith.andi %real, %even : i1
      %uo = arith.andi %real, %odd : i1
      %nne = arith.select %ue, %s, %ne : i64
      %nno = arith.select %uo, %s, %no : i64
      scf.yield %nne, %nno : i64, i64
    }
    return
  }
  func.func private @odd_at(%lev: !llvm.ptr, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %l = func.call @i8at(%lev, %i) : (!llvm.ptr, i64) -> i64
    %o = arith.andi %l, %c1 : i64
    %r = arith.cmpi ne, %o, %c0 : i64
    return %r : i1
  }

  //===-- paragraphs ----------------------------------------------------===//

  func.func private @is_space(%cp: i64) -> i1 {
    %c9 = arith.constant 9 : i64
    %s = layout.constant @UCD_GC_SHIFT
    %m = layout.constant @UCD_GC_MASK
    %zs = layout.constant @UCD_GC_Zs
    %r = func.call @ucd_props(%cp) : (i64) -> i64
    %g0 = arith.shrui %r, %s : i64
    %g = arith.andi %g0, %m : i64
    %a = arith.cmpi eq, %g, %zs : i64
    %b = arith.cmpi eq, %cp, %c9 : i64
    %o = arith.ori %a, %b : i1
    return %o : i1
  }

  // Shapes p[a, b) as one visual run into run record r at x; returns the
  // run's width (0 when shaping failed: the run is then empty).
  func.func private @place(%p: !llvm.ptr, %n: i64, %a: i64, %b: i64, %sc: i64, %lev: i64, %lang: i64, %face: i64, %px: i64, %r: !llvm.ptr, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm2 = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rtl = arith.andi %lev, %c1 : i64
    %s = func.call @shape_run(%p, %n, %a, %b, %sc, %rtl, %lang, %face, %px, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %cm1 = arith.constant -1 : i64
    %ok = arith.cmpi sge, %s, %cm1 : i64
    %run = scf.if %ok -> (!llvm.ptr) {
      %v = llvm.load %op : !llvm.ptr -> !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %slot = arith.select %ok, %s, %cm2 : i64
    %w = scf.if %ok -> (i64) {
      %v = layout.load %run, @shaped_run::@width : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %run, %r, @tl_run::@run : !llvm.ptr, !llvm.ptr
    layout.store %slot, %r, @tl_run::@slot : i64, !llvm.ptr
    layout.store %x, %r, @tl_run::@x : i64, !llvm.ptr
    layout.store %a, %r, @tl_run::@start : i64, !llvm.ptr
    layout.store %b, %r, @tl_run::@end : i64, !llvm.ptr
    layout.store %lev, %r, @tl_run::@level : i64, !llvm.ptr
    return %w : i64
  }

  func.func private @para_free(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %runs = layout.load %q, @tl_para::@runs : !llvm.ptr -> !llvm.ptr
    %nr = layout.load %q, @tl_para::@nruns : !llvm.ptr -> i64
    %rsz = layout.size @tl_run
    scf.for %i = %c0 to %nr step %c1 : i64 {
      %o = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %runs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %slot = layout.load %r, @tl_run::@slot : !llvm.ptr -> i64
      %run = layout.load %r, @tl_run::@run : !llvm.ptr -> !llvm.ptr
      %cm1 = arith.constant -1 : i64
      %held = arith.cmpi sge, %slot, %cm1 : i64
      scf.if %held {
        func.call @shape_run_release(%slot, %run) : (i64, !llvm.ptr) -> ()
      }
    }
    %lines = layout.load %q, @tl_para::@lines : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%runs) : (!llvm.ptr) -> ()
    llvm.call @free(%lines) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    return
  }

  // Decodes paragraph p[0, n) into its code points cps (i32) at byte
  // offsets off (i64, off[m] = n), their UAX #9 levels lev (i8; paragraph
  // direction dir) and resolved scripts sc (i32): (m code points, the
  // paragraph level, negative when the bidi algorithm ran out of memory).
  func.func private @analyse(%p: !llvm.ptr, %n: i64, %dir: i64, %cps: !llvm.ptr, %off: !llvm.ptr, %sc: !llvm.ptr, %lev: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dr:2 = scf.while (%pos = %c0, %i = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %pos, %n : i64
      scf.condition(%more) %pos, %i : i64, i64
    } do {
    ^bb0(%pos: i64, %i: i64):
      %np = func.call @utf8_next(%p, %n, %pos, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpp : !llvm.ptr -> i64
      func.call @i32set(%cps, %i, %cp) : (!llvm.ptr, i64, i64) -> ()
      func.call @i64set(%off, %i, %pos) : (!llvm.ptr, i64, i64) -> ()
      %s = func.call @script_of(%cp) : (i64) -> i64
      func.call @i32set(%sc, %i, %s) : (!llvm.ptr, i64, i64) -> ()
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %np, %i1 : i64, i64
    }
    %m = arith.addi %dr#1, %c0 : i64
    func.call @i64set(%off, %m, %n) : (!llvm.ptr, i64, i64) -> ()
    %pl = func.call @bidi_levels(%cps, %m, %dir, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %plok = arith.cmpi sge, %pl, %c0 : i64
    scf.if %plok {
      func.call @resolve_scripts(%sc, %lev, %m) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return %m, %pl : i64, i64
  }

  // Shapes the items (maximal runs of equal level and script) of an
  // analysed paragraph p[0, n) of m code points and adds each cluster's
  // advance to adv[cluster's first byte] (i64, 1/64 pixel): (total
  // advance, 0 | the first -errno of shaping).
  func.func private @shape_items(%p: !llvm.ptr, %n: i64, %off: !llvm.ptr, %sc: !llvm.ptr, %lev: !llvm.ptr, %m: i64, %lang: i64, %face: i64, %px: i64, %adv: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r:3 = scf.while (%i = %c0, %w = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %i, %m : i64
      scf.condition(%more) %i, %w, %err : i64, i64, i64
    } do {
    ^bb0(%i: i64, %w: i64, %err: i64):
      %j = func.call @item_end(%lev, %sc, %i, %m) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %a = func.call @i64at(%off, %i) : (!llvm.ptr, i64) -> i64
      %bb = func.call @i64at(%off, %j) : (!llvm.ptr, i64) -> i64
      %s = func.call @i32at(%sc, %i) : (!llvm.ptr, i64) -> i64
      %l = func.call @i8at(%lev, %i) : (!llvm.ptr, i64) -> i64
      %rtl = arith.andi %l, %c1 : i64
      %slot = func.call @shape_run(%p, %n, %a, %bb, %s, %rtl, %lang, %face, %px, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sge, %slot, %cm1 : i64
      %res:2 = scf.if %ok -> (i64, i64) {
        %run = llvm.load %op : !llvm.ptr -> !llvm.ptr
        %ng = layout.load %run, @shaped_run::@n : !llvm.ptr -> i64
        scf.for %k = %c0 to %ng step %c1 : i64 {
          %gp = func.call @glyph(%run, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %cl = func.call @gf(%gp, %c2) : (!llvm.ptr, i64) -> i64
          %xa = func.call @gf(%gp, %c3) : (!llvm.ptr, i64) -> i64
          %old = func.call @i64at(%adv, %cl) : (!llvm.ptr, i64) -> i64
          %nw = arith.addi %old, %xa : i64
          func.call @i64set(%adv, %cl, %nw) : (!llvm.ptr, i64, i64) -> ()
        }
        %rw = layout.load %run, @shaped_run::@width : !llvm.ptr -> i64
        func.call @shape_run_release(%slot, %run) : (i64, !llvm.ptr) -> ()
        scf.yield %rw, %err : i64, i64
      } else {
        %keep = arith.cmpi ne, %err, %c0 : i64
        %e = arith.select %keep, %err, %slot : i64
        scf.yield %c0, %e : i64, i64
      }
      %w1 = arith.addi %w, %res#0 : i64
      scf.yield %j, %w1, %res#1 : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // Lays out paragraph p[0, n) (see the header); null when out of memory.
  func.func private @para_new(%p: !llvm.ptr, %n: i64, %face: i64, %px: i64, %width: i64, %dir: i64, %lang: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Scratch, one block: cps, off, sc, piece (i32/i64 per code point),
    // levels, breaks, advances.
    %n1 = arith.addi %n, %c1 : i64
    %b4 = arith.muli %n1, %c4 : i64
    %b8 = arith.muli %n1, %c8 : i64
    %s0 = arith.addi %b4, %b8 : i64
    %s1 = arith.addi %s0, %b4 : i64
    %s2 = arith.addi %s1, %b4 : i64
    %s3 = arith.addi %s2, %n1 : i64
    %s4 = arith.addi %s3, %n1 : i64
    %s5 = arith.addi %s4, %b8 : i64
    %s6 = arith.addi %s5, %b4 : i64
    %scr = llvm.call @alloc_zeroed(%s6) : (i64) -> !llvm.ptr
    %ok0 = llvm.icmp "ne" %scr, %null : !llvm.ptr
    cf.cond_br %ok0, ^decode, ^fail
  ^decode:
    %cps = llvm.getelementptr %scr[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %off = llvm.getelementptr %scr[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sc = llvm.getelementptr %scr[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %piece = llvm.getelementptr %scr[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lev = llvm.getelementptr %scr[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %brk = llvm.getelementptr %scr[%s3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %adv = llvm.getelementptr %scr[%s4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %map = llvm.getelementptr %scr[%s5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %an:2 = func.call @analyse(%p, %n, %dir, %cps, %off, %sc, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %m = arith.addi %an#0, %c0 : i64
    %pl0 = arith.addi %an#1, %c0 : i64
    %plok = arith.cmpi sge, %pl0, %c0 : i64
    cf.cond_br %plok, ^scripts, ^freescr
  ^scripts:
    %lbrc = func.call @lb_breaks(%p, %n, %brk) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // Items -> advance of each cluster start.
    %items:2 = func.call @shape_items(%p, %n, %off, %sc, %lev, %m, %lang, %face, %px, %adv) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %shaped = arith.cmpi eq, %items#1, %c0 : i64
    cf.cond_br %shaped, ^out, ^freescr
  ^out:
    // Output arrays: lines and runs, at most one per code point (+1).
    %m1 = arith.addi %m, %c1 : i64
    %lsz = layout.size @tl_line
    %rsz2 = layout.size @tl_run
    %lb = arith.muli %m1, %lsz : i64
    %rb = arith.muli %m1, %rsz2 : i64
    %qsz = layout.size @tl_para
    %q = llvm.call @alloc_zeroed(%qsz) : (i64) -> !llvm.ptr
    %lines = llvm.call @alloc_zeroed(%lb) : (i64) -> !llvm.ptr
    %runs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %k1 = llvm.icmp "ne" %q, %null : !llvm.ptr
    %k2 = llvm.icmp "ne" %lines, %null : !llvm.ptr
    %k3 = llvm.icmp "ne" %runs, %null : !llvm.ptr
    %k12 = arith.andi %k1, %k2 : i1
    %kall = arith.andi %k12, %k3 : i1
    cf.cond_br %kall, ^lines, ^nomem
  ^lines:
    layout.store %c1, %q, @tl_para::@refs : i64, !llvm.ptr
    layout.store %n, %q, @tl_para::@len : i64, !llvm.ptr
    layout.store %pl0, %q, @tl_para::@level : i64, !llvm.ptr
    layout.store %lines, %q, @tl_para::@lines : !llvm.ptr, !llvm.ptr
    layout.store %runs, %q, @tl_para::@runs : !llvm.ptr, !llvm.ptr
    %wlim = arith.muli %width, %c64 : i64
    %wrap = arith.cmpi sgt, %width, %c0 : i64
    // Greedy breaking; an empty paragraph is one empty line.
    %lr:4 = scf.while (%ls = %c0, %nl = %c0, %nr = %c0, %maxw = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi slt, %ls, %m : i64
      %empty = arith.cmpi eq, %m, %c0 : i64
      %none = arith.cmpi eq, %nl, %c0 : i64
      %first_empty = arith.andi %empty, %none : i1
      %go = arith.ori %more, %first_empty : i1
      scf.condition(%go) %ls, %nl, %nr, %maxw : i64, i64, i64, i64
    } do {
    ^bb0(%ls: i64, %nl: i64, %nr: i64, %maxw: i64):
      %le = func.call @line_end(%off, %brk, %adv, %cps, %ls, %m, %wlim, %wrap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> i64
      %lo = arith.muli %nl, %lsz : i64
      %line = llvm.getelementptr %lines[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %res:2 = func.call @line_runs(%p, %n, %cps, %off, %lev, %sc, %piece, %map, %pl0, %ls, %le, %lang, %face, %px, %runs, %nr) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      %a = func.call @i64at(%off, %ls) : (!llvm.ptr, i64) -> i64
      %bb = func.call @i64at(%off, %le) : (!llvm.ptr, i64) -> i64
      %odd0 = arith.andi %pl0, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      %right = arith.andi %odd, %wrap : i1
      %slack = arith.subi %wlim, %res#1 : i64
      %x0 = arith.select %right, %slack, %c0 : i64
      %cnt = arith.subi %res#0, %nr : i64
      layout.store %nr, %line, @tl_line::@first : i64, !llvm.ptr
      layout.store %cnt, %line, @tl_line::@nruns : i64, !llvm.ptr
      layout.store %res#1, %line, @tl_line::@width : i64, !llvm.ptr
      layout.store %a, %line, @tl_line::@start : i64, !llvm.ptr
      layout.store %bb, %line, @tl_line::@end : i64, !llvm.ptr
      layout.store %x0, %line, @tl_line::@x0 : i64, !llvm.ptr
      %nl1 = arith.addi %nl, %c1 : i64
      %mw = arith.maxsi %maxw, %res#1 : i64
      // An empty paragraph's line ends the loop (le = ls = 0).
      %adv_ls = arith.cmpi eq, %le, %ls : i64
      %next = arith.select %adv_ls, %m1, %le : i64
      scf.yield %next, %nl1, %res#0, %mw : i64, i64, i64, i64
    }
    layout.store %lr#1, %q, @tl_para::@nlines : i64, !llvm.ptr
    layout.store %lr#2, %q, @tl_para::@nruns : i64, !llvm.ptr
    layout.store %lr#3, %q, @tl_para::@width : i64, !llvm.ptr
    llvm.call @free(%scr) : (!llvm.ptr) -> ()
    return %q : !llvm.ptr
  ^nomem:
    scf.if %k1 {
      llvm.call @free(%q) : (!llvm.ptr) -> ()
    }
    scf.if %k2 {
      llvm.call @free(%lines) : (!llvm.ptr) -> ()
    }
    scf.if %k3 {
      llvm.call @free(%runs) : (!llvm.ptr) -> ()
    }
    cf.br ^freescr
  ^freescr:
    llvm.call @free(%scr) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^fail:
    return %null : !llvm.ptr
  }

  // End of the item starting at code point i: equal level and script.
  func.func private @item_end(%lev: !llvm.ptr, %sc: !llvm.ptr, %i: i64, %m: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %l0 = func.call @i8at(%lev, %i) : (!llvm.ptr, i64) -> i64
    %s0 = func.call @i32at(%sc, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %j = scf.while (%j = %i1) : (i64) -> i64 {
      %in = arith.cmpi slt, %j, %m : i64
      %same = scf.if %in -> (i1) {
        %l = func.call @i8at(%lev, %j) : (!llvm.ptr, i64) -> i64
        %s = func.call @i32at(%sc, %j) : (!llvm.ptr, i64) -> i64
        %a = arith.cmpi eq, %l, %l0 : i64
        %b = arith.cmpi eq, %s, %s0 : i64
        %ab = arith.andi %a, %b : i1
        scf.yield %ab : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %j : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    return %j : i64
  }

  // Greedy line end (code point index) for a line starting at ls.
  func.func private @line_end(%off: !llvm.ptr, %brk: !llvm.ptr, %adv: !llvm.ptr, %cps: !llvm.ptr, %ls: i64, %m: i64, %wlim: i64, %wrap: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    // State: i, width, width without trailing spaces, best break, end.
    %r:5 = scf.while (%i = %ls, %w = %c0, %wns = %c0, %best = %cm1, %end = %cm1) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi slt, %i, %m : i64
      %open = arith.cmpi slt, %end, %c0 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %i, %w, %wns, %best, %end : i64, i64, i64, i64, i64
    } do {
    ^bb0(%i: i64, %w: i64, %wns: i64, %best: i64, %end: i64):
      %b = func.call @i64at(%off, %i) : (!llvm.ptr, i64) -> i64
      %bk = func.call @i8at(%brk, %b) : (!llvm.ptr, i64) -> i64
      %after = arith.cmpi sgt, %i, %ls : i64
      %mand0 = arith.cmpi eq, %bk, %c2 : i64
      %mand = arith.andi %after, %mand0 : i1
      %opp0 = arith.cmpi eq, %bk, %c1 : i64
      %opp = arith.andi %after, %opp0 : i1
      %nbest = arith.select %opp, %i, %best : i64
      %a = func.call @i64at(%adv, %b) : (!llvm.ptr, i64) -> i64
      %nw = arith.addi %w, %a : i64
      %cp = func.call @i32at(%cps, %i) : (!llvm.ptr, i64) -> i64
      %sp = func.call @is_space(%cp) : (i64) -> i1
      %nwns = arith.select %sp, %wns, %nw : i64
      %over0 = arith.cmpi sgt, %nwns, %wlim : i64
      %over1 = arith.andi %over0, %wrap : i1
      %over = arith.andi %over1, %after : i1
      %hasbest = arith.cmpi sgt, %nbest, %ls : i64
      %oend = arith.select %hasbest, %nbest, %i : i64
      %e0 = arith.select %over, %oend, %end : i64
      %e1 = arith.select %mand, %i, %e0 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %nw, %nwns, %nbest, %e1 : i64, i64, i64, i64, i64
    }
    %done = arith.cmpi sge, %r#4, %c0 : i64
    %res = arith.select %done, %r#4, %m : i64
    return %res : i64
  }

  // Runs of the line [ls, le) (code points) in visual order, appended to
  // runs from index nr: (new run count, line width).
  func.func private @line_runs(%p: !llvm.ptr, %n: i64, %cps: !llvm.ptr, %off: !llvm.ptr, %lev: !llvm.ptr, %sc: !llvm.ptr, %piece: !llvm.ptr, %map: !llvm.ptr, %plevel: i64, %ls: i64, %le: i64, %lang: i64, %face: i64, %px: i64, %runs: !llvm.ptr, %nr: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %empty = arith.cmpi eq, %ls, %le : i64
    cf.cond_br %empty, ^none, ^go
  ^go:
    %z = func.call @bidi_line(%cps, %lev, %plevel, %ls, %le, %map) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    // Logical pieces of equal (level, script), numbered by their start.
    %last = scf.for %i = %ls to %le step %c1 iter_args(%start = %ls) -> (i64) : i64 {
      %new = arith.cmpi eq, %i, %ls : i64
      %im1 = arith.subi %i, %c1 : i64
      %pi = arith.select %new, %ls, %im1 : i64
      %l = func.call @i8at(%lev, %i) : (!llvm.ptr, i64) -> i64
      %s = func.call @i32at(%sc, %i) : (!llvm.ptr, i64) -> i64
      %lp = func.call @i8at(%lev, %pi) : (!llvm.ptr, i64) -> i64
      %sp = func.call @i32at(%sc, %pi) : (!llvm.ptr, i64) -> i64
      %d1 = arith.cmpi ne, %l, %lp : i64
      %d2 = arith.cmpi ne, %s, %sp : i64
      %d = arith.ori %d1, %d2 : i1
      %st = arith.select %d, %i, %start : i64
      func.call @i32set(%piece, %i, %st) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %st : i64
    }
    // Visual order: a piece starts where the mapped piece changes.
    %cnt = arith.subi %le, %ls : i64
    %rsz = layout.size @tl_run
    %r:3 = scf.for %v = %c0 to %cnt step %c1 iter_args(%k = %nr, %x = %c0, %prevp = %cm1) -> (i64, i64, i64) : i64 {
      %li = func.call @i32at(%map, %v) : (!llvm.ptr, i64) -> i64
      %pc = func.call @i32at(%piece, %li) : (!llvm.ptr, i64) -> i64
      %newp = arith.cmpi ne, %pc, %prevp : i64
      %res:2 = scf.if %newp -> (i64, i64) {
        // The piece's logical extent [pc, e).
        %e = scf.while (%j = %pc) : (i64) -> i64 {
          %in = arith.cmpi slt, %j, %le : i64
          %same = scf.if %in -> (i1) {
            %pj = func.call @i32at(%piece, %j) : (!llvm.ptr, i64) -> i64
            %q = arith.cmpi eq, %pj, %pc : i64
            scf.yield %q : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%same) %j : i64
        } do {
        ^bb0(%j: i64):
          %j1 = arith.addi %j, %c1 : i64
          scf.yield %j1 : i64
        }
        %a = func.call @i64at(%off, %pc) : (!llvm.ptr, i64) -> i64
        %b = func.call @i64at(%off, %e) : (!llvm.ptr, i64) -> i64
        %s = func.call @i32at(%sc, %pc) : (!llvm.ptr, i64) -> i64
        %l = func.call @i8at(%lev, %pc) : (!llvm.ptr, i64) -> i64
        %ro = arith.muli %k, %rsz : i64
        %rr = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w = func.call @place(%p, %n, %a, %b, %s, %l, %lang, %face, %px, %rr, %x) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %k1 = arith.addi %k, %c1 : i64
        %x1 = arith.addi %x, %w : i64
        scf.yield %k1, %x1 : i64, i64
      } else {
        scf.yield %k, %x : i64, i64
      }
      scf.yield %res#0, %res#1, %pc : i64, i64, i64
    }
    return %r#0, %r#1 : i64, i64
  ^none:
    return %nr, %c0 : i64, i64
  }

  //===-- layouts -------------------------------------------------------===//

  // Paragraph k: (paragraph, start byte).
  func.func private @pent(%l: !llvm.ptr, %k: i64) -> (!llvm.ptr, i64) {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %ps = layout.load %l, @text_layout::@paras : !llvm.ptr -> !llvm.ptr
    %i = arith.muli %k, %c2 : i64
    %pp = llvm.getelementptr %ps[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %pp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %s = llvm.load %sp : !llvm.ptr -> i64
    return %q, %s : !llvm.ptr, i64
  }
  func.func private @pset(%ps: !llvm.ptr, %k: i64, %q: !llvm.ptr, %s: i64) {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %i = arith.muli %k, %c2 : i64
    %pp = llvm.getelementptr %ps[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %pp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %q, %pp : !llvm.ptr, !llvm.ptr
    llvm.store %s, %sp : i64, !llvm.ptr
    return
  }

  // The paragraph separator at byte i of t (len n): its length (LF, CR,
  // CR LF, U+2029), or 0.
  func.func private @sep_len(%t: !llvm.ptr, %n: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %b = func.call @i8at(%t, %i) : (!llvm.ptr, i64) -> i64
    %lf = arith.constant 10 : i64
    %cr = arith.constant 13 : i64
    %e2 = arith.constant 0xE2 : i64
    %islf = arith.cmpi eq, %b, %lf : i64
    %iscr = arith.cmpi eq, %b, %cr : i64
    %ise2 = arith.cmpi eq, %b, %e2 : i64
    cf.cond_br %islf, ^one, ^n1
  ^n1:
    cf.cond_br %iscr, ^cr, ^n2
  ^n2:
    cf.cond_br %ise2, ^ps, ^no
  ^one:
    return %c1 : i64
  ^cr:
    %i1 = arith.addi %i, %c1 : i64
    %in = arith.cmpi slt, %i1, %n : i64
    cf.cond_br %in, ^crlf, ^one
  ^crlf:
    %b1 = func.call @i8at(%t, %i1) : (!llvm.ptr, i64) -> i64
    %l2 = arith.cmpi eq, %b1, %lf : i64
    %r = arith.select %l2, %c2, %c1 : i64
    return %r : i64
  ^ps:
    %i3 = arith.addi %i, %c2 : i64
    %in3 = arith.cmpi slt, %i3, %n : i64
    cf.cond_br %in3, ^ps2, ^no
  ^ps2:
    %i1b = arith.addi %i, %c1 : i64
    %x1 = func.call @i8at(%t, %i1b) : (!llvm.ptr, i64) -> i64
    %x2 = func.call @i8at(%t, %i3) : (!llvm.ptr, i64) -> i64
    %v80 = arith.constant 0x80 : i64
    %va9 = arith.constant 0xA9 : i64
    %k1 = arith.cmpi eq, %x1, %v80 : i64
    %k2 = arith.cmpi eq, %x2, %va9 : i64
    %k = arith.andi %k1, %k2 : i1
    %r3 = arith.select %k, %c3, %c0 : i64
    return %r3 : i64
  ^no:
    return %c0 : i64
  }

  // The paragraphs of t[r0, r1) (atend: r1 is the end of the text, so a
  // trailing separator opens an empty last paragraph): calls with
  // starts = null count them; otherwise also writes each one's start byte
  // to starts[j] and its end to starts[j + 1] ... as start, end pairs
  // (2 words per paragraph).  Returns the count.
  func.func private @para_spans(%t: !llvm.ptr, %n: i64, %r0: i64, %r1: i64, %atend: i1, %starts: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fill = llvm.icmp "ne" %starts, %null : !llvm.ptr
    %r:3 = scf.while (%i = %r0, %s = %r0, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %i, %r1 : i64
      scf.condition(%more) %i, %s, %k : i64, i64, i64
    } do {
    ^bb0(%i: i64, %s: i64, %k: i64):
      %sl = func.call @sep_len(%t, %n, %i) : (!llvm.ptr, i64, i64) -> i64
      %is = arith.cmpi ne, %sl, %c0 : i64
      %res:3 = scf.if %is -> (i64, i64, i64) {
        scf.if %fill {
          %o = arith.muli %k, %c2 : i64
          %p0 = llvm.getelementptr %starts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
          llvm.store %s, %p0 : i64, !llvm.ptr
          llvm.store %i, %p1 : i64, !llvm.ptr
        }
        %ni = arith.addi %i, %sl : i64
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %ni, %ni, %k1 : i64, i64, i64
      } else {
        %ni = arith.addi %i, %c1 : i64
        scf.yield %ni, %s, %k : i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i64, i64
    }
    %rest = arith.cmpi slt, %r#1, %r1 : i64
    %tail = arith.ori %rest, %atend : i1
    %out = scf.if %tail -> (i64) {
      scf.if %fill {
        %o = arith.muli %r#2, %c2 : i64
        %p0 = llvm.getelementptr %starts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %r#1, %p0 : i64, !llvm.ptr
        llvm.store %r1, %p1 : i64, !llvm.ptr
      }
      %k1 = arith.addi %r#2, %c1 : i64
      scf.yield %k1 : i64
    } else {
      scf.yield %r#2 : i64
    }
    return %out : i64
  }

  // Lays out the paragraphs of t[r0, r1) into ps from index k (atend: r1
  // is the end of the text, so a trailing separator opens an empty last
  // paragraph); returns the new count, or -1 when out of memory (then no
  // entry from k on is set).  Paragraphs are independent (UAX #9 P1: the
  // bidi algorithm, script itemisation, shaping and line breaking all run
  // within one paragraph), so after a serial separator scan they are laid
  // out by the iterations of a parallel loop, each into its own entry.
  func.func private @lay_range(%l: !llvm.ptr, %t: !llvm.ptr, %n: i64, %r0: i64, %r1: i64, %atend: i1, %ps: !llvm.ptr, %k0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %face = layout.load %l, @text_layout::@face : !llvm.ptr -> i64
    %px = layout.load %l, @text_layout::@px : !llvm.ptr -> i64
    %w = layout.load %l, @text_layout::@width : !llvm.ptr -> i64
    %dir = layout.load %l, @text_layout::@dir : !llvm.ptr -> i64
    %lang = layout.load %l, @text_layout::@lang : !llvm.ptr -> i64
    %np = func.call @para_spans(%t, %n, %r0, %r1, %atend, %null) : (!llvm.ptr, i64, i64, i64, i1, !llvm.ptr) -> i64
    %sb0 = arith.muli %np, %c16 : i64
    %sb = arith.maxsi %sb0, %c16 : i64
    %spans = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %sok = llvm.icmp "ne" %spans, %null : !llvm.ptr
    cf.cond_br %sok, ^lay, ^out(%cm1 : i64)
  ^lay:
    %np2 = func.call @para_spans(%t, %n, %r0, %r1, %atend, %spans) : (!llvm.ptr, i64, i64, i64, i1, !llvm.ptr) -> i64
    %failed = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %failed : i64, !llvm.ptr
    work.parallel_for %c0 to %np {
    ^bb0(%j: i64):
      %o = arith.muli %j, %c2 : i64
      %p0 = llvm.getelementptr %spans[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %s = llvm.load %p0 : !llvm.ptr -> i64
      %e = llvm.load %p1 : !llvm.ptr -> i64
      %pl = arith.subi %e, %s : i64
      %pt = llvm.getelementptr %t[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q = func.call @para_new(%pt, %pl, %face, %px, %w, %dir, %lang) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %k = arith.addi %k0, %j : i64
      func.call @pset(%ps, %k, %q, %s) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %qok {
      } else {
        llvm.store %c1, %failed atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    llvm.call @free(%spans) : (!llvm.ptr) -> ()
    %fv = llvm.load %failed : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %fv, %c0 : i64
    cf.cond_br %bad, ^undo, ^ok
  ^ok:
    %kn = arith.addi %k0, %np : i64
    cf.br ^out(%kn : i64)
  ^undo:
    scf.for %j = %c0 to %np step %c1 : i64 {
      %k = arith.addi %k0, %j : i64
      %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %has = llvm.icmp "ne" %e#0, %null : !llvm.ptr
      scf.if %has {
        func.call @para_release(%e#0) : (!llvm.ptr) -> ()
      }
      func.call @pset(%ps, %k, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    cf.br ^out(%cm1 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Line metrics of face at px pixels per em with requested line height
  // lh (0: natural), from the face's first font (ascender A, descender D,
  // line gap G, unitsPerEm U): (line height, baseline offset from the
  // line's top, natural line height) in pixels.  The natural line height
  // is ceil((A - D + G) px / U); the baseline follows CSS 2.1 section
  // 10.8.1 (half-leading: the line height less the content height
  // (A - D) px / U is split equally above and below), rounded to the
  // nearest pixel, halves up.  (-1, 0, 0) when the font cannot be opened
  // (out of memory).
  func.func private @metrics(%face: i64, %px: i64, %lh: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = func.call @font_face_font(%face, %c0) : (i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %f, %null : !llvm.ptr
    cf.cond_br %ok, ^go, ^fail
  ^go:
    %upem = layout.load %f, @font::@upem : !llvm.ptr -> i64
    %asc = layout.load %f, @font::@ascender : !llvm.ptr -> i64
    %des = layout.load %f, @font::@descender : !llvm.ptr -> i64
    %gap = layout.load %f, @font::@line_gap : !llvm.ptr -> i64
    %band0 = arith.subi %asc, %des : i64
    %band = arith.addi %band0, %gap : i64
    %hpx = arith.muli %band, %px : i64
    %nat = arith.ceildivsi %hpx, %upem : i64
    %set = arith.cmpi sgt, %lh, %c0 : i64
    %h = arith.select %set, %lh, %nat : i64
    // ((h U - (A - D) px) / 2 + A px) / U = (h U + (A + D) px) / (2 U),
    // rounded: floor((h U + (A + D) px + U) / (2 U)).
    %hu = arith.muli %h, %upem : i64
    %ad = arith.addi %asc, %des : i64
    %adp = arith.muli %ad, %px : i64
    %num0 = arith.addi %hu, %adp : i64
    %num = arith.addi %num0, %upem : i64
    %den = arith.muli %upem, %c2 : i64
    %base = arith.floordivsi %num, %den : i64
    return %h, %base, %nat : i64, i64, i64
  ^fail:
    return %cm1, %c0, %c0 : i64, i64, i64
  }

  // A layout record with text t (len n, copied) and the parameters; the
  // paragraph array has room for cap entries.  Null when out of memory.
  func.func private @shell(%t: !llvm.ptr, %n: i64, %face: i64, %px: i64, %lh: i64, %w: i64, %dir: i64, %lang: i64, %cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %met:3 = func.call @metrics(%face, %px, %lh) : (i64, i64, i64) -> (i64, i64, i64)
    %mok = arith.cmpi sgt, %met#0, %c0 : i64
    cf.cond_br %mok, ^alloc, ^none
  ^alloc:
    %lsz = layout.size @text_layout
    %l = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    %txt = llvm.call @alloc(%n1) : (i64) -> !llvm.ptr
    %pb = arith.muli %cap, %c16 : i64
    %ps = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
    %k1 = llvm.icmp "ne" %l, %null : !llvm.ptr
    %k2 = llvm.icmp "ne" %txt, %null : !llvm.ptr
    %k3 = llvm.icmp "ne" %ps, %null : !llvm.ptr
    %k12 = arith.andi %k1, %k2 : i1
    %all = arith.andi %k12, %k3 : i1
    cf.cond_br %all, ^fill, ^undo
  ^fill:
    %cp = llvm.call @memcpy(%txt, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c1, %l, @text_layout::@refs : i64, !llvm.ptr
    layout.store %txt, %l, @text_layout::@text : !llvm.ptr, !llvm.ptr
    layout.store %n, %l, @text_layout::@len : i64, !llvm.ptr
    layout.store %face, %l, @text_layout::@face : i64, !llvm.ptr
    layout.store %px, %l, @text_layout::@px : i64, !llvm.ptr
    layout.store %lh, %l, @text_layout::@lh : i64, !llvm.ptr
    layout.store %w, %l, @text_layout::@width : i64, !llvm.ptr
    layout.store %dir, %l, @text_layout::@dir : i64, !llvm.ptr
    layout.store %lang, %l, @text_layout::@lang : i64, !llvm.ptr
    layout.store %ps, %l, @text_layout::@paras : !llvm.ptr, !llvm.ptr
    layout.store %met#0, %l, @text_layout::@line_h : i64, !llvm.ptr
    layout.store %met#1, %l, @text_layout::@ascent : i64, !llvm.ptr
    return %l : !llvm.ptr
  ^undo:
    scf.if %k1 {
      llvm.call @free(%l) : (!llvm.ptr) -> ()
    }
    scf.if %k2 {
      llvm.call @free(%txt) : (!llvm.ptr) -> ()
    }
    scf.if %k3 {
      llvm.call @free(%ps) : (!llvm.ptr) -> ()
    }
    cf.br ^none
  ^none:
    return %null : !llvm.ptr
  }

  // Paragraph count bound of t[0, n): separators + 1.
  func.func private @para_bound(%t: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c1) -> (i64) : i64 {
      %sl = func.call @sep_len(%t, %n, %i) : (!llvm.ptr, i64, i64) -> i64
      %is = arith.cmpi ne, %sl, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      %nk = arith.select %is, %k1, %k : i64
      scf.yield %nk : i64
    }
    return %r : i64
  }

  func.func private @para_release(%q: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %q, @tl_para::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      func.call @para_free(%q) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @text_layout_retain(%l: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %l, @text_layout::@refs : !llvm.ptr
    %old = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @text_layout_release(%l: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %l, @text_layout::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %np = layout.load %l, @text_layout::@npara : !llvm.ptr -> i64
      scf.for %k = %c0 to %np step %c1 : i64 {
        %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
        func.call @para_release(%e#0) : (!llvm.ptr) -> ()
      }
      %ps = layout.load %l, @text_layout::@paras : !llvm.ptr -> !llvm.ptr
      %t = layout.load %l, @text_layout::@text : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%ps) : (!llvm.ptr) -> ()
      llvm.call @free(%t) : (!llvm.ptr) -> ()
      llvm.call @free(%l) : (!llvm.ptr) -> ()
    }
    return
  }

  // The parameters of a layout are valid: face a @FACE_*, px > 0, lh,
  // width and the length >= 0.
  func.func private @args_ok(%face: i64, %px: i64, %lh: i64, %w: i64, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %id = func.call @font_face_id(%face, %c0) : (i64, i64) -> i64
    %a = arith.cmpi sge, %id, %c0 : i64
    %b = arith.cmpi sgt, %px, %c0 : i64
    %c = arith.cmpi sge, %lh, %c0 : i64
    %d = arith.cmpi sge, %w, %c0 : i64
    %e = arith.cmpi sge, %n, %c0 : i64
    %ab = arith.andi %a, %b : i1
    %cd = arith.andi %c, %d : i1
    %abcd = arith.andi %ab, %cd : i1
    %r = arith.andi %abcd, %e : i1
    return %r : i1
  }

  func.func @text_layout_new(%t: !llvm.ptr, %n: i64, %face: i64, %px: i64, %lh: i64, %w: i64, %dir: i64, %lang: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %valid = func.call @args_ok(%face, %px, %lh, %w, %n) : (i64, i64, i64, i64, i64) -> i1
    cf.cond_br %valid, ^make, ^fail
  ^make:
    %cap = func.call @para_bound(%t, %n) : (!llvm.ptr, i64) -> i64
    %l = func.call @shell(%t, %n, %face, %px, %lh, %w, %dir, %lang, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %l, %null : !llvm.ptr
    cf.cond_br %ok, ^lay, ^fail
  ^lay:
    %txt = layout.load %l, @text_layout::@text : !llvm.ptr -> !llvm.ptr
    %ps = layout.load %l, @text_layout::@paras : !llvm.ptr -> !llvm.ptr
    %k = func.call @lay_range(%l, %txt, %n, %c0, %n, %true, %ps, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i1, !llvm.ptr, i64) -> i64
    %kok = arith.cmpi sge, %k, %c0 : i64
    cf.cond_br %kok, ^done(%k : i64), ^drop
  ^done(%np: i64):
    layout.store %np, %l, @text_layout::@npara : i64, !llvm.ptr
    layout.store %np, %l, @text_layout::@relaid : i64, !llvm.ptr
    return %l : !llvm.ptr
  ^drop:
    // Paragraphs made before the failure are in ps up to the first null.
    %pcount = func.call @nonnull(%ps, %cap) : (!llvm.ptr, i64) -> i64
    layout.store %pcount, %l, @text_layout::@npara : i64, !llvm.ptr
    func.call @text_layout_release(%l) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^fail:
    return %null : !llvm.ptr
  }

  // Leading non-null paragraph entries of ps (cap entries).
  func.func private @nonnull(%ps: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.while (%k = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %k, %cap : i64
      %go = scf.if %in -> (i1) {
        %i = arith.muli %k, %c2 : i64
        %pp = llvm.getelementptr %ps[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %q = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %nz = llvm.icmp "ne" %q, %null : !llvm.ptr
        scf.yield %nz : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    return %r : i64
  }

  // Index of the paragraph holding byte pos (pos at a paragraph's start
  // belongs to it; past the last start: the last).
  func.func private @para_at(%l: !llvm.ptr, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = layout.load %l, @text_layout::@npara : !llvm.ptr -> i64
    %r = scf.for %k = %c0 to %np step %c1 iter_args(%best = %c0) -> (i64) : i64 {
      %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %le = arith.cmpi sle, %e#1, %pos : i64
      %nb = arith.select %le, %k, %best : i64
      scf.yield %nb : i64
    }
    return %r : i64
  }

  func.func @text_layout_edit(%old: !llvm.ptr, %pos: i64, %del: i64, %ins: !llvm.ptr, %ilen: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %on = layout.load %old, @text_layout::@len : !llvm.ptr -> i64
    %ot = layout.load %old, @text_layout::@text : !llvm.ptr -> !llvm.ptr
    %onp = layout.load %old, @text_layout::@npara : !llvm.ptr -> i64
    // Clamp the edit to the text.
    %p0 = arith.maxsi %pos, %c0 : i64
    %p = arith.minsi %p0, %on : i64
    %room = arith.subi %on, %p : i64
    %d0 = arith.maxsi %del, %c0 : i64
    %d = arith.minsi %d0, %room : i64
    %delta = arith.subi %ilen, %d : i64
    %nn = arith.addi %on, %delta : i64
    // The new text in a scratch buffer (copied by the new layout).
    %nn1 = arith.addi %nn, %c1 : i64
    %nt = llvm.call @alloc(%nn1) : (i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %nt, %null : !llvm.ptr
    cf.cond_br %tok, ^build, ^fail
  ^build:
    %a1 = llvm.call @memcpy(%nt, %ot, %p) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ip = llvm.getelementptr %nt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a2 = llvm.call @memcpy(%ip, %ins, %ilen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pd = arith.addi %p, %d : i64
    %rest = arith.subi %on, %pd : i64
    %pi = arith.addi %p, %ilen : i64
    %dst = llvm.getelementptr %nt[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %ot[%pd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a3 = llvm.call @memcpy(%dst, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Affected old paragraphs a .. b (a CR before a's start may pair with
    // an inserted LF: a's predecessor is affected too).
    %a0 = func.call @para_at(%old, %p) : (!llvm.ptr, i64) -> i64
    %e0:2 = func.call @pent(%old, %a0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %hasprev = arith.cmpi sgt, %a0, %c0 : i64
    %crb = scf.if %hasprev -> (i1) {
      %s1 = arith.subi %e0#1, %c1 : i64
      %ch = func.call @i8at(%ot, %s1) : (!llvm.ptr, i64) -> i64
      %iscr = arith.cmpi eq, %ch, %c13 : i64
      scf.yield %iscr : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %am1 = arith.subi %a0, %c1 : i64
    %a = arith.select %crb, %am1, %a0 : i64
    %b = func.call @para_at(%old, %pd) : (!llvm.ptr, i64) -> i64
    %ea:2 = func.call @pent(%old, %a) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %b1 = arith.addi %b, %c1 : i64
    %last = arith.cmpi sge, %b1, %onp : i64
    %r1 = scf.if %last -> (i64) {
      scf.yield %nn : i64
    } else {
      %eb:2 = func.call @pent(%old, %b1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %s = arith.addi %eb#1, %delta : i64
      scf.yield %s : i64
    }
    %r0 = arith.addi %ea#1, %c0 : i64
    %rlen = arith.subi %r1, %r0 : i64
    %rt = llvm.getelementptr %nt[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rb = func.call @para_bound(%rt, %rlen) : (!llvm.ptr, i64) -> i64
    %keep_after = arith.subi %onp, %b1 : i64
    %cap0 = arith.addi %a, %rb : i64
    %cap = arith.addi %cap0, %keep_after : i64
    %face = layout.load %old, @text_layout::@face : !llvm.ptr -> i64
    %px = layout.load %old, @text_layout::@px : !llvm.ptr -> i64
    %lh = layout.load %old, @text_layout::@lh : !llvm.ptr -> i64
    %w = layout.load %old, @text_layout::@width : !llvm.ptr -> i64
    %dir = layout.load %old, @text_layout::@dir : !llvm.ptr -> i64
    %lang = layout.load %old, @text_layout::@lang : !llvm.ptr -> i64
    %l = func.call @shell(%nt, %nn, %face, %px, %lh, %w, %dir, %lang, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    llvm.call @free(%nt) : (!llvm.ptr) -> ()
    %lok = llvm.icmp "ne" %l, %null : !llvm.ptr
    cf.cond_br %lok, ^reuse, ^fail
  ^reuse:
    %ps = layout.load %l, @text_layout::@paras : !llvm.ptr -> !llvm.ptr
    %txt = layout.load %l, @text_layout::@text : !llvm.ptr -> !llvm.ptr
    scf.for %k = %c0 to %a step %c1 : i64 {
      %e:2 = func.call @pent(%old, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %rp = layout.addr %e#0, @tl_para::@refs : !llvm.ptr
      %x = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
      func.call @pset(%ps, %k, %e#0, %e#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %k = func.call @lay_range(%l, %txt, %nn, %r0, %r1, %last, %ps, %a) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i1, !llvm.ptr, i64) -> i64
    %kok = arith.cmpi sge, %k, %c0 : i64
    cf.cond_br %kok, ^after, ^drop
  ^after:
    %fin = scf.for %j = %b1 to %onp step %c1 iter_args(%kk = %k) -> (i64) : i64 {
      %e:2 = func.call @pent(%old, %j) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %rp = layout.addr %e#0, @tl_para::@refs : !llvm.ptr
      %x = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
      %s = arith.addi %e#1, %delta : i64
      func.call @pset(%ps, %kk, %e#0, %s) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %kk1 = arith.addi %kk, %c1 : i64
      scf.yield %kk1 : i64
    }
    %relaid = arith.subi %k, %a : i64
    layout.store %fin, %l, @text_layout::@npara : i64, !llvm.ptr
    layout.store %relaid, %l, @text_layout::@relaid : i64, !llvm.ptr
    return %l : !llvm.ptr
  ^drop:
    %pc = func.call @nonnull(%ps, %cap) : (!llvm.ptr, i64) -> i64
    layout.store %pc, %l, @text_layout::@npara : i64, !llvm.ptr
    func.call @text_layout_release(%l) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^fail:
    return %null : !llvm.ptr
  }

  func.func @text_layout_size(%l: !llvm.ptr, %wo: !llvm.ptr, %ho: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %np = layout.load %l, @text_layout::@npara : !llvm.ptr -> i64
    %r:2 = scf.for %k = %c0 to %np step %c1 iter_args(%mw = %c0, %nl = %c0) -> (i64, i64) : i64 {
      %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %pw = layout.load %e#0, @tl_para::@width : !llvm.ptr -> i64
      %pl = layout.load %e#0, @tl_para::@nlines : !llvm.ptr -> i64
      %m = arith.maxsi %mw, %pw : i64
      %n = arith.addi %nl, %pl : i64
      scf.yield %m, %n : i64, i64
    }
    %w = layout.load %l, @text_layout::@width : !llvm.ptr -> i64
    %lh = layout.load %l, @text_layout::@line_h : !llvm.ptr -> i64
    %natural = arith.ceildivsi %r#0, %c64 : i64
    %set = arith.cmpi sgt, %w, %c0 : i64
    %ww = arith.select %set, %w, %natural : i64
    %hh = arith.muli %r#1, %lh : i64
    llvm.store %ww, %wo : i64, !llvm.ptr
    llvm.store %hh, %ho : i64, !llvm.ptr
    return
  }

  //===-- drawing -------------------------------------------------------===//

  // Line li of paragraph q and run k of the paragraph.
  func.func private @line(%q: !llvm.ptr, %li: i64) -> !llvm.ptr {
    %lines = layout.load %q, @tl_para::@lines : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @tl_line
    %o = arith.muli %li, %sz : i64
    %p = llvm.getelementptr %lines[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @run(%q: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %runs = layout.load %q, @tl_para::@runs : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @tl_run
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %runs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @glyph(%run: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %hsz = layout.size @shaped_run
    %rsz = layout.size @run_glyph
    %o0 = arith.muli %j, %rsz : i64
    %o = arith.addi %hsz, %o0 : i64
    %p = llvm.getelementptr %run[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @gf(%g: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  func.func @text_layout_glyphs(%l: !llvm.ptr, %x: i64, %y: i64, %clip: !llvm.ptr, %fmt: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %np = layout.load %l, @text_layout::@npara : !llvm.ptr -> i64
    %lh = layout.load %l, @text_layout::@line_h : !llvm.ptr -> i64
    %asc = layout.load %l, @text_layout::@ascent : !llvm.ptr -> i64
    %px = layout.load %l, @text_layout::@px : !llvm.ptr -> i64
    %big = arith.constant 4611686018427387904 : i64
    %small = arith.constant -4611686018427387904 : i64
    // Lines are culled against the clip's rows (none without a clip).
    %noclip = llvm.icmp "eq" %clip, %null : !llvm.ptr
    %cyb:2 = scf.if %noclip -> (i64, i64) {
      scf.yield %small, %big : i64, i64
    } else {
      %q1 = llvm.getelementptr %clip[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q3 = llvm.getelementptr %clip[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v0 = llvm.load %q1 : !llvm.ptr -> i64
      %v1 = llvm.load %q3 : !llvm.ptr -> i64
      scf.yield %v0, %v1 : i64, i64
    }
    %fin:2 = scf.for %k = %c0 to %np step %c1 iter_args(%top0 = %y, %err0 = %c0) -> (i64, i64) : i64 {
      %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %nl = layout.load %e#0, @tl_para::@nlines : !llvm.ptr -> i64
      %t1:2 = scf.for %li = %c0 to %nl step %c1 iter_args(%top = %top0, %err1 = %err0) -> (i64, i64) : i64 {
        %bot = arith.addi %top, %lh : i64
        // Ink may reach one em past the line box (accents, marks).
        %itop = arith.subi %top, %px : i64
        %ibot = arith.addi %bot, %px : i64
        %a = arith.cmpi slt, %itop, %cyb#1 : i64
        %b = arith.cmpi sgt, %ibot, %cyb#0 : i64
        %vis = arith.andi %a, %b : i1
        %errl = scf.if %vis -> (i64) {
          %ln = func.call @line(%e#0, %li) : (!llvm.ptr, i64) -> !llvm.ptr
          %first = layout.load %ln, @tl_line::@first : !llvm.ptr -> i64
          %nr = layout.load %ln, @tl_line::@nruns : !llvm.ptr -> i64
          %x0 = layout.load %ln, @tl_line::@x0 : !llvm.ptr -> i64
          %base = arith.addi %top, %asc : i64
          %rend = arith.addi %first, %nr : i64
          %errr = scf.for %ri = %first to %rend step %c1 iter_args(%err2 = %err1) -> (i64) : i64 {
            %r = func.call @run(%e#0, %ri) : (!llvm.ptr, i64) -> !llvm.ptr
            %sr = layout.load %r, @tl_run::@run : !llvm.ptr -> !llvm.ptr
            %has = llvm.icmp "ne" %sr, %null : !llvm.ptr
            %errg = scf.if %has -> (i64) {
              %rx = layout.load %r, @tl_run::@x : !llvm.ptr -> i64
              %pen0 = arith.addi %x0, %rx : i64
              %ng = layout.load %sr, @shaped_run::@n : !llvm.ptr -> i64
              %pe:2 = scf.for %j = %c0 to %ng step %c1 iter_args(%pen = %pen0, %err3 = %err2) -> (i64, i64) : i64 {
                %g = func.call @glyph(%sr, %j) : (!llvm.ptr, i64) -> !llvm.ptr
                %gid = func.call @gf(%g, %c0) : (!llvm.ptr, i64) -> i64
                %fid = func.call @gf(%g, %c1) : (!llvm.ptr, i64) -> i64
                %xa = func.call @gf(%g, %c3) : (!llvm.ptr, i64) -> i64
                %xo = func.call @gf(%g, %c4) : (!llvm.ptr, i64) -> i64
                %yo = func.call @gf(%g, %c5) : (!llvm.ptr, i64) -> i64
                // The pen to the nearest quarter pixel (glyph_visit's
                // subpixel phase), halves up.
                %gx0 = arith.addi %pen, %xo : i64
                %gx8 = arith.addi %gx0, %c8 : i64
                %gq = arith.floordivsi %gx8, %c16 : i64
                %x4o = arith.muli %x, %c4 : i64
                %gx = arith.addi %x4o, %gq : i64
                %yr = arith.addi %yo, %c32 : i64
                %yd = arith.floordivsi %yr, %c64 : i64
                %gy = arith.subi %base, %yd : i64
                %f = func.call @font_get(%fid) : (i64) -> !llvm.ptr
                %fok = llvm.icmp "ne" %f, %null : !llvm.ptr
                %rg = scf.if %fok -> (i64) {
                  %rv = func.call @glyph_visit(%f, %gid, %px, %gx, %gy, %clip, %fmt, %fn, %ctx) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
                  scf.yield %rv : i64
                } else {
                  %enodev = arith.constant -19 : i64
                  scf.yield %enodev : i64
                }
                // The first error is kept; later glyphs are still visited.
                %keep = arith.cmpi ne, %err3, %c0 : i64
                %err4 = arith.select %keep, %err3, %rg : i64
                %pn = arith.addi %pen, %xa : i64
                scf.yield %pn, %err4 : i64, i64
              }
              scf.yield %pe#1 : i64
            } else {
              scf.yield %err2 : i64
            }
            scf.yield %errg : i64
          }
          scf.yield %errr : i64
        } else {
          scf.yield %err1 : i64
        }
        scf.yield %bot, %errl : i64, i64
      }
      scf.yield %t1#0, %t1#1 : i64, i64
    }
    return %fin#1 : i64
  }

  func.func @text_layout_draw(%l: !llvm.ptr, %cv: !llvm.ptr, %x: i64, %y: i64, %color: i64) {
    %c1 = arith.constant 1 : i64
    %csz = layout.size @glyph_blend_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %clip = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %fmt = func.call @glyph_subpixel() : () -> i64
    layout.store %cv, %ctx, @glyph_blend_ctx::@canvas : !llvm.ptr, !llvm.ptr
    layout.store %color, %ctx, @glyph_blend_ctx::@color : i64, !llvm.ptr
    layout.store %fmt, %ctx, @glyph_blend_ctx::@format : i64, !llvm.ptr
    %cx0 = layout.load %cv, @canvas::@clip_x0 : !llvm.ptr -> i64
    %cy0 = layout.load %cv, @canvas::@clip_y0 : !llvm.ptr -> i64
    %cx1 = layout.load %cv, @canvas::@clip_x1 : !llvm.ptr -> i64
    %cy1 = layout.load %cv, @canvas::@clip_y1 : !llvm.ptr -> i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %q1 = llvm.getelementptr %clip[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %clip[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %clip[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %cx0, %clip : i64, !llvm.ptr
    llvm.store %cy0, %q1 : i64, !llvm.ptr
    llvm.store %cx1, %q2 : i64, !llvm.ptr
    llvm.store %cy1, %q3 : i64, !llvm.ptr
    %fn = work.fn_addr @glyph_blend
    // Drawing has no error result: a glyph that could not be drawn is
    // redrawn with the next damage of its region.
    %rc = func.call @text_layout_glyphs(%l, %x, %y, %clip, %fmt, %fn, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return
  }

  // Reports [s, e) (1/64 pixel, from x) x [top, top + lh) to fn when it
  // covers a pixel; returns the rectangles reported (0 or 1).
  func.func private @span(%fn: !llvm.ptr, %ctx: !llvm.ptr, %x: i64, %s: i64, %e: i64, %top: i64, %lh: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %a = arith.floordivsi %s, %c64 : i64
    %b = arith.ceildivsi %e, %c64 : i64
    %w = arith.subi %b, %a : i64
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi sgt, %w, %c0 : i64
    scf.if %some {
      %xx = arith.addi %x, %a : i64
      llvm.call %fn(%ctx, %xx, %top, %w, %lh) : !llvm.ptr, (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    %n = arith.extui %some : i1 to i64
    return %n : i64
  }

  // text_layout_select's callback: ctx = {canvas, color}.
  func.func private @select_fill(%ctx: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    %c1 = arith.constant 1 : i64
    %cv = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %color = llvm.load %cp : !llvm.ptr -> i64
    func.call @canvas_fill_rect(%cv, %x, %y, %w, %h, %color) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @text_layout_select(%l: !llvm.ptr, %cv: !llvm.ptr, %x: i64, %y: i64, %start: i64, %end: i64, %color: i64) {
    %c1 = arith.constant 1 : i64
    %ctx = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %cv, %ctx : !llvm.ptr, !llvm.ptr
    llvm.store %color, %cp : i64, !llvm.ptr
    %fn = work.fn_addr @select_fill
    %n = func.call @text_layout_select_rects(%l, %x, %y, %start, %end, %fn, %ctx) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return
  }

  func.func @text_layout_select_rects(%l: !llvm.ptr, %x: i64, %y: i64, %start: i64, %end: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %np = layout.load %l, @text_layout::@npara : !llvm.ptr -> i64
    %lh = layout.load %l, @text_layout::@line_h : !llvm.ptr -> i64
    %fin:2 = scf.for %k = %c0 to %np step %c1 iter_args(%top0 = %y, %cnt0 = %c0) -> (i64, i64) : i64 {
      %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %nl = layout.load %e#0, @tl_para::@nlines : !llvm.ptr -> i64
      %t1:2 = scf.for %li = %c0 to %nl step %c1 iter_args(%top = %top0, %cnt1 = %cnt0) -> (i64, i64) : i64 {
        %ln = func.call @line(%e#0, %li) : (!llvm.ptr, i64) -> !llvm.ptr
        %first = layout.load %ln, @tl_line::@first : !llvm.ptr -> i64
        %nr = layout.load %ln, @tl_line::@nruns : !llvm.ptr -> i64
        %x0 = layout.load %ln, @tl_line::@x0 : !llvm.ptr -> i64
        %rend = arith.addi %first, %nr : i64
        // Open span start (or -1) and end, in 1/64 pixel.
        %sp:4 = scf.for %ri = %first to %rend step %c1 iter_args(%ss = %cm1, %se = %c0, %pen0 = %x0, %cnt2 = %cnt1) -> (i64, i64, i64, i64) : i64 {
          %r = func.call @run(%e#0, %ri) : (!llvm.ptr, i64) -> !llvm.ptr
          %sr = layout.load %r, @tl_run::@run : !llvm.ptr -> !llvm.ptr
          %rx = layout.load %r, @tl_run::@x : !llvm.ptr -> i64
          %pstart = arith.addi %x0, %rx : i64
          %has = llvm.icmp "ne" %sr, %null : !llvm.ptr
          %res:4 = scf.if %has -> (i64, i64, i64, i64) {
            %ng = layout.load %sr, @shaped_run::@n : !llvm.ptr -> i64
            %g3:4 = scf.for %j = %c0 to %ng step %c1 iter_args(%s1 = %ss, %e1 = %se, %pen = %pstart, %cnt3 = %cnt2) -> (i64, i64, i64, i64) : i64 {
              %g = func.call @glyph(%sr, %j) : (!llvm.ptr, i64) -> !llvm.ptr
              %cl = func.call @gf(%g, %c2) : (!llvm.ptr, i64) -> i64
              %xa = func.call @gf(%g, %c3) : (!llvm.ptr, i64) -> i64
              %abs = arith.addi %e#1, %cl : i64
              %i0 = arith.cmpi sge, %abs, %start : i64
              %i1 = arith.cmpi slt, %abs, %end : i64
              %in = arith.andi %i0, %i1 : i1
              %pn = arith.addi %pen, %xa : i64
              %open = arith.cmpi sge, %s1, %c0 : i64
              %out:3 = scf.if %in -> (i64, i64, i64) {
                %ns = arith.select %open, %s1, %pen : i64
                scf.yield %ns, %pn, %cnt3 : i64, i64, i64
              } else {
                // A glyph outside the range closes the span (zero-width
                // glyphs such as marks do not).
                %zw = arith.cmpi eq, %xa, %c0 : i64
                %t = arith.constant true
                %nzw = arith.xori %zw, %t : i1
                %close = arith.andi %open, %nzw : i1
                %nc = scf.if %close -> (i64) {
                  %r1 = func.call @span(%fn, %ctx, %x, %s1, %e1, %top, %lh) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
                  %c4 = arith.addi %cnt3, %r1 : i64
                  scf.yield %c4 : i64
                } else {
                  scf.yield %cnt3 : i64
                }
                %ns = arith.select %close, %cm1, %s1 : i64
                scf.yield %ns, %e1, %nc : i64, i64, i64
              }
              scf.yield %out#0, %out#1, %pn, %out#2 : i64, i64, i64, i64
            }
            scf.yield %g3#0, %g3#1, %g3#2, %g3#3 : i64, i64, i64, i64
          } else {
            scf.yield %ss, %se, %pstart, %cnt2 : i64, i64, i64, i64
          }
          scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, i64, i64
        }
        %open = arith.cmpi sge, %sp#0, %c0 : i64
        %lc = scf.if %open -> (i64) {
          %r2 = func.call @span(%fn, %ctx, %x, %sp#0, %sp#1, %top, %lh) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %c5 = arith.addi %sp#3, %r2 : i64
          scf.yield %c5 : i64
        } else {
          scf.yield %sp#3 : i64
        }
        %bot = arith.addi %top, %lh : i64
        scf.yield %bot, %lc : i64, i64
      }
      scf.yield %t1#0, %t1#1 : i64, i64
    }
    return %fin#1 : i64
  }

  //===-- carets and hit testing ----------------------------------------===//

  // The glyph group of run sr (ng glyphs) starting at glyph j: the glyphs
  // of one cluster (contiguous: HarfBuzz cluster level 0 keeps clusters
  // monotone): (end glyph, cluster, advance sum in 1/64 pixel).
  func.func private @group(%sr: !llvm.ptr, %j: i64, %ng: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %g0 = func.call @glyph(%sr, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = func.call @gf(%g0, %c2) : (!llvm.ptr, i64) -> i64
    %r:2 = scf.while (%k = %j, %w = %c0) : (i64, i64) -> (i64, i64) {
      %in = arith.cmpi slt, %k, %ng : i64
      %same = scf.if %in -> (i1) {
        %g = func.call @glyph(%sr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %c = func.call @gf(%g, %c2) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %c, %cl : i64
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %k, %w : i64, i64
    } do {
    ^bb0(%k: i64, %w: i64):
      %g = func.call @glyph(%sr, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %xa = func.call @gf(%g, %c3) : (!llvm.ptr, i64) -> i64
      %w1 = arith.addi %w, %xa : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %w1 : i64, i64
    }
    return %r#0, %cl, %r#1 : i64, i64, i64
  }

  // The cluster after the group ending at glyph j2 in logical order: in a
  // left-to-right run the next group's cluster (the run's end e after the
  // last), in a right-to-left run prev, the cluster of the group before.
  func.func private @cluster_end(%sr: !llvm.ptr, %j2: i64, %ng: i64, %e: i64, %rtl: i1, %prev: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %more = arith.cmpi slt, %j2, %ng : i64
    %next = scf.if %more -> (i64) {
      %g = func.call @glyph(%sr, %j2) : (!llvm.ptr, i64) -> !llvm.ptr
      %c = func.call @gf(%g, %c2) : (!llvm.ptr, i64) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %e : i64
    }
    %r = arith.select %rtl, %prev, %next : i64
    return %r : i64
  }

  // Grapheme clusters (UAX #29, lib/text/segment.mlir) of paragraph text
  // pt (plen bytes) in [a, b): (their count, the number of them before
  // byte rel).
  func.func private @graphemes(%pt: !llvm.ptr, %plen: i64, %a: i64, %b: i64, %rel: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:3 = scf.while (%g = %a, %k = %c0, %j = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %g, %b : i64
      scf.condition(%more) %g, %k, %j : i64, i64, i64
    } do {
    ^bb0(%g: i64, %k: i64, %j: i64):
      %n0 = func.call @gc_next(%pt, %plen, %g) : (!llvm.ptr, i64, i64) -> i64
      %n = arith.minsi %n0, %b : i64
      %k1 = arith.addi %k, %c1 : i64
      %before = arith.cmpi sle, %n, %rel : i64
      %j1 = arith.addi %j, %c1 : i64
      %nj = arith.select %before, %j1, %j : i64
      scf.yield %n, %k1, %nj : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // The grapheme cluster boundary of pt (plen bytes) at or before rel.
  func.func private @snap(%pt: !llvm.ptr, %plen: i64, %rel: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r:2 = scf.while (%g = %c0, %n = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %g, %plen : i64
      %nx = scf.if %more -> (i64) {
        %v = func.call @gc_next(%pt, %plen, %g) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %g : i64
      }
      %le = arith.cmpi sle, %nx, %rel : i64
      %go = arith.andi %more, %le : i1
      scf.condition(%go) %g, %nx : i64, i64
    } do {
    ^bb0(%g: i64, %n: i64):
      scf.yield %n, %n : i64, i64
    }
    return %r#0 : i64
  }

  // x (1/64 pixel from the layout's left) of the caret before byte rel (a
  // grapheme boundary of the line ln of paragraph q, text pt of plen
  // bytes): in the run holding rel, the leading edge of the cluster
  // starting at rel (left in a left-to-right run, right in a right-to-left
  // one), a cluster of k graphemes (a ligature) divided into k equal parts
  // (Blink's caret positions inside ligatures); rel at the line's end
  // (no run holds it): the trailing edge of the logically last run.
  func.func private @caret_x(%q: !llvm.ptr, %pt: !llvm.ptr, %plen: i64, %ln: !llvm.ptr, %rel: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %first = layout.load %ln, @tl_line::@first : !llvm.ptr -> i64
    %nr = layout.load %ln, @tl_line::@nruns : !llvm.ptr -> i64
    %x0 = layout.load %ln, @tl_line::@x0 : !llvm.ptr -> i64
    %le = layout.load %ln, @tl_line::@end : !llvm.ptr -> i64
    %rend = arith.addi %first, %nr : i64
    %r:3 = scf.for %ri = %first to %rend step %c1 iter_args(%found = %false, %x = %c0, %ex = %x0) -> (i1, i64, i64) : i64 {
      %rr = func.call @run(%q, %ri) : (!llvm.ptr, i64) -> !llvm.ptr
      %sr = layout.load %rr, @tl_run::@run : !llvm.ptr -> !llvm.ptr
      %rx = layout.load %rr, @tl_run::@x : !llvm.ptr -> i64
      %rs = layout.load %rr, @tl_run::@start : !llvm.ptr -> i64
      %re = layout.load %rr, @tl_run::@end : !llvm.ptr -> i64
      %lv = layout.load %rr, @tl_run::@level : !llvm.ptr -> i64
      %odd = arith.andi %lv, %c1 : i64
      %rtl = arith.cmpi ne, %odd, %c0 : i64
      %has = llvm.icmp "ne" %sr, %null : !llvm.ptr
      %rw = scf.if %has -> (i64) {
        %v = layout.load %sr, @shaped_run::@width : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %left = arith.addi %x0, %rx : i64
      %right = arith.addi %left, %rw : i64
      // The trailing edge of the run ending the line.
      %last = arith.cmpi eq, %re, %le : i64
      %trail = arith.select %rtl, %left, %right : i64
      %nex = arith.select %last, %trail, %ex : i64
      %i0 = arith.cmpi sle, %rs, %rel : i64
      %i1 = arith.cmpi slt, %rel, %re : i64
      %inr = arith.andi %i0, %i1 : i1
      %nf = arith.xori %found, %true : i1
      %look = arith.andi %inr, %nf : i1
      %res:2 = scf.if %look -> (i1, i64) {
        // A run without glyphs (shaping failed) has its caret at its start.
        %ng = scf.if %has -> (i64) {
          %v = layout.load %sr, @shaped_run::@n : !llvm.ptr -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        %w:5 = scf.while (%j = %c0, %pen = %left, %prev = %re, %done = %false, %xx = %left) : (i64, i64, i64, i1, i64) -> (i64, i64, i64, i1, i64) {
          %more = arith.cmpi slt, %j, %ng : i64
          %nd = arith.xori %done, %true : i1
          %go = arith.andi %more, %nd : i1
          scf.condition(%go) %j, %pen, %prev, %done, %xx : i64, i64, i64, i1, i64
        } do {
        ^bb0(%j: i64, %pen: i64, %prev: i64, %done: i1, %xx: i64):
          %gr:3 = func.call @group(%sr, %j, %ng) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
          %ce = func.call @cluster_end(%sr, %gr#0, %ng, %re, %rtl, %prev) : (!llvm.ptr, i64, i64, i64, i1, i64) -> i64
          %xr = arith.addi %pen, %gr#2 : i64
          %h0 = arith.cmpi sle, %gr#1, %rel : i64
          %h1 = arith.cmpi slt, %rel, %ce : i64
          %hit = arith.andi %h0, %h1 : i1
          %nx = scf.if %hit -> (i64) {
            %kj:2 = func.call @graphemes(%pt, %plen, %gr#1, %ce, %rel) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
            %part0 = arith.muli %gr#2, %kj#1 : i64
            %part = arith.divsi %part0, %kj#0 : i64
            %fromr = arith.subi %xr, %part : i64
            %froml = arith.addi %pen, %part : i64
            %v = arith.select %rtl, %fromr, %froml : i64
            scf.yield %v : i64
          } else {
            scf.yield %xx : i64
          }
          scf.yield %gr#0, %xr, %gr#1, %hit, %nx : i64, i64, i64, i1, i64
        }
        scf.yield %true, %w#4 : i1, i64
      } else {
        scf.yield %found, %x : i1, i64
      }
      scf.yield %res#0, %res#1, %nex : i1, i64, i64
    }
    %out = arith.select %r#0, %r#1, %r#2 : i64
    return %out : i64
  }

  func.func @text_layout_caret(%l: !llvm.ptr, %byte: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %len = layout.load %l, @text_layout::@len : !llvm.ptr -> i64
    %b0 = arith.cmpi sge, %byte, %c0 : i64
    %b1 = arith.cmpi sle, %byte, %len : i64
    %ok = arith.andi %b0, %b1 : i1
    cf.cond_br %ok, ^find, ^bad
  ^find:
    %t = layout.load %l, @text_layout::@text : !llvm.ptr -> !llvm.ptr
    %lh = layout.load %l, @text_layout::@line_h : !llvm.ptr -> i64
    %k = func.call @para_at(%l, %byte) : (!llvm.ptr, i64) -> i64
    %e:2 = func.call @pent(%l, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %plen = layout.load %e#0, @tl_para::@len : !llvm.ptr -> i64
    %pt = llvm.getelementptr %t[%e#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // A byte inside the paragraph's separator is its end.
    %r0 = arith.subi %byte, %e#1 : i64
    %r1 = arith.minsi %r0, %plen : i64
    %rel = func.call @snap(%pt, %plen, %r1) : (!llvm.ptr, i64, i64) -> i64
    // Lines above the paragraph.
    %above = scf.for %j = %c0 to %k step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %pj:2 = func.call @pent(%l, %j) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %n = layout.load %pj#0, @tl_para::@nlines : !llvm.ptr -> i64
      %a1 = arith.addi %a, %n : i64
      scf.yield %a1 : i64
    }
    // The first line ending after rel (a wrap point starts the next
    // line), else the last.
    %nl = layout.load %e#0, @tl_para::@nlines : !llvm.ptr -> i64
    %li0 = scf.for %j = %c0 to %nl step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %ln = func.call @line(%e#0, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %end = layout.load %ln, @tl_line::@end : !llvm.ptr -> i64
      %after = arith.cmpi slt, %rel, %end : i64
      %unset = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %after, %unset : i1
      %nf = arith.select %take, %j, %f : i64
      scf.yield %nf : i64
    }
    %nl1 = arith.subi %nl, %c1 : i64
    %none = arith.cmpi slt, %li0, %c0 : i64
    %li = arith.select %none, %nl1, %li0 : i64
    %ln = func.call @line(%e#0, %li) : (!llvm.ptr, i64) -> !llvm.ptr
    %x64 = func.call @caret_x(%e#0, %pt, %plen, %ln, %rel) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %xr = arith.addi %x64, %c32 : i64
    %x = arith.floordivsi %xr, %c64 : i64
    %row = arith.addi %above, %li : i64
    %y = arith.muli %row, %lh : i64
    %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %x, %out : i64, !llvm.ptr
    llvm.store %y, %o1 : i64, !llvm.ptr
    llvm.store %lh, %o2 : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  // The nearer of the edge at ex (1/64 pixel) with byte offset eo and the
  // best so far (distance bd, offset bo) from X: (distance, offset); a tie
  // keeps the earlier.
  func.func private @nearer(%x: i64, %ex: i64, %eo: i64, %bd: i64, %bo: i64) -> (i64, i64) {
    %d0 = arith.subi %x, %ex : i64
    %c0 = arith.constant 0 : i64
    %neg = arith.subi %c0, %d0 : i64
    %d = arith.maxsi %d0, %neg : i64
    %better = arith.cmpi slt, %d, %bd : i64
    %nd = arith.select %better, %d, %bd : i64
    %no = arith.select %better, %eo, %bo : i64
    return %nd, %no : i64, i64
  }

  func.func @text_layout_hit(%l: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %big = arith.constant 4611686018427387904 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %l, @text_layout::@text : !llvm.ptr -> !llvm.ptr
    %lh = layout.load %l, @text_layout::@line_h : !llvm.ptr -> i64
    %np = layout.load %l, @text_layout::@npara : !llvm.ptr -> i64
    // The row under y, clamped to the first and last lines.
    %total = scf.for %j = %c0 to %np step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %pj:2 = func.call @pent(%l, %j) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %n = layout.load %pj#0, @tl_para::@nlines : !llvm.ptr -> i64
      %a1 = arith.addi %a, %n : i64
      scf.yield %a1 : i64
    }
    %row0 = arith.floordivsi %y, %lh : i64
    %last = arith.subi %total, %c1 : i64
    %row1 = arith.minsi %row0, %last : i64
    %row = arith.maxsi %row1, %c0 : i64
    // Its paragraph k and line li.
    %pl:3 = scf.for %j = %c0 to %np step %c1 iter_args(%base = %c0, %k = %cm1, %li = %c0) -> (i64, i64, i64) : i64 {
      %pj:2 = func.call @pent(%l, %j) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %n = layout.load %pj#0, @tl_para::@nlines : !llvm.ptr -> i64
      %end = arith.addi %base, %n : i64
      %i0 = arith.cmpi sle, %base, %row : i64
      %i1 = arith.cmpi slt, %row, %end : i64
      %in = arith.andi %i0, %i1 : i1
      %nk = arith.select %in, %j, %k : i64
      %off = arith.subi %row, %base : i64
      %nli = arith.select %in, %off, %li : i64
      scf.yield %end, %nk, %nli : i64, i64, i64
    }
    %e:2 = func.call @pent(%l, %pl#1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %plen = layout.load %e#0, @tl_para::@len : !llvm.ptr -> i64
    %pt = llvm.getelementptr %t[%e#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ln = func.call @line(%e#0, %pl#2) : (!llvm.ptr, i64) -> !llvm.ptr
    %first = layout.load %ln, @tl_line::@first : !llvm.ptr -> i64
    %nr = layout.load %ln, @tl_line::@nruns : !llvm.ptr -> i64
    %x0 = layout.load %ln, @tl_line::@x0 : !llvm.ptr -> i64
    %ls = layout.load %ln, @tl_line::@start : !llvm.ptr -> i64
    // The pixel's centre, in 1/64 pixel.
    %x64 = arith.muli %x, %c64 : i64
    %xq = arith.addi %x64, %c32 : i64
    %rend = arith.addi %first, %nr : i64
    // The grapheme under the point (a cluster of k graphemes divided into
    // k equal parts) gives its nearer edge; a point beside every grapheme
    // takes the nearest edge; an empty line: its start.
    %false = arith.constant false
    %best:4 = scf.for %ri = %first to %rend step %c1 iter_args(%bd0 = %big, %bo0 = %ls, %fd0 = %false, %an0 = %ls) -> (i64, i64, i1, i64) : i64 {
      %rr = func.call @run(%e#0, %ri) : (!llvm.ptr, i64) -> !llvm.ptr
      %sr = layout.load %rr, @tl_run::@run : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %sr, %null : !llvm.ptr
      %rb:4 = scf.if %has -> (i64, i64, i1, i64) {
        %rx = layout.load %rr, @tl_run::@x : !llvm.ptr -> i64
        %re = layout.load %rr, @tl_run::@end : !llvm.ptr -> i64
        %lv = layout.load %rr, @tl_run::@level : !llvm.ptr -> i64
        %odd = arith.andi %lv, %c1 : i64
        %rtl = arith.cmpi ne, %odd, %c0 : i64
        %ng = layout.load %sr, @shaped_run::@n : !llvm.ptr -> i64
        %left = arith.addi %x0, %rx : i64
        %w:7 = scf.while (%j = %c0, %pen = %left, %prev = %re, %bd = %bd0, %bo = %bo0, %fd = %fd0, %an = %an0) : (i64, i64, i64, i64, i64, i1, i64) -> (i64, i64, i64, i64, i64, i1, i64) {
          %more = arith.cmpi slt, %j, %ng : i64
          scf.condition(%more) %j, %pen, %prev, %bd, %bo, %fd, %an : i64, i64, i64, i64, i64, i1, i64
        } do {
        ^bb0(%j: i64, %pen: i64, %prev: i64, %bd: i64, %bo: i64, %fd: i1, %an: i64):
          %gr:3 = func.call @group(%sr, %j, %ng) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
          %ce = func.call @cluster_end(%sr, %gr#0, %ng, %re, %rtl, %prev) : (!llvm.ptr, i64, i64, i64, i1, i64) -> i64
          %kc:2 = func.call @graphemes(%pt, %plen, %gr#1, %ce, %ce) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
          %xr = arith.addi %pen, %gr#2 : i64
          %gw:6 = scf.while (%g = %gr#1, %u = %c0, %d1 = %bd, %o1 = %bo, %f1 = %fd, %a1 = %an) : (i64, i64, i64, i64, i1, i64) -> (i64, i64, i64, i64, i1, i64) {
            %in = arith.cmpi slt, %g, %ce : i64
            scf.condition(%in) %g, %u, %d1, %o1, %f1, %a1 : i64, i64, i64, i64, i1, i64
          } do {
          ^bb0(%g: i64, %u: i64, %d1: i64, %o1: i64, %f1: i1, %a1: i64):
            %g10 = func.call @gc_next(%pt, %plen, %g) : (!llvm.ptr, i64, i64) -> i64
            %g1 = arith.minsi %g10, %ce : i64
            %u1 = arith.addi %u, %c1 : i64
            %a0 = arith.muli %gr#2, %u : i64
            %a = arith.divsi %a0, %kc#0 : i64
            %b0 = arith.muli %gr#2, %u1 : i64
            %b = arith.divsi %b0, %kc#0 : i64
            %xl_l = arith.addi %pen, %a : i64
            %xr_l = arith.addi %pen, %b : i64
            %xl_r = arith.subi %xr, %b : i64
            %xr_r = arith.subi %xr, %a : i64
            %xl = arith.select %rtl, %xl_r, %xl_l : i64
            %xrr = arith.select %rtl, %xr_r, %xr_l : i64
            %ol = arith.select %rtl, %g1, %g : i64
            %or = arith.select %rtl, %g, %g1 : i64
            %n1:2 = func.call @nearer(%xq, %xl, %ol, %d1, %o1) : (i64, i64, i64, i64, i64) -> (i64, i64)
            %n2:2 = func.call @nearer(%xq, %xrr, %or, %n1#0, %n1#1) : (i64, i64, i64, i64, i64) -> (i64, i64)
            // Under the point: the edge of the half it is in.
            %i0 = arith.cmpi sle, %xl, %xq : i64
            %i1 = arith.cmpi slt, %xq, %xrr : i64
            %inside0 = arith.andi %i0, %i1 : i1
            %nf = arith.xori %f1, %true : i1
            %inside = arith.andi %inside0, %nf : i1
            %twice = arith.muli %xq, %c2 : i64
            %mid2 = arith.addi %xl, %xrr : i64
            %lefthalf = arith.cmpi slt, %twice, %mid2 : i64
            %edge = arith.select %lefthalf, %ol, %or : i64
            %na = arith.select %inside, %edge, %a1 : i64
            %nfd = arith.ori %f1, %inside : i1
            scf.yield %g1, %u1, %n2#0, %n2#1, %nfd, %na : i64, i64, i64, i64, i1, i64
          }
          scf.yield %gr#0, %xr, %gr#1, %gw#2, %gw#3, %gw#4, %gw#5 : i64, i64, i64, i64, i64, i1, i64
        }
        scf.yield %w#3, %w#4, %w#5, %w#6 : i64, i64, i1, i64
      } else {
        scf.yield %bd0, %bo0, %fd0, %an0 : i64, i64, i1, i64
      }
      scf.yield %rb#0, %rb#1, %rb#2, %rb#3 : i64, i64, i1, i64
    }
    %pick = arith.select %best#2, %best#3, %best#1 : i64
    %abs = arith.addi %e#1, %pick : i64
    return %abs : i64
  }

  //===-- measuring and ellipsizing -------------------------------------===//

  // Shapes str[0, len) as one line in face at px (auto direction, default
  // language): (advance in 1/64 pixel, 0 | -errno: -EINVAL when the text
  // holds a paragraph separator, -ENOMEM); adv (len + 1 i64) receives
  // each cluster's advance at its first byte.
  func.func private @line_advance(%str: !llvm.ptr, %len: i64, %face: i64, %px: i64, %adv: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %np = func.call @para_bound(%str, %len) : (!llvm.ptr, i64) -> i64
    %one = arith.cmpi eq, %np, %c1 : i64
    cf.cond_br %one, ^scratch, ^out(%c0, %einval : i64, i64)
  ^scratch:
    %n1 = arith.addi %len, %c1 : i64
    %ab = arith.muli %n1, %c8 : i64
    %z = llvm.call @memset(%adv, %z8, %ab) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    // cps, sc (i32), off (i64), lev (i8) per code point.
    %b4 = arith.muli %n1, %c4 : i64
    %s0 = arith.addi %b4, %b4 : i64
    %s1 = arith.addi %s0, %ab : i64
    %s2 = arith.addi %s1, %n1 : i64
    %scr = llvm.call @alloc(%s2) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %scr, %null : !llvm.ptr
    cf.cond_br %ok, ^shape, ^out(%c0, %enomem : i64, i64)
  ^shape:
    %cps = llvm.getelementptr %scr[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sc = llvm.getelementptr %scr[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %off = llvm.getelementptr %scr[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lev = llvm.getelementptr %scr[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %an:2 = func.call @analyse(%str, %len, %cm1, %cps, %off, %sc, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %bok = arith.cmpi sge, %an#1, %c0 : i64
    cf.cond_br %bok, ^items, ^free(%c0, %enomem : i64, i64)
  ^items:
    %it:2 = func.call @shape_items(%str, %len, %off, %sc, %lev, %an#0, %c0, %face, %px, %adv) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    cf.br ^free(%it#0, %it#1 : i64, i64)
  ^free(%w: i64, %e: i64):
    llvm.call @free(%scr) : (!llvm.ptr) -> ()
    cf.br ^out(%w, %e : i64, i64)
  ^out(%rw: i64, %re: i64):
    return %rw, %re : i64, i64
  }

  // The face, size and length arguments of text_measure / text_ellipsize.
  func.func private @measure_args(%face: i64, %px: i64, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %ok = func.call @args_ok(%face, %px, %c0, %c0, %len) : (i64, i64, i64, i64, i64) -> i1
    return %ok : i1
  }

  func.func @text_measure(%face: i64, %px: i64, %str: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %valid = func.call @measure_args(%face, %px, %len) : (i64, i64, i64) -> i1
    cf.cond_br %valid, ^metrics, ^out(%einval : i64)
  ^metrics:
    %met:3 = func.call @metrics(%face, %px, %c0) : (i64, i64, i64) -> (i64, i64, i64)
    %mok = arith.cmpi sgt, %met#0, %c0 : i64
    %n1 = arith.addi %len, %c1 : i64
    %ab = arith.muli %n1, %c8 : i64
    %adv = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %aok = llvm.icmp "ne" %adv, %null : !llvm.ptr
    %ok = arith.andi %mok, %aok : i1
    cf.cond_br %ok, ^shape, ^nomem
  ^nomem:
    scf.if %aok {
      llvm.call @free(%adv) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%enomem : i64)
  ^shape:
    %wa:2 = func.call @line_advance(%str, %len, %face, %px, %adv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    llvm.call @free(%adv) : (!llvm.ptr) -> ()
    %wok = arith.cmpi eq, %wa#1, %c0 : i64
    cf.cond_br %wok, ^store, ^out(%wa#1 : i64)
  ^store:
    %w = arith.ceildivsi %wa#0, %c64 : i64
    %des = arith.subi %met#0, %met#1 : i64
    %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %w, %out : i64, !llvm.ptr
    llvm.store %met#1, %o1 : i64, !llvm.ptr
    llvm.store %des, %o2 : i64, !llvm.ptr
    llvm.store %met#0, %o3 : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // The largest grapheme boundary of str (len bytes) below cut (cut > 0).
  func.func private @prev_boundary(%str: !llvm.ptr, %len: i64, %cut: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r:2 = scf.while (%g = %c0, %n = %c0) : (i64, i64) -> (i64, i64) {
      %nx = func.call @gc_next(%str, %len, %g) : (!llvm.ptr, i64, i64) -> i64
      %lt = arith.cmpi slt, %nx, %cut : i64
      scf.condition(%lt) %g, %nx : i64, i64
    } do {
    ^bb0(%g: i64, %n: i64):
      scf.yield %n, %n : i64, i64
    }
    return %r#0 : i64
  }

  // Whether str[0, cut) followed by U+2026, shaped as one line, is at most
  // lim (1/64 pixel) wide: (fits, 0 | -errno); cand (cut + 3 bytes) and
  // adv (cut + 4 words) are scratch.
  func.func private @prefix_fits(%str: !llvm.ptr, %cut: i64, %face: i64, %px: i64, %lim: i64, %cand: !llvm.ptr, %adv: !llvm.ptr) -> (i1, i64) {
    %c3 = arith.constant 3 : i64
    %ell = llvm.mlir.addressof @ellipsis : !llvm.ptr
    %c1 = llvm.call @memcpy(%cand, %str, %cut) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tail = llvm.getelementptr %cand[%cut] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c2 = llvm.call @memcpy(%tail, %ell, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n = arith.addi %cut, %c3 : i64
    %w:2 = func.call @line_advance(%cand, %n, %face, %px, %adv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %fits = arith.cmpi sle, %w#0, %lim : i64
    return %fits, %w#1 : i1, i64
  }

  func.func @text_ellipsize(%face: i64, %px: i64, %str: !llvm.ptr, %len: i64, %max_w: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %v0 = func.call @measure_args(%face, %px, %len) : (i64, i64, i64) -> i1
    %v1 = arith.cmpi sge, %max_w, %c0 : i64
    %v2 = arith.cmpi sge, %cap, %c0 : i64
    %v01 = arith.andi %v0, %v1 : i1
    %valid = arith.andi %v01, %v2 : i1
    cf.cond_br %valid, ^alloc, ^out(%einval : i64)
  ^alloc:
    // Advances for the text, and later for a prefix with the ellipsis.
    %n4 = arith.addi %len, %c4 : i64
    %ab = arith.muli %n4, %c8 : i64
    %adv = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %aok = llvm.icmp "ne" %adv, %null : !llvm.ptr
    cf.cond_br %aok, ^whole, ^out(%enomem : i64)
  ^whole:
    %lim = arith.muli %max_w, %c64 : i64
    %wa:2 = func.call @line_advance(%str, %len, %face, %px, %adv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %wok = arith.cmpi eq, %wa#1, %c0 : i64
    cf.cond_br %wok, ^fits_q, ^done(%wa#1 : i64)
  ^fits_q:
    %fits = arith.cmpi sle, %wa#0, %lim : i64
    cf.cond_br %fits, ^copy, ^ellipsis
  ^copy:
    %room = arith.cmpi sle, %len, %cap : i64
    cf.cond_br %room, ^copied, ^done(%enospc : i64)
  ^copied:
    %cp = llvm.call @memcpy(%buf, %str, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^done(%len : i64)
  ^ellipsis:
    %ell = llvm.mlir.addressof @ellipsis : !llvm.ptr
    %ew:2 = func.call @line_advance(%ell, %c3, %face, %px, %adv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %eok = arith.cmpi eq, %ew#1, %c0 : i64
    cf.cond_br %eok, ^budget, ^done(%ew#1 : i64)
  ^budget:
    %budget = arith.subi %lim, %ew#0 : i64
    %some = arith.cmpi sge, %budget, %c0 : i64
    cf.cond_br %some, ^cut, ^done(%c0 : i64)
  ^cut:
    // The text's cluster advances again (the ellipsis overwrote them).
    %wb:2 = func.call @line_advance(%str, %len, %face, %px, %adv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %bok = arith.cmpi eq, %wb#1, %c0 : i64
    cf.cond_br %bok, ^walk, ^done(%wb#1 : i64)
  ^walk:
    // The longest prefix of whole graphemes within the budget by the
    // full text's advances (Pango's ellipsize.c measures the same way).
    %g:3 = scf.while (%pos = %c0, %acc = %c0, %best = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %pos, %len : i64
      %under = arith.cmpi sle, %acc, %budget : i64
      %go = arith.andi %more, %under : i1
      scf.condition(%go) %pos, %acc, %best : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %acc: i64, %best: i64):
      %nx = func.call @gc_next(%str, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
      %sum = scf.for %b = %pos to %nx step %c1 iter_args(%s = %acc) -> (i64) : i64 {
        %a = func.call @i64at(%adv, %b) : (!llvm.ptr, i64) -> i64
        %s1 = arith.addi %s, %a : i64
        scf.yield %s1 : i64
      }
      %in = arith.cmpi sle, %sum, %budget : i64
      %nb = arith.select %in, %nx, %best : i64
      scf.yield %nx, %sum, %nb : i64, i64, i64
    }
    // Shaping the prefix with the ellipsis may differ from the sum
    // (kerning, joining at the cut): the estimate grows by one cluster at
    // a time while the shaped result still fits, else shrinks until it
    // does (the ellipsis alone fits: the budget is not negative).
    %n3 = arith.addi %len, %c3 : i64
    %cand = llvm.call @alloc(%n3) : (i64) -> !llvm.ptr
    %cok = llvm.icmp "ne" %cand, %null : !llvm.ptr
    cf.cond_br %cok, ^first, ^done(%enomem : i64)
  ^first:
    %f0:2 = func.call @prefix_fits(%str, %g#2, %face, %px, %lim, %cand, %adv) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i64)
    %f0ok = arith.cmpi eq, %f0#1, %c0 : i64
    cf.cond_br %f0ok, ^search, ^freecand(%f0#1 : i64)
  ^search:
    cf.cond_br %f0#0, ^grow, ^shrink
  ^grow:
    %gr:3 = scf.while (%cut = %g#2, %go = %true, %err = %c0) : (i64, i1, i64) -> (i64, i1, i64) {
      %more = arith.cmpi slt, %cut, %len : i64
      %cont = arith.andi %more, %go : i1
      scf.condition(%cont) %cut, %go, %err : i64, i1, i64
    } do {
    ^bb0(%cut: i64, %go: i1, %err: i64):
      %nx = func.call @gc_next(%str, %len, %cut) : (!llvm.ptr, i64, i64) -> i64
      %ft:2 = func.call @prefix_fits(%str, %nx, %face, %px, %lim, %cand, %adv) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i64)
      %ok = arith.cmpi eq, %ft#1, %c0 : i64
      %take = arith.andi %ok, %ft#0 : i1
      %ncut = arith.select %take, %nx, %cut : i64
      scf.yield %ncut, %take, %ft#1 : i64, i1, i64
    }
    cf.br ^found(%gr#0, %gr#2 : i64, i64)
  ^shrink:
    %sh:3 = scf.while (%cut = %g#2, %go = %true, %err = %c0) : (i64, i1, i64) -> (i64, i1, i64) {
      %more = arith.cmpi sgt, %cut, %c0 : i64
      %cont = arith.andi %more, %go : i1
      scf.condition(%cont) %cut, %go, %err : i64, i1, i64
    } do {
    ^bb0(%cut: i64, %go: i1, %err: i64):
      %pc = func.call @prev_boundary(%str, %len, %cut) : (!llvm.ptr, i64, i64) -> i64
      %ft:2 = func.call @prefix_fits(%str, %pc, %face, %px, %lim, %cand, %adv) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i64)
      %ok = arith.cmpi eq, %ft#1, %c0 : i64
      %nf = arith.xori %ft#0, %true : i1
      %again = arith.andi %ok, %nf : i1
      scf.yield %pc, %again, %ft#1 : i64, i1, i64
    }
    cf.br ^found(%sh#0, %sh#2 : i64, i64)
  ^found(%cut: i64, %ferr: i64):
    %fok = arith.cmpi eq, %ferr, %c0 : i64
    cf.cond_br %fok, ^write(%cut : i64), ^freecand(%ferr : i64)
  ^write(%wcut: i64):
    %total = arith.addi %wcut, %c3 : i64
    %fitsbuf = arith.cmpi sle, %total, %cap : i64
    cf.cond_br %fitsbuf, ^emit, ^freecand(%enospc : i64)
  ^emit:
    %c1a = llvm.call @memcpy(%buf, %str, %wcut) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tail = llvm.getelementptr %buf[%wcut] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c2a = llvm.call @memcpy(%tail, %ell, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^freecand(%total : i64)
  ^freecand(%fr: i64):
    llvm.call @free(%cand) : (!llvm.ptr) -> ()
    cf.br ^done(%fr : i64)
  ^done(%rc: i64):
    llvm.call @free(%adv) : (!llvm.ptr) -> ()
    cf.br ^out(%rc : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
