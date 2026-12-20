// render/textlayout.mlir in FACE_SANS (Geist, unitsPerEm 1000) at 32 px
// per em, natural line height ceil(1300 * 32 / 1000) = 42; advances are
// HarfBuzz 11.3.2's (tools/shape_expect.py) rounded to 1/64 pixel each,
// round(v * 2048 / 1000):
//   - bidi line: "abc שלום 123 def" (auto direction: LTR paragraph) has the
//     UAX #9 levels abc_ 0, שלום_ 1, 123 2, _def 0, so its one line holds
//     the visual runs (byte start, level) (0, 0), (13, 2), (4, 1),
//     (16, 0): L2 reverses the right-to-left part, the digits keep their
//     own order;
//   - wrap: "aaa bbb ccc" into 130 pixels breaks after "aaa bbb " (7511
//     1/64 pixel without the trailing space; advances 1128 per "a", 1198,
//     1198, 1219 for "bbb", 512 per space) at the UAX #14 opportunity
//     before "ccc": lines [0, 8) and [8, 11);
//   - incremental relayout: "one\ntwo\nthree" edited to "one\nTWO\nthree"
//     lays out only the middle paragraph (relaid 1); the first and last
//     paragraphs are the old layout's (same objects).
// test_text_glyph_pens: text_layout_glyphs places "AA" (FACE_SANS, 16 px,
// at x = 0) with each pen rounded to a quarter pixel: the second 'A' has
// its pen at 684 / 64 = 10.69 px (advance 668 units), i.e. pixel 10 phase
// 3 (43 quarters): the callback gets glyph_key(Geist, 'A', 16, 1000, 3)
// and the mask at x = 11 (10 + the phase 3 box's left, 1).  (Whole-pixel
// pens put it at floor(10.69) = 10 with the unshifted mask, left of the
// caret, which rounds.)
// test_text_select: selection rectangles (text_layout_select_rects, and
// text_layout_select drawing them):
//   - "aaa bbb ccc" placed at (10, 20), bytes [4, 7) "bbb": one rectangle
//     from pen 3896 to 7511 (1/64 px), x = 10 + 60, w = 118 - 60, y = 20,
//     h = the line height; text_layout_select fills exactly it;
//   - the bidi line, bytes [0, 8) ("abc " and the first two Hebrew
//     letters): two rectangles, because the visual order puts "123"
//     between "abc " and the right-to-left run whose visually last two
//     glyphs are those letters.
// test_text_caret: text_layout_caret's {x, top, height} (x rounded to the
// nearest pixel, height 42) on
//   - "aaa bbb ccc": byte 4 at pen 3896 (61), the end at 11337 (177);
//     bytes -1 and 12 are -EINVAL;
//   - "aaa bbb ccc" wrapped into 130: byte 8 starts line 1 (0, 42); byte
//     7 is on line 0 at 7511 (117);
//   - "e" U+0301 "x" (Geist composes "é", 1047): bytes 1 and 2 snap to the
//     cluster at 0 (0); byte 3 at 16; the end (1047 + 1198) at 35;
//   - "שלום" (a right-to-left paragraph in Noto Sans Hebrew, advances in
//     visual order 1401, 596, 1069, 1495, 4561 in all): byte 0 at the
//     right edge (71), byte 2 at 4561 - 1495 (48), the end at the left (0);
//   - "ab سلام" (left-to-right paragraph; "ab " 2843 in Geist, then the
//     Arabic run in Noto Sans Arabic UI, visually م 991, the lam-alef
//     ligature 1227, س 1606): byte 3 (س, the run's logical start) at the
//     run's right edge 6667 (104); the end at the run's trailing (left)
//     edge 2843 (44); bytes 5 and 7, the two graphemes of the ligature,
//     at its right edge 5061 (79) and halfway, 5061 - 613 (70).
// test_text_hit: text_layout_hit on the same layouts: the grapheme under
// the pixel centre gives the edge of its half, a point beside the line the
// nearest edge, rows clamp to the lines: "aaa bbb ccc" (61, 10) -> 4,
// (-5, 10) -> 0, (500, 10) -> 11; wrapped (5, 50) -> 8, (300, 1000) ->
// 11; "e" U+0301 "x" (5, 0) -> 0, (15, 0) -> 3 (never inside the
// cluster); "שלום" (0, 0) -> 8, (71, 0) -> 0; "ab سلام" (103, 0) -> 3,
// (45, 0) -> 11 (the left half of م, whose left edge is its logical end),
// (70, 0) -> 7 (inside the ligature) -- each the byte whose caret is there.
// test_text_measure: text_measure of "aaa bbb ccc" at 32 px: FACE_SANS
// {178 (11337 rounded up), ascent 32, descent 10, line 42} (the baseline
// floor((42 * 1000 + (1005 - 295) * 32 + 1000) / 2000) = 32 below the top),
// FACE_MONO 212 wide (11 x 1229, Geist Mono); "ab سلام" measures 105, the
// width text_layout_size gives its layout; a line feed, face 3 and px 0
// are -EINVAL.
// test_text_ellipsize: text_ellipsize of "aaa bbb ccc" (FACE_SANS, 32 px;
// "…" is 1169): within 200 pixels the whole text; within 100, "aaa b…"
// (shaped 6284 <= 6400, "aaa bb…" 7482 is not); within 37, "a…" (2338);
// within 18 not even the ellipsis (0 bytes); a 7-byte buffer for "aaa b…"
// is -ENOSPC; "e" U+0301 four times within 54 is "e" U+0301 "e" U+0301
// "…" (3446 <= 3456; the marks stay with their bases); for "שָׁלוֹם" within
// 50 and "سلام عليكم" within 60 the result is a prefix ending at a
// grapheme boundary plus "…" that measures within the limit, while one
// grapheme more does not.
// test_text_paragraphs_par: 64 wrapped paragraphs (mixed Latin and Hebrew,
// LF-separated) laid out at once (the paragraphs as iterations of a
// parallel loop) draw exactly what the 64 paragraphs laid out one by one
// as separate layouts draw when stacked line by line.  Bench (best of 3
// layouts of the whole text):
//   bench: text_layout paragraphs 64 us <t>
module {
  llvm.mlir.global internal constant @t_aa("AA")
  llvm.mlir.global internal constant @t_bidi("abc \D7\A9\D7\9C\D7\95\D7\9D 123 def")
  llvm.mlir.global internal constant @t_wrap("aaa bbb ccc")
  llvm.mlir.global internal constant @t_par("one\0Atwo\0Athree")
  llvm.mlir.global internal constant @t_two("TWO")
  func.func private @text_layout_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.mlir.global internal constant @t_comb("e\CC\81x")
  llvm.mlir.global internal constant @t_heb2("\D7\A9\D7\9C\D7\95\D7\9D")
  llvm.mlir.global internal constant @t_mixed("ab \D8\B3\D9\84\D8\A7\D9\85")
  llvm.mlir.global internal constant @t_comb4("e\CC\81e\CC\81e\CC\81e\CC\81")
  llvm.mlir.global internal constant @t_nl("a\0Ab")
  llvm.mlir.global internal constant @t_hebp("\D7\A9\D6\B8\D7\81\D7\9C\D7\95\D6\B9\D7\9D")
  llvm.mlir.global internal constant @t_arab("\D8\B3\D9\84\D8\A7\D9\85 \D8\B9\D9\84\D9\8A\D9\83\D9\85")
  llvm.mlir.global internal constant @t_ell_ab("aaa b\E2\80\A6")
  llvm.mlir.global internal constant @t_ell_c("e\CC\81e\CC\81\E2\80\A6")
  func.func private @text_layout_caret(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_layout_hit(!llvm.ptr, i64, i64) -> i64
  func.func private @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_ellipsize(i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @gc_next(!llvm.ptr, i64, i64) -> i64
  func.func private @text_layout_edit(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @text_layout_release(!llvm.ptr)
  func.func private @text_layout_select_rects(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @text_layout_select(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64)
  func.func private @text_layout_glyphs(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @glyph_key(!llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @font_get(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  func.func private @text_layout_size(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @text_layout_draw(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @t_para_line("The quick brown fox \D7\A9\D7\9C\D7\95\D7\9D jumps over the lazy dog 0123456789, again and again until the line wraps. ")
  llvm.mlir.global internal constant @m_tbench("bench: text_layout paragraphs 64 us \00")
  llvm.mlir.global internal constant @m_tnl("\0A\00")
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @para(%l: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %ps = layout.load %l, @text_layout::@paras : !llvm.ptr -> !llvm.ptr
    %i = arith.muli %k, %c2 : i64
    %pp = llvm.getelementptr %ps[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }
  func.func private @run(%q: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %runs = layout.load %q, @tl_para::@runs : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @tl_run
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %runs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @line(%q: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %lines = layout.load %q, @tl_para::@lines : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @tl_line
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %lines[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Run k's (start, level) against (s, l): 0 or code.
  func.func private @run_is(%acc: i64, %q: !llvm.ptr, %k: i64, %s: i64, %l: i64, %code: i64) -> i64 {
    %r = func.call @run(%q, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %rs = layout.load %r, @tl_run::@start : !llvm.ptr -> i64
    %rl = layout.load %r, @tl_run::@level : !llvm.ptr -> i64
    %a = arith.cmpi eq, %rs, %s : i64
    %b = arith.cmpi eq, %rl, %l : i64
    %ab = arith.andi %a, %b : i1
    %e = func.call @t_expect(%acc, %ab, %code) : (i64, i1, i64) -> i64
    return %e : i64
  }

  func.func @test_text_layout() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c130 = arith.constant 130 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Bidi line.
    %tb = llvm.mlir.addressof @t_bidi : !llvm.ptr
    %face1 = layout.constant @FACE_SANS
    %lb = func.call @text_layout_new(%tb, %c20, %face1, %c32, %c0, %c0, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %ok1 = llvm.icmp "ne" %lb, %null : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %ok1, ^bidi, ^done(%e1 : i64)
  ^bidi:
    %qb = func.call @para(%lb, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %nl = layout.load %qb, @tl_para::@nlines : !llvm.ptr -> i64
    %nr = layout.load %qb, @tl_para::@nruns : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %nl, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %nr, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @run_is(%e3, %qb, %c0, %c0, %c0, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e5 = func.call @run_is(%e4, %qb, %c1, %c13, %c2, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e6 = func.call @run_is(%e5, %qb, %c2, %c4, %c1, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e7 = func.call @run_is(%e6, %qb, %c3, %c16, %c0, %c7) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%lb) : (!llvm.ptr) -> ()
    // Wrap.
    %tw = llvm.mlir.addressof @t_wrap : !llvm.ptr
    %face2 = layout.constant @FACE_SANS
    %lw = func.call @text_layout_new(%tw, %c11, %face2, %c32, %c0, %c130, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %qw = func.call @para(%lw, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %wl = layout.load %qw, @tl_para::@nlines : !llvm.ptr -> i64
    %e8 = func.call @t_expect_eq(%e7, %wl, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %l0 = func.call @line(%qw, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %l1 = func.call @line(%qw, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %l0e = layout.load %l0, @tl_line::@end : !llvm.ptr -> i64
    %l1s = layout.load %l1, @tl_line::@start : !llvm.ptr -> i64
    %l1e = layout.load %l1, @tl_line::@end : !llvm.ptr -> i64
    %e9 = func.call @t_expect_eq(%e8, %l0e, %c8, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %l1s, %c8, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %l1e, %c11, %c11) : (i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%lw) : (!llvm.ptr) -> ()
    // Incremental relayout.
    %tp = llvm.mlir.addressof @t_par : !llvm.ptr
    %two = llvm.mlir.addressof @t_two : !llvm.ptr
    %face3 = layout.constant @FACE_SANS
    %lp = func.call @text_layout_new(%tp, %c13, %face3, %c32, %c0, %c0, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %le = func.call @text_layout_edit(%lp, %c4, %c3, %two, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %rl = layout.load %le, @text_layout::@relaid : !llvm.ptr -> i64
    %np = layout.load %le, @text_layout::@npara : !llvm.ptr -> i64
    %e12 = func.call @t_expect_eq(%e11, %rl, %c1, %c12) : (i64, i64, i64, i64) -> i64
    %e13 = func.call @t_expect_eq(%e12, %np, %c3, %c13) : (i64, i64, i64, i64) -> i64
    %a0 = func.call @para(%lp, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %b0 = func.call @para(%le, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %a2 = func.call @para(%lp, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %b2 = func.call @para(%le, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %a1 = func.call @para(%lp, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %b1 = func.call @para(%le, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %s0 = llvm.icmp "eq" %a0, %b0 : !llvm.ptr
    %s2 = llvm.icmp "eq" %a2, %b2 : !llvm.ptr
    %d1 = llvm.icmp "ne" %a1, %b1 : !llvm.ptr
    %s02 = arith.andi %s0, %s2 : i1
    %all = arith.andi %s02, %d1 : i1
    %e14 = func.call @t_expect(%e13, %all, %c14) : (i64, i1, i64) -> i64
    func.call @text_layout_release(%lp) : (!llvm.ptr) -> ()
    func.call @text_layout_release(%le) : (!llvm.ptr) -> ()
    cf.br ^done(%e14 : i64)
  ^done(%r: i64):
    return %r : i64
  }

  // Recording callback: rec = {calls, x, y, w, h} of the last call.
  func.func @text_test_rect(%rec: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n = llvm.load %rec : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %rec : i64, !llvm.ptr
    %p1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %rec[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %x, %p1 : i64, !llvm.ptr
    llvm.store %y, %p2 : i64, !llvm.ptr
    llvm.store %w, %p3 : i64, !llvm.ptr
    llvm.store %h, %p4 : i64, !llvm.ptr
    return
  }

  // Pixel (x, y) of a 200-pixel-wide surface.
  func.func private @pix(%px: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c200 = arith.constant 200 : i64
    %r = arith.muli %y, %c200 : i64
    %i = arith.addi %r, %x : i64
    %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %w = arith.extui %v : i32 to i64
    return %w : i64
  }

  func.func @test_text_select() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c32 = arith.constant 32 : i64
    %c58 = arith.constant 58 : i64
    %c69 = arith.constant 69 : i64
    %c70 = arith.constant 70 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c200 = arith.constant 200 : i64
    %c800 = arith.constant 800 : i64
    %cm1 = arith.constant -1 : i64
    %red = arith.constant 0xFFFF0000 : i64
    %redpx = arith.constant 4294901760 : i64
    %rec = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %fn = work.fn_addr @text_test_rect
    %tw = llvm.mlir.addressof @t_wrap : !llvm.ptr
    %face4 = layout.constant @FACE_SANS
    %lw = func.call @text_layout_new(%tw, %c11, %face4, %c32, %c0, %c0, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %lh = layout.load %lw, @text_layout::@line_h : !llvm.ptr -> i64
    llvm.store %c0, %rec : i64, !llvm.ptr
    %n1 = func.call @text_layout_select_rects(%lw, %c10, %c20, %c4, %c7, %fn, %rec) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %n1, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %calls = llvm.load %rec : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %calls, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %q1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q4 = llvm.getelementptr %rec[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %rx = llvm.load %q1 : !llvm.ptr -> i64
    %ry = llvm.load %q2 : !llvm.ptr -> i64
    %rw = llvm.load %q3 : !llvm.ptr -> i64
    %rh = llvm.load %q4 : !llvm.ptr -> i64
    %e3 = func.call @t_expect_eq(%e2, %rx, %c70, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %ry, %c20, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %rw, %c58, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %rh, %lh, %c6) : (i64, i64, i64, i64) -> i64
    // text_layout_select fills exactly that rectangle.
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hh = arith.addi %lh, %c32 : i64
    %area = arith.muli %c200, %hh : i64
    %bytes = arith.muli %area, %c4 : i64
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c200, %hh, %c800) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @text_layout_select(%lw, %cv, %c10, %c20, %c4, %c7, %red) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %a = func.call @pix(%px, %c70, %c21) : (!llvm.ptr, i64, i64) -> i64
    %b = func.call @pix(%px, %c127, %c21) : (!llvm.ptr, i64, i64) -> i64
    %c = func.call @pix(%px, %c69, %c21) : (!llvm.ptr, i64, i64) -> i64
    %d = func.call @pix(%px, %c128, %c21) : (!llvm.ptr, i64, i64) -> i64
    %ab0 = arith.cmpi eq, %a, %redpx : i64
    %ab1 = arith.cmpi eq, %b, %redpx : i64
    %cd0 = arith.cmpi eq, %c, %c0 : i64
    %cd1 = arith.cmpi eq, %d, %c0 : i64
    %in = arith.andi %ab0, %ab1 : i1
    %out = arith.andi %cd0, %cd1 : i1
    %e7 = func.call @t_expect(%e6, %in, %c7) : (i64, i1, i64) -> i64
    %e8 = func.call @t_expect(%e7, %out, %c8) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    func.call @text_layout_release(%lw) : (!llvm.ptr) -> ()
    // Bidi: [0, 8) is two visual pieces.
    %tb = llvm.mlir.addressof @t_bidi : !llvm.ptr
    %face5 = layout.constant @FACE_SANS
    %lb = func.call @text_layout_new(%tb, %c20, %face5, %c32, %c0, %c0, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    llvm.store %c0, %rec : i64, !llvm.ptr
    %n2 = func.call @text_layout_select_rects(%lb, %c0, %c0, %c0, %c8, %fn, %rec) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %e9 = func.call @t_expect_eq(%e8, %n2, %c2, %c9) : (i64, i64, i64, i64) -> i64
    %calls2 = llvm.load %rec : !llvm.ptr -> i64
    %e10 = func.call @t_expect_eq(%e9, %calls2, %c2, %c10) : (i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%lb) : (!llvm.ptr) -> ()
    return %e10 : i64
  }
  func.func @test_text_paragraphs_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    %lf = arith.constant 10 : i8
    %np = arith.constant 64 : i64
    %W = arith.constant 400 : i64
    %black = arith.constant 0xFF000000 : i64
    %line = llvm.mlir.addressof @t_para_line : !llvm.ptr
    // Paragraph j: the 103-byte line repeated 1 + j % 4 times.
    %ll = arith.constant 103 : i64
    %maxp = arith.muli %ll, %c4 : i64
    %cap0 = arith.addi %maxp, %c1 : i64
    %capb = arith.muli %cap0, %np : i64
    %txt = llvm.call @alloc(%capb) : (i64) -> !llvm.ptr
    %offs = arith.muli %np, %c16 : i64
    %spans = llvm.call @alloc(%offs) : (i64) -> !llvm.ptr
    %n = scf.for %j = %c0 to %np step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %r = arith.remui %j, %c4 : i64
      %reps = arith.addi %r, %c1 : i64
      %end = scf.for %k = %c0 to %reps step %c1 iter_args(%p = %at) -> (i64) : i64 {
        %d = llvm.getelementptr %txt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @memcpy(%d, %line, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %p1 = arith.addi %p, %ll : i64
        scf.yield %p1 : i64
      }
      %o = arith.muli %j, %c2 : i64
      %sp = llvm.getelementptr %spans[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ep = llvm.getelementptr %sp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %at, %sp : i64, !llvm.ptr
      llvm.store %end, %ep : i64, !llvm.ptr
      %lp = llvm.getelementptr %txt[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %lf, %lp : i8, !llvm.ptr
      %e1 = arith.addi %end, %c1 : i64
      scf.yield %e1 : i64
    }
    // Without the last separator (no empty trailing paragraph).
    %nt = arith.subi %n, %c1 : i64
    %best = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bt = %c0) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %face6 = layout.constant @FACE_SANS
      %lx = func.call @text_layout_new(%txt, %nt, %face6, %c16, %c0, %W, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %t1 = llvm.call @monotonic_ns() : () -> i64
      func.call @text_layout_release(%lx) : (!llvm.ptr) -> ()
      %dt = arith.subi %t1, %t0 : i64
      %first = arith.cmpi eq, %rep, %c0 : i64
      %mn = arith.minui %bt, %dt : i64
      %nb = arith.select %first, %dt, %mn : i64
      scf.yield %nb : i64
    }
    %face7 = layout.constant @FACE_SANS
    %l = func.call @text_layout_new(%txt, %nt, %face7, %c16, %c0, %W, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %wo = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ho = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    func.call @text_layout_size(%l, %wo, %ho) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %H = llvm.load %ho : !llvm.ptr -> i64
    %stride = arith.muli %W, %c4 : i64
    %fb = arith.muli %stride, %H : i64
    %pa = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %pb = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %cvsz = layout.size @canvas
    %ca = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%ca, %pa, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cb, %pb, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @text_layout_draw(%l, %ca, %c0, %c0, %black) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    // Reference: each paragraph alone, stacked.
    %ytot = scf.for %j = %c0 to %np step %c1 iter_args(%y = %c0) -> (i64) : i64 {
      %o = arith.muli %j, %c2 : i64
      %sp = llvm.getelementptr %spans[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ep = llvm.getelementptr %sp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %e = llvm.load %ep : !llvm.ptr -> i64
      %len = arith.subi %e, %s : i64
      %pt = llvm.getelementptr %txt[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %face8 = layout.constant @FACE_SANS
      %lj = func.call @text_layout_new(%pt, %len, %face8, %c16, %c0, %W, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      func.call @text_layout_draw(%lj, %cb, %c0, %y, %black) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      func.call @text_layout_size(%lj, %wo, %ho) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %hj = llvm.load %ho : !llvm.ptr -> i64
      func.call @text_layout_release(%lj) : (!llvm.ptr) -> ()
      %y1 = arith.addi %y, %hj : i64
      scf.yield %y1 : i64
    }
    %e1 = func.call @t_expect_eq(%c0, %ytot, %H, %c1) : (i64, i64, i64, i64) -> i64
    %cmp = llvm.call @memcmp(%pa, %pb, %fb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %cmp64 = arith.extsi %cmp : i32 to i64
    %e2 = func.call @t_expect_eq(%e1, %cmp64, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %mb = llvm.mlir.addressof @m_tbench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %us = arith.divui %best, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_tnl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    func.call @text_layout_release(%l) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%txt) : (!llvm.ptr) -> ()
    llvm.call @free(%spans) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  // A FACE_SANS layout of t (n bytes) at 32 px, natural lines, width w.
  func.func private @lay32(%t: !llvm.ptr, %n: i64, %w: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %face = layout.constant @FACE_SANS
    %l = func.call @text_layout_new(%t, %n, %face, %c32, %c0, %w, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    return %l : !llvm.ptr
  }

  // The caret before byte b of layout l is {x, y, 42}: acc or code.
  func.func private @caret_is(%acc: i64, %l: !llvm.ptr, %b: i64, %x: i64, %y: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c42 = arith.constant 42 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %out : i64, !llvm.ptr
    %rc = func.call @text_layout_caret(%l, %b, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %gx = llvm.load %out : !llvm.ptr -> i64
    %gy = llvm.load %p1 : !llvm.ptr -> i64
    %gh = llvm.load %p2 : !llvm.ptr -> i64
    %k0 = arith.cmpi eq, %rc, %c0 : i64
    %k1 = arith.cmpi eq, %gx, %x : i64
    %k2 = arith.cmpi eq, %gy, %y : i64
    %k3 = arith.cmpi eq, %gh, %c42 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %k23 = arith.andi %k2, %k3 : i1
    %ok = arith.andi %k01, %k23 : i1
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_text_caret() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c42 = arith.constant 42 : i64
    %c130 = arith.constant 130 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %tw = llvm.mlir.addressof @t_wrap : !llvm.ptr
    %l1 = func.call @lay32(%tw, %c11, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v61 = arith.constant 61 : i64
    %v177 = arith.constant 177 : i64
    %e1 = func.call @caret_is(%c0, %l1, %c4, %v61, %c0, %c1) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e2 = func.call @caret_is(%e1, %l1, %c11, %v177, %c0, %c2) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %r1 = func.call @text_layout_caret(%l1, %cm1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r2 = func.call @text_layout_caret(%l1, %c12, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e3 = func.call @t_expect_eq(%e2, %r1, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %r2, %einval, %c4) : (i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l1) : (!llvm.ptr) -> ()
    // Wrapped.
    %l2 = func.call @lay32(%tw, %c11, %c130) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v117 = arith.constant 117 : i64
    %e5 = func.call @caret_is(%e4, %l2, %c8, %c0, %c42, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %e6 = func.call @caret_is(%e5, %l2, %c7, %v117, %c0, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l2) : (!llvm.ptr) -> ()
    // Combining mark: the cluster is one caret stop.
    %tc = llvm.mlir.addressof @t_comb : !llvm.ptr
    %l3 = func.call @lay32(%tc, %c4, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v16 = arith.constant 16 : i64
    %v35 = arith.constant 35 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %e7 = func.call @caret_is(%e6, %l3, %c1, %c0, %c0, %c7) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e8 = func.call @caret_is(%e7, %l3, %c2, %c0, %c0, %c8) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e9 = func.call @caret_is(%e8, %l3, %c3, %v16, %c0, %c9) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e10 = func.call @caret_is(%e9, %l3, %c4, %v35, %c0, %c10) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l3) : (!llvm.ptr) -> ()
    // Right-to-left paragraph.
    %th = llvm.mlir.addressof @t_heb2 : !llvm.ptr
    %l4 = func.call @lay32(%th, %c8, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v71 = arith.constant 71 : i64
    %v48 = arith.constant 48 : i64
    %e11 = func.call @caret_is(%e10, %l4, %c0, %v71, %c0, %c11) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e12 = func.call @caret_is(%e11, %l4, %c2, %v48, %c0, %c12) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e13 = func.call @caret_is(%e12, %l4, %c8, %c0, %c0, %c13) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l4) : (!llvm.ptr) -> ()
    // Bidi: an Arabic run in a left-to-right paragraph, with a ligature.
    %tm = llvm.mlir.addressof @t_mixed : !llvm.ptr
    %l5 = func.call @lay32(%tm, %c11, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v104 = arith.constant 104 : i64
    %v44 = arith.constant 44 : i64
    %v79 = arith.constant 79 : i64
    %v70 = arith.constant 70 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %e14 = func.call @caret_is(%e13, %l5, %c3, %v104, %c0, %c14) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e15 = func.call @caret_is(%e14, %l5, %c11, %v44, %c0, %c15) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e16 = func.call @caret_is(%e15, %l5, %c5, %v79, %c0, %c16) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e17 = func.call @caret_is(%e16, %l5, %c7, %v70, %c0, %c17) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l5) : (!llvm.ptr) -> ()
    return %e17 : i64
  }

  // text_layout_hit(l, x, y) is want: acc or code.
  func.func private @hit_is(%acc: i64, %l: !llvm.ptr, %x: i64, %y: i64, %want: i64, %code: i64) -> i64 {
    %h = func.call @text_layout_hit(%l, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %r = func.call @t_expect_eq(%acc, %h, %want, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_text_hit() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c50 = arith.constant 50 : i64
    %c130 = arith.constant 130 : i64
    %cm5 = arith.constant -5 : i64
    %v45 = arith.constant 45 : i64
    %v61 = arith.constant 61 : i64
    %v70 = arith.constant 70 : i64
    %v71 = arith.constant 71 : i64
    %v103 = arith.constant 103 : i64
    %v300 = arith.constant 300 : i64
    %v500 = arith.constant 500 : i64
    %v1000 = arith.constant 1000 : i64
    %tw = llvm.mlir.addressof @t_wrap : !llvm.ptr
    %l1 = func.call @lay32(%tw, %c11, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %e1 = func.call @hit_is(%c0, %l1, %v61, %c10, %c4, %c1) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e2 = func.call @hit_is(%e1, %l1, %cm5, %c10, %c0, %c2) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e3 = func.call @hit_is(%e2, %l1, %v500, %c10, %c11, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l1) : (!llvm.ptr) -> ()
    %l2 = func.call @lay32(%tw, %c11, %c130) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %e4 = func.call @hit_is(%e3, %l2, %c5, %c50, %c8, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e5 = func.call @hit_is(%e4, %l2, %v300, %v1000, %c11, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l2) : (!llvm.ptr) -> ()
    %tc = llvm.mlir.addressof @t_comb : !llvm.ptr
    %l3 = func.call @lay32(%tc, %c4, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %e6 = func.call @hit_is(%e5, %l3, %c5, %c0, %c0, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e7 = func.call @hit_is(%e6, %l3, %c15, %c0, %c3, %c7) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l3) : (!llvm.ptr) -> ()
    %th = llvm.mlir.addressof @t_heb2 : !llvm.ptr
    %l4 = func.call @lay32(%th, %c8, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %e8 = func.call @hit_is(%e7, %l4, %c0, %c0, %c8, %c8) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e9 = func.call @hit_is(%e8, %l4, %v71, %c0, %c0, %c9) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l4) : (!llvm.ptr) -> ()
    %tm = llvm.mlir.addressof @t_mixed : !llvm.ptr
    %l5 = func.call @lay32(%tm, %c11, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %e10 = func.call @hit_is(%e9, %l5, %v103, %c0, %c3, %c10) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e11 = func.call @hit_is(%e10, %l5, %v45, %c0, %c11, %c11) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e12 = func.call @hit_is(%e11, %l5, %v70, %c0, %c7, %c12) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l5) : (!llvm.ptr) -> ()
    return %e12 : i64
  }

  // text_measure(face, 32, t, n) -> (rc, width, ascent, descent, line).
  func.func private @measure32(%face: i64, %t: !llvm.ptr, %n: i64) -> (i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %c0, %out : i64, !llvm.ptr
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %c0, %p2 : i64, !llvm.ptr
    llvm.store %c0, %p3 : i64, !llvm.ptr
    %rc = func.call @text_measure(%face, %c32, %t, %n, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %w = llvm.load %out : !llvm.ptr -> i64
    %a = llvm.load %p1 : !llvm.ptr -> i64
    %d = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    return %rc, %w, %a, %d, %h : i64, i64, i64, i64, i64
  }

  func.func @test_text_measure() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %einval = arith.constant -22 : i64
    %sans = layout.constant @FACE_SANS
    %mono = layout.constant @FACE_MONO
    %nface = layout.constant @FACE_COUNT
    %tw = llvm.mlir.addressof @t_wrap : !llvm.ptr
    %m1:5 = func.call @measure32(%sans, %tw, %c11) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %v178 = arith.constant 178 : i64
    %e1 = func.call @t_expect_eq(%c0, %m1#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %m1#1, %v178, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %m1#2, %c32, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %m1#3, %c10, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %m1#4, %c42, %c5) : (i64, i64, i64, i64) -> i64
    %m2:5 = func.call @measure32(%mono, %tw, %c11) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %v212 = arith.constant 212 : i64
    %e6 = func.call @t_expect_eq(%e5, %m2#1, %v212, %c6) : (i64, i64, i64, i64) -> i64
    // A bidi line measures what its layout is wide.
    %tm = llvm.mlir.addressof @t_mixed : !llvm.ptr
    %m3:5 = func.call @measure32(%sans, %tm, %c11) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %l = func.call @lay32(%tm, %c11, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %wo = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ho = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    func.call @text_layout_size(%l, %wo, %ho) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @text_layout_release(%l) : (!llvm.ptr) -> ()
    %lw = llvm.load %wo : !llvm.ptr -> i64
    %v105 = arith.constant 105 : i64
    %e7 = func.call @t_expect_eq(%e6, %m3#1, %v105, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %lw, %v105, %c8) : (i64, i64, i64, i64) -> i64
    // Invalid: a paragraph separator, a face past the faces, px 0.
    %tn = llvm.mlir.addressof @t_nl : !llvm.ptr
    %m4:5 = func.call @measure32(%sans, %tn, %c3) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %m5:5 = func.call @measure32(%nface, %tw, %c11) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %r6 = func.call @text_measure(%sans, %c0, %tw, %c11, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e9 = func.call @t_expect_eq(%e8, %m4#0, %einval, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %m5#0, %einval, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %r6, %einval, %c11) : (i64, i64, i64, i64) -> i64
    return %e11 : i64
  }

  // text_ellipsize(FACE_SANS, 32, t, n, max, buf, cap).
  func.func private @ell32(%t: !llvm.ptr, %n: i64, %max: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %sans = layout.constant @FACE_SANS
    %r = func.call @text_ellipsize(%sans, %c32, %t, %n, %max, %buf, %cap) : (i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // rc == n and buf[0, n) == want: acc or code.
  func.func private @ell_is(%acc: i64, %rc: i64, %buf: !llvm.ptr, %want: !llvm.ptr, %n: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %len = arith.cmpi eq, %rc, %n : i64
    %r = scf.if %len -> (i64) {
      %m = llvm.call @memcmp(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %m64 = arith.extsi %m : i32 to i64
      %same = arith.cmpi eq, %m64, %c0 : i64
      %v = func.call @t_expect(%acc, %same, %code) : (i64, i1, i64) -> i64
      scf.yield %v : i64
    } else {
      %f = arith.constant false
      %v = func.call @t_expect(%acc, %f, %code) : (i64, i1, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The contract of text_ellipsize(t, n, max) for a text wider than max:
  // a prefix of t ending at a grapheme boundary, then U+2026, measuring at
  // most max, while the prefix one grapheme longer with U+2026 does not.
  func.func private @ell_contract(%acc: i64, %t: !llvm.ptr, %n: i64, %max: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %e0 = arith.constant 0xE2 : i8
    %e1 = arith.constant 0x80 : i8
    %e2 = arith.constant 0xA6 : i8
    %sans = layout.constant @FACE_SANS
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %nxt = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %rc = func.call @ell32(%t, %n, %max, %buf, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %n3 = arith.addi %n, %c3 : i64
    %r0 = arith.cmpi sge, %rc, %c3 : i64
    %r1 = arith.cmpi slt, %rc, %n3 : i64
    %shape = arith.andi %r0, %r1 : i1
    %ok = scf.if %shape -> (i1) {
      %cut = arith.subi %rc, %c3 : i64
      // The ellipsis, the prefix.
      %q0 = llvm.getelementptr %buf[%cut] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %b0 = llvm.load %q0 : !llvm.ptr -> i8
      %b1 = llvm.load %q1 : !llvm.ptr -> i8
      %b2 = llvm.load %q2 : !llvm.ptr -> i8
      %k0 = arith.cmpi eq, %b0, %e0 : i8
      %k1 = arith.cmpi eq, %b1, %e1 : i8
      %k2 = arith.cmpi eq, %b2, %e2 : i8
      %m = llvm.call @memcmp(%buf, %t, %cut) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %m0 = arith.constant 0 : i32
      %k3 = arith.cmpi eq, %m, %m0 : i32
      // cut is a grapheme boundary: the walk from 0 lands on it.
      %at = scf.while (%g = %c0) : (i64) -> i64 {
        %lt = arith.cmpi slt, %g, %cut : i64
        scf.condition(%lt) %g : i64
      } do {
      ^bb0(%g: i64):
        %g1 = func.call @gc_next(%t, %n, %g) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %g1 : i64
      }
      %k4 = arith.cmpi eq, %at, %cut : i64
      // It fits; one grapheme more does not.
      %ms:5 = func.call @measure32(%sans, %buf, %rc) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
      %k5a = arith.cmpi eq, %ms#0, %c0 : i64
      %k5b = arith.cmpi sle, %ms#1, %max : i64
      %k5 = arith.andi %k5a, %k5b : i1
      %more = func.call @gc_next(%t, %n, %cut) : (!llvm.ptr, i64, i64) -> i64
      %cp1 = llvm.call @memcpy(%nxt, %t, %more) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %nt = llvm.getelementptr %nxt[%more] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp2 = llvm.call @memcpy(%nt, %q0, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %nn = arith.addi %more, %c3 : i64
      %mn:5 = func.call @measure32(%sans, %nxt, %nn) : (i64, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
      %k6 = arith.cmpi sgt, %mn#1, %max : i64
      %k01 = arith.andi %k0, %k1 : i1
      %k23 = arith.andi %k2, %k3 : i1
      %k45 = arith.andi %k4, %k5 : i1
      %k0123 = arith.andi %k01, %k23 : i1
      %k456 = arith.andi %k45, %k6 : i1
      %all = arith.andi %k0123, %k456 : i1
      scf.yield %all : i1
    } else {
      scf.yield %false : i1
    }
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_text_ellipsize() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c64 = arith.constant 64 : i64
    %enospc = arith.constant -28 : i64
    %v37 = arith.constant 37 : i64
    %v50 = arith.constant 50 : i64
    %v54 = arith.constant 54 : i64
    %v60 = arith.constant 60 : i64
    %v100 = arith.constant 100 : i64
    %v200 = arith.constant 200 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %tw = llvm.mlir.addressof @t_wrap : !llvm.ptr
    %r1 = func.call @ell32(%tw, %c11, %v200, %buf, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e1 = func.call @ell_is(%c0, %r1, %buf, %tw, %c11, %c1) : (i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r2 = func.call @ell32(%tw, %c11, %v100, %buf, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %wab = llvm.mlir.addressof @t_ell_ab : !llvm.ptr
    %e2 = func.call @ell_is(%e1, %r2, %buf, %wab, %c8, %c2) : (i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r3 = func.call @ell32(%tw, %c11, %v37, %buf, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %wa = llvm.mlir.addressof @t_ell_ab : !llvm.ptr
    %e3a = func.call @t_expect_eq(%e2, %r3, %c4, %c3) : (i64, i64, i64, i64) -> i64
    // "a…": the first byte and the ellipsis of "aaa b…".
    %b0 = llvm.load %buf : !llvm.ptr -> i8
    %a8 = arith.constant 97 : i8
    %ka = arith.cmpi eq, %b0, %a8 : i8
    %tail = llvm.getelementptr %buf[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wtail = llvm.getelementptr %wa[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mt = llvm.call @memcmp(%tail, %wtail, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %kt = arith.cmpi eq, %mt, %z32 : i32
    %kat = arith.andi %ka, %kt : i1
    %e3 = func.call @t_expect(%e3a, %kat, %c3) : (i64, i1, i64) -> i64
    %r4 = func.call @ell32(%tw, %c11, %c18, %buf, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %r4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @ell32(%tw, %c11, %v100, %buf, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %r5, %enospc, %c5) : (i64, i64, i64, i64) -> i64
    // Marks stay with their bases.
    %tc = llvm.mlir.addressof @t_comb4 : !llvm.ptr
    %r6 = func.call @ell32(%tc, %c12, %v54, %buf, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %wc = llvm.mlir.addressof @t_ell_c : !llvm.ptr
    %e6 = func.call @ell_is(%e5, %r6, %buf, %wc, %c9, %c6) : (i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Right-to-left texts with points and joining.
    %th = llvm.mlir.addressof @t_hebp : !llvm.ptr
    %e7 = func.call @ell_contract(%e6, %th, %c14, %v50, %c7) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %ta = llvm.mlir.addressof @t_arab : !llvm.ptr
    %e8 = func.call @ell_contract(%e7, %ta, %c19, %v60, %c8) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    return %e8 : i64
  }

  // Recording callback: rec = {calls, key, dx} of the last call.
  func.func @text_test_pen(%rec: !llvm.ptr, %key: i64, %m: !llvm.ptr, %x: i64, %y: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = llvm.load %rec : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %rec : i64, !llvm.ptr
    %p1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %key, %p1 : i64, !llvm.ptr
    llvm.store %x, %p2 : i64, !llvm.ptr
    return
  }

  func.func @test_text_glyph_pens() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %u1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sans = layout.constant @FACE_SANS
    %t = llvm.mlir.addressof @t_aa : !llvm.ptr
    %l = func.call @text_layout_new(%t, %c2, %sans, %c16, %c0, %c0, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %l, %null : !llvm.ptr
    cf.cond_br %ok, ^go, ^fail
  ^fail:
    return %c1 : i64
  ^go:
    %rec = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %rec : i64, !llvm.ptr
    %fn = work.fn_addr @text_test_pen
    %rc = func.call @text_layout_glyphs(%l, %c0, %c0, %null, %c0, %fn, %rec) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %calls = llvm.load %rec : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %key = llvm.load %p1 : !llvm.ptr -> i64
    %dx = llvm.load %p2 : !llvm.ptr -> i64
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %want = func.call @glyph_key(%f, %c1, %c16, %u1000, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %rc, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %calls, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %key, %want, %c4) : (i64, i64, i64, i64) -> i64
    %c5 = arith.constant 5 : i64
    %e4 = func.call @t_expect_eq(%e3, %dx, %c11, %c5) : (i64, i64, i64, i64) -> i64
    func.call @text_layout_release(%l) : (!llvm.ptr) -> ()
    return %e4 : i64
  }
}
