// render/glyphatlas with Geist (font 0).  Glyph sizes at 12 / 1000 pixels
// per unit, from the glyphs' boxes (fontTools 4.60.1 on the committed
// subset): 'A' 8 x 9, 'H' 7 x 9, 'V' 8 x 9, 'x' 7 x 7, 'O' 9 x 10, 'W'
// 11 x 9.
//   - cache, on a 16 x 24 grayscale page (two 12-pixel shelves): 'A' then
//     'H' share shelf 0 (offsets 0, 8), 'V' opens shelf 1 (192), 'x' joins
//     it (200); a cached 'A' is a hit at the same place, and its mask holds
//     the rasterised coverage (byte 50, row 3 column 2, is 198 +- 1, the
//     exact area computed offline); with both shelves full, 'O' evicts the
//     least recently used shelf 1 (shelf 0 was touched by 'A' since) and
//     lands at 192, 'x' then fits beside it (201), while 'A' is still a
//     hit; with 'A' and 'O' pinned (acquired, not released) no shelf can
//     be evicted: 'W' gets -ENOSPC; 'A' at 40 / 1000 (26 pixels wide) is
//     larger than the page: -ENOSPC; space has no pixels (-ENOENT);
//   - pages: the shared pages keep formats and size classes apart: 'A' at
//     16 px per em comes from page 0 (grayscale, stride 512, 11 pixels
//     wide), in R, G, B subpixel format from page 2 (stride 3 * 512, 13
//     pixels wide: the filter's spread), at 48 px from page 1 (stride
//     1024); eviction is local to a page: two 16 x 12 pages both hold 'A'
//     at offset 0; filling the first ('H' at 8, then 'V', which empties
//     its only shelf and lands at 0) moves 'A' there to 8 when it is asked
//     for again, while the second page still has it at 0 (a hit: the same
//     entry).
// test_glyphatlas_concurrent: 94 printable ASCII glyphs at 4 sizes (376
// keys) each acquired 3 times from the iterations of a parallel loop on a
// fresh 1024 x 1024 page (misses rasterised concurrently outside the page
// lock, repeats finding the key pending or ready): every mask (size,
// bearing, coverage bytes) equals the one a serial acquire on another
// fresh page returns, and every key holds one entry.  Bench (best of 3
// fresh pages, the 376 misses as one parallel loop):
//   bench: glyph_atlas misses 376 us <t>
// test_glyphatlas_fill_bench: the 96 characters of a pangram ("Sphinx of
// black quartz, judge my vow!", its capitals, digits and punctuation) at
// 11, 13, 16 and 20 px per em on a fresh 512 x 512
// grayscale page: how much of the page's height its shelves took
//   bench: glyph_atlas fill rows R shelves S
// (all of them must fit without eviction).
// Returns 0 or the number of the first failed check.
module {
  llvm.mlir.global internal constant @fill_text("Sphinx of black quartz, judge my vow! SPHINX OF BLACK QUARTZ, JUDGE MY VOW? 0123456789 (-_.;:') \00")
  llvm.mlir.global internal constant @m_fill("bench: glyph_atlas fill rows \00")
  llvm.mlir.global internal constant @m_shelves(" shelves \00")
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @font_glyph_index(!llvm.ptr, i64) -> i64
  func.func private @glyph_atlas_new(i64, i64, i64, i64) -> !llvm.ptr
  func.func private @glyph_atlas_free(!llvm.ptr)
  func.func private @glyph_atlas_acquire(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @glyph_atlas_release(!llvm.ptr, i64)
  func.func private @glyph_pages_acquire(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @glyph_pages_release(i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_gbench("bench: glyph_atlas misses 376 us \00")
  llvm.mlir.global internal constant @m_gnl("\0A\00")

  // Acquires the glyph of code point cp at num / 1000; returns the mask's
  // page offset from base (or the negative status) and the entry.
  func.func private @get(%a: !llvm.ptr, %f: !llvm.ptr, %cp: i64, %num: i64, %m: !llvm.ptr, %base: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %den = arith.constant 1000 : i64
    %g = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
    %e = func.call @glyph_atlas_acquire(%a, %f, %g, %num, %den, %c0, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %px = layout.load %m, @glyph_mask::@px : !llvm.ptr -> !llvm.ptr
      %pi = llvm.ptrtoint %px : !llvm.ptr to i64
      %o = arith.subi %pi, %base : i64
      scf.yield %o : i64
    } else {
      scf.yield %e : i64
    }
    return %r, %e : i64, i64
  }

  // get at 12 / 1000, then release.
  func.func private @use(%a: !llvm.ptr, %f: !llvm.ptr, %cp: i64, %m: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %num = arith.constant 12 : i64
    %r:2 = func.call @get(%a, %f, %cp, %num, %m, %base) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %ok = arith.cmpi sge, %r#1, %c0 : i64
    scf.if %ok {
      func.call @glyph_atlas_release(%a, %r#1) : (!llvm.ptr, i64) -> ()
    }
    return %r#0 : i64
  }

  // Releases entry e of atlas a when the acquire succeeded (e >= 0).
  func.func private @release_ok(%a: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi sge, %e, %c0 : i64
    scf.if %ok {
      func.call @glyph_atlas_release(%a, %e) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Releases a shared-page handle when the acquire succeeded (h >= 0).
  func.func private @pages_release_ok(%h: i64) {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi sge, %h, %c0 : i64
    scf.if %ok {
      func.call @glyph_pages_release(%h) : (i64) -> ()
    }
    return
  }

  func.func @test_glyphatlas_cache() -> i64 {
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
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c207 = arith.constant 197 : i64
    %c209 = arith.constant 199 : i64
    %num = arith.constant 12 : i64
    %c192 = arith.constant 192 : i64
    %c200 = arith.constant 200 : i64
    %c201 = arith.constant 201 : i64
    %enoent = arith.constant -2 : i64
    %enospc = arith.constant -28 : i64
    %ch_a = arith.constant 65 : i64
    %ch_h = arith.constant 72 : i64
    %ch_m = arith.constant 86 : i64
    %ch_w = arith.constant 87 : i64
    %ch_o = arith.constant 79 : i64
    %ch_x = arith.constant 120 : i64
    %ch_sp = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %a = func.call @glyph_atlas_new(%c16, %c24, %c8, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %fok = llvm.icmp "ne" %f, %null : !llvm.ptr
    %aok = llvm.icmp "ne" %a, %null : !llvm.ptr
    %ok = arith.andi %fok, %aok : i1
    %e1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %ok, ^run, ^out(%e1 : i64)
  ^run:
    // The page base: 'A' goes first, at offset 0.  Without it there is no
    // mask to look at: check 2 fails.
    %first:2 = func.call @get(%a, %f, %ch_a, %num, %m, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %got = arith.cmpi sge, %first#1, %c0 : i64
    cf.cond_br %got, ^cached, ^nofirst
  ^nofirst:
    func.call @glyph_atlas_free(%a) : (!llvm.ptr) -> ()
    cf.br ^out(%c2 : i64)
  ^cached:
    func.call @glyph_atlas_release(%a, %first#1) : (!llvm.ptr, i64) -> ()
    %pg = layout.load %m, @glyph_mask::@px : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %pg[%c50] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b8 = llvm.load %bp : !llvm.ptr -> i8
    %bv = arith.extui %b8 : i8 to i64
    %blo = arith.cmpi sge, %bv, %c207 : i64
    %bhi = arith.cmpi sle, %bv, %c209 : i64
    %bok = arith.andi %blo, %bhi : i1
    %e2 = func.call @t_expect(%e1, %bok, %c2) : (i64, i1, i64) -> i64
    %oh = func.call @use(%a, %f, %ch_h, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %om = func.call @use(%a, %f, %ch_m, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %oa = func.call @use(%a, %f, %ch_a, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ox = func.call @use(%a, %f, %ch_x, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %oh, %c8, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %om, %c192, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %oa, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %ox, %c200, %c6) : (i64, i64, i64, i64) -> i64
    // Touch shelf 0, then evict the least recently used shelf 1.
    %oa2 = func.call @use(%a, %f, %ch_a, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %oo = func.call @use(%a, %f, %ch_o, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ox2 = func.call @use(%a, %f, %ch_x, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %oa3 = func.call @use(%a, %f, %ch_a, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %oa2, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %oo, %c192, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %ox2, %c201, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %oa3, %c0, %c10) : (i64, i64, i64, i64) -> i64
    // Both shelves pinned.
    %pa:2 = func.call @get(%a, %f, %ch_a, %num, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %po:2 = func.call @get(%a, %f, %ch_o, %num, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %ow = func.call @use(%a, %f, %ch_w, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @release_ok(%a, %pa#1) : (!llvm.ptr, i64) -> ()
    func.call @release_ok(%a, %po#1) : (!llvm.ptr, i64) -> ()
    %e11 = func.call @t_expect_eq(%e10, %po#0, %c192, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %ow, %enospc, %c12) : (i64, i64, i64, i64) -> i64
    %big:2 = func.call @get(%a, %f, %ch_a, %c40, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %e13 = func.call @t_expect_eq(%e12, %big#1, %enospc, %c13) : (i64, i64, i64, i64) -> i64
    %sp = func.call @use(%a, %f, %ch_sp, %m, %first#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %sp, %enoent, %c14) : (i64, i64, i64, i64) -> i64
    func.call @glyph_atlas_free(%a) : (!llvm.ptr) -> ()
    cf.br ^out(%e14 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @test_glyphatlas_pages() -> i64 {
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
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %s512 = arith.constant 512 : i64
    %s1024 = arith.constant 1024 : i64
    %s1536 = arith.constant 1536 : i64
    %ch_a = arith.constant 65 : i64
    %ch_h = arith.constant 72 : i64
    %ch_m = arith.constant 86 : i64
    %num = arith.constant 12 : i64
    %m = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    // Zero, so the fields read after a failed acquire are defined (and
    // fail their checks).
    %z6 = llvm.mlir.zero : !llvm.array<6 x i64>
    llvm.store %z6, %m : !llvm.array<6 x i64>, !llvm.ptr
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    // Shared pages by format and size class.
    %h0 = func.call @glyph_pages_acquire(%f, %c1, %c16, %c0, %c0, %m) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %st0 = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
    %w0 = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
    %h1 = func.call @glyph_pages_acquire(%f, %c1, %c16, %c0, %c1, %m) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %st1 = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
    %w1 = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
    %h2 = func.call @glyph_pages_acquire(%f, %c1, %c48, %c0, %c0, %m) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %st2 = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
    %p0 = arith.shrsi %h0, %c32 : i64
    %p1 = arith.shrsi %h1, %c32 : i64
    %p2 = arith.shrsi %h2, %c32 : i64
    %e1 = func.call @t_expect_eq(%c0, %p0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %st0, %s512, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %w0, %c11, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %p1, %c2, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %st1, %s1536, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %w1, %c13, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %p2, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %st2, %s1024, %c8) : (i64, i64, i64, i64) -> i64
    func.call @pages_release_ok(%h0) : (i64) -> ()
    func.call @pages_release_ok(%h1) : (i64) -> ()
    func.call @pages_release_ok(%h2) : (i64) -> ()
    // Eviction stays in the page that is full.
    %pa = func.call @glyph_atlas_new(%c16, %c12, %c8, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %pb = func.call @glyph_atlas_new(%c16, %c12, %c8, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ka = llvm.icmp "ne" %pa, %null : !llvm.ptr
    %kb = llvm.icmp "ne" %pb, %null : !llvm.ptr
    %kab = arith.andi %ka, %kb : i1
    cf.cond_br %kab, ^evict, ^nopages
  ^nopages:
    scf.if %ka {
      func.call @glyph_atlas_free(%pa) : (!llvm.ptr) -> ()
    }
    scf.if %kb {
      func.call @glyph_atlas_free(%pb) : (!llvm.ptr) -> ()
    }
    %e9n = func.call @t_expect(%e8, %kab, %c9) : (i64, i1, i64) -> i64
    return %e9n : i64
  ^evict:
    %fa:2 = func.call @get(%pa, %f, %ch_a, %num, %m, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    func.call @release_ok(%pa, %fa#1) : (!llvm.ptr, i64) -> ()
    %fb:2 = func.call @get(%pb, %f, %ch_a, %num, %m, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    func.call @release_ok(%pb, %fb#1) : (!llvm.ptr, i64) -> ()
    %oh = func.call @use(%pa, %f, %ch_h, %m, %fa#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %om = func.call @use(%pa, %f, %ch_m, %m, %fa#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %oa = func.call @use(%pa, %f, %ch_a, %m, %fa#0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ob:2 = func.call @get(%pb, %f, %ch_a, %num, %m, %fb#0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
    func.call @release_ok(%pb, %ob#1) : (!llvm.ptr, i64) -> ()
    %e9 = func.call @t_expect_eq(%e8, %oh, %c8, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %om, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %oa, %c8, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %ob#0, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %e13 = func.call @t_expect_eq(%e12, %ob#1, %fb#1, %c13) : (i64, i64, i64, i64) -> i64
    func.call @glyph_atlas_free(%pa) : (!llvm.ptr) -> ()
    func.call @glyph_atlas_free(%pb) : (!llvm.ptr) -> ()
    return %e13 : i64
  }
  // Key k (0 .. 375) of the concurrent test: code point 33 + k % 94 at
  // 24, 32, 40 or 48 / 2048 pixels per unit.
  func.func private @ckey(%f: !llvm.ptr, %k: i64) -> (i64, i64) {
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c33 = arith.constant 33 : i64
    %c94 = arith.constant 94 : i64
    %cp0 = arith.remui %k, %c94 : i64
    %cp = arith.addi %cp0, %c33 : i64
    %sz = arith.divui %k, %c94 : i64
    %s8 = arith.muli %sz, %c8 : i64
    %num = arith.addi %s8, %c24 : i64
    %g = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
    return %g, %num : i64, i64
  }

  // FNV-1a over the mask's size, bearing and coverage bytes (bpp 1), or
  // the negative acquire status; the mask is released.
  func.func private @mask_hash(%a: !llvm.ptr, %f: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %den = arith.constant 2048 : i64
    %prime = arith.constant 1099511628211 : i64
    %basis = arith.constant -3750763034362895579 : i64
    %m = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %g, %num = func.call @ckey(%f, %k) : (!llvm.ptr, i64) -> (i64, i64)
    %e = func.call @glyph_atlas_acquire(%a, %f, %g, %num, %den, %c0, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %px = layout.load %m, @glyph_mask::@px : !llvm.ptr -> !llvm.ptr
      %st = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
      %w = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
      %h = layout.load %m, @glyph_mask::@h : !llvm.ptr -> i64
      %l = layout.load %m, @glyph_mask::@left : !llvm.ptr -> i64
      %t = layout.load %m, @glyph_mask::@top : !llvm.ptr -> i64
      %h0 = arith.xori %basis, %w : i64
      %h1 = arith.muli %h0, %prime : i64
      %h2 = arith.xori %h1, %h : i64
      %h3 = arith.muli %h2, %prime : i64
      %h4 = arith.xori %h3, %l : i64
      %h5 = arith.muli %h4, %prime : i64
      %h6 = arith.xori %h5, %t : i64
      %h7 = arith.muli %h6, %prime : i64
      %hv = scf.for %y = %c0 to %h step %c1 iter_args(%acc = %h7) -> (i64) : i64 {
        %ro = arith.muli %y, %st : i64
        %hr = scf.for %x = %c0 to %w step %c1 iter_args(%a2 = %acc) -> (i64) : i64 {
          %o = arith.addi %ro, %x : i64
          %p = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %p : !llvm.ptr -> i8
          %v64 = arith.extui %v : i8 to i64
          %x1 = arith.xori %a2, %v64 : i64
          %x2 = arith.muli %x1, %prime : i64
          scf.yield %x2 : i64
        }
        scf.yield %hr : i64
      }
      func.call @glyph_atlas_release(%a, %e) : (!llvm.ptr, i64) -> ()
      %pos = arith.constant 9223372036854775807 : i64
      %hp = arith.andi %hv, %pos : i64
      scf.yield %hp : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @test_glyphatlas_concurrent() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %nk = arith.constant 376 : i64
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %nreq = arith.muli %nk, %c3 : i64
    %hb = arith.muli %nreq, %c8 : i64
    %hs = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %rs = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    // Bench: fresh pages, the 376 misses as one parallel loop.
    %best = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bt = %c0) -> (i64) : i64 {
      %pg = func.call @glyph_atlas_new(%c1024, %c1024, %c1024, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      work.parallel_for %c0 to %nk {
      ^bb0(%k: i64):
        %h = func.call @mask_hash(%pg, %f, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        work.parallel_yield
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      func.call @glyph_atlas_free(%pg) : (!llvm.ptr) -> ()
      %dt = arith.subi %t1, %t0 : i64
      %first = arith.cmpi eq, %rep, %c0 : i64
      %mn = arith.minui %bt, %dt : i64
      %nb = arith.select %first, %dt, %mn : i64
      scf.yield %nb : i64
    }
    // Concurrent: each key 3 times, interleaved over the loop.
    %pa = func.call @glyph_atlas_new(%c1024, %c1024, %c1024, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    work.parallel_for %c0 to %nreq {
    ^bb0(%i: i64):
      %k = arith.remui %i, %nk : i64
      %h = func.call @mask_hash(%pa, %f, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %h, %p : i64, !llvm.ptr
      work.parallel_yield
    }
    // Serial reference on a fresh page.
    %pb = func.call @glyph_atlas_new(%c1024, %c1024, %c1024, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    scf.for %k = %c0 to %nk step %c1 : i64 {
      %h = func.call @mask_hash(%pb, %f, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %rs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %h, %p : i64, !llvm.ptr
    }
    %bad = scf.for %i = %c0 to %nreq step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k = arith.remui %i, %nk : i64
      %p = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.getelementptr %rs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %w = llvm.load %q : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %v, %w : i64
      %neg = arith.cmpi slt, %w, %c0 : i64
      %b = arith.ori %ne, %neg : i1
      %b64 = arith.extui %b : i1 to i64
      %a2 = arith.addi %acc, %b64 : i64
      scf.yield %a2 : i64
    }
    %e1 = func.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // One entry per key: the page's free list lost exactly 376 entries.
    %fr0 = layout.load %pa, @glyph_atlas::@free : !llvm.ptr -> i64
    %entries = layout.load %pa, @glyph_atlas::@entries : !llvm.ptr -> !llvm.ptr
    %nfree:2 = scf.while (%i = %fr0, %cnt = %c0) : (i64, i64) -> (i64, i64) {
      %live = arith.cmpi sge, %i, %c0 : i64
      scf.condition(%live) %i, %cnt : i64, i64
    } do {
    ^bb0(%i: i64, %cnt: i64):
      %esz = layout.size @glyph_entry
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %entries[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nx = layout.load %e, @glyph_entry::@snext : !llvm.ptr -> i64
      %c2n = arith.addi %cnt, %c1 : i64
      scf.yield %nx, %c2n : i64, i64
    }
    %taken = arith.subi %c1024, %nfree#1 : i64
    %e2 = func.call @t_expect_eq(%e1, %taken, %nk, %c2) : (i64, i64, i64, i64) -> i64
    %mb = llvm.mlir.addressof @m_gbench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %us = arith.divui %best, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_gnl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    func.call @glyph_atlas_free(%pa) : (!llvm.ptr) -> ()
    func.call @glyph_atlas_free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    llvm.call @free(%rs) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  func.func @test_glyphatlas_fill_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c512 = arith.constant 512 : i64
    %c4096 = arith.constant 4096 : i64
    %c96 = arith.constant 96 : i64
    %den = arith.constant 1000 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sizes = arith.constant 4 : i64
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %a = func.call @glyph_atlas_new(%c512, %c512, %c4096, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %a, %null : !llvm.ptr
    cf.cond_br %ok, ^go, ^fail
  ^fail:
    return %c1 : i64
  ^go:
    %m = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %t = llvm.mlir.addressof @fill_text : !llvm.ptr
    %bad = scf.for %si = %c0 to %sizes step %c1 iter_args(%b0 = %c0) -> (i64) : i64 {
      // 11, 13, 16, 20.
      %c11 = arith.constant 11 : i64
      %c13 = arith.constant 13 : i64
      %c16 = arith.constant 16 : i64
      %c20 = arith.constant 20 : i64
      %is0 = arith.cmpi eq, %si, %c0 : i64
      %is1 = arith.cmpi eq, %si, %c1 : i64
      %c2 = arith.constant 2 : i64
      %is2 = arith.cmpi eq, %si, %c2 : i64
      %s23 = arith.select %is2, %c16, %c20 : i64
      %s123 = arith.select %is1, %c13, %s23 : i64
      %num = arith.select %is0, %c11, %s123 : i64
      %bs = scf.for %k = %c0 to %c96 step %c1 iter_args(%b1 = %b0) -> (i64) : i64 {
        %pc = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch8 = llvm.load %pc : !llvm.ptr -> i8
        %ch = arith.extui %ch8 : i8 to i64
        %g = func.call @font_glyph_index(%f, %ch) : (!llvm.ptr, i64) -> i64
        %e = func.call @glyph_atlas_acquire(%a, %f, %g, %num, %den, %c0, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
        %got = arith.cmpi sge, %e, %c0 : i64
        scf.if %got {
          func.call @glyph_atlas_release(%a, %e) : (!llvm.ptr, i64) -> ()
        }
        // A space (no pixels) is fine; anything else is a failure.
        %sp = arith.cmpi eq, %e, %enoent : i64
        %fine = arith.ori %got, %sp : i1
        %one = arith.extui %fine : i1 to i64
        %nb = arith.subi %c1, %one : i64
        %b2 = arith.addi %b1, %nb : i64
        scf.yield %b2 : i64
      }
      scf.yield %bs : i64
    }
    %rows = layout.load %a, @glyph_atlas::@next_y : !llvm.ptr -> i64
    %ns = layout.load %a, @glyph_atlas::@nshelves : !llvm.ptr -> i64
    %mf = llvm.mlir.addressof @m_fill : !llvm.ptr
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    llvm.call @putu64(%rows) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_shelves : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ns) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_gnl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    func.call @glyph_atlas_free(%a) : (!llvm.ptr) -> ()
    %r = func.call @t_expect_eq(%c0, %bad, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
}
