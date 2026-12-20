// Outline fonts (guest/render/font.mlir) on the embedded fonts; expected
// values read from the committed subsets with fontTools 4.60.1
// (tools/font_subset.sh's version: TTFont(...).getBestCmap(),
// getGlyphOrder(), ['hmtx'], ['glyf']):
//   - parsing: a non-font is rejected, and so is a font under an id with
//     no generated glyph-index table (12, @FONT_EMBEDDED); font_get opens
//     the 12 embedded fonts and nothing past them; Geist (font 0:
//     unitsPerEm 1000, 974 glyphs, a format 4 cmap), Noto Sans Math (font
//     10: a format 12 cmap only) and Noto Sans CJK SC (font 11: unitsPerEm
//     1000);
//   - faces: font_face_id gives each face's chain (FACE_MONO's first font
//     is Geist Mono, 2; FACE_SANS_SEMIBOLD's second Noto Sans SemiBold, 4;
//     every chain ends in Noto Sans CJK SC, 11) and -EINVAL past a face's
//     chain or the faces;
//   - cmap (the generated three-stage table, r0-gen tables): 'A' -> 1
//     (advance 668) in Geist, U+05D0 -> 1 in Noto Sans Hebrew (font 5),
//     the supplementary U+1D538 -> 1 in Noto Sans Math (format 12), U+6F22
//     -> 0 in Geist and 1841 in Noto Sans CJK, U+AC00 -> 1385 (advance
//     920); code points past U+10FFFF -> 0;
//   - hmtx: CJK glyph 2200 is past numberOfHMetrics (2181): advance 1000
//     (the last long metric) and lsb 163 from the leftSideBearing array;
//   - extents of Geist's 'A' (HarfBuzz's): x bearing = lsb 20, y bearing =
//     yMax 710, width 648 - 20, height 0 - 710;
//   - loca: Geist's space (glyph 737) has an empty record, glyph 974 none.
// Returns 0 or the number of the first failed check.
module {
  llvm.mlir.global internal constant @s_junk("AB")
  func.func private @font_open(!llvm.ptr, i64, i64) -> !llvm.ptr
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @font_face_id(i64, i64) -> i64
  func.func private @font_glyph_index(!llvm.ptr, i64) -> i64
  func.func private @font_advance(!llvm.ptr, i64) -> i64
  func.func private @font_lsb(!llvm.ptr, i64) -> i64
  func.func private @font_glyph_data(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @font_glyph_extents(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @gid(%f: !llvm.ptr, %cp: i64) -> i64 {
    %g = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
    return %g : i64
  }

  func.func @test_font_parse() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.mlir.addressof @s_junk : !llvm.ptr
    %junk = func.call @font_open(%s, %c2, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %jnull = llvm.icmp "eq" %junk, %null : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %jnull, %c1) : (i64, i1, i64) -> i64
    // Faces.
    %fmono = layout.constant @FACE_MONO
    %fsemi = layout.constant @FACE_SANS_SEMIBOLD
    %fsans = layout.constant @FACE_SANS
    %nface = layout.constant @FACE_COUNT
    %nk = layout.constant @FACE_CHAIN_LEN
    %klast = arith.subi %nk, %c1 : i64
    %id_m = func.call @font_face_id(%fmono, %c0) : (i64, i64) -> i64
    %id_s = func.call @font_face_id(%fsemi, %c1) : (i64, i64) -> i64
    %id_c = func.call @font_face_id(%fsans, %klast) : (i64, i64) -> i64
    %id_x = func.call @font_face_id(%fsans, %nk) : (i64, i64) -> i64
    %id_y = func.call @font_face_id(%nface, %c0) : (i64, i64) -> i64
    %v2f = layout.constant @FONT_GEIST_MONO
    %v4f = layout.constant @FONT_NOTO_SANS_SEMIBOLD
    %v11f = layout.constant @FONT_NOTO_CJK
    %einval = arith.constant -22 : i64
    %fa = arith.cmpi eq, %id_m, %v2f : i64
    %fb = arith.cmpi eq, %id_s, %v4f : i64
    %fc = arith.cmpi eq, %id_c, %v11f : i64
    %fd = arith.cmpi eq, %id_x, %einval : i64
    %fe = arith.cmpi eq, %id_y, %einval : i64
    %fab = arith.andi %fa, %fb : i1
    %fcd = arith.andi %fc, %fd : i1
    %fabcd = arith.andi %fab, %fcd : i1
    %faces = arith.andi %fabcd, %fe : i1
    %e2 = func.call @t_expect(%e1, %faces, %c2) : (i64, i1, i64) -> i64
    %nf = layout.constant @FONT_EMBEDDED
    %idheb = layout.constant @FONT_NOTO_HEBREW
    %idmath = layout.constant @FONT_NOTO_MATH
    %f0 = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %f1 = func.call @font_get(%v11f) : (i64) -> !llvm.ptr
    %f2 = func.call @font_get(%nf) : (i64) -> !llvm.ptr
    %fh = func.call @font_get(%idheb) : (i64) -> !llvm.ptr
    %fm = func.call @font_get(%idmath) : (i64) -> !llvm.ptr
    %okh = llvm.icmp "ne" %fh, %null : !llvm.ptr
    %okm = llvm.icmp "ne" %fm, %null : !llvm.ptr
    %ok0 = llvm.icmp "ne" %f0, %null : !llvm.ptr
    %ok1 = llvm.icmp "ne" %f1, %null : !llvm.ptr
    %no2 = llvm.icmp "eq" %f2, %null : !llvm.ptr
    %ok01 = arith.andi %ok0, %ok1 : i1
    %okhm = arith.andi %okh, %okm : i1
    %ok012 = arith.andi %ok01, %no2 : i1
    %ok = arith.andi %ok012, %okhm : i1
    %e3 = func.call @t_expect(%e2, %ok, %c3) : (i64, i1, i64) -> i64
    cf.cond_br %ok, ^fonts, ^done(%e3 : i64)
  ^fonts:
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
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %u0 = layout.load %f0, @font::@upem : !llvm.ptr -> i64
    %u1 = layout.load %f1, @font::@upem : !llvm.ptr -> i64
    %ng0 = layout.load %f0, @font::@glyphs : !llvm.ptr -> i64
    // Font 0's data under id 12: no glyph-index table, rejected.
    %d0 = layout.load %f0, @font::@data : !llvm.ptr -> !llvm.ptr
    %l0 = layout.load %f0, @font::@len : !llvm.ptr -> i64
    %f2b = func.call @font_open(%d0, %l0, %nf) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %no2b = llvm.icmp "eq" %f2b, %null : !llvm.ptr
    %past = arith.constant 0x110000 : i64
    %gpast = func.call @gid(%f0, %past) : (!llvm.ptr, i64) -> i64
    %i0 = layout.load %f0, @font::@id : !llvm.ptr -> i64
    %i1 = layout.load %f1, @font::@id : !llvm.ptr -> i64
    %v1000 = arith.constant 1000 : i64
    %v974 = arith.constant 974 : i64
    %e4 = func.call @t_expect_eq(%e3, %u0, %v1000, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %u1, %v1000, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %ng0, %v974, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect(%e6, %no2b, %c7) : (i64, i1, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %gpast, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %i01 = arith.addi %i0, %i1 : i64
    %e9 = func.call @t_expect_eq(%e8, %i01, %v11f, %c9) : (i64, i64, i64, i64) -> i64
    // cmap and hmtx.
    %ch_a = arith.constant 65 : i64
    %alef = arith.constant 0x5D0 : i64
    %dsa = arith.constant 0x1D538 : i64
    %han = arith.constant 0x6F22 : i64
    %ga = arith.constant 0xAC00 : i64
    %gA = func.call @gid(%f0, %ch_a) : (!llvm.ptr, i64) -> i64
    %gal = func.call @gid(%fh, %alef) : (!llvm.ptr, i64) -> i64
    %gds = func.call @gid(%fm, %dsa) : (!llvm.ptr, i64) -> i64
    %gh0 = func.call @gid(%f0, %han) : (!llvm.ptr, i64) -> i64
    %gh1 = func.call @gid(%f1, %han) : (!llvm.ptr, i64) -> i64
    %gga = func.call @gid(%f1, %ga) : (!llvm.ptr, i64) -> i64
    %v34 = arith.constant 1 : i64
    %v846 = arith.constant 1 : i64
    %v1357 = arith.constant 1 : i64
    %v1841 = arith.constant 1841 : i64
    %v1385 = arith.constant 1385 : i64
    %e10 = func.call @t_expect_eq(%e9, %gA, %v34, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %gal, %v846, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %gds, %v1357, %c12) : (i64, i64, i64, i64) -> i64
    %e13 = func.call @t_expect_eq(%e12, %gh0, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %gh1, %v1841, %c14) : (i64, i64, i64, i64) -> i64
    %e15 = func.call @t_expect_eq(%e14, %gga, %v1385, %c15) : (i64, i64, i64, i64) -> i64
    %aA = func.call @font_advance(%f0, %gA) : (!llvm.ptr, i64) -> i64
    %aga = func.call @font_advance(%f1, %gga) : (!llvm.ptr, i64) -> i64
    %g2200 = arith.constant 2200 : i64
    %a2200 = func.call @font_advance(%f1, %g2200) : (!llvm.ptr, i64) -> i64
    %l2200 = func.call @font_lsb(%f1, %g2200) : (!llvm.ptr, i64) -> i64
    %v1401 = arith.constant 668 : i64
    %v920 = arith.constant 920 : i64
    %v163 = arith.constant 163 : i64
    %e16 = func.call @t_expect_eq(%e15, %aA, %v1401, %c16) : (i64, i64, i64, i64) -> i64
    %e17 = func.call @t_expect_eq(%e16, %aga, %v920, %c17) : (i64, i64, i64, i64) -> i64
    %e18 = func.call @t_expect_eq(%e17, %a2200, %v1000, %c18) : (i64, i64, i64, i64) -> i64
    %e19 = func.call @t_expect_eq(%e18, %l2200, %v163, %c19) : (i64, i64, i64, i64) -> i64
    // Extents of 'A'.
    %ex = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @font_glyph_extents(%f0, %gA, %ex) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %x1p = llvm.getelementptr %ex[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x2p = llvm.getelementptr %ex[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x3p = llvm.getelementptr %ex[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %xb = llvm.load %ex : !llvm.ptr -> i64
    %yb = llvm.load %x1p : !llvm.ptr -> i64
    %xw = llvm.load %x2p : !llvm.ptr -> i64
    %xh = llvm.load %x3p : !llvm.ptr -> i64
    %v1493 = arith.constant 710 : i64
    %v1368 = arith.constant 628 : i64
    %vm1493 = arith.constant -710 : i64
    %t0 = arith.cmpi eq, %rc, %c0 : i64
    %t1 = arith.cmpi eq, %xb, %c20 : i64
    %t2 = arith.cmpi eq, %yb, %v1493 : i64
    %t3 = arith.cmpi eq, %xw, %v1368 : i64
    %t4 = arith.cmpi eq, %xh, %vm1493 : i64
    %t01 = arith.andi %t0, %t1 : i1
    %t23 = arith.andi %t2, %t3 : i1
    %t0123 = arith.andi %t01, %t23 : i1
    %tall = arith.andi %t0123, %t4 : i1
    %e20 = func.call @t_expect(%e19, %tall, %c20) : (i64, i1, i64) -> i64
    // loca.
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %v1000, %lenp : i64, !llvm.ptr
    %g737 = arith.constant 737 : i64
    %sp = func.call @font_glyph_data(%f0, %g737, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %sl = llvm.load %lenp : !llvm.ptr -> i64
    %spok = llvm.icmp "ne" %sp, %null : !llvm.ptr
    %sl0 = arith.cmpi eq, %sl, %c0 : i64
    %space = arith.andi %spok, %sl0 : i1
    %e21 = func.call @t_expect(%e20, %space, %c21) : (i64, i1, i64) -> i64
    %np = func.call @font_glyph_data(%f0, %v974, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %np, %null : !llvm.ptr
    %e22 = func.call @t_expect(%e21, %none, %c22) : (i64, i1, i64) -> i64
    cf.br ^done(%e22 : i64)
  ^done(%r: i64):
    return %r : i64
  }
}
