// Outline fonts: TrueType parsing, the embedded fonts and the faces.
//
// The fonts are committed subsets (tools/font_subset.sh, all SIL OFL 1.1,
// licences in guest/render/fonts/) embedded by `r0-gen tables` as
// @FONT_TTF_i (@FONT_TTF_i_LEN bytes), i being the font id of
// guest/layout/text.mlir (@FONT_*):
//   0..2  Geist Regular, Geist SemiBold, Geist Mono Regular: Latin,
//         Latin-1, Latin Extended-A, Cyrillic, common combining marks,
//         punctuation and symbols
//   3, 4  Noto Sans Regular / SemiBold: Latin-1, Latin Extended-A, all
//         combining diacritics, Greek, Cyrillic, punctuation, U+FFFD
//   5, 6  Noto Sans Hebrew Regular / SemiBold: Hebrew with points
//   7, 8  Noto Sans Arabic UI Regular / SemiBold: Arabic with joining
//   9     Noto Sans Coptic: the Coptic letters of the Greek block
//   10    Noto Sans Math: the double-struck letters U+1D538..U+1D56B (a
//         format 12 cmap, outside the BMP)
//   11    Noto Sans CJK SC, converted to TrueType outlines: CJK
//         punctuation, kana, a Han and a Hangul sample, fullwidth forms
// A face (@FACE_*) is an ordered fallback chain of @FACE_CHAIN_LEN fonts,
// the font-family list of CSS Fonts 4 section 5 ("font matching") fixed at
// build time; each fallback is in the face's weight where upstream has it
// (CSS weight matching picks the nearest weight, here the same one):
//   FACE_SANS           Geist, Noto Sans, Hebrew, Arabic UI, Coptic,
//                       Math, CJK
//   FACE_SANS_SEMIBOLD  Geist SemiBold, Noto Sans SemiBold, Hebrew
//                       SemiBold, Arabic UI SemiBold, Coptic, Math, CJK
//   FACE_MONO           Geist Mono, Noto Sans, Hebrew, Arabic UI, Coptic,
//                       Math, CJK
//
// Parsing follows the OpenType specification 1.9.1 (Microsoft, "OpenType
// Specification", tables 'head', 'hhea', 'maxp', 'hmtx', 'loca', 'glyf',
// 'GDEF', 'GSUB', 'GPOS'), all big-endian:
//   - the table directory (sfnt version 0x00010000) locates each table;
//     every table used must lie inside the data;
//   - head: unitsPerEm, indexToLocFormat (0: loca holds offset / 2 as u16,
//     1: offsets as u32); maxp: numGlyphs; hhea: ascender, descender,
//     lineGap, numberOfHMetrics;
//   - hmtx: advanceWidth and lsb of glyph g are the u16 / i16 at 4 g and
//     4 g + 2 for g < numberOfHMetrics; later glyphs share the last
//     advance and take their lsb from the leftSideBearing array after the
//     long metrics;
//   - cmap: evaluated at build time.  `r0-gen tables` maps every code
//     point of every embedded font through its Unicode subtable (format 12
//     preferred, else format 4) and emits one three-stage table keyed
//     font << 21 | cp (@FONT_CMAP_S1/S2/S3, shifts @FONT_CMAP_HI/LO), so
//     font_glyph_index is three dependent loads; unmapped -> glyph 0;
//   - loca/glyf: glyph g's record is glyf[loca[g] .. loca[g + 1]); its
//     header holds numberOfContours and the bounding box;
//   - GDEF, GSUB and GPOS are optional; their offset and length are kept
//     for render/otlayout.mlir, which bounds every read by the table's
//     length.
// font_open validates every offset the lookups here rely on, so they never
// read outside the font, and accepts only the ids of the embedded fonts
// (@FONT_EMBEDDED), whose glyph-index tables exist.  Outlines are decoded and
// rasterised by render/glyphoutline.mlir.
//
// The embedded fonts are opened once, on first use, and published with a
// compare-and-swap (the loser of a race frees its copy); they are shared
// by every CPU and never freed.
//
//   font_open(data, len, id) -> font (@font in guest/layout/glyph.mlir;
//       id is its font id, part of every cache key), or null when the data
//       is not a usable TrueType font, id is not an embedded font's or
//       memory is out
//   font_glyph_index(f, cp) -> glyph index of code point cp (0 if unmapped)
//   font_advance(f, g) -> advance width of glyph g in font units
//   font_lsb(f, g) -> left side bearing of glyph g in font units
//   font_glyph_data(f, g, &len) -> glyf record of glyph g and its length
//       (len 0: no outline), or null when g is out of range or its loca
//       entries are inconsistent
//   font_glyph_extents(f, g, e) -> 0, e[0..3] = x bearing (the lsb), y
//       bearing (yMax), width (xMax - xMin), height (yMin - yMax) in font
//       units, HarfBuzz's hb_glyph_extents_t of a 'glyf' glyph (all 0 for
//       a glyph without outline); -EINVAL when g has no valid record
//   font_get(id) -> embedded font id (opened on first use), or null when id
//       is not an embedded font's or memory is out
//   font_face_id(face, k) -> the id of font k (0 <= k < @FACE_CHAIN_LEN)
//       of face's chain | -EINVAL (face or k out of range)
//   font_face_font(face, k) -> font_get(font_face_id(face, k)): null when
//       face or k is out of range or memory is out
// Lookups are O(1).
module {
  llvm.mlir.global external constant @FONT_TTF_0() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_0_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_1() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_1_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_2() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_2_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_3() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_3_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_4() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_4_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_5() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_5_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_6() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_6_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_7() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_7_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_8() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_8_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_9() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_9_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_10() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_10_LEN() : i64
  llvm.mlir.global external constant @FONT_TTF_11() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @FONT_TTF_11_LEN() : i64
  llvm.mlir.global external constant @FONT_CMAP_S1() : !llvm.array<0 x i16>
  llvm.mlir.global external constant @FONT_CMAP_S2() : !llvm.array<0 x i16>
  llvm.mlir.global external constant @FONT_CMAP_S3() : !llvm.array<0 x i16>
  llvm.mlir.global external constant @FONT_CMAP_HI() : i64
  llvm.mlir.global external constant @FONT_CMAP_LO() : i64
  // The opened embedded fonts by id (@FONT_EMBEDDED), published once each.
  llvm.mlir.global internal @text_fonts() {alignment = 8 : i64} : !llvm.array<12 x ptr> {
    %0 = llvm.mlir.zero : !llvm.array<12 x ptr>
    llvm.return %0 : !llvm.array<12 x ptr>
  }
  // The faces' chains, @FACE_CHAIN_LEN font ids per face in @FACE_* order
  // (see the header).
  llvm.mlir.global internal constant @face_chains(dense<[
      0, 3, 5, 7, 9, 10, 11,
      1, 4, 6, 8, 9, 10, 11,
      2, 3, 5, 7, 9, 10, 11]> : tensor<21xi8>) : !llvm.array<21 x i8>
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64

  //===-- big-endian fields ---------------------------------------------===//

  func.func private @u16(%d: !llvm.ptr, %o: i64) -> i64 {
    %p = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be16_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @s16(%d: !llvm.ptr, %o: i64) -> i64 {
    %v = func.call @u16(%d, %o) : (!llvm.ptr, i64) -> i64
    %t = arith.trunci %v : i64 to i16
    %s = arith.extsi %t : i16 to i64
    return %s : i64
  }
  func.func private @u32(%d: !llvm.ptr, %o: i64) -> i64 {
    %p = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be32_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }

  //===-- parsing -------------------------------------------------------===//

  // (offset, length) of the table tagged `tag` (big-endian u32), or
  // (-1, 0) when it is missing or does not lie inside the data.
  func.func private @table(%d: !llvm.ptr, %len: i64, %n: i64, %tag: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%off = %cm1, %ln = %c0) -> (i64, i64) : i64 {
      %ri = arith.muli %i, %c16 : i64
      %rec = arith.addi %ri, %c12 : i64
      %t = func.call @u32(%d, %rec) : (!llvm.ptr, i64) -> i64
      %ofp = arith.addi %rec, %c8 : i64
      %lnp = arith.addi %rec, %c12 : i64
      %o = func.call @u32(%d, %ofp) : (!llvm.ptr, i64) -> i64
      %l = func.call @u32(%d, %lnp) : (!llvm.ptr, i64) -> i64
      %end = arith.addi %o, %l : i64
      %inside = arith.cmpi ule, %end, %len : i64
      %match = arith.cmpi eq, %t, %tag : i64
      %unset = arith.cmpi slt, %off, %c0 : i64
      %m0 = arith.andi %match, %inside : i1
      %take = arith.andi %m0, %unset : i1
      %no = arith.select %take, %o, %off : i64
      %nl = arith.select %take, %l, %ln : i64
      scf.yield %no, %nl : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @font_open(%d: !llvm.ptr, %len: i64, %id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c50 = arith.constant 50 : i64
    %c54 = arith.constant 54 : i64
    %sfnt = arith.constant 65536 : i64
    %t_head = arith.constant 0x68656164 : i64
    %t_hhea = arith.constant 0x68686561 : i64
    %t_hmtx = arith.constant 0x686D7478 : i64
    %t_maxp = arith.constant 0x6D617870 : i64
    %t_loca = arith.constant 0x6C6F6361 : i64
    %t_glyf = arith.constant 0x676C7966 : i64
    %t_gdef = arith.constant 0x47444546 : i64
    %t_gsub = arith.constant 0x47535542 : i64
    %t_gpos = arith.constant 0x47504F53 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %big = arith.cmpi uge, %len, %c12 : i64
    cf.cond_br %big, ^hdr, ^fail
  ^hdr:
    %ver = func.call @u32(%d, %c0) : (!llvm.ptr, i64) -> i64
    %nt = func.call @u16(%d, %c4) : (!llvm.ptr, i64) -> i64
    %dir = arith.muli %nt, %c16 : i64
    %dend = arith.addi %dir, %c12 : i64
    %vok = arith.cmpi eq, %ver, %sfnt : i64
    %dok = arith.cmpi ule, %dend, %len : i64
    %hok = arith.andi %vok, %dok : i1
    cf.cond_br %hok, ^tables, ^fail
  ^tables:
    %head:2 = func.call @table(%d, %len, %nt, %t_head) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %hhea:2 = func.call @table(%d, %len, %nt, %t_hhea) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %hmtx:2 = func.call @table(%d, %len, %nt, %t_hmtx) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %maxp:2 = func.call @table(%d, %len, %nt, %t_maxp) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %loca:2 = func.call @table(%d, %len, %nt, %t_loca) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %glyf:2 = func.call @table(%d, %len, %nt, %t_glyf) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %gdef:2 = func.call @table(%d, %len, %nt, %t_gdef) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %gsub:2 = func.call @table(%d, %len, %nt, %t_gsub) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %gpos:2 = func.call @table(%d, %len, %nt, %t_gpos) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %k1 = arith.cmpi uge, %head#1, %c54 : i64
    %k2 = arith.cmpi uge, %hhea#1, %c36 : i64
    %k3 = arith.cmpi uge, %maxp#1, %c6 : i64
    %k4 = arith.cmpi sge, %hmtx#0, %c0 : i64
    %nfonts = layout.constant @FONT_EMBEDDED
    %k5 = arith.cmpi ult, %id, %nfonts : i64
    %k6 = arith.cmpi sge, %loca#0, %c0 : i64
    %k7 = arith.cmpi sge, %glyf#0, %c0 : i64
    %k12 = arith.andi %k1, %k2 : i1
    %k34 = arith.andi %k3, %k4 : i1
    %k56 = arith.andi %k5, %k6 : i1
    %k567 = arith.andi %k56, %k7 : i1
    %k1234 = arith.andi %k12, %k34 : i1
    %tok = arith.andi %k1234, %k567 : i1
    cf.cond_br %tok, ^fields, ^fail
  ^fields:
    %upp = arith.addi %head#0, %c18 : i64
    %upem = func.call @u16(%d, %upp) : (!llvm.ptr, i64) -> i64
    %lfp = arith.addi %head#0, %c50 : i64
    %lf = func.call @u16(%d, %lfp) : (!llvm.ptr, i64) -> i64
    %ngp = arith.addi %maxp#0, %c4 : i64
    %ng = func.call @u16(%d, %ngp) : (!llvm.ptr, i64) -> i64
    %ascp = arith.addi %hhea#0, %c4 : i64
    %asc = func.call @s16(%d, %ascp) : (!llvm.ptr, i64) -> i64
    %desp = arith.addi %hhea#0, %c6 : i64
    %des = func.call @s16(%d, %desp) : (!llvm.ptr, i64) -> i64
    %gapp = arith.addi %hhea#0, %c8 : i64
    %gap = func.call @s16(%d, %gapp) : (!llvm.ptr, i64) -> i64
    %nhp = arith.addi %hhea#0, %c34 : i64
    %nh = func.call @u16(%d, %nhp) : (!llvm.ptr, i64) -> i64
    // loca: numGlyphs + 1 entries of 2 or 4 bytes.
    %long = arith.cmpi eq, %lf, %c1 : i64
    %short = arith.cmpi eq, %lf, %c0 : i64
    %fmt_ok = arith.ori %long, %short : i1
    %esz = arith.select %long, %c4, %c2 : i64
    %ng1 = arith.addi %ng, %c1 : i64
    %lneed = arith.muli %ng1, %esz : i64
    %loca_ok = arith.cmpi ule, %lneed, %loca#1 : i64
    // hmtx: numberOfHMetrics long metrics, then numGlyphs - that lsbs.
    %hneed0 = arith.muli %nh, %c4 : i64
    %rest = arith.subi %ng, %nh : i64
    %rest2 = arith.muli %rest, %c2 : i64
    %hneed = arith.addi %hneed0, %rest2 : i64
    %hm_ok = arith.cmpi ule, %hneed, %hmtx#1 : i64
    %nh_pos = arith.cmpi ugt, %nh, %c0 : i64
    %nh_le = arith.cmpi ule, %nh, %ng : i64
    %upem_pos = arith.cmpi ugt, %upem, %c0 : i64
    %v1 = arith.andi %fmt_ok, %loca_ok : i1
    %v2 = arith.andi %hm_ok, %nh_pos : i1
    %v3 = arith.andi %nh_le, %nh_pos : i1
    %v12 = arith.andi %v1, %v2 : i1
    %v3u = arith.andi %v3, %upem_pos : i1
    %valid = arith.andi %v12, %v3u : i1
    cf.cond_br %valid, ^make, ^fail
  ^make:
    %sz = layout.size @font
    %o = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %o, %null : !llvm.ptr
    cf.cond_br %got, ^fill, ^fail
  ^fill:
    // Optional layout tables: offset 0 when absent (0 is the directory,
    // never a table).
    %hgd = arith.cmpi sge, %gdef#0, %c0 : i64
    %hgs = arith.cmpi sge, %gsub#0, %c0 : i64
    %hgp = arith.cmpi sge, %gpos#0, %c0 : i64
    %gdo = arith.select %hgd, %gdef#0, %c0 : i64
    %gdl = arith.select %hgd, %gdef#1, %c0 : i64
    %gso = arith.select %hgs, %gsub#0, %c0 : i64
    %gsl = arith.select %hgs, %gsub#1, %c0 : i64
    %gpo = arith.select %hgp, %gpos#0, %c0 : i64
    %gpl = arith.select %hgp, %gpos#1, %c0 : i64
    %lflag = arith.extui %long : i1 to i64
    layout.store %d, %o, @font::@data : !llvm.ptr, !llvm.ptr
    layout.store %len, %o, @font::@len : i64, !llvm.ptr
    layout.store %id, %o, @font::@id : i64, !llvm.ptr
    layout.store %ng, %o, @font::@glyphs : i64, !llvm.ptr
    layout.store %upem, %o, @font::@upem : i64, !llvm.ptr
    layout.store %loca#0, %o, @font::@loca : i64, !llvm.ptr
    layout.store %lflag, %o, @font::@loca_long : i64, !llvm.ptr
    layout.store %glyf#0, %o, @font::@glyf : i64, !llvm.ptr
    layout.store %glyf#1, %o, @font::@glyf_len : i64, !llvm.ptr
    layout.store %hmtx#0, %o, @font::@hmtx : i64, !llvm.ptr
    layout.store %nh, %o, @font::@hmetrics : i64, !llvm.ptr
    layout.store %asc, %o, @font::@ascender : i64, !llvm.ptr
    layout.store %des, %o, @font::@descender : i64, !llvm.ptr
    layout.store %gap, %o, @font::@line_gap : i64, !llvm.ptr
    layout.store %gdo, %o, @font::@gdef : i64, !llvm.ptr
    layout.store %gdl, %o, @font::@gdef_len : i64, !llvm.ptr
    layout.store %gso, %o, @font::@gsub : i64, !llvm.ptr
    layout.store %gsl, %o, @font::@gsub_len : i64, !llvm.ptr
    layout.store %gpo, %o, @font::@gpos : i64, !llvm.ptr
    layout.store %gpl, %o, @font::@gpos_len : i64, !llvm.ptr
    layout.store %null, %o, @font::@plans : !llvm.ptr, !llvm.ptr
    return %o : !llvm.ptr
  ^fail:
    return %null : !llvm.ptr
  }

  //===-- lookups -------------------------------------------------------===//

  // The generated three-stage table at key id << 21 | cp (r0-gen tables:
  // Unicode Standard 18.0 section 5.1 multistage table, u16 entries).
  func.func @font_glyph_index(%f: !llvm.ptr, %cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c21 = arith.constant 21 : i64
    %top = arith.constant 0x10FFFF : i64
    %in = arith.cmpi ule, %cp, %top : i64
    cf.cond_br %in, ^look, ^none
  ^look:
    %id = layout.load %f, @font::@id : !llvm.ptr -> i64
    %idk = arith.shli %id, %c21 : i64
    %key = arith.ori %idk, %cp : i64
    %hip = llvm.mlir.addressof @FONT_CMAP_HI : !llvm.ptr
    %lop = llvm.mlir.addressof @FONT_CMAP_LO : !llvm.ptr
    %hi = llvm.load %hip : !llvm.ptr -> i64
    %lo = llvm.load %lop : !llvm.ptr -> i64
    %s1 = llvm.mlir.addressof @FONT_CMAP_S1 : !llvm.ptr
    %s2 = llvm.mlir.addressof @FONT_CMAP_S2 : !llvm.ptr
    %s3 = llvm.mlir.addressof @FONT_CMAP_S3 : !llvm.ptr
    %i1 = arith.shrui %key, %hi : i64
    %b1 = func.call @u16at(%s1, %i1) : (!llvm.ptr, i64) -> i64
    %mid = arith.subi %hi, %lo : i64
    %b1s = arith.shli %b1, %mid : i64
    %mmask0 = arith.shli %c1, %mid : i64
    %mmask = arith.subi %mmask0, %c1 : i64
    %k1 = arith.shrui %key, %lo : i64
    %k1m = arith.andi %k1, %mmask : i64
    %i2 = arith.ori %b1s, %k1m : i64
    %b2 = func.call @u16at(%s2, %i2) : (!llvm.ptr, i64) -> i64
    %b2s = arith.shli %b2, %lo : i64
    %lmask0 = arith.shli %c1, %lo : i64
    %lmask = arith.subi %lmask0, %c1 : i64
    %k2 = arith.andi %key, %lmask : i64
    %i3 = arith.ori %b2s, %k2 : i64
    %g = func.call @u16at(%s3, %i3) : (!llvm.ptr, i64) -> i64
    return %g : i64
  ^none:
    return %c0 : i64
  }

  // Unsigned i16 element i of t.
  func.func private @u16at(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %p : !llvm.ptr -> i16
    %x = arith.extui %v : i16 to i64
    return %x : i64
  }

  func.func @font_advance(%f: !llvm.ptr, %g: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %d = layout.load %f, @font::@data : !llvm.ptr -> !llvm.ptr
    %hm = layout.load %f, @font::@hmtx : !llvm.ptr -> i64
    %nh = layout.load %f, @font::@hmetrics : !llvm.ptr -> i64
    %last = arith.subi %nh, %c1 : i64
    %i = arith.minui %g, %last : i64
    %o = arith.muli %i, %c4 : i64
    %p = arith.addi %hm, %o : i64
    %a = func.call @u16(%d, %p) : (!llvm.ptr, i64) -> i64
    return %a : i64
  }

  func.func @font_lsb(%f: !llvm.ptr, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %d = layout.load %f, @font::@data : !llvm.ptr -> !llvm.ptr
    %hm = layout.load %f, @font::@hmtx : !llvm.ptr -> i64
    %nh = layout.load %f, @font::@hmetrics : !llvm.ptr -> i64
    %ng = layout.load %f, @font::@glyphs : !llvm.ptr -> i64
    %in = arith.cmpi ult, %g, %ng : i64
    cf.cond_br %in, ^ok, ^none
  ^ok:
    %long = arith.cmpi ult, %g, %nh : i64
    %o4 = arith.muli %g, %c4 : i64
    %ol = arith.addi %o4, %c2 : i64
    %k = arith.subi %g, %nh : i64
    %k2 = arith.muli %k, %c2 : i64
    %nh4 = arith.muli %nh, %c4 : i64
    %os = arith.addi %nh4, %k2 : i64
    %o = arith.select %long, %ol, %os : i64
    %p = arith.addi %hm, %o : i64
    %v = func.call @s16(%d, %p) : (!llvm.ptr, i64) -> i64
    return %v : i64
  ^none:
    return %c0 : i64
  }

  func.func @font_glyph_data(%f: !llvm.ptr, %g: i64, %len_out: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %f, @font::@data : !llvm.ptr -> !llvm.ptr
    %ng = layout.load %f, @font::@glyphs : !llvm.ptr -> i64
    %loca = layout.load %f, @font::@loca : !llvm.ptr -> i64
    %long = layout.load %f, @font::@loca_long : !llvm.ptr -> i64
    %glyf = layout.load %f, @font::@glyf : !llvm.ptr -> i64
    %glen = layout.load %f, @font::@glyf_len : !llvm.ptr -> i64
    %in = arith.cmpi ult, %g, %ng : i64
    cf.cond_br %in, ^loca, ^bad
  ^loca:
    %c0 = arith.constant 0 : i64
    %islong = arith.cmpi ne, %long, %c0 : i64
    %g1 = arith.addi %g, %c1 : i64
    %ab:2 = scf.if %islong -> (i64, i64) {
      %o0 = arith.muli %g, %c4 : i64
      %o1 = arith.muli %g1, %c4 : i64
      %p0 = arith.addi %loca, %o0 : i64
      %p1 = arith.addi %loca, %o1 : i64
      %a = func.call @u32(%d, %p0) : (!llvm.ptr, i64) -> i64
      %b = func.call @u32(%d, %p1) : (!llvm.ptr, i64) -> i64
      scf.yield %a, %b : i64, i64
    } else {
      %o0 = arith.muli %g, %c2 : i64
      %o1 = arith.muli %g1, %c2 : i64
      %p0 = arith.addi %loca, %o0 : i64
      %p1 = arith.addi %loca, %o1 : i64
      %a = func.call @u16(%d, %p0) : (!llvm.ptr, i64) -> i64
      %b = func.call @u16(%d, %p1) : (!llvm.ptr, i64) -> i64
      %a2 = arith.muli %a, %c2 : i64
      %b2 = arith.muli %b, %c2 : i64
      scf.yield %a2, %b2 : i64, i64
    }
    %ordered = arith.cmpi ule, %ab#0, %ab#1 : i64
    %inside = arith.cmpi ule, %ab#1, %glen : i64
    %ok = arith.andi %ordered, %inside : i1
    cf.cond_br %ok, ^rec, ^bad
  ^rec:
    %n = arith.subi %ab#1, %ab#0 : i64
    llvm.store %n, %len_out : i64, !llvm.ptr
    %o = arith.addi %glyf, %ab#0 : i64
    %q = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  ^bad:
    return %null : !llvm.ptr
  }

  func.func @font_glyph_extents(%f: !llvm.ptr, %g: i64, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %lenp : i64, !llvm.ptr
    %p = func.call @font_glyph_data(%f, %g, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %bad = llvm.icmp "eq" %p, %null : !llvm.ptr
    %n = llvm.load %lenp : !llvm.ptr -> i64
    %e1 = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %e2 = llvm.getelementptr %e[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %e3 = llvm.getelementptr %e[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    cf.cond_br %bad, ^bad, ^rec
  ^rec:
    %empty = arith.cmpi ult, %n, %c10 : i64
    cf.cond_br %empty, ^zero, ^box
  ^zero:
    llvm.store %c0, %e : i64, !llvm.ptr
    llvm.store %c0, %e1 : i64, !llvm.ptr
    llvm.store %c0, %e2 : i64, !llvm.ptr
    llvm.store %c0, %e3 : i64, !llvm.ptr
    return %c0 : i64
  ^box:
    %x0 = func.call @s16(%p, %c2) : (!llvm.ptr, i64) -> i64
    %y0 = func.call @s16(%p, %c4) : (!llvm.ptr, i64) -> i64
    %x1 = func.call @s16(%p, %c6) : (!llvm.ptr, i64) -> i64
    %y1 = func.call @s16(%p, %c8) : (!llvm.ptr, i64) -> i64
    %lsb = func.call @font_lsb(%f, %g) : (!llvm.ptr, i64) -> i64
    %xmn = arith.minsi %x0, %x1 : i64
    %xmx = arith.maxsi %x0, %x1 : i64
    %ymn = arith.minsi %y0, %y1 : i64
    %ymx = arith.maxsi %y0, %y1 : i64
    %w = arith.subi %xmx, %xmn : i64
    %h = arith.subi %ymn, %ymx : i64
    llvm.store %lsb, %e : i64, !llvm.ptr
    llvm.store %ymx, %e1 : i64, !llvm.ptr
    llvm.store %w, %e2 : i64, !llvm.ptr
    llvm.store %h, %e3 : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  //===-- the embedded fonts and the faces --------------------------------===//

  // The embedded data of font id (0 <= id < @FONT_EMBEDDED) and its length.
  func.func private @font_data(%id: i64) -> (!llvm.ptr, i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    cf.switch %id : i64, [
      default: ^none,
      0: ^f0,
      1: ^f1,
      2: ^f2,
      3: ^f3,
      4: ^f4,
      5: ^f5,
      6: ^f6,
      7: ^f7,
      8: ^f8,
      9: ^f9,
      10: ^f10,
      11: ^f11
    ]
  ^f0:
    %d0 = llvm.mlir.addressof @FONT_TTF_0 : !llvm.ptr
    %p0 = llvm.mlir.addressof @FONT_TTF_0_LEN : !llvm.ptr
    %l0 = llvm.load %p0 : !llvm.ptr -> i64
    return %d0, %l0 : !llvm.ptr, i64
  ^f1:
    %d1 = llvm.mlir.addressof @FONT_TTF_1 : !llvm.ptr
    %p1 = llvm.mlir.addressof @FONT_TTF_1_LEN : !llvm.ptr
    %l1 = llvm.load %p1 : !llvm.ptr -> i64
    return %d1, %l1 : !llvm.ptr, i64
  ^f2:
    %d2 = llvm.mlir.addressof @FONT_TTF_2 : !llvm.ptr
    %p2 = llvm.mlir.addressof @FONT_TTF_2_LEN : !llvm.ptr
    %l2 = llvm.load %p2 : !llvm.ptr -> i64
    return %d2, %l2 : !llvm.ptr, i64
  ^f3:
    %d3 = llvm.mlir.addressof @FONT_TTF_3 : !llvm.ptr
    %p3 = llvm.mlir.addressof @FONT_TTF_3_LEN : !llvm.ptr
    %l3 = llvm.load %p3 : !llvm.ptr -> i64
    return %d3, %l3 : !llvm.ptr, i64
  ^f4:
    %d4 = llvm.mlir.addressof @FONT_TTF_4 : !llvm.ptr
    %p4 = llvm.mlir.addressof @FONT_TTF_4_LEN : !llvm.ptr
    %l4 = llvm.load %p4 : !llvm.ptr -> i64
    return %d4, %l4 : !llvm.ptr, i64
  ^f5:
    %d5 = llvm.mlir.addressof @FONT_TTF_5 : !llvm.ptr
    %p5 = llvm.mlir.addressof @FONT_TTF_5_LEN : !llvm.ptr
    %l5 = llvm.load %p5 : !llvm.ptr -> i64
    return %d5, %l5 : !llvm.ptr, i64
  ^f6:
    %d6 = llvm.mlir.addressof @FONT_TTF_6 : !llvm.ptr
    %p6 = llvm.mlir.addressof @FONT_TTF_6_LEN : !llvm.ptr
    %l6 = llvm.load %p6 : !llvm.ptr -> i64
    return %d6, %l6 : !llvm.ptr, i64
  ^f7:
    %d7 = llvm.mlir.addressof @FONT_TTF_7 : !llvm.ptr
    %p7 = llvm.mlir.addressof @FONT_TTF_7_LEN : !llvm.ptr
    %l7 = llvm.load %p7 : !llvm.ptr -> i64
    return %d7, %l7 : !llvm.ptr, i64
  ^f8:
    %d8 = llvm.mlir.addressof @FONT_TTF_8 : !llvm.ptr
    %p8 = llvm.mlir.addressof @FONT_TTF_8_LEN : !llvm.ptr
    %l8 = llvm.load %p8 : !llvm.ptr -> i64
    return %d8, %l8 : !llvm.ptr, i64
  ^f9:
    %d9 = llvm.mlir.addressof @FONT_TTF_9 : !llvm.ptr
    %p9 = llvm.mlir.addressof @FONT_TTF_9_LEN : !llvm.ptr
    %l9 = llvm.load %p9 : !llvm.ptr -> i64
    return %d9, %l9 : !llvm.ptr, i64
  ^f10:
    %d10 = llvm.mlir.addressof @FONT_TTF_10 : !llvm.ptr
    %p10 = llvm.mlir.addressof @FONT_TTF_10_LEN : !llvm.ptr
    %l10 = llvm.load %p10 : !llvm.ptr -> i64
    return %d10, %l10 : !llvm.ptr, i64
  ^f11:
    %d11 = llvm.mlir.addressof @FONT_TTF_11 : !llvm.ptr
    %p11 = llvm.mlir.addressof @FONT_TTF_11_LEN : !llvm.ptr
    %l11 = llvm.load %p11 : !llvm.ptr -> i64
    return %d11, %l11 : !llvm.ptr, i64
  ^none:
    return %null, %c0 : !llvm.ptr, i64
  }

  func.func @font_get(%i: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %nf = layout.constant @FONT_EMBEDDED
    %null = llvm.mlir.zero : !llvm.ptr
    %ge = arith.cmpi sge, %i, %c0 : i64
    %lt = arith.cmpi slt, %i, %nf : i64
    %in = arith.andi %ge, %lt : i1
    cf.cond_br %in, ^look, ^none
  ^look:
    %base = llvm.mlir.addressof @text_fonts : !llvm.ptr
    %g = llvm.getelementptr %base[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %null : !llvm.ptr
    cf.cond_br %have, ^done(%cur : !llvm.ptr), ^open
  ^open:
    %dl:2 = func.call @font_data(%i) : (i64) -> (!llvm.ptr, i64)
    %f = func.call @font_open(%dl#0, %dl#1, %i) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %f, %null : !llvm.ptr
    cf.cond_br %ok, ^publish, ^none
  ^publish:
    %pair = llvm.cmpxchg %g, %null, %f acq_rel acquire : !llvm.ptr, !llvm.ptr
    %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^done(%f : !llvm.ptr), ^lost
  ^lost:
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    cf.br ^done(%old : !llvm.ptr)
  ^done(%r: !llvm.ptr):
    return %r : !llvm.ptr
  ^none:
    return %null : !llvm.ptr
  }

  func.func @font_face_id(%face: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %nface = layout.constant @FACE_COUNT
    %nk = layout.constant @FACE_CHAIN_LEN
    %f0 = arith.cmpi sge, %face, %c0 : i64
    %f1 = arith.cmpi slt, %face, %nface : i64
    %k0 = arith.cmpi sge, %k, %c0 : i64
    %k1 = arith.cmpi slt, %k, %nk : i64
    %fok = arith.andi %f0, %f1 : i1
    %kok = arith.andi %k0, %k1 : i1
    %in = arith.andi %fok, %kok : i1
    cf.cond_br %in, ^look, ^none
  ^look:
    %row = arith.muli %face, %nk : i64
    %i = arith.addi %row, %k : i64
    %t = llvm.mlir.addressof @face_chains : !llvm.ptr
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %p : !llvm.ptr -> i8
    %id = arith.extui %v : i8 to i64
    return %id : i64
  ^none:
    return %einval : i64
  }

  func.func @font_face_font(%face: i64, %k: i64) -> !llvm.ptr {
    %id = func.call @font_face_id(%face, %k) : (i64, i64) -> i64
    %f = func.call @font_get(%id) : (i64) -> !llvm.ptr
    return %f : !llvm.ptr
  }
}
