// OpenType layout: GDEF, GSUB and GPOS on a shaping buffer.
//
// Implements the common layout tables of the OpenType specification 1.9.1
// (Microsoft, "OpenType Layout common table formats", "GDEF", "GSUB",
// "GPOS") with HarfBuzz's application rules as the reference (HarfBuzz
// 11.3.2: hb-ot-layout-gsubgpos.hh, OT/Layout/GSUB, OT/Layout/GPOS,
// hb-ot-map.cc), so that shaping results equal hb_shape()'s for the same
// font, script, language and direction:
//   - Coverage formats 1 (sorted glyph array) and 2 (sorted ranges) and
//     ClassDef formats 1 (glyph-indexed array) and 2 (sorted ranges), by
//     binary search; GDEF GlyphClassDef, MarkAttachClassDef and
//     MarkGlyphSetsDef give each glyph's properties (base 2, ligature 4,
//     mark 8 | mark attachment class << 8, the bits LookupFlag's
//     IgnoreBaseGlyphs / IgnoreLigatures / IgnoreMarks test); without a
//     GlyphClassDef the classes are synthesised from the general category
//     (render/shaper.mlir: non-spacing marks are marks, everything else a
//     base).
//   - Plans: each lookup of a plan carries the set digest of the glyphs
//     its subtables check first (the union of their first Coverage
//     tables; HarfBuzz hb_set_digest_t, three 64-bit Bloom words of glyph
//     bits 4.., 0.. and 9..), so applying a lookup skips at once every
//     glyph no subtable can match (most glyphs for most lookups) instead
//     of searching each subtable's coverage.  The script is chosen in the
//     ScriptList by its tag, else
//     'DFLT', 'dflt', 'latn'; the LangSys by the language tag (0: the
//     default LangSys); the required feature's lookups join stage 0.  Each
//     feature of the shaper's list (below) found in the LangSys contributes
//     its lookups to its stage with its mask and joiner flags; within a
//     stage the lookups are applied in lookup-list order, a lookup listed
//     by several features once, with their masks or'ed (hb-ot-map.cc).
//     GPOS has a single stage.  Feature lists:
//       default (Latin, Greek, Cyrillic, Hebrew, CJK, ...): stage 0 rvrn;
//         stage 1 ltra, ltrm (LTR) or rtla, rtlm (RTL), abvm, blwm, ccmp,
//         locl, mark, mkmk, rlig, calt, clig, curs, dist, kern, liga, rclt;
//       Arabic (hb-ot-shaper-arabic.cc): stage 0 rvrn; 1 rtla, rtlm, stch;
//         2 ccmp, locl; 3 isol; 4 fina; 5 fin2; 6 fin3; 7 medi; 8 med2;
//         9 init; 10 rlig; 11 calt; 12 liga, clig, mset, abvm, blwm,
//         mark, mkmk, curs, dist, kern, rclt;
//       Hangul (hb-ot-shaper-hangul.cc): the default list without calt
//         (Uniscribe does not apply it to Hangul), with ljmo, vjmo, tjmo
//         in stage 1 for the jamo render/shaper.mlir could not compose;
//     mark and mkmk do not skip joiners (manual ZWJ/ZWNJ), the Arabic
//     ligating features do not skip ZWJ; rtlm applies to glyphs whose
//     mirrored character the font lacks, the Arabic form features to the
//     glyphs render/shaper.mlir's joining gave that form; every other
//     feature to all glyphs.  Random alternates ('rand') and automatic
//     fractions are not applied.
//   - Glyph skipping (HarfBuzz's matcher_t / skipping_iterator_t): a glyph
//     is skipped when its class is ignored by the lookup flag or its mark
//     is filtered out (MarkAttachmentType, UseMarkFilteringSet); default
//     ignorables are skipped unless they are a ZWNJ that is not ignored
//     (GSUB input of features with automatic ZWNJ handling), a ZWJ that is
//     not ignored, or hidden; input glyphs must carry the lookup's mask.
//   - GSUB lookup types 1 (single, formats 1/2), 2 (multiple), 3
//     (alternate: the first alternate, as the features are enabled with
//     value 1), 4 (ligature, with HarfBuzz's ligature id / component
//     bookkeeping for the marks between and after the components), 5 and 6
//     (contextual and chained contextual, formats 1/2/3, with nested
//     lookups and the shift of the match positions when a nested lookup
//     changes the length), 7 (extension); type 8 (reverse chaining) is not
//     applied.  Substitution sets the glyph properties as HarfBuzz's
//     _set_glyph_class (substituted / ligated / multiplied flags and the
//     new glyph's GDEF class); clusters of a ligature's range are merged
//     (the smallest cluster value).
//   - GPOS lookup types 1 (single), 2 (pair: formats 1 and 2; the pair's
//     second glyph is skipped when it has a value), 4 (mark-to-base: the
//     nearest preceding non-mark, not a later glyph of a multiple
//     substitution), 5 (mark-to-ligature: the component given by the
//     ligature ids), 6 (mark-to-mark: the preceding mark of the same base
//     or ligature component), 7 and 8 (contextual), 9 (extension); value
//     records use their placement and advance fields (device tables only
//     matter at hinted sizes and are not read); anchors of all three
//     formats use their x, y coordinates.  Cursive attachment (type 3) is
//     not applied.  Attached marks record the base's index; ot_position
//     finally adds the base's offset and the advances between (HarfBuzz's
//     propagate_attachment_offsets).
// Every read of a table is bounded by its length (a read outside yields 0),
// so a malformed font cannot make the shaper read outside it; nesting of
// contextual lookups stops at depth 8, and, as HarfBuzz bounds a buffer's
// work (hb-buffer.hh max_ops / max_len), a shaping call applies at most
// max(1024 n, 16384) nested lookups and GSUB never grows the buffer past
// max(64 n, 16384) records (n: its length when GSUB starts), so a font
// cannot make shaping take exponential time or unbounded memory.
//
// Buffer: @shape_buf (guest/layout/glyph.mlir) of @shape_glyph records in
// logical order; render/shaper.mlir fills it and finishes positioning.
//
//   ot_plan(font, script_tag, lang_tag, kind, rtl) -> plan (@ot_plan) |
//       null (out of memory): the lookups for kind 0 (default), 1
//       (Arabic) or 2 (Hangul), built once per (script, language, kind,
//       direction) and cached in the font's list (@font::@plans, a
//       lock-free list published by compare-and-swap; HarfBuzz caches
//       shape plans the same way, hb_shape_plan_create_cached); plans are
//       immutable and live as long as the font
//   ot_substitute(font, plan, buf) -> 0 | -ENOMEM | -ENOSPC (the buffer
//       limit): GDEF properties, then the GSUB stages
//   ot_position(font, plan, buf): the GPOS lookups and attachment offsets
//       (advances and offsets already initialised by the caller)
// Time: per lookup O(glyphs) digest tests plus, for the glyphs a digest
// admits, O(subtables + log coverage + match length); GSUB edits move the
// buffer tail (O(glyphs) each).  A plan is built once per font and key in
// O(lookups^2 + coverage sizes).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64

  // Feature lists: (tag, GSUB stage, mask, flags) with flags bit 0
  // automatic ZWJ, bit 1 automatic ZWNJ, bit 2 LTR only, bit 3 RTL only.
  // Masks: 1 global, 2 isol, 4 fina, 8 fin2, 16 fin3, 32 medi, 64 med2,
  // 128 init, 256 rtlm, 512 ljmo, 1024 vjmo, 2048 tjmo.
  llvm.mlir.global internal constant @feat_default(dense<[
      0x7276726E, 0, 1, 3,
      0x6C747261, 1, 1, 7,  0x6C74726D, 1, 1, 7,
      0x72746C61, 1, 1, 11, 0x72746C6D, 1, 256, 11,
      0x6162766D, 1, 1, 3,  0x626C776D, 1, 1, 3,
      0x63636D70, 1, 1, 3,  0x6C6F636C, 1, 1, 3,
      0x6D61726B, 1, 1, 0,  0x6D6B6D6B, 1, 1, 0,
      0x726C6967, 1, 1, 3,  0x63616C74, 1, 1, 3,
      0x636C6967, 1, 1, 3,  0x63757273, 1, 1, 3,
      0x64697374, 1, 1, 3,  0x6B65726E, 1, 1, 3,
      0x6C696761, 1, 1, 3,  0x72636C74, 1, 1, 3]> : tensor<76xi32>) {alignment = 16 : i64} : !llvm.array<76 x i32>
  llvm.mlir.global internal constant @feat_arabic(dense<[
      0x7276726E, 0, 1, 3,
      0x72746C61, 1, 1, 3,  0x72746C6D, 1, 256, 3,  0x73746368, 1, 1, 3,
      0x63636D70, 2, 1, 2,  0x6C6F636C, 2, 1, 2,
      0x69736F6C, 3, 2, 2,  0x66696E61, 4, 4, 2,  0x66696E32, 5, 8, 2,
      0x66696E33, 6, 16, 2, 0x6D656469, 7, 32, 2, 0x6D656432, 8, 64, 2,
      0x696E6974, 9, 128, 2,
      0x726C6967, 10, 1, 2, 0x63616C74, 11, 1, 2,
      0x6C696761, 12, 1, 2, 0x636C6967, 12, 1, 2, 0x6D736574, 12, 1, 2,
      0x6162766D, 12, 1, 3, 0x626C776D, 12, 1, 3,
      0x6D61726B, 12, 1, 0, 0x6D6B6D6B, 12, 1, 0,
      0x63757273, 12, 1, 3, 0x64697374, 12, 1, 3, 0x6B65726E, 12, 1, 3,
      0x72636C74, 12, 1, 3]> : tensor<104xi32>) {alignment = 16 : i64} : !llvm.array<104 x i32>
  llvm.mlir.global internal constant @feat_hangul(dense<[
      0x7276726E, 0, 1, 3,
      0x6C747261, 1, 1, 7,  0x6C74726D, 1, 1, 7,
      0x72746C61, 1, 1, 11, 0x72746C6D, 1, 256, 11,
      0x6162766D, 1, 1, 3,  0x626C776D, 1, 1, 3,
      0x63636D70, 1, 1, 3,  0x6C6F636C, 1, 1, 3,
      0x6D61726B, 1, 1, 0,  0x6D6B6D6B, 1, 1, 0,
      0x726C6967, 1, 1, 3,
      0x636C6967, 1, 1, 3,  0x63757273, 1, 1, 3,
      0x64697374, 1, 1, 3,  0x6B65726E, 1, 1, 3,
      0x6C696761, 1, 1, 3,  0x72636C74, 1, 1, 3,
      0x6C6A6D6F, 1, 512, 3, 0x766A6D6F, 1, 1024, 3, 0x746A6D6F, 1, 2048, 3]> : tensor<84xi32>) {alignment = 16 : i64} : !llvm.array<84 x i32>

  //===-- bounded big-endian reads --------------------------------------===//

  // u16 at table offset o, 0 outside [0, n).
  func.func private @r16(%t: !llvm.ptr, %n: i64, %o: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %e = arith.addi %o, %c2 : i64
    %ok = arith.cmpi ule, %e, %n : i64
    %pos = arith.cmpi sge, %o, %c0 : i64
    %in = arith.andi %ok, %pos : i1
    cf.cond_br %in, ^rd, ^z
  ^rd:
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be16_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  ^z:
    return %c0 : i64
  }
  func.func private @s16(%t: !llvm.ptr, %n: i64, %o: i64) -> i64 {
    %v = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    %t16 = arith.trunci %v : i64 to i16
    %s = arith.extsi %t16 : i16 to i64
    return %s : i64
  }
  func.func private @r32(%t: !llvm.ptr, %n: i64, %o: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %e = arith.addi %o, %c4 : i64
    %ok = arith.cmpi ule, %e, %n : i64
    %pos = arith.cmpi sge, %o, %c0 : i64
    %in = arith.andi %ok, %pos : i1
    cf.cond_br %in, ^rd, ^z
  ^rd:
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be32_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  ^z:
    return %c0 : i64
  }

  //===-- Coverage and ClassDef -----------------------------------------===//

  // Coverage index of glyph g in the Coverage table at o, or -1 (also
  // for o = 0, a null offset: HarfBuzz's empty Null coverage).
  func.func private @coverage(%t: !llvm.ptr, %n: i64, %o: i64, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %isnull = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %isnull, ^none, ^read
  ^read:
    %fmt = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    %o2 = arith.addi %o, %c2 : i64
    %cnt = func.call @r16(%t, %n, %o2) : (!llvm.ptr, i64, i64) -> i64
    %arr = arith.addi %o, %c4 : i64
    %is1 = arith.cmpi eq, %fmt, %c1 : i64
    %is2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %is1, ^f1, ^n1
  ^n1:
    cf.cond_br %is2, ^f2, ^none
  ^f1:
    // Smallest i with glyph[i] >= g.
    %b1:2 = scf.while (%lo = %c0, %hi = %cnt) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %s = arith.addi %lo, %hi : i64
      %mid = arith.shrui %s, %c1 : i64
      %m2 = arith.muli %mid, %c2 : i64
      %ep = arith.addi %arr, %m2 : i64
      %v = func.call @r16(%t, %n, %ep) : (!llvm.ptr, i64, i64) -> i64
      %below = arith.cmpi ult, %v, %g : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %below, %m1, %lo : i64
      %nhi = arith.select %below, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %in1 = arith.cmpi ult, %b1#0, %cnt : i64
    cf.cond_br %in1, ^c1, ^none
  ^c1:
    %i2 = arith.muli %b1#0, %c2 : i64
    %ip = arith.addi %arr, %i2 : i64
    %gv = func.call @r16(%t, %n, %ip) : (!llvm.ptr, i64, i64) -> i64
    %eq = arith.cmpi eq, %gv, %g : i64
    %r1 = arith.select %eq, %b1#0, %cm1 : i64
    return %r1 : i64
  ^f2:
    // Ranges (start, end, startCoverageIndex), 6 bytes each: smallest i
    // with end[i] >= g.
    %b2:2 = scf.while (%lo = %c0, %hi = %cnt) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %s = arith.addi %lo, %hi : i64
      %mid = arith.shrui %s, %c1 : i64
      %m6 = arith.muli %mid, %c6 : i64
      %rp = arith.addi %arr, %m6 : i64
      %ep = arith.addi %rp, %c2 : i64
      %v = func.call @r16(%t, %n, %ep) : (!llvm.ptr, i64, i64) -> i64
      %below = arith.cmpi ult, %v, %g : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %below, %m1, %lo : i64
      %nhi = arith.select %below, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %in2 = arith.cmpi ult, %b2#0, %cnt : i64
    cf.cond_br %in2, ^c2, ^none
  ^c2:
    %i6 = arith.muli %b2#0, %c6 : i64
    %rp2 = arith.addi %arr, %i6 : i64
    %st = func.call @r16(%t, %n, %rp2) : (!llvm.ptr, i64, i64) -> i64
    %sip = arith.addi %rp2, %c4 : i64
    %si = func.call @r16(%t, %n, %sip) : (!llvm.ptr, i64, i64) -> i64
    %ge = arith.cmpi uge, %g, %st : i64
    %k = arith.subi %g, %st : i64
    %ix = arith.addi %si, %k : i64
    %r2 = arith.select %ge, %ix, %cm1 : i64
    return %r2 : i64
  ^none:
    return %cm1 : i64
  }

  // Class of glyph g in the ClassDef table at o (0 when o is 0 or g is
  // not listed).
  func.func private @classdef(%t: !llvm.ptr, %n: i64, %o: i64, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %none = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %none, ^zero, ^read
  ^read:
    %fmt = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    %is1 = arith.cmpi eq, %fmt, %c1 : i64
    %is2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %is1, ^f1, ^n1
  ^n1:
    cf.cond_br %is2, ^f2, ^zero
  ^f1:
    %o2 = arith.addi %o, %c2 : i64
    %start = func.call @r16(%t, %n, %o2) : (!llvm.ptr, i64, i64) -> i64
    %o4 = arith.addi %o, %c4 : i64
    %cnt = func.call @r16(%t, %n, %o4) : (!llvm.ptr, i64, i64) -> i64
    %k = arith.subi %g, %start : i64
    %ge = arith.cmpi sge, %k, %c0 : i64
    %lt = arith.cmpi slt, %k, %cnt : i64
    %in = arith.andi %ge, %lt : i1
    cf.cond_br %in, ^v1, ^zero
  ^v1:
    %k2 = arith.muli %k, %c2 : i64
    %a0 = arith.addi %o, %c6 : i64
    %ap = arith.addi %a0, %k2 : i64
    %v = func.call @r16(%t, %n, %ap) : (!llvm.ptr, i64, i64) -> i64
    return %v : i64
  ^f2:
    %o2b = arith.addi %o, %c2 : i64
    %rc = func.call @r16(%t, %n, %o2b) : (!llvm.ptr, i64, i64) -> i64
    %arr = arith.addi %o, %c4 : i64
    %b:2 = scf.while (%lo = %c0, %hi = %rc) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %s = arith.addi %lo, %hi : i64
      %mid = arith.shrui %s, %c1 : i64
      %m6 = arith.muli %mid, %c6 : i64
      %rp = arith.addi %arr, %m6 : i64
      %ep = arith.addi %rp, %c2 : i64
      %e = func.call @r16(%t, %n, %ep) : (!llvm.ptr, i64, i64) -> i64
      %below = arith.cmpi ult, %e, %g : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %below, %m1, %lo : i64
      %nhi = arith.select %below, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %found = arith.cmpi ult, %b#0, %rc : i64
    cf.cond_br %found, ^v2, ^zero
  ^v2:
    %i6 = arith.muli %b#0, %c6 : i64
    %rp2 = arith.addi %arr, %i6 : i64
    %st = func.call @r16(%t, %n, %rp2) : (!llvm.ptr, i64, i64) -> i64
    %cp = arith.addi %rp2, %c4 : i64
    %cl = func.call @r16(%t, %n, %cp) : (!llvm.ptr, i64, i64) -> i64
    %ge2 = arith.cmpi uge, %g, %st : i64
    %r = arith.select %ge2, %cl, %c0 : i64
    return %r : i64
  ^zero:
    return %c0 : i64
  }

  //===-- context, glyph records ----------------------------------------===//

  func.func private @gp(%c: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %b = layout.load %c, @ot_ctx::@buf : !llvm.ptr -> !llvm.ptr
    %info = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @shape_glyph
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %info[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @blen(%c: !llvm.ptr) -> i64 {
    %b = layout.load %c, @ot_ctx::@buf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    return %n : i64
  }
  func.func private @gid(%c: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %p, @shape_glyph::@gid : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @fld_gprops(%p: !llvm.ptr) -> i64 {
    %v = layout.load %p, @shape_glyph::@gprops : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @fld_lig(%p: !llvm.ptr) -> i64 {
    %v = layout.load %p, @shape_glyph::@lig : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @fld_cluster(%p: !llvm.ptr) -> i64 {
    %v = layout.load %p, @shape_glyph::@cluster : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @set_cluster(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i32
    layout.store %t, %p, @shape_glyph::@cluster : i32, !llvm.ptr
    return
  }
  // Ligature properties: id = lig >> 5, 0x10 = the ligature glyph itself,
  // low 4 bits = its component count or the component a mark belongs to.
  func.func private @lig_id(%p: !llvm.ptr) -> i64 {
    %c5 = arith.constant 5 : i64
    %l = func.call @fld_lig(%p) : (!llvm.ptr) -> i64
    %r = arith.shrui %l, %c5 : i64
    return %r : i64
  }
  func.func private @lig_comp(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %l = func.call @fld_lig(%p) : (!llvm.ptr) -> i64
    %b = arith.andi %l, %c16 : i64
    %base = arith.cmpi ne, %b, %c0 : i64
    %v = arith.andi %l, %c15 : i64
    %r = arith.select %base, %c0, %v : i64
    return %r : i64
  }
  func.func private @lig_num(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %l = func.call @fld_lig(%p) : (!llvm.ptr) -> i64
    %g = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %b = arith.andi %l, %c16 : i64
    %gl = arith.andi %g, %c4 : i64
    %k1 = arith.cmpi ne, %b, %c0 : i64
    %k2 = arith.cmpi ne, %gl, %c0 : i64
    %k = arith.andi %k1, %k2 : i1
    %v = arith.andi %l, %c15 : i64
    %r = arith.select %k, %v, %c1 : i64
    return %r : i64
  }
  func.func private @set_lig(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i32
    layout.store %t, %p, @shape_glyph::@lig : i32, !llvm.ptr
    return
  }
  // lig props of a mark attached to component comp of ligature id.
  func.func private @lig_mark(%id: i64, %comp: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %s = arith.shli %id, %c5 : i64
    %cc = arith.andi %comp, %c15 : i64
    %r = arith.ori %s, %cc : i64
    return %r : i64
  }
  func.func private @is_mark(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %g = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %m = arith.andi %g, %c8 : i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }

  //===-- GDEF ----------------------------------------------------------===//

  // Glyph properties of g from GDEF (0 without GlyphClassDef).
  func.func private @gdef_props(%c: !llvm.ptr, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %gd = layout.load %c, @ot_ctx::@gd : !llvm.ptr -> !llvm.ptr
    %gdn = layout.load %c, @ot_ctx::@gdn : !llvm.ptr -> i64
    %cd = func.call @r16(%gd, %gdn, %c4) : (!llvm.ptr, i64, i64) -> i64
    %k = func.call @classdef(%gd, %gdn, %cd, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %is2 = arith.cmpi eq, %k, %c2 : i64
    %is3 = arith.cmpi eq, %k, %c3 : i64
    cf.cond_br %is3, ^mark, ^other
  ^mark:
    %mo = func.call @r16(%gd, %gdn, %c10) : (!llvm.ptr, i64, i64) -> i64
    %mc = func.call @classdef(%gd, %gdn, %mo, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    %mcs = arith.shli %mc, %c8 : i64
    %r = arith.ori %mcs, %c8 : i64
    return %r : i64
  ^other:
    %b = arith.select %is1, %c2, %c0 : i64
    %r2 = arith.select %is2, %c4, %b : i64
    return %r2 : i64
  }

  // Whether mark glyph set s of GDEF (version 1.2+) covers g.
  func.func private @mark_set(%c: !llvm.ptr, %s: i64, %g: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %v12 = arith.constant 65538 : i64
    %false = arith.constant false
    %gd = layout.load %c, @ot_ctx::@gd : !llvm.ptr -> !llvm.ptr
    %gdn = layout.load %c, @ot_ctx::@gdn : !llvm.ptr -> i64
    %ver = func.call @r32(%gd, %gdn, %c0) : (!llvm.ptr, i64, i64) -> i64
    %new = arith.cmpi uge, %ver, %v12 : i64
    cf.cond_br %new, ^sets, ^no
  ^sets:
    %msd = func.call @r16(%gd, %gdn, %c12) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi ne, %msd, %c0 : i64
    %cp = arith.addi %msd, %c2 : i64
    %cnt = func.call @r16(%gd, %gdn, %cp) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi ult, %s, %cnt : i64
    %ok = arith.andi %has, %in : i1
    cf.cond_br %ok, ^cov, ^no
  ^cov:
    %s4 = arith.muli %s, %c4 : i64
    %e0 = arith.addi %msd, %c4 : i64
    %ep = arith.addi %e0, %s4 : i64
    %off = func.call @r32(%gd, %gdn, %ep) : (!llvm.ptr, i64, i64) -> i64
    %co = arith.addi %msd, %off : i64
    %ix = func.call @coverage(%gd, %gdn, %co, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.cmpi sge, %ix, %c0 : i64
    return %r : i1
  ^no:
    return %false : i1
  }

  // HarfBuzz check_glyph_property: glyph i passes lookup properties props.
  func.func private @glyph_ok(%c: !llvm.ptr, %i: i64, %props: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %ff00 = arith.constant 65280 : i64
    %true = arith.constant true
    %false = arith.constant false
    %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %ig0 = arith.andi %g, %props : i64
    %ig = arith.andi %ig0, %c14 : i64
    %ignored = arith.cmpi ne, %ig, %c0 : i64
    cf.cond_br %ignored, ^no, ^mk
  ^mk:
    %mb = arith.andi %g, %c8 : i64
    %mark = arith.cmpi ne, %mb, %c0 : i64
    cf.cond_br %mark, ^markck, ^yes
  ^markck:
    %fsb = arith.andi %props, %c16 : i64
    %fs = arith.cmpi ne, %fsb, %c0 : i64
    cf.cond_br %fs, ^set, ^mat
  ^set:
    %s = arith.shrui %props, %c16 : i64
    %gi = func.call @gid(%c, %i) : (!llvm.ptr, i64) -> i64
    %in = func.call @mark_set(%c, %s, %gi) : (!llvm.ptr, i64, i64) -> i1
    return %in : i1
  ^mat:
    %mt = arith.andi %props, %ff00 : i64
    %any = arith.cmpi ne, %mt, %c0 : i64
    %gm = arith.andi %g, %ff00 : i64
    %same = arith.cmpi eq, %mt, %gm : i64
    %nany = arith.xori %any, %true : i1
    %r = arith.ori %nany, %same : i1
    return %r : i1
  ^yes:
    return %true : i1
  ^no:
    return %false : i1
  }

  //===-- skipping iterator ---------------------------------------------===//
  // Matchers: kind 0 none, 1 glyph == v, 2 class(classdef at base) == v,
  // 3 coverage at base + v covers the glyph.

  // 0 MATCH, 1 NOT_MATCH, 2 SKIP for glyph j; ctxm: backtrack/lookahead
  // (any mask, ZWJ ignored), else input (lookup mask).
  func.func private @step(%c: !llvm.ptr, %j: i64, %ctxm: i1, %props: i64, %kind: i64, %v: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %ok = func.call @glyph_ok(%c, %j, %props) : (!llvm.ptr, i64, i64) -> i1
    cf.cond_br %ok, ^ign, ^skip
  ^ign:
    %table = layout.load %c, @ot_ctx::@table : !llvm.ptr -> i64
    %azwj = layout.load %c, @ot_ctx::@zwj : !llvm.ptr -> i64
    %azwnj = layout.load %c, @ot_ctx::@zwnj : !llvm.ptr -> i64
    %pos = arith.cmpi eq, %table, %c1 : i64
    %aznj = arith.cmpi ne, %azwnj, %c0 : i64
    %azj = arith.cmpi ne, %azwj, %c0 : i64
    %cz = arith.andi %ctxm, %aznj : i1
    %izwnj = arith.ori %pos, %cz : i1
    %izwj = arith.ori %ctxm, %azj : i1
    %p = func.call @gp(%c, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %fl32 = layout.load %p, @shape_glyph::@flags : !llvm.ptr -> i32
    %fl = arith.extui %fl32 : i32 to i64
    %f_ign = arith.andi %fl, %c1 : i64
    %f_znj = arith.andi %fl, %c2 : i64
    %f_zj = arith.andi %fl, %c4 : i64
    %f_hid = arith.andi %fl, %c8 : i64
    // A default ignorable GSUB substituted is no longer one (HarfBuzz
    // _hb_glyph_info_is_default_ignorable).
    %gpr = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %x10 = arith.constant 16 : i64
    %subst0 = arith.andi %gpr, %x10 : i64
    %unsub = arith.cmpi eq, %subst0, %c0 : i64
    %ign0 = arith.cmpi ne, %f_ign, %c0 : i64
    %ign = arith.andi %ign0, %unsub : i1
    %nznj = arith.cmpi eq, %f_znj, %c0 : i64
    %nzj = arith.cmpi eq, %f_zj, %c0 : i64
    %nhid = arith.cmpi eq, %f_hid, %c0 : i64
    %a = arith.ori %izwnj, %nznj : i1
    %b = arith.ori %izwj, %nzj : i1
    %d = arith.ori %pos, %nhid : i1
    %ab = arith.andi %a, %b : i1
    %abd = arith.andi %ab, %d : i1
    %maybe = arith.andi %ign, %abd : i1
    // may_match
    %gmask32 = layout.load %p, @shape_glyph::@mask : !llvm.ptr -> i32
    %gmask = arith.extui %gmask32 : i32 to i64
    %lmask = layout.load %c, @ot_ctx::@mask : !llvm.ptr -> i64
    %mask = arith.select %ctxm, %cm1, %lmask : i64
    %mm = arith.andi %gmask, %mask : i64
    %masked = arith.cmpi ne, %mm, %c0 : i64
    cf.cond_br %masked, ^func, ^decide(%c0 : i64)
  ^func:
    %none = arith.cmpi eq, %kind, %c0 : i64
    cf.cond_br %none, ^decide(%c2 : i64), ^fn
  ^fn:
    %g = func.call @gid(%c, %j) : (!llvm.ptr, i64) -> i64
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %k1 = arith.cmpi eq, %kind, %c1 : i64
    %k2 = arith.cmpi eq, %kind, %c2 : i64
    cf.cond_br %k1, ^byglyph, ^nk1
  ^nk1:
    cf.cond_br %k2, ^byclass, ^bycov
  ^byglyph:
    %e1 = arith.cmpi eq, %g, %v : i64
    %r1 = arith.extui %e1 : i1 to i64
    cf.br ^decide(%r1 : i64)
  ^byclass:
    %cl = func.call @classdef(%t, %n, %base, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    %e2 = arith.cmpi eq, %cl, %v : i64
    %r2 = arith.extui %e2 : i1 to i64
    cf.br ^decide(%r2 : i64)
  ^bycov:
    %co = arith.addi %base, %v : i64
    %ix = func.call @coverage(%t, %n, %co, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    %e3 = arith.cmpi sge, %ix, %c0 : i64
    %r3 = arith.extui %e3 : i1 to i64
    cf.br ^decide(%r3 : i64)
  ^decide(%m: i64):
    // m: 0 NO, 1 YES, 2 MAYBE; skip state: maybe (SKIP_MAYBE) or NO.
    %yes = arith.cmpi eq, %m, %c1 : i64
    %mb = arith.cmpi eq, %m, %c2 : i64
    %skipno = arith.xori %maybe, %true : i1
    %mbno = arith.andi %mb, %skipno : i1
    %matched = arith.ori %yes, %mbno : i1
    %nm = arith.select %skipno, %c1, %c2 : i64
    %res = arith.select %matched, %c0, %nm : i64
    return %res : i64
  ^skip:
    return %c2 : i64
  }

  // Next / previous matching glyph from `from`, or -1.
  func.func private @next(%c: !llvm.ptr, %from: i64, %ctxm: i1, %props: i64, %kind: i64, %v: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %n = func.call @blen(%c) : (!llvm.ptr) -> i64
    %stop = arith.subi %n, %c1 : i64
    %r:2 = scf.while (%i = %from, %res = %cm1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %stop : i64
      %open = arith.cmpi eq, %res, %cm1 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %i, %res : i64, i64
    } do {
    ^bb0(%i: i64, %res: i64):
      %j = arith.addi %i, %c1 : i64
      %s = func.call @step(%c, %j, %ctxm, %props, %kind, %v, %base) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
      %m = arith.cmpi eq, %s, %c0 : i64
      %nm = arith.cmpi eq, %s, %c1 : i64
      // NOT_MATCH ends the search (-2), MATCH returns j.
      %cm2 = arith.constant -2 : i64
      %r0 = arith.select %nm, %cm2, %cm1 : i64
      %r1 = arith.select %m, %j, %r0 : i64
      scf.yield %j, %r1 : i64, i64
    }
    %found = arith.cmpi sge, %r#1, %c0 : i64
    %out = arith.select %found, %r#1, %cm1 : i64
    return %out : i64
  }
  func.func private @prev(%c: !llvm.ptr, %from: i64, %ctxm: i1, %props: i64, %kind: i64, %v: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %r:2 = scf.while (%i = %from, %res = %cm1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sgt, %i, %c0 : i64
      %open = arith.cmpi eq, %res, %cm1 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %i, %res : i64, i64
    } do {
    ^bb0(%i: i64, %res: i64):
      %j = arith.subi %i, %c1 : i64
      %s = func.call @step(%c, %j, %ctxm, %props, %kind, %v, %base) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
      %m = arith.cmpi eq, %s, %c0 : i64
      %nm = arith.cmpi eq, %s, %c1 : i64
      %r0 = arith.select %nm, %cm2, %cm1 : i64
      %r1 = arith.select %m, %j, %r0 : i64
      scf.yield %j, %r1 : i64, i64
    }
    %found = arith.cmpi sge, %r#1, %c0 : i64
    %out = arith.select %found, %r#1, %cm1 : i64
    return %out : i64
  }

  //===-- buffer edits (GSUB) -------------------------------------------===//

  // Room for k more records (the capacity doubles); false when the
  // buffer would exceed @max_len (-ENOSPC) or memory is out (-ENOMEM),
  // the context's error then set.
  func.func private @room(%c: !llvm.ptr, %k: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = layout.load %c, @ot_ctx::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %cap = layout.load %b, @shape_buf::@cap : !llvm.ptr -> i64
    %maxl = layout.load %c, @ot_ctx::@max_len : !llvm.ptr -> i64
    %need = arith.addi %len, %k : i64
    %fits = arith.cmpi sle, %need, %cap : i64
    %over = arith.cmpi sgt, %need, %maxl : i64
    cf.cond_br %over, ^limit, ^cap
  ^limit:
    layout.store %enospc, %c, @ot_ctx::@err : i64, !llvm.ptr
    return %false : i1
  ^cap:
    cf.cond_br %fits, ^ok, ^grow
  ^grow:
    %c2x = arith.muli %cap, %c2 : i64
    %ncap = arith.maxsi %c2x, %need : i64
    %sz = layout.size @shape_glyph
    %bytes = arith.muli %ncap, %sz : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %p, %null : !llvm.ptr
    cf.cond_br %got, ^copy, ^fail
  ^copy:
    %old = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    %ob = arith.muli %len, %sz : i64
    %cp = llvm.call @memcpy(%p, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    layout.store %p, %b, @shape_buf::@info : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %b, @shape_buf::@cap : i64, !llvm.ptr
    cf.br ^ok
  ^ok:
    return %true : i1
  ^fail:
    layout.store %enomem, %c, @ot_ctx::@err : i64, !llvm.ptr
    return %false : i1
  }

  // k - 1 copies of record at inserted after it (k >= 1): at .. at + k - 1
  // then hold the same record.
  func.func private @dup(%c: !llvm.ptr, %at: i64, %k: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %extra = arith.subi %k, %c1 : i64
    %ok = func.call @room(%c, %extra) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^move, ^fail
  ^move:
    %b = layout.load %c, @ot_ctx::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %sz = layout.size @shape_glyph
    %a1 = arith.addi %at, %c1 : i64
    %src = func.call @gp(%c, %a1) : (!llvm.ptr, i64) -> !llvm.ptr
    %dsti = arith.addi %a1, %extra : i64
    %dst = func.call @gp(%c, %dsti) : (!llvm.ptr, i64) -> !llvm.ptr
    %tail = arith.subi %len, %a1 : i64
    %tb = arith.muli %tail, %sz : i64
    %mv = llvm.call @memmove(%dst, %src, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %orig = func.call @gp(%c, %at) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.for %j = %a1 to %dsti step %c1 : i64 {
      %q = func.call @gp(%c, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @memcpy(%q, %orig, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %nl = arith.addi %len, %extra : i64
    layout.store %nl, %b, @shape_buf::@len : i64, !llvm.ptr
    %t = arith.constant true
    return %t : i1
  ^fail:
    %f = arith.constant false
    return %f : i1
  }

  func.func private @remove(%c: !llvm.ptr, %at: i64) {
    %c1 = arith.constant 1 : i64
    %b = layout.load %c, @ot_ctx::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %sz = layout.size @shape_glyph
    %a1 = arith.addi %at, %c1 : i64
    %src = func.call @gp(%c, %a1) : (!llvm.ptr, i64) -> !llvm.ptr
    %dst = func.call @gp(%c, %at) : (!llvm.ptr, i64) -> !llvm.ptr
    %tail = arith.subi %len, %a1 : i64
    %tb = arith.muli %tail, %sz : i64
    %mv = llvm.call @memmove(%dst, %src, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nl = arith.subi %len, %c1 : i64
    layout.store %nl, %b, @shape_buf::@len : i64, !llvm.ptr
    return
  }

  // HarfBuzz merge_clusters(start, end): the range, extended over equal
  // neighbouring clusters, takes its smallest cluster value.
  func.func private @merge(%c: !llvm.ptr, %start: i64, %end: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %span = arith.subi %end, %start : i64
    %some = arith.cmpi sge, %span, %c2 : i64
    cf.cond_br %some, ^go, ^done
  ^go:
    %len = func.call @blen(%c) : (!llvm.ptr) -> i64
    %p0 = func.call @gp(%c, %start) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl0 = func.call @fld_cluster(%p0) : (!llvm.ptr) -> i64
    %s1 = arith.addi %start, %c1 : i64
    %cl = scf.for %i = %s1 to %end step %c1 iter_args(%m = %cl0) -> (i64) : i64 {
      %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = func.call @fld_cluster(%p) : (!llvm.ptr) -> i64
      %mn = arith.minui %m, %v : i64
      scf.yield %mn : i64
    }
    %em1 = arith.subi %end, %c1 : i64
    %pl = func.call @gp(%c, %em1) : (!llvm.ptr, i64) -> !llvm.ptr
    %cll = func.call @fld_cluster(%pl) : (!llvm.ptr) -> i64
    %extend_e = arith.cmpi ne, %cl, %cll : i64
    %e2 = scf.if %extend_e -> (i64) {
      %r = scf.while (%e = %end) : (i64) -> i64 {
        %more = arith.cmpi slt, %e, %len : i64
        %same = scf.if %more -> (i1) {
          %e1 = arith.subi %e, %c1 : i64
          %pa = func.call @gp(%c, %e1) : (!llvm.ptr, i64) -> !llvm.ptr
          %pb = func.call @gp(%c, %e) : (!llvm.ptr, i64) -> !llvm.ptr
          %va = func.call @fld_cluster(%pa) : (!llvm.ptr) -> i64
          %vb = func.call @fld_cluster(%pb) : (!llvm.ptr) -> i64
          %q = arith.cmpi eq, %va, %vb : i64
          scf.yield %q : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %e : i64
      } do {
      ^bb0(%e: i64):
        %e1 = arith.addi %e, %c1 : i64
        scf.yield %e1 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %end : i64
    }
    %extend_s = arith.cmpi ne, %cl, %cl0 : i64
    %s2 = scf.if %extend_s -> (i64) {
      %r = scf.while (%s = %start) : (i64) -> i64 {
        %more = arith.cmpi sgt, %s, %c0 : i64
        %same = scf.if %more -> (i1) {
          %s0 = arith.subi %s, %c1 : i64
          %pa = func.call @gp(%c, %s0) : (!llvm.ptr, i64) -> !llvm.ptr
          %pb = func.call @gp(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          %va = func.call @fld_cluster(%pa) : (!llvm.ptr) -> i64
          %vb = func.call @fld_cluster(%pb) : (!llvm.ptr) -> i64
          %q = arith.cmpi eq, %va, %vb : i64
          scf.yield %q : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %s : i64
      } do {
      ^bb0(%s: i64):
        %s0 = arith.subi %s, %c1 : i64
        scf.yield %s0 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %start : i64
    }
    scf.for %i = %s2 to %e2 step %c1 : i64 {
      %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_cluster(%p, %cl) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^done
  ^done:
    return
  }

  // HarfBuzz _set_glyph_class plus the new glyph id at i.
  func.func private @set_glyph(%c: !llvm.ptr, %i: i64, %g: i64, %guess: i64, %lig: i1, %comp: i1) {
    %c0 = arith.constant 0 : i64
    %x10 = arith.constant 16 : i64
    %x20 = arith.constant 32 : i64
    %x40 = arith.constant 64 : i64
    %x70 = arith.constant 112 : i64
    %nx40 = arith.constant -65 : i64
    %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %old = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %a = arith.ori %old, %x10 : i64
    %al = arith.ori %a, %x20 : i64
    %alm = arith.andi %al, %nx40 : i64
    %b = arith.select %lig, %alm, %a : i64
    %bc = arith.ori %b, %x40 : i64
    %d = arith.select %comp, %bc, %b : i64
    %classes = layout.load %c, @ot_ctx::@classes : !llvm.ptr -> i64
    %hc = arith.cmpi ne, %classes, %c0 : i64
    %keep = arith.andi %d, %x70 : i64
    %gdp = func.call @gdef_props(%c, %g) : (!llvm.ptr, i64) -> i64
    %fromg = arith.ori %keep, %gdp : i64
    %hasg = arith.cmpi ne, %guess, %c0 : i64
    %fromguess = arith.ori %keep, %guess : i64
    %e = arith.select %hasg, %fromguess, %d : i64
    %f = arith.select %hc, %fromg, %e : i64
    %f32 = arith.trunci %f : i64 to i32
    layout.store %f32, %p, @shape_glyph::@gprops : i32, !llvm.ptr
    %g32 = arith.trunci %g : i64 to i32
    layout.store %g32, %p, @shape_glyph::@gid : i32, !llvm.ptr
    return
  }

  // HarfBuzz delete_glyph at i (multiple substitution by nothing): the
  // glyph goes, its cluster merging into a neighbour when it was alone.
  func.func private @delete_at(%c: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %len = func.call @blen(%c) : (!llvm.ptr) -> i64
    %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = func.call @fld_cluster(%p) : (!llvm.ptr) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %hn = arith.cmpi slt, %i1, %len : i64
    %hp = arith.cmpi sgt, %i, %c0 : i64
    %nsame = scf.if %hn -> (i1) {
      %q = func.call @gp(%c, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = func.call @fld_cluster(%q) : (!llvm.ptr) -> i64
      %e = arith.cmpi eq, %v, %cl : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %im1 = arith.subi %i, %c1 : i64
    %pcl = scf.if %hp -> (i64) {
      %q = func.call @gp(%c, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = func.call @fld_cluster(%q) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %psame0 = arith.cmpi eq, %pcl, %cl : i64
    %psame = arith.andi %hp, %psame0 : i1
    %survives = arith.ori %nsame, %psame : i1
    cf.cond_br %survives, ^del, ^merge
  ^merge:
    cf.cond_br %hp, ^back, ^fwd
  ^back:
    %lower = arith.cmpi ult, %cl, %pcl : i64
    scf.if %lower {
      %r = scf.while (%k = %i) : (i64) -> i64 {
        %more = arith.cmpi sgt, %k, %c0 : i64
        %same = scf.if %more -> (i1) {
          %k1 = arith.subi %k, %c1 : i64
          %q = func.call @gp(%c, %k1) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = func.call @fld_cluster(%q) : (!llvm.ptr) -> i64
          %e = arith.cmpi eq, %v, %pcl : i64
          scf.if %e {
            func.call @set_cluster(%q, %cl) : (!llvm.ptr, i64) -> ()
          }
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.subi %k, %c1 : i64
        scf.yield %k1 : i64
      }
    }
    cf.br ^del
  ^fwd:
    scf.if %hn {
      %i2 = arith.addi %i, %c2 : i64
      func.call @merge(%c, %i, %i2) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^del
  ^del:
    func.call @remove(%c, %i) : (!llvm.ptr, i64) -> ()
    return
  }

  // Next ligature id 1..7 (HarfBuzz _hb_allocate_lig_id).
  func.func private @lig_alloc(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %b = layout.load %c, @ot_ctx::@buf : !llvm.ptr -> !llvm.ptr
    %s = layout.load %b, @shape_buf::@serial : !llvm.ptr -> i64
    %r:2 = scf.while (%v = %s, %id = %c0) : (i64, i64) -> (i64, i64) {
      %zero = arith.cmpi eq, %id, %c0 : i64
      scf.condition(%zero) %v, %id : i64, i64
    } do {
    ^bb0(%v: i64, %id: i64):
      %v1 = arith.addi %v, %c1 : i64
      %i = arith.andi %v1, %c7 : i64
      scf.yield %v1, %i : i64, i64
    }
    layout.store %r#0, %b, @shape_buf::@serial : i64, !llvm.ptr
    return %r#1 : i64
  }

  //===-- sequence matching ---------------------------------------------===//

  // Element k of the u16 array at a.
  func.func private @elt(%c: !llvm.ptr, %a: i64, %k: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %k2 = arith.muli %k, %c2 : i64
    %o = arith.addi %a, %k2 : i64
    %v = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    return %v : i64
  }
  func.func private @mp_get(%mp: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %mp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @mp_set(%mp: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %mp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  // HarfBuzz match_input from the current glyph: count glyphs, components
  // 1.. matched by (kind, arr[k - 1], base); positions to mp.  Returns
  // (end, total components), end -1 when it does not match.
  func.func private @match_input(%c: !llvm.ptr, %count: i64, %kind: i64, %arr: i64, %base: i64, %mp: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %props = layout.load %c, @ot_ctx::@props : !llvm.ptr -> i64
    func.call @mp_set(%mp, %c0, %idx) : (!llvm.ptr, i64, i64) -> ()
    %p0 = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %fid = func.call @lig_id(%p0) : (!llvm.ptr) -> i64
    %fcomp = func.call @lig_comp(%p0) : (!llvm.ptr) -> i64
    %fid_nz = arith.cmpi ne, %fid, %c0 : i64
    %fcomp_nz = arith.cmpi ne, %fcomp, %c0 : i64
    %attached = arith.andi %fid_nz, %fcomp_nz : i1
    // State: (i, j, ligbase 0 unchecked / 1 may not skip / 2 may skip,
    // total, ok).
    %r:5 = scf.while (%i = %c1, %j = %idx, %lb = %c0, %tot = %c0, %ok = %true) : (i64, i64, i64, i64, i1) -> (i64, i64, i64, i64, i1) {
      %more = arith.cmpi slt, %i, %count : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %j, %lb, %tot, %ok : i64, i64, i64, i64, i1
    } do {
    ^bb0(%i: i64, %j: i64, %lb: i64, %tot: i64, %ok: i1):
      %im1 = arith.subi %i, %c1 : i64
      %v = func.call @elt(%c, %arr, %im1) : (!llvm.ptr, i64, i64) -> i64
      %nj = func.call @next(%c, %j, %false, %props, %kind, %v, %base) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
      %found = arith.cmpi sge, %nj, %c0 : i64
      %res:3 = scf.if %found -> (i64, i64, i1) {
        func.call @mp_set(%mp, %i, %nj) : (!llvm.ptr, i64, i64) -> ()
        %q = func.call @gp(%c, %nj) : (!llvm.ptr, i64) -> !llvm.ptr
        %tid = func.call @lig_id(%q) : (!llvm.ptr) -> i64
        %tcomp = func.call @lig_comp(%q) : (!llvm.ptr) -> i64
        %num = func.call @lig_num(%q) : (!llvm.ptr) -> i64
        %t1 = arith.addi %tot, %num : i64
        %r2:2 = scf.if %attached -> (i64, i1) {
          %d1 = arith.cmpi ne, %fid, %tid : i64
          %d2 = arith.cmpi ne, %fcomp, %tcomp : i64
          %diff = arith.ori %d1, %d2 : i1
          %r3:2 = scf.if %diff -> (i64, i1) {
            %unchecked = arith.cmpi eq, %lb, %c0 : i64
            %lb2 = scf.if %unchecked -> (i64) {
              // Is the ligature the first component is attached to
              // skipped by this lookup?
              %s:3 = scf.while (%k = %idx, %fnd = %false, %run = %true) : (i64, i1, i1) -> (i64, i1, i1) {
                %kp = arith.cmpi sgt, %k, %c0 : i64
                %g0 = arith.andi %kp, %run : i1
                %g = scf.if %g0 -> (i1) {
                  %k1 = arith.subi %k, %c1 : i64
                  %qq = func.call @gp(%c, %k1) : (!llvm.ptr, i64) -> !llvm.ptr
                  %qid = func.call @lig_id(%qq) : (!llvm.ptr) -> i64
                  %e = arith.cmpi eq, %qid, %fid : i64
                  scf.yield %e : i1
                } else {
                  scf.yield %false : i1
                }
                scf.condition(%g) %k, %fnd, %run : i64, i1, i1
              } do {
              ^bb0(%k: i64, %fnd: i1, %run: i1):
                %k1 = arith.subi %k, %c1 : i64
                %qq = func.call @gp(%c, %k1) : (!llvm.ptr, i64) -> !llvm.ptr
                %qc = func.call @lig_comp(%qq) : (!llvm.ptr) -> i64
                %z = arith.cmpi eq, %qc, %c0 : i64
                %nrun = arith.xori %z, %true : i1
                scf.yield %k1, %z, %nrun : i64, i1, i1
              }
              %ok2 = func.call @glyph_ok(%c, %s#0, %props) : (!llvm.ptr, i64, i64) -> i1
              %skipy = arith.xori %ok2, %true : i1
              %may = arith.andi %s#1, %skipy : i1
              %v2 = arith.select %may, %c2, %c1 : i64
              scf.yield %v2 : i64
            } else {
              scf.yield %lb : i64
            }
            %fine = arith.cmpi eq, %lb2, %c2 : i64
            scf.yield %lb2, %fine : i64, i1
          } else {
            scf.yield %lb, %true : i64, i1
          }
          scf.yield %r3#0, %r3#1 : i64, i1
        } else {
          %tid_nz = arith.cmpi ne, %tid, %c0 : i64
          %tc_nz = arith.cmpi ne, %tcomp, %c0 : i64
          %other = arith.cmpi ne, %tid, %fid : i64
          %b0 = arith.andi %tid_nz, %tc_nz : i1
          %bad = arith.andi %b0, %other : i1
          %fine = arith.xori %bad, %true : i1
          scf.yield %lb, %fine : i64, i1
        }
        scf.yield %r2#0, %t1, %r2#1 : i64, i64, i1
      } else {
        scf.yield %lb, %tot, %false : i64, i64, i1
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %nj, %res#0, %res#1, %res#2 : i64, i64, i64, i64, i1
    }
    cf.cond_br %r#4, ^ok, ^no
  ^ok:
    %n0 = func.call @lig_num(%p0) : (!llvm.ptr) -> i64
    %tot = arith.addi %r#3, %n0 : i64
    %end = arith.addi %r#1, %c1 : i64
    return %end, %tot : i64, i64
  ^no:
    return %cm1, %c0 : i64, i64
  }

  // Backtrack (before the current glyph) or lookahead (after end - 1)
  // matching of count glyphs.
  func.func private @match_back(%c: !llvm.ptr, %count: i64, %kind: i64, %arr: i64, %base: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %props = layout.load %c, @ot_ctx::@props : !llvm.ptr -> i64
    %r:3 = scf.while (%i = %c0, %j = %idx, %ok = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi slt, %i, %count : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %j, %ok : i64, i64, i1
    } do {
    ^bb0(%i: i64, %j: i64, %ok: i1):
      %v = func.call @elt(%c, %arr, %i) : (!llvm.ptr, i64, i64) -> i64
      %nj = func.call @prev(%c, %j, %true, %props, %kind, %v, %base) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
      %f = arith.cmpi sge, %nj, %c0 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %nj, %f : i64, i64, i1
    }
    return %r#2 : i1
  }
  func.func private @match_ahead(%c: !llvm.ptr, %count: i64, %kind: i64, %arr: i64, %base: i64, %end: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %props = layout.load %c, @ot_ctx::@props : !llvm.ptr -> i64
    %start = arith.subi %end, %c1 : i64
    %r:3 = scf.while (%i = %c0, %j = %start, %ok = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi slt, %i, %count : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %j, %ok : i64, i64, i1
    } do {
    ^bb0(%i: i64, %j: i64, %ok: i1):
      %v = func.call @elt(%c, %arr, %i) : (!llvm.ptr, i64, i64) -> i64
      %nj = func.call @next(%c, %j, %true, %props, %kind, %v, %base) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
      %f = arith.cmpi sge, %nj, %c0 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %nj, %f : i64, i64, i1
    }
    return %r#2 : i1
  }

  // HarfBuzz ligate_input: the matched count glyphs (mp) become glyph lig.
  func.func private @ligate(%c: !llvm.ptr, %count: i64, %end: i64, %total: i64, %lig: i64, %mp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %nsm = arith.constant -49 : i64
    %c32 = arith.constant 32 : i64
    %true = arith.constant true
    %false = arith.constant false
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %p0 = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %g0 = func.call @fld_gprops(%p0) : (!llvm.ptr) -> i64
    %bb = arith.andi %g0, %c2 : i64
    %isb0 = arith.cmpi ne, %bb, %c0 : i64
    %ism0 = func.call @is_mark(%p0) : (!llvm.ptr) -> i1
    %allm = scf.for %i = %c1 to %count step %c1 iter_args(%a = %true) -> (i1) : i64 {
      %pi = func.call @mp_get(%mp, %i) : (!llvm.ptr, i64) -> i64
      %q = func.call @gp(%c, %pi) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @is_mark(%q) : (!llvm.ptr) -> i1
      %a1 = arith.andi %a, %m : i1
      scf.yield %a1 : i1
    }
    %is_base = arith.andi %isb0, %allm : i1
    %is_markl = arith.andi %ism0, %allm : i1
    %either = arith.ori %is_base, %is_markl : i1
    %is_lig = arith.xori %either, %true : i1
    %klass = arith.select %is_lig, %c4, %c0 : i64
    %newid = scf.if %is_lig -> (i64) {
      %v = func.call @lig_alloc(%c) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %last_id0 = func.call @lig_id(%p0) : (!llvm.ptr) -> i64
    %last_n0 = func.call @lig_num(%p0) : (!llvm.ptr) -> i64
    scf.if %is_lig {
      %ids = arith.shli %newid, %c5 : i64
      %tc = arith.andi %total, %c15 : i64
      %l0 = arith.ori %ids, %c16 : i64
      %l1 = arith.ori %l0, %tc : i64
      func.call @set_lig(%p0, %l1) : (!llvm.ptr, i64) -> ()
      // A non-spacing mark that became a ligature is a letter (Lo).
      %fl32 = layout.load %p0, @shape_glyph::@flags : !llvm.ptr -> i32
      %fl = arith.extui %fl32 : i32 to i64
      %nb = arith.andi %fl, %c32 : i64
      %was = arith.cmpi ne, %nb, %c0 : i64
      scf.if %was {
        %nf = arith.andi %fl, %nsm : i64
        %nf32 = arith.trunci %nf : i64 to i32
        layout.store %nf32, %p0, @shape_glyph::@flags : i32, !llvm.ptr
      }
    }
    func.call @merge(%c, %idx, %end) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_glyph(%c, %idx, %lig, %klass, %true, %false) : (!llvm.ptr, i64, i64, i64, i1, i1) -> ()
    %i0 = arith.addi %idx, %c1 : i64
    // Components 1..: renumber the marks in between, drop the component.
    %st:4 = scf.for %i = %c1 to %count step %c1 iter_args(%pos = %i0, %lid = %last_id0, %ln = %last_n0, %sofar = %last_n0) -> (i64, i64, i64, i64) : i64 {
      %mpi = func.call @mp_get(%mp, %i) : (!llvm.ptr, i64) -> i64
      %im1 = arith.subi %i, %c1 : i64
      %target = arith.subi %mpi, %im1 : i64
      scf.for %k = %pos to %target step %c1 : i64 {
        scf.if %is_lig {
          %q = func.call @gp(%c, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %tc0 = func.call @lig_comp(%q) : (!llvm.ptr) -> i64
          %z = arith.cmpi eq, %tc0, %c0 : i64
          %tc = arith.select %z, %ln, %tc0 : i64
          %b0 = arith.subi %sofar, %ln : i64
          %mn = arith.minui %tc, %ln : i64
          %nc = arith.addi %b0, %mn : i64
          %lv = func.call @lig_mark(%newid, %nc) : (i64, i64) -> i64
          func.call @set_lig(%q, %lv) : (!llvm.ptr, i64) -> ()
        }
      }
      %qc = func.call @gp(%c, %target) : (!llvm.ptr, i64) -> !llvm.ptr
      %nid = func.call @lig_id(%qc) : (!llvm.ptr) -> i64
      %nn = func.call @lig_num(%qc) : (!llvm.ptr) -> i64
      %ns = arith.addi %sofar, %nn : i64
      func.call @remove(%c, %target) : (!llvm.ptr, i64) -> ()
      scf.yield %target, %nid, %nn, %ns : i64, i64, i64, i64
    }
    %nm = arith.xori %is_markl, %true : i1
    %has_last = arith.cmpi ne, %st#1, %c0 : i64
    %readjust = arith.andi %nm, %has_last : i1
    scf.if %readjust {
      %len = func.call @blen(%c) : (!llvm.ptr) -> i64
      %w = scf.while (%k = %st#0) : (i64) -> i64 {
        %in = arith.cmpi slt, %k, %len : i64
        %go = scf.if %in -> (i1) {
          %q = func.call @gp(%c, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %qid = func.call @lig_id(%q) : (!llvm.ptr) -> i64
          %qc0 = func.call @lig_comp(%q) : (!llvm.ptr) -> i64
          %same = arith.cmpi eq, %qid, %st#1 : i64
          %nz = arith.cmpi ne, %qc0, %c0 : i64
          %g = arith.andi %same, %nz : i1
          scf.if %g {
            %b0 = arith.subi %st#3, %st#2 : i64
            %mn = arith.minui %qc0, %st#2 : i64
            %nc = arith.addi %b0, %mn : i64
            %lv = func.call @lig_mark(%newid, %nc) : (i64, i64) -> i64
            func.call @set_lig(%q, %lv) : (!llvm.ptr, i64) -> ()
          }
          scf.yield %g : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%go) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
    }
    layout.store %st#0, %c, @ot_ctx::@idx : i64, !llvm.ptr
    return
  }

  // Applies the nested lookups of a matched context (HarfBuzz
  // apply_lookup): records at recs, count matched positions in mp.
  func.func private @apply_seq(%c: !llvm.ptr, %count0: i64, %nrec: i64, %recs: i64, %end0: i64, %mp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %r:4 = scf.while (%r = %c0, %count = %count0, %end = %end0, %live = %true) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
      %more = arith.cmpi slt, %r, %nrec : i64
      %ops = layout.load %c, @ot_ctx::@ops : !llvm.ptr -> i64
      %budget = arith.cmpi sgt, %ops, %c0 : i64
      %go0 = arith.andi %more, %live : i1
      %go = arith.andi %go0, %budget : i1
      scf.condition(%go) %r, %count, %end, %live : i64, i64, i64, i1
    } do {
    ^bb0(%r: i64, %count: i64, %end: i64, %live: i1):
      %r2 = arith.muli %r, %c2 : i64
      %seq = func.call @elt(%c, %recs, %r2) : (!llvm.ptr, i64, i64) -> i64
      %r21 = arith.addi %r2, %c1 : i64
      %li = func.call @elt(%c, %recs, %r21) : (!llvm.ptr, i64, i64) -> i64
      %r1 = arith.addi %r, %c1 : i64
      %inseq = arith.cmpi slt, %seq, %count : i64
      %res:3 = scf.if %inseq -> (i64, i64, i1) {
        %olen = func.call @blen(%c) : (!llvm.ptr) -> i64
        %at = func.call @mp_get(%mp, %seq) : (!llvm.ptr, i64) -> i64
        %inbuf = arith.cmpi slt, %at, %olen : i64
        %res2:3 = scf.if %inbuf -> (i64, i64, i1) {
          layout.store %at, %c, @ot_ctx::@idx : i64, !llvm.ptr
          %applied = func.call @recurse(%c, %li) : (!llvm.ptr, i64) -> i1
          %nlen = func.call @blen(%c) : (!llvm.ptr) -> i64
          %d0 = arith.subi %nlen, %olen : i64
          %changed = arith.cmpi ne, %d0, %c0 : i64
          %adj = arith.andi %applied, %changed : i1
          %res3:3 = scf.if %adj -> (i64, i64, i1) {
            %e1 = arith.addi %end, %d0 : i64
            %back = arith.cmpi slt, %e1, %at : i64
            %fix = arith.subi %at, %e1 : i64
            %d1a = arith.addi %d0, %fix : i64
            %d1 = arith.select %back, %d1a, %d0 : i64
            %e2 = arith.select %back, %at, %e1 : i64
            %next0 = arith.addi %seq, %c1 : i64
            %pos = arith.cmpi sgt, %d1, %c0 : i64
            %dc = arith.addi %d1, %count : i64
            %toolong = arith.cmpi sgt, %dc, %c64 : i64
            %stop = arith.andi %pos, %toolong : i1
            %res4:3 = scf.if %stop -> (i64, i64, i1) {
              %f = arith.constant false
              scf.yield %count, %e2, %f : i64, i64, i1
            } else {
              // delta clamped so that no position before next moves.
              %lim = arith.subi %next0, %count : i64
              %dneg = arith.maxsi %d1, %lim : i64
              %delta = arith.select %pos, %d1, %dneg : i64
              %nx = arith.subi %next0, %dneg : i64
              %next = arith.select %pos, %next0, %nx : i64
              // memmove mp[next .. count) to next + delta.
              %ncount = arith.subi %count, %next : i64
              %dst_i = arith.addi %next, %delta : i64
              %src = llvm.getelementptr %mp[%next] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %dst = llvm.getelementptr %mp[%dst_i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %c8 = arith.constant 8 : i64
              %nb = arith.muli %ncount, %c8 : i64
              %mv = llvm.call @memmove(%dst, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %next2 = arith.addi %next, %delta : i64
              %count2 = arith.addi %count, %delta : i64
              %s1 = arith.addi %seq, %c1 : i64
              scf.for %j = %s1 to %next2 step %c1 : i64 {
                %jm = arith.subi %j, %c1 : i64
                %pv = func.call @mp_get(%mp, %jm) : (!llvm.ptr, i64) -> i64
                %pv1 = arith.addi %pv, %c1 : i64
                func.call @mp_set(%mp, %j, %pv1) : (!llvm.ptr, i64, i64) -> ()
              }
              scf.for %j = %next2 to %count2 step %c1 : i64 {
                %pv = func.call @mp_get(%mp, %j) : (!llvm.ptr, i64) -> i64
                %pv1 = arith.addi %pv, %delta : i64
                func.call @mp_set(%mp, %j, %pv1) : (!llvm.ptr, i64, i64) -> ()
              }
              scf.yield %count2, %e2, %true : i64, i64, i1
            }
            scf.yield %res4#0, %res4#1, %res4#2 : i64, i64, i1
          } else {
            scf.yield %count, %end, %true : i64, i64, i1
          }
          scf.yield %res3#0, %res3#1, %res3#2 : i64, i64, i1
        } else {
          scf.yield %count, %end, %true : i64, i64, i1
        }
        scf.yield %res2#0, %res2#1, %res2#2 : i64, i64, i1
      } else {
        scf.yield %count, %end, %true : i64, i64, i1
      }
      scf.yield %r1, %res#0, %res#1, %res#2 : i64, i64, i64, i1
    }
    layout.store %r#2, %c, @ot_ctx::@idx : i64, !llvm.ptr
    return
  }

  // A (chained) context rule: input of ninput glyphs (kind ik, the
  // ninput - 1 values at ia, base ib), backtrack and lookahead likewise,
  // then nrec records at recs.  True when it matched and was applied.
  func.func private @rule(%c: !llvm.ptr, %ninput: i64, %ik: i64, %ia: i64, %ib: i64, %nb: i64, %bk: i64, %ba: i64, %bb: i64, %nl: i64, %lk: i64, %la: i64, %lb: i64, %nrec: i64, %recs: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %true = arith.constant true
    %mp = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %ok_n0 = arith.cmpi sge, %ninput, %c1 : i64
    %ok_n1 = arith.cmpi sle, %ninput, %c64 : i64
    %ok_n = arith.andi %ok_n0, %ok_n1 : i1
    cf.cond_br %ok_n, ^input, ^no
  ^input:
    %m:2 = func.call @match_input(%c, %ninput, %ik, %ia, %ib, %mp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %mok = arith.cmpi sge, %m#0, %c0 : i64
    cf.cond_br %mok, ^back, ^no
  ^back:
    %bok = func.call @match_back(%c, %nb, %bk, %ba, %bb) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    cf.cond_br %bok, ^ahead, ^no
  ^ahead:
    %lok = func.call @match_ahead(%c, %nl, %lk, %la, %lb, %m#0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    cf.cond_br %lok, ^apply, ^no
  ^apply:
    func.call @apply_seq(%c, %ninput, %nrec, %recs, %m#0, %mp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
    return %true : i1
  ^no:
    return %false : i1
  }

  //===-- contextual subtables (GSUB 5/6, GPOS 7/8) ---------------------===//

  func.func private @tr16(%c: !llvm.ptr, %o: i64) -> i64 {
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %v = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    return %v : i64
  }
  // s + the u16 offset at o, or 0 for a null offset.
  func.func private @toff(%c: !llvm.ptr, %s: i64, %o: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = func.call @tr16(%c, %o) : (!llvm.ptr, i64) -> i64
    %z = arith.cmpi eq, %v, %c0 : i64
    %a = arith.addi %s, %v : i64
    %r = arith.select %z, %c0, %a : i64
    return %r : i64
  }
  func.func private @cov_at(%c: !llvm.ptr, %cov: i64, %g: i64) -> i64 {
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %v = func.call @coverage(%t, %n, %cov, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    return %v : i64
  }
  func.func private @cls_at(%c: !llvm.ptr, %cd: i64, %g: i64) -> i64 {
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %v = func.call @classdef(%t, %n, %cd, %g) : (!llvm.ptr, i64, i64, i64) -> i64
    return %v : i64
  }
  func.func private @cur_gid(%c: !llvm.ptr) -> i64 {
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %g = func.call @gid(%c, %idx) : (!llvm.ptr, i64) -> i64
    return %g : i64
  }

  // Rules of a (Class)SequenceRuleSet at rs (kind 1 glyphs, 2 classes of
  // classdef cd): the first one that applies.
  func.func private @ruleset(%c: !llvm.ptr, %rs: i64, %kind: i64, %cd: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %nr = func.call @tr16(%c, %rs) : (!llvm.ptr, i64) -> i64
    %r:2 = scf.while (%k = %c0, %done = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %k, %nr : i64
      %tt = arith.constant true
      %nd = arith.xori %done, %tt : i1
      %go = arith.andi %more, %nd : i1
      scf.condition(%go) %k, %done : i64, i1
    } do {
    ^bb0(%k: i64, %done: i1):
      %k2 = arith.muli %k, %c2 : i64
      %ro0 = arith.addi %rs, %c2 : i64
      %ro = arith.addi %ro0, %k2 : i64
      %rule = func.call @toff(%c, %rs, %ro) : (!llvm.ptr, i64, i64) -> i64
      %gc = func.call @tr16(%c, %rule) : (!llvm.ptr, i64) -> i64
      %scp = arith.addi %rule, %c2 : i64
      %sc = func.call @tr16(%c, %scp) : (!llvm.ptr, i64) -> i64
      %ia = arith.addi %rule, %c4 : i64
      %gm1 = arith.subi %gc, %c1 : i64
      %gm2 = arith.muli %gm1, %c2 : i64
      %recs = arith.addi %ia, %gm2 : i64
      %ok = func.call @rule(%c, %gc, %kind, %ia, %cd, %c0, %c0, %c0, %c0, %c0, %c0, %c0, %c0, %sc, %recs) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %ok : i64, i1
    }
    return %r#1 : i1
  }

  // Chained rules of a (Class)ChainedSequenceRuleSet; classdefs bcd, icd,
  // lcd for kind 2.
  func.func private @chainset(%c: !llvm.ptr, %rs: i64, %kind: i64, %bcd: i64, %icd: i64, %lcd: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %nr = func.call @tr16(%c, %rs) : (!llvm.ptr, i64) -> i64
    %r:2 = scf.while (%k = %c0, %done = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %k, %nr : i64
      %tt = arith.constant true
      %nd = arith.xori %done, %tt : i1
      %go = arith.andi %more, %nd : i1
      scf.condition(%go) %k, %done : i64, i1
    } do {
    ^bb0(%k: i64, %done: i1):
      %k2 = arith.muli %k, %c2 : i64
      %ro0 = arith.addi %rs, %c2 : i64
      %ro = arith.addi %ro0, %k2 : i64
      %rule = func.call @toff(%c, %rs, %ro) : (!llvm.ptr, i64, i64) -> i64
      %bc = func.call @tr16(%c, %rule) : (!llvm.ptr, i64) -> i64
      %ba = arith.addi %rule, %c2 : i64
      %bc2 = arith.muli %bc, %c2 : i64
      %icp = arith.addi %ba, %bc2 : i64
      %ic = func.call @tr16(%c, %icp) : (!llvm.ptr, i64) -> i64
      %ia = arith.addi %icp, %c2 : i64
      %icm1 = arith.subi %ic, %c1 : i64
      %ic2 = arith.muli %icm1, %c2 : i64
      %lcp = arith.addi %ia, %ic2 : i64
      %lc = func.call @tr16(%c, %lcp) : (!llvm.ptr, i64) -> i64
      %la = arith.addi %lcp, %c2 : i64
      %lc2 = arith.muli %lc, %c2 : i64
      %scp = arith.addi %la, %lc2 : i64
      %sc = func.call @tr16(%c, %scp) : (!llvm.ptr, i64) -> i64
      %recs = arith.addi %scp, %c2 : i64
      %ok = func.call @rule(%c, %ic, %kind, %ia, %icd, %bc, %kind, %ba, %bcd, %lc, %kind, %la, %lcd, %sc, %recs) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %ok : i64, i1
    }
    return %r#1 : i1
  }

  func.func private @context(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %fmt = func.call @tr16(%c, %s) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %s6 = arith.addi %s, %c6 : i64
    %f3 = arith.cmpi eq, %fmt, %c3 : i64
    cf.cond_br %f3, ^fmt3, ^covck
  ^covck:
    %cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi sge, %ci, %c0 : i64
    %f1 = arith.cmpi eq, %fmt, %c1 : i64
    %f2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %in, ^which, ^no
  ^which:
    cf.cond_br %f1, ^fmt1, ^w2
  ^w2:
    cf.cond_br %f2, ^fmt2, ^no
  ^fmt1:
    %ns1 = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    cf.br ^set(%ci, %ns1, %s6, %c1, %c0 : i64, i64, i64, i64, i64)
  ^fmt2:
    %cd = func.call @toff(%c, %s, %s4) : (!llvm.ptr, i64, i64) -> i64
    %k = func.call @cls_at(%c, %cd, %g) : (!llvm.ptr, i64, i64) -> i64
    %ns2 = func.call @tr16(%c, %s6) : (!llvm.ptr, i64) -> i64
    %s8 = arith.addi %s, %c8 : i64
    cf.br ^set(%k, %ns2, %s8, %c2, %cd : i64, i64, i64, i64, i64)
  ^set(%i: i64, %nsets: i64, %arr: i64, %kind: i64, %cdv: i64):
    %inr = arith.cmpi ult, %i, %nsets : i64
    cf.cond_br %inr, ^rs, ^no
  ^rs:
    %i2 = arith.muli %i, %c2 : i64
    %ro = arith.addi %arr, %i2 : i64
    %rs = func.call @toff(%c, %s, %ro) : (!llvm.ptr, i64, i64) -> i64
    %hr = arith.cmpi ne, %rs, %c0 : i64
    cf.cond_br %hr, ^apply, ^no
  ^apply:
    %r = func.call @ruleset(%c, %rs, %kind, %cdv) : (!llvm.ptr, i64, i64, i64) -> i1
    return %r : i1
  ^fmt3:
    %gc = func.call @tr16(%c, %s2) : (!llvm.ptr, i64) -> i64
    %sc = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    %cov3 = func.call @toff(%c, %s, %s6) : (!llvm.ptr, i64, i64) -> i64
    %ci3 = func.call @cov_at(%c, %cov3, %g) : (!llvm.ptr, i64, i64) -> i64
    %in3 = arith.cmpi sge, %ci3, %c0 : i64
    cf.cond_br %in3, ^apply3, ^no
  ^apply3:
    %ia = arith.addi %s, %c8 : i64
    %gc2 = arith.muli %gc, %c2 : i64
    %recs = arith.addi %s6, %gc2 : i64
    %r3 = func.call @rule(%c, %gc, %c3, %ia, %s, %c0, %c0, %c0, %c0, %c0, %c0, %c0, %c0, %sc, %recs) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    return %r3 : i1
  ^no:
    return %false : i1
  }

  func.func private @chain(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %false = arith.constant false
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %fmt = func.call @tr16(%c, %s) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %f3 = arith.cmpi eq, %fmt, %c3 : i64
    cf.cond_br %f3, ^fmt3, ^covck
  ^covck:
    %cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi sge, %ci, %c0 : i64
    %f1 = arith.cmpi eq, %fmt, %c1 : i64
    %f2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %in, ^which, ^no
  ^which:
    cf.cond_br %f1, ^fmt1, ^w2
  ^w2:
    cf.cond_br %f2, ^fmt2, ^no
  ^fmt1:
    %ns1 = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    %s6 = arith.addi %s, %c6 : i64
    cf.br ^set(%ci, %ns1, %s6, %c1, %c0, %c0, %c0 : i64, i64, i64, i64, i64, i64, i64)
  ^fmt2:
    %s6b = arith.addi %s, %c6 : i64
    %s8 = arith.addi %s, %c8 : i64
    %s10 = arith.addi %s, %c10 : i64
    %bcd = func.call @toff(%c, %s, %s4) : (!llvm.ptr, i64, i64) -> i64
    %icd = func.call @toff(%c, %s, %s6b) : (!llvm.ptr, i64, i64) -> i64
    %lcd = func.call @toff(%c, %s, %s8) : (!llvm.ptr, i64, i64) -> i64
    %k = func.call @cls_at(%c, %icd, %g) : (!llvm.ptr, i64, i64) -> i64
    %ns2 = func.call @tr16(%c, %s10) : (!llvm.ptr, i64) -> i64
    %s12 = arith.addi %s, %c12 : i64
    cf.br ^set(%k, %ns2, %s12, %c2, %bcd, %icd, %lcd : i64, i64, i64, i64, i64, i64, i64)
  ^set(%i: i64, %nsets: i64, %arr: i64, %kind: i64, %b: i64, %ic: i64, %l: i64):
    %inr = arith.cmpi ult, %i, %nsets : i64
    cf.cond_br %inr, ^rs, ^no
  ^rs:
    %i2 = arith.muli %i, %c2 : i64
    %ro = arith.addi %arr, %i2 : i64
    %rs = func.call @toff(%c, %s, %ro) : (!llvm.ptr, i64, i64) -> i64
    %hr = arith.cmpi ne, %rs, %c0 : i64
    cf.cond_br %hr, ^apply, ^no
  ^apply:
    %r = func.call @chainset(%c, %rs, %kind, %b, %ic, %l) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    return %r : i1
  ^fmt3:
    %bc = func.call @tr16(%c, %s2) : (!llvm.ptr, i64) -> i64
    %ba = arith.addi %s, %c4 : i64
    %bc2 = arith.muli %bc, %c2 : i64
    %icp = arith.addi %ba, %bc2 : i64
    %icn = func.call @tr16(%c, %icp) : (!llvm.ptr, i64) -> i64
    %ia0 = arith.addi %icp, %c2 : i64
    %cov3 = func.call @toff(%c, %s, %ia0) : (!llvm.ptr, i64, i64) -> i64
    %ci3 = func.call @cov_at(%c, %cov3, %g) : (!llvm.ptr, i64, i64) -> i64
    %ia = arith.addi %ia0, %c2 : i64
    %ic2 = arith.muli %icn, %c2 : i64
    %lcp = arith.addi %ia0, %ic2 : i64
    %lcn = func.call @tr16(%c, %lcp) : (!llvm.ptr, i64) -> i64
    %la = arith.addi %lcp, %c2 : i64
    %lc2 = arith.muli %lcn, %c2 : i64
    %scp = arith.addi %la, %lc2 : i64
    %sc = func.call @tr16(%c, %scp) : (!llvm.ptr, i64) -> i64
    %recs = arith.addi %scp, %c2 : i64
    %in3 = arith.cmpi sge, %ci3, %c0 : i64
    cf.cond_br %in3, ^apply3, ^no
  ^apply3:
    %r3 = func.call @rule(%c, %icn, %c3, %ia, %s, %bc, %c3, %ba, %s, %lcn, %c3, %la, %s, %sc, %recs) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    return %r3 : i1
  ^no:
    return %false : i1
  }

  //===-- GSUB subtables ------------------------------------------------===//

  func.func private @adv_idx(%c: !llvm.ptr, %k: i64) {
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %n = arith.addi %idx, %k : i64
    layout.store %n, %c, @ot_ctx::@idx : i64, !llvm.ptr
    return
  }
  func.func private @replace(%c: !llvm.ptr, %g: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    func.call @set_glyph(%c, %idx, %g, %c0, %false, %false) : (!llvm.ptr, i64, i64, i64, i1, i1) -> ()
    func.call @adv_idx(%c, %c1) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @gsub_single(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %ffff = arith.constant 65535 : i64
    %false = arith.constant false
    %true = arith.constant true
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %fmt = func.call @tr16(%c, %s) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi sge, %ci, %c0 : i64
    cf.cond_br %in, ^fmt, ^no
  ^fmt:
    %f1 = arith.cmpi eq, %fmt, %c1 : i64
    %f2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %f1, ^one, ^t2
  ^t2:
    cf.cond_br %f2, ^two, ^no
  ^one:
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %d = func.call @s16(%t, %n, %s4) : (!llvm.ptr, i64, i64) -> i64
    %ng = arith.addi %g, %d : i64
    %ngm = arith.andi %ng, %ffff : i64
    func.call @replace(%c, %ngm) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^two:
    %cnt = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi ult, %ci, %cnt : i64
    cf.cond_br %ok, ^two_go, ^no
  ^two_go:
    %s6 = arith.addi %s, %c6 : i64
    %ng2 = func.call @elt(%c, %s6, %ci) : (!llvm.ptr, i64, i64) -> i64
    func.call @replace(%c, %ng2) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^no:
    return %false : i1
  }

  // Coverage index of the current glyph in the subtable's coverage (at
  // +2) when below the count at +4, with the u16 offset array at +6; the
  // indexed offset (absolute) or 0.
  func.func private @indexed(%c: !llvm.ptr, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %cnt = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    %ge = arith.cmpi sge, %ci, %c0 : i64
    %lt = arith.cmpi slt, %ci, %cnt : i64
    %ok = arith.andi %ge, %lt : i1
    cf.cond_br %ok, ^yes, ^no
  ^yes:
    %ci2 = arith.muli %ci, %c2 : i64
    %s6 = arith.addi %s, %c6 : i64
    %o = arith.addi %s6, %ci2 : i64
    %r = func.call @toff(%c, %s, %o) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  ^no:
    return %c0 : i64
  }

  func.func private @gsub_multiple(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %true = arith.constant true
    %seq = func.call @indexed(%c, %s) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi ne, %seq, %c0 : i64
    cf.cond_br %has, ^go, ^no
  ^go:
    %gc = func.call @tr16(%c, %seq) : (!llvm.ptr, i64) -> i64
    %arr = arith.addi %seq, %c2 : i64
    %one = arith.cmpi eq, %gc, %c1 : i64
    %zero = arith.cmpi eq, %gc, %c0 : i64
    cf.cond_br %one, ^single, ^nz
  ^nz:
    cf.cond_br %zero, ^del, ^many
  ^single:
    %g1 = func.call @elt(%c, %arr, %c0) : (!llvm.ptr, i64, i64) -> i64
    func.call @replace(%c, %g1) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^del:
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    func.call @delete_at(%c, %idx) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^many:
    %idx2 = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %p = func.call @gp(%c, %idx2) : (!llvm.ptr, i64) -> !llvm.ptr
    %gpr = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %lb = arith.andi %gpr, %c4 : i64
    %islig = arith.cmpi ne, %lb, %c0 : i64
    %klass = arith.select %islig, %c2, %c0 : i64
    %lid = func.call @lig_id(%p) : (!llvm.ptr) -> i64
    %nolid = arith.cmpi eq, %lid, %c0 : i64
    %ok = func.call @dup(%c, %idx2, %gc) : (!llvm.ptr, i64, i64) -> i1
    cf.cond_br %ok, ^fill, ^yes
  ^fill:
    scf.for %i = %c0 to %gc step %c1 : i64 {
      %at = arith.addi %idx2, %i : i64
      scf.if %nolid {
        %q = func.call @gp(%c, %at) : (!llvm.ptr, i64) -> !llvm.ptr
        %lv = func.call @lig_mark(%c0, %i) : (i64, i64) -> i64
        func.call @set_lig(%q, %lv) : (!llvm.ptr, i64) -> ()
      }
      %gi = func.call @elt(%c, %arr, %i) : (!llvm.ptr, i64, i64) -> i64
      func.call @set_glyph(%c, %at, %gi, %klass, %false, %true) : (!llvm.ptr, i64, i64, i64, i1, i1) -> ()
    }
    func.call @adv_idx(%c, %gc) : (!llvm.ptr, i64) -> ()
    cf.br ^yes
  ^yes:
    return %true : i1
  ^no:
    return %false : i1
  }

  func.func private @gsub_alternate(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %set = func.call @indexed(%c, %s) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi ne, %set, %c0 : i64
    cf.cond_br %has, ^go, ^no
  ^go:
    // The feature value (1 for an enabled feature) picks the alternate.
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %p = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %gm32 = layout.load %p, @shape_glyph::@mask : !llvm.ptr -> i32
    %gm = arith.extui %gm32 : i32 to i64
    %lm = layout.load %c, @ot_ctx::@mask : !llvm.ptr -> i64
    %m = arith.andi %gm, %lm : i64
    %on = arith.cmpi ne, %m, %c0 : i64
    %cnt = func.call @tr16(%c, %set) : (!llvm.ptr, i64) -> i64
    %any = arith.cmpi ne, %cnt, %c0 : i64
    %ok = arith.andi %on, %any : i1
    cf.cond_br %ok, ^sub, ^no
  ^sub:
    %arr = arith.addi %set, %c2 : i64
    %g = func.call @elt(%c, %arr, %c0) : (!llvm.ptr, i64, i64) -> i64
    func.call @replace(%c, %g) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^no:
    return %false : i1
  }

  func.func private @gsub_ligature(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %true = arith.constant true
    %ls = func.call @indexed(%c, %s) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi ne, %ls, %c0 : i64
    cf.cond_br %has, ^go, ^no
  ^go:
    %mp = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %nl = func.call @tr16(%c, %ls) : (!llvm.ptr, i64) -> i64
    %r:2 = scf.while (%k = %c0, %done = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %k, %nl : i64
      %nd = arith.xori %done, %true : i1
      %go2 = arith.andi %more, %nd : i1
      scf.condition(%go2) %k, %done : i64, i1
    } do {
    ^bb0(%k: i64, %done: i1):
      %k2 = arith.muli %k, %c2 : i64
      %lo0 = arith.addi %ls, %c2 : i64
      %lo = arith.addi %lo0, %k2 : i64
      %lg = func.call @toff(%c, %ls, %lo) : (!llvm.ptr, i64, i64) -> i64
      %glyph = func.call @tr16(%c, %lg) : (!llvm.ptr, i64) -> i64
      %ccp = arith.addi %lg, %c2 : i64
      %cc = func.call @tr16(%c, %ccp) : (!llvm.ptr, i64) -> i64
      %single = arith.cmpi eq, %cc, %c1 : i64
      %applied = scf.if %single -> (i1) {
        func.call @replace(%c, %glyph) : (!llvm.ptr, i64) -> ()
        scf.yield %true : i1
      } else {
        %fits0 = arith.cmpi sge, %cc, %c2 : i64
        %fits1 = arith.cmpi sle, %cc, %c64 : i64
        %fits = arith.andi %fits0, %fits1 : i1
        %a = scf.if %fits -> (i1) {
          %ia = arith.addi %lg, %c4 : i64
          %m:2 = func.call @match_input(%c, %cc, %c1, %ia, %c0, %mp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> (i64, i64)
          %ok = arith.cmpi sge, %m#0, %c0 : i64
          scf.if %ok {
            func.call @ligate(%c, %cc, %m#0, %m#1, %glyph, %mp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
          }
          scf.yield %ok : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %a : i1
      }
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %applied : i64, i1
    }
    return %r#1 : i1
  ^no:
    return %false : i1
  }

  //===-- GPOS subtables ------------------------------------------------===//

  func.func private @vlen(%vf: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %m = arith.andi %vf, %c255 : i64
    %p = math.ctpop %m : i64
    return %p : i64
  }
  func.func private @add32(%p: !llvm.ptr, %v: i64, %which: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %is0 = arith.cmpi eq, %which, %c0 : i64
    %is1 = arith.cmpi eq, %which, %c1 : i64
    cf.cond_br %is0, ^xo, ^n0
  ^n0:
    cf.cond_br %is1, ^yo, ^xa
  ^xo:
    %a = layout.load %p, @shape_glyph::@xo : !llvm.ptr -> i32
    %v32 = arith.trunci %v : i64 to i32
    %s = arith.addi %a, %v32 : i32
    layout.store %s, %p, @shape_glyph::@xo : i32, !llvm.ptr
    return
  ^yo:
    %b = layout.load %p, @shape_glyph::@yo : !llvm.ptr -> i32
    %w32 = arith.trunci %v : i64 to i32
    %t = arith.addi %b, %w32 : i32
    layout.store %t, %p, @shape_glyph::@yo : i32, !llvm.ptr
    return
  ^xa:
    %d = layout.load %p, @shape_glyph::@xa : !llvm.ptr -> i32
    %u32 = arith.trunci %v : i64 to i32
    %u = arith.addi %d, %u32 : i32
    layout.store %u, %p, @shape_glyph::@xa : i32, !llvm.ptr
    return
  }
  // Applies the value record at o (format vf) to glyph i: xPlacement,
  // yPlacement, xAdvance (yAdvance and devices are read past).
  func.func private @apply_value(%c: !llvm.ptr, %i: i64, %vf: i64, %o: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %p = func.call @gp(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %b0 = arith.andi %vf, %c1 : i64
    %h0 = arith.cmpi ne, %b0, %c0 : i64
    %o1 = scf.if %h0 -> (i64) {
      %v = func.call @s16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
      func.call @add32(%p, %v, %c0) : (!llvm.ptr, i64, i64) -> ()
      %x = arith.addi %o, %c2 : i64
      scf.yield %x : i64
    } else {
      scf.yield %o : i64
    }
    %b1 = arith.andi %vf, %c2 : i64
    %h1 = arith.cmpi ne, %b1, %c0 : i64
    %o2 = scf.if %h1 -> (i64) {
      %v = func.call @s16(%t, %n, %o1) : (!llvm.ptr, i64, i64) -> i64
      func.call @add32(%p, %v, %c1) : (!llvm.ptr, i64, i64) -> ()
      %x = arith.addi %o1, %c2 : i64
      scf.yield %x : i64
    } else {
      scf.yield %o1 : i64
    }
    %b2 = arith.andi %vf, %c4 : i64
    %h2 = arith.cmpi ne, %b2, %c0 : i64
    scf.if %h2 {
      %v = func.call @s16(%t, %n, %o2) : (!llvm.ptr, i64, i64) -> i64
      func.call @add32(%p, %v, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func private @gpos_single(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %true = arith.constant true
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %fmt = func.call @tr16(%c, %s) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %s6 = arith.addi %s, %c6 : i64
    %cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %vf = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    %in = arith.cmpi sge, %ci, %c0 : i64
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    cf.cond_br %in, ^fmt, ^no
  ^fmt:
    %f1 = arith.cmpi eq, %fmt, %c1 : i64
    %f2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %f1, ^one, ^t2
  ^t2:
    cf.cond_br %f2, ^two, ^no
  ^one:
    func.call @apply_value(%c, %idx, %vf, %s6) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @adv_idx(%c, %c1) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^two:
    %cnt = func.call @tr16(%c, %s6) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi slt, %ci, %cnt : i64
    cf.cond_br %ok, ^two_go, ^no
  ^two_go:
    %len = func.call @vlen(%vf) : (i64) -> i64
    %l2 = arith.muli %len, %c2 : i64
    %off = arith.muli %ci, %l2 : i64
    %s8 = arith.addi %s, %c8 : i64
    %vo = arith.addi %s8, %off : i64
    func.call @apply_value(%c, %idx, %vf, %vo) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @adv_idx(%c, %c1) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^no:
    return %false : i1
  }

  func.func private @gpos_pair(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %false = arith.constant false
    %true = arith.constant true
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %props = layout.load %c, @ot_ctx::@props : !llvm.ptr -> i64
    %fmt = func.call @tr16(%c, %s) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %s6 = arith.addi %s, %c6 : i64
    %cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %vf1 = func.call @tr16(%c, %s4) : (!llvm.ptr, i64) -> i64
    %vf2 = func.call @tr16(%c, %s6) : (!llvm.ptr, i64) -> i64
    %len1 = func.call @vlen(%vf1) : (i64) -> i64
    %len2 = func.call @vlen(%vf2) : (i64) -> i64
    %in = arith.cmpi sge, %ci, %c0 : i64
    cf.cond_br %in, ^second, ^no
  ^second:
    %j = func.call @next(%c, %idx, %false, %props, %c0, %c0, %c0) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
    %hj = arith.cmpi sge, %j, %c0 : i64
    cf.cond_br %hj, ^fmt, ^no
  ^fmt:
    %g2 = func.call @gid(%c, %j) : (!llvm.ptr, i64) -> i64
    %f1 = arith.cmpi eq, %fmt, %c1 : i64
    %f2 = arith.cmpi eq, %fmt, %c2 : i64
    cf.cond_br %f1, ^one, ^t2
  ^t2:
    cf.cond_br %f2, ^two, ^no
  ^one:
    %s8 = arith.addi %s, %c8 : i64
    %nsets = func.call @tr16(%c, %s8) : (!llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi slt, %ci, %nsets : i64
    cf.cond_br %ok1, ^set, ^no
  ^set:
    %s10 = arith.addi %s, %c10 : i64
    %ci2 = arith.muli %ci, %c2 : i64
    %po = arith.addi %s10, %ci2 : i64
    %ps = func.call @toff(%c, %s, %po) : (!llvm.ptr, i64, i64) -> i64
    %cnt = func.call @tr16(%c, %ps) : (!llvm.ptr, i64) -> i64
    %lsum = arith.addi %len1, %len2 : i64
    %lsum2 = arith.muli %lsum, %c2 : i64
    %rsz = arith.addi %lsum2, %c2 : i64
    %recs = arith.addi %ps, %c2 : i64
    // Binary search of the second glyph.
    %b:2 = scf.while (%lo = %c0, %hi = %cnt) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %sm = arith.addi %lo, %hi : i64
      %mid = arith.shrui %sm, %c1 : i64
      %mo = arith.muli %mid, %rsz : i64
      %rp = arith.addi %recs, %mo : i64
      %v = func.call @tr16(%c, %rp) : (!llvm.ptr, i64) -> i64
      %below = arith.cmpi ult, %v, %g2 : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %below, %m1, %lo : i64
      %nhi = arith.select %below, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %found = arith.cmpi ult, %b#0, %cnt : i64
    cf.cond_br %found, ^chk, ^no
  ^chk:
    %fo = arith.muli %b#0, %rsz : i64
    %rec = arith.addi %recs, %fo : i64
    %sg2 = func.call @tr16(%c, %rec) : (!llvm.ptr, i64) -> i64
    %eq = arith.cmpi eq, %sg2, %g2 : i64
    %v1 = arith.addi %rec, %c2 : i64
    cf.cond_br %eq, ^apply(%v1 : i64), ^no
  ^two:
    %s8b = arith.addi %s, %c8 : i64
    %s10b = arith.addi %s, %c10 : i64
    %s12 = arith.addi %s, %c12 : i64
    %s14 = arith.addi %s, %c14 : i64
    %cd1 = func.call @toff(%c, %s, %s8b) : (!llvm.ptr, i64, i64) -> i64
    %cd2 = func.call @toff(%c, %s, %s10b) : (!llvm.ptr, i64, i64) -> i64
    %n1 = func.call @tr16(%c, %s12) : (!llvm.ptr, i64) -> i64
    %n2 = func.call @tr16(%c, %s14) : (!llvm.ptr, i64) -> i64
    %k1 = func.call @cls_at(%c, %cd1, %g) : (!llvm.ptr, i64, i64) -> i64
    %k2 = func.call @cls_at(%c, %cd2, %g2) : (!llvm.ptr, i64, i64) -> i64
    %in1 = arith.cmpi ult, %k1, %n1 : i64
    %in2 = arith.cmpi ult, %k2, %n2 : i64
    %in12 = arith.andi %in1, %in2 : i1
    cf.cond_br %in12, ^rec2, ^no
  ^rec2:
    %row = arith.muli %k1, %n2 : i64
    %cell = arith.addi %row, %k2 : i64
    %lsumb = arith.addi %len1, %len2 : i64
    %rl = arith.muli %lsumb, %c2 : i64
    %co = arith.muli %cell, %rl : i64
    %s16 = arith.addi %s, %c16 : i64
    %v1b = arith.addi %s16, %co : i64
    cf.br ^apply(%v1b : i64)
  ^apply(%vo: i64):
    func.call @apply_value(%c, %idx, %vf1, %vo) : (!llvm.ptr, i64, i64, i64) -> ()
    %l12 = arith.muli %len1, %c2 : i64
    %vo2 = arith.addi %vo, %l12 : i64
    func.call @apply_value(%c, %j, %vf2, %vo2) : (!llvm.ptr, i64, i64, i64) -> ()
    %has2 = arith.cmpi ne, %len2, %c0 : i64
    %j1 = arith.addi %j, %c1 : i64
    %ni = arith.select %has2, %j1, %j : i64
    layout.store %ni, %c, @ot_ctx::@idx : i64, !llvm.ptr
    return %true : i1
  ^no:
    return %false : i1
  }

  // Anchor at a (formats 1-3: x, y).
  func.func private @anchor(%c: !llvm.ptr, %a: i64) -> (i64, i64) {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %a2 = arith.addi %a, %c2 : i64
    %a4 = arith.addi %a, %c4 : i64
    %x = func.call @s16(%t, %n, %a2) : (!llvm.ptr, i64, i64) -> i64
    %y = func.call @s16(%t, %n, %a4) : (!llvm.ptr, i64, i64) -> i64
    return %x, %y : i64, i64
  }

  // HarfBuzz MarkArray::apply: the current mark (index mi in the mark
  // array ma) onto glyph j's anchor (row of the anchor matrix mb).
  func.func private @mark_apply(%c: !llvm.ptr, %ma: i64, %mi: i64, %mb: i64, %row: i64, %ncls: i64, %j: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %true = arith.constant true
    %mcnt = func.call @tr16(%c, %ma) : (!llvm.ptr, i64) -> i64
    %rows = func.call @tr16(%c, %mb) : (!llvm.ptr, i64) -> i64
    %k1 = arith.cmpi slt, %mi, %mcnt : i64
    %k2 = arith.cmpi slt, %row, %rows : i64
    %k = arith.andi %k1, %k2 : i1
    cf.cond_br %k, ^rec, ^no
  ^rec:
    %mi4 = arith.muli %mi, %c4 : i64
    %r0 = arith.addi %ma, %c2 : i64
    %rec = arith.addi %r0, %mi4 : i64
    %cls = func.call @tr16(%c, %rec) : (!llvm.ptr, i64) -> i64
    %rec2 = arith.addi %rec, %c2 : i64
    %mao = func.call @tr16(%c, %rec2) : (!llvm.ptr, i64) -> i64
    %cok = arith.cmpi slt, %cls, %ncls : i64
    cf.cond_br %cok, ^anc, ^no
  ^anc:
    %rr = arith.muli %row, %ncls : i64
    %cell = arith.addi %rr, %cls : i64
    %cell2 = arith.muli %cell, %c2 : i64
    %ao0 = arith.addi %mb, %c2 : i64
    %ao = arith.addi %ao0, %cell2 : i64
    %bao = func.call @tr16(%c, %ao) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi ne, %bao, %c0 : i64
    cf.cond_br %found, ^set, ^no
  ^set:
    %maa = arith.addi %ma, %mao : i64
    %baa = arith.addi %mb, %bao : i64
    %m:2 = func.call @anchor(%c, %maa) : (!llvm.ptr, i64) -> (i64, i64)
    %b:2 = func.call @anchor(%c, %baa) : (!llvm.ptr, i64) -> (i64, i64)
    %xo = arith.subi %b#0, %m#0 : i64
    %yo = arith.subi %b#1, %m#1 : i64
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %p = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %xo32 = arith.trunci %xo : i64 to i32
    %yo32 = arith.trunci %yo : i64 to i32
    layout.store %xo32, %p, @shape_glyph::@xo : i32, !llvm.ptr
    layout.store %yo32, %p, @shape_glyph::@yo : i32, !llvm.ptr
    %ch = arith.subi %j, %idx : i64
    %ch32 = arith.trunci %ch : i64 to i32
    %one = arith.constant 1 : i32
    layout.store %ch32, %p, @shape_glyph::@chain : i32, !llvm.ptr
    layout.store %one, %p, @shape_glyph::@atype : i32, !llvm.ptr
    func.call @adv_idx(%c, %c1) : (!llvm.ptr, i64) -> ()
    return %true : i1
  ^no:
    return %false : i1
  }

  // MarkBasePos's acceptance of j: not a later glyph of a multiple
  // substitution's sequence (HarfBuzz MarkBasePosFormat1::accept).
  func.func private @accept(%c: !llvm.ptr, %j: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %x40 = arith.constant 64 : i64
    %true = arith.constant true
    %p = func.call @gp(%c, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = func.call @fld_gprops(%p) : (!llvm.ptr) -> i64
    %mb = arith.andi %g, %x40 : i64
    %notmul = arith.cmpi eq, %mb, %c0 : i64
    %comp = func.call @lig_comp(%p) : (!llvm.ptr) -> i64
    %c0c = arith.cmpi eq, %comp, %c0 : i64
    %first = arith.cmpi eq, %j, %c0 : i64
    %a0 = arith.ori %notmul, %c0c : i1
    %a1 = arith.ori %a0, %first : i1
    cf.cond_br %a1, ^yes, ^prev
  ^prev:
    %jm = arith.subi %j, %c1 : i64
    %q = func.call @gp(%c, %jm) : (!llvm.ptr, i64) -> !llvm.ptr
    %qm = func.call @is_mark(%q) : (!llvm.ptr) -> i1
    %qg = func.call @fld_gprops(%q) : (!llvm.ptr) -> i64
    %qmb = arith.andi %qg, %x40 : i64
    %qnm = arith.cmpi eq, %qmb, %c0 : i64
    %id1 = func.call @lig_id(%p) : (!llvm.ptr) -> i64
    %id2 = func.call @lig_id(%q) : (!llvm.ptr) -> i64
    %idd = arith.cmpi ne, %id1, %id2 : i64
    %qc = func.call @lig_comp(%q) : (!llvm.ptr) -> i64
    %qc1 = arith.addi %qc, %c1 : i64
    %cd = arith.cmpi ne, %comp, %qc1 : i64
    %b0 = arith.ori %qm, %qnm : i1
    %b1 = arith.ori %b0, %idd : i1
    %b2 = arith.ori %b1, %cd : i1
    return %b2 : i1
  ^yes:
    return %true : i1
  }

  // The nearest preceding glyph that is not a mark (skipping as the
  // lookup's matcher with IgnoreMarks); with check, MarkBasePos's
  // acceptance or coverage by cov.  -1 when none.
  func.func private @find_base(%c: !llvm.ptr, %check: i1, %cov: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %r:2 = scf.while (%j = %idx, %res = %cm1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sgt, %j, %c0 : i64
      %open = arith.cmpi eq, %res, %cm1 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %j, %res : i64, i64
    } do {
    ^bb0(%j: i64, %res: i64):
      %jm = arith.subi %j, %c1 : i64
      %s = func.call @step(%c, %jm, %false, %c8, %c0, %c0, %c0) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
      %m = arith.cmpi eq, %s, %c0 : i64
      %acc = scf.if %m -> (i1) {
        %need = arith.andi %check, %true : i1
        %a = scf.if %need -> (i1) {
          %ok = func.call @accept(%c, %jm) : (!llvm.ptr, i64) -> i1
          %g = func.call @gid(%c, %jm) : (!llvm.ptr, i64) -> i64
          %ci = func.call @cov_at(%c, %cov, %g) : (!llvm.ptr, i64, i64) -> i64
          %cv = arith.cmpi sge, %ci, %c0 : i64
          %o = arith.ori %ok, %cv : i1
          scf.yield %o : i1
        } else {
          scf.yield %true : i1
        }
        scf.yield %a : i1
      } else {
        scf.yield %false : i1
      }
      %nr = arith.select %acc, %jm, %cm1 : i64
      scf.yield %jm, %nr : i64, i64
    }
    return %r#1 : i64
  }

  func.func private @gpos_markbase(%c: !llvm.ptr, %s: i64, %lig: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %false = arith.constant false
    %true = arith.constant true
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %s6 = arith.addi %s, %c6 : i64
    %s8 = arith.addi %s, %c8 : i64
    %s10 = arith.addi %s, %c10 : i64
    %mcov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %bcov = func.call @toff(%c, %s, %s4) : (!llvm.ptr, i64, i64) -> i64
    %ncls = func.call @tr16(%c, %s6) : (!llvm.ptr, i64) -> i64
    %ma = func.call @toff(%c, %s, %s8) : (!llvm.ptr, i64, i64) -> i64
    %ba = func.call @toff(%c, %s, %s10) : (!llvm.ptr, i64, i64) -> i64
    %mi = func.call @cov_at(%c, %mcov, %g) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi sge, %mi, %c0 : i64
    cf.cond_br %in, ^base, ^no
  ^base:
    %nl = arith.xori %lig, %true : i1
    %j = func.call @find_base(%c, %nl, %bcov) : (!llvm.ptr, i1, i64) -> i64
    %hj = arith.cmpi sge, %j, %c0 : i64
    cf.cond_br %hj, ^cov, ^no
  ^cov:
    %gj = func.call @gid(%c, %j) : (!llvm.ptr, i64) -> i64
    %bi = func.call @cov_at(%c, %bcov, %gj) : (!llvm.ptr, i64, i64) -> i64
    %hb = arith.cmpi sge, %bi, %c0 : i64
    cf.cond_br %hb, ^kind, ^no
  ^kind:
    cf.cond_br %lig, ^ligature, ^plain
  ^plain:
    %r = func.call @mark_apply(%c, %ma, %mi, %ba, %bi, %ncls, %j) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    return %r : i1
  ^ligature:
    // LigatureArray -> LigatureAttach (rows = components).
    %lcnt = func.call @tr16(%c, %ba) : (!llvm.ptr, i64) -> i64
    %lin = arith.cmpi slt, %bi, %lcnt : i64
    cf.cond_br %lin, ^attach, ^no
  ^attach:
    %bi2 = arith.muli %bi, %c2 : i64
    %lo0 = arith.addi %ba, %c2 : i64
    %lo = arith.addi %lo0, %bi2 : i64
    %la = func.call @toff(%c, %ba, %lo) : (!llvm.ptr, i64, i64) -> i64
    %comps = func.call @tr16(%c, %la) : (!llvm.ptr, i64) -> i64
    %hc = arith.cmpi ne, %comps, %c0 : i64
    cf.cond_br %hc, ^comp, ^no
  ^comp:
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %pb = func.call @gp(%c, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %pm = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %lid = func.call @lig_id(%pb) : (!llvm.ptr) -> i64
    %mid = func.call @lig_id(%pm) : (!llvm.ptr) -> i64
    %mcomp = func.call @lig_comp(%pm) : (!llvm.ptr) -> i64
    %k0 = arith.cmpi ne, %lid, %c0 : i64
    %k1 = arith.cmpi eq, %lid, %mid : i64
    %k2 = arith.cmpi sgt, %mcomp, %c0 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %same = arith.andi %k01, %k2 : i1
    %mn = arith.minui %comps, %mcomp : i64
    %ci0 = arith.subi %mn, %c1 : i64
    %last = arith.subi %comps, %c1 : i64
    %ci = arith.select %same, %ci0, %last : i64
    %r2 = func.call @mark_apply(%c, %ma, %mi, %la, %ci, %ncls, %j) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    return %r2 : i1
  ^no:
    return %false : i1
  }

  func.func private @gpos_markmark(%c: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %nign = arith.constant -15 : i64
    %false = arith.constant false
    %g = func.call @cur_gid(%c) : (!llvm.ptr) -> i64
    %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
    %props = layout.load %c, @ot_ctx::@props : !llvm.ptr -> i64
    %s2 = arith.addi %s, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %s6 = arith.addi %s, %c6 : i64
    %s8 = arith.addi %s, %c8 : i64
    %s10 = arith.addi %s, %c10 : i64
    %m1cov = func.call @toff(%c, %s, %s2) : (!llvm.ptr, i64, i64) -> i64
    %m2cov = func.call @toff(%c, %s, %s4) : (!llvm.ptr, i64, i64) -> i64
    %ncls = func.call @tr16(%c, %s6) : (!llvm.ptr, i64) -> i64
    %m1a = func.call @toff(%c, %s, %s8) : (!llvm.ptr, i64, i64) -> i64
    %m2a = func.call @toff(%c, %s, %s10) : (!llvm.ptr, i64, i64) -> i64
    %mi = func.call @cov_at(%c, %m1cov, %g) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi sge, %mi, %c0 : i64
    cf.cond_br %in, ^prev, ^no
  ^prev:
    %pp = arith.andi %props, %nign : i64
    %j = func.call @prev(%c, %idx, %false, %pp, %c0, %c0, %c0) : (!llvm.ptr, i64, i1, i64, i64, i64, i64) -> i64
    %hj = arith.cmpi sge, %j, %c0 : i64
    cf.cond_br %hj, ^mk, ^no
  ^mk:
    %pj = func.call @gp(%c, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %ism = func.call @is_mark(%pj) : (!llvm.ptr) -> i1
    cf.cond_br %ism, ^ids, ^no
  ^ids:
    %pc = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %id1 = func.call @lig_id(%pc) : (!llvm.ptr) -> i64
    %id2 = func.call @lig_id(%pj) : (!llvm.ptr) -> i64
    %cp1 = func.call @lig_comp(%pc) : (!llvm.ptr) -> i64
    %cp2 = func.call @lig_comp(%pj) : (!llvm.ptr) -> i64
    %eq = arith.cmpi eq, %id1, %id2 : i64
    %z1 = arith.cmpi eq, %id1, %c0 : i64
    %ceq = arith.cmpi eq, %cp1, %cp2 : i64
    %good_eq = arith.ori %z1, %ceq : i1
    %i1nz = arith.cmpi sgt, %id1, %c0 : i64
    %i2nz = arith.cmpi sgt, %id2, %c0 : i64
    %c1z = arith.cmpi eq, %cp1, %c0 : i64
    %c2z = arith.cmpi eq, %cp2, %c0 : i64
    %l1 = arith.andi %i1nz, %c1z : i1
    %l2 = arith.andi %i2nz, %c2z : i1
    %good_ne = arith.ori %l1, %l2 : i1
    %good = arith.select %eq, %good_eq, %good_ne : i1
    cf.cond_br %good, ^cov2, ^no
  ^cov2:
    %gj = func.call @gid(%c, %j) : (!llvm.ptr, i64) -> i64
    %m2i = func.call @cov_at(%c, %m2cov, %gj) : (!llvm.ptr, i64, i64) -> i64
    %h2 = arith.cmpi sge, %m2i, %c0 : i64
    cf.cond_br %h2, ^apply, ^no
  ^apply:
    %r = func.call @mark_apply(%c, %m1a, %mi, %m2a, %m2i, %ncls, %j) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    return %r : i1
  ^no:
    return %false : i1
  }

  //===-- lookups -------------------------------------------------------===//

  // Lookup li of the context's table: (offset, type, props, subtables).
  func.func private @lookup_hdr(%c: !llvm.ptr, %li: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %ll = func.call @tr16(%c, %c8) : (!llvm.ptr, i64) -> i64
    %li2 = arith.muli %li, %c2 : i64
    %e0 = arith.addi %ll, %c2 : i64
    %ep = arith.addi %e0, %li2 : i64
    %lo = func.call @toff(%c, %ll, %ep) : (!llvm.ptr, i64, i64) -> i64
    %type = func.call @tr16(%c, %lo) : (!llvm.ptr, i64) -> i64
    %lo2 = arith.addi %lo, %c2 : i64
    %flag = func.call @tr16(%c, %lo2) : (!llvm.ptr, i64) -> i64
    %lo4 = arith.addi %lo, %c4 : i64
    %sc0 = func.call @tr16(%c, %lo4) : (!llvm.ptr, i64) -> i64
    // A null lookup offset is an empty lookup (HarfBuzz's Null object).
    %nul = arith.cmpi eq, %lo, %c0 : i64
    %sc = arith.select %nul, %c0, %sc0 : i64
    %fs = arith.andi %flag, %c16 : i64
    %hfs = arith.cmpi ne, %fs, %c0 : i64
    %sc2 = arith.muli %sc, %c2 : i64
    %mo0 = arith.addi %lo, %c6 : i64
    %mo = arith.addi %mo0, %sc2 : i64
    %mfs = func.call @tr16(%c, %mo) : (!llvm.ptr, i64) -> i64
    %mfss = arith.shli %mfs, %c16 : i64
    %withset = arith.ori %flag, %mfss : i64
    %props = arith.select %hfs, %withset, %flag : i64
    return %lo, %type, %props, %sc : i64, i64, i64, i64
  }

  // One subtable (at s) of lookup type `type` at the current glyph.
  func.func private @subtable(%c: !llvm.ptr, %type0: i64, %s0: i64) -> i1 {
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
    %false = arith.constant false
    %true = arith.constant true
    %table = layout.load %c, @ot_ctx::@table : !llvm.ptr -> i64
    %pos = arith.cmpi eq, %table, %c1 : i64
    // Extension: (type, 32-bit offset) at +2 / +4.
    %ext_t = arith.select %pos, %c9, %c7 : i64
    %isext = arith.cmpi eq, %type0, %ext_t : i64
    %s2 = arith.addi %s0, %c2 : i64
    %s4 = arith.addi %s0, %c4 : i64
    %et = func.call @tr16(%c, %s2) : (!llvm.ptr, i64) -> i64
    %t = layout.load %c, @ot_ctx::@t : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @ot_ctx::@n : !llvm.ptr -> i64
    %eo = func.call @r32(%t, %n, %s4) : (!llvm.ptr, i64, i64) -> i64
    %es = arith.addi %s0, %eo : i64
    %type = arith.select %isext, %et, %type0 : i64
    %s = arith.select %isext, %es, %s0 : i64
    cf.cond_br %pos, ^gpos, ^gsub
  ^gsub:
    cf.switch %type : i64, [
      default: ^no,
      1: ^g1,
      2: ^g2,
      3: ^g3,
      4: ^g4,
      5: ^ctx,
      6: ^chn
    ]
  ^gpos:
    cf.switch %type : i64, [
      default: ^no,
      1: ^p1,
      2: ^p2,
      4: ^p4,
      5: ^p5,
      6: ^p6,
      7: ^ctx,
      8: ^chn
    ]
  ^g1:
    %r1 = func.call @gsub_single(%c, %s) : (!llvm.ptr, i64) -> i1
    return %r1 : i1
  ^g2:
    %r2 = func.call @gsub_multiple(%c, %s) : (!llvm.ptr, i64) -> i1
    return %r2 : i1
  ^g3:
    %r3 = func.call @gsub_alternate(%c, %s) : (!llvm.ptr, i64) -> i1
    return %r3 : i1
  ^g4:
    %r4 = func.call @gsub_ligature(%c, %s) : (!llvm.ptr, i64) -> i1
    return %r4 : i1
  ^ctx:
    %r5 = func.call @context(%c, %s) : (!llvm.ptr, i64) -> i1
    return %r5 : i1
  ^chn:
    %r6 = func.call @chain(%c, %s) : (!llvm.ptr, i64) -> i1
    return %r6 : i1
  ^p1:
    %q1 = func.call @gpos_single(%c, %s) : (!llvm.ptr, i64) -> i1
    return %q1 : i1
  ^p2:
    %q2 = func.call @gpos_pair(%c, %s) : (!llvm.ptr, i64) -> i1
    return %q2 : i1
  ^p4:
    %q4 = func.call @gpos_markbase(%c, %s, %false) : (!llvm.ptr, i64, i1) -> i1
    return %q4 : i1
  ^p5:
    %q5 = func.call @gpos_markbase(%c, %s, %true) : (!llvm.ptr, i64, i1) -> i1
    return %q5 : i1
  ^p6:
    %q6 = func.call @gpos_markmark(%c, %s) : (!llvm.ptr, i64) -> i1
    return %q6 : i1
  ^no:
    return %false : i1
  }

  // The first subtable of lookup lo (type, sc subtables) applying here.
  func.func private @subtables(%c: !llvm.ptr, %lo: i64, %type: i64, %sc: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %false = arith.constant false
    %true = arith.constant true
    %r:2 = scf.while (%k = %c0, %done = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %k, %sc : i64
      %nd = arith.xori %done, %true : i1
      %go = arith.andi %more, %nd : i1
      scf.condition(%go) %k, %done : i64, i1
    } do {
    ^bb0(%k: i64, %done: i1):
      %k2 = arith.muli %k, %c2 : i64
      %o0 = arith.addi %lo, %c6 : i64
      %o = arith.addi %o0, %k2 : i64
      %s = func.call @toff(%c, %lo, %o) : (!llvm.ptr, i64, i64) -> i64
      %some = arith.cmpi ne, %s, %c0 : i64
      %ok = scf.if %some -> (i1) {
        %v = func.call @subtable(%c, %type, %s) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %v : i1
      } else {
        scf.yield %false : i1
      }
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %ok : i64, i1
    }
    return %r#1 : i1
  }

  // A nested lookup at the current glyph (contextual lookups), depth <= 8.
  func.func private @recurse(%c: !llvm.ptr, %li: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %d = layout.load %c, @ot_ctx::@depth : !llvm.ptr -> i64
    %ops = layout.load %c, @ot_ctx::@ops : !llvm.ptr -> i64
    %deep = arith.cmpi sge, %d, %c8 : i64
    %spent = arith.cmpi sle, %ops, %c0 : i64
    %stop = arith.ori %deep, %spent : i1
    cf.cond_br %stop, ^no, ^go
  ^go:
    %ops1 = arith.subi %ops, %c1 : i64
    layout.store %ops1, %c, @ot_ctx::@ops : i64, !llvm.ptr
    %h:4 = func.call @lookup_hdr(%c, %li) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %old = layout.load %c, @ot_ctx::@props : !llvm.ptr -> i64
    %d1 = arith.addi %d, %c1 : i64
    layout.store %d1, %c, @ot_ctx::@depth : i64, !llvm.ptr
    layout.store %h#2, %c, @ot_ctx::@props : i64, !llvm.ptr
    %r = func.call @subtables(%c, %h#0, %h#1, %h#3) : (!llvm.ptr, i64, i64, i64) -> i1
    layout.store %old, %c, @ot_ctx::@props : i64, !llvm.ptr
    layout.store %d, %c, @ot_ctx::@depth : i64, !llvm.ptr
    return %r : i1
  ^no:
    return %false : i1
  }

  // Lookup li over the whole buffer (HarfBuzz apply_forward).
  func.func private @apply_lookup(%c: !llvm.ptr, %li: i64, %mask: i64, %flags: i64, %d4: i64, %d0: i64, %d9: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %h:4 = func.call @lookup_hdr(%c, %li) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %table = layout.load %c, @ot_ctx::@table : !llvm.ptr -> i64
    %gsub = arith.cmpi eq, %table, %c0 : i64
    %rev = arith.cmpi eq, %h#1, %c8 : i64
    %skip = arith.andi %gsub, %rev : i1
    cf.cond_br %skip, ^done, ^go
  ^go:
    %zj = arith.andi %flags, %c1 : i64
    %znj0 = arith.andi %flags, %c2 : i64
    %znj = arith.shrui %znj0, %c1 : i64
    layout.store %mask, %c, @ot_ctx::@mask : i64, !llvm.ptr
    layout.store %h#2, %c, @ot_ctx::@props : i64, !llvm.ptr
    layout.store %zj, %c, @ot_ctx::@zwj : i64, !llvm.ptr
    layout.store %znj, %c, @ot_ctx::@zwnj : i64, !llvm.ptr
    layout.store %c0, %c, @ot_ctx::@idx : i64, !llvm.ptr
    %w = scf.while (%run = %c0) : (i64) -> i64 {
      %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
      %len = func.call @blen(%c) : (!llvm.ptr) -> i64
      %err = layout.load %c, @ot_ctx::@err : !llvm.ptr -> i64
      %more = arith.cmpi slt, %idx, %len : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %run : i64
    } do {
    ^bb0(%run: i64):
      %idx = layout.load %c, @ot_ctx::@idx : !llvm.ptr -> i64
      %p = func.call @gp(%c, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
      %gm32 = layout.load %p, @shape_glyph::@mask : !llvm.ptr -> i32
      %gm = arith.extui %gm32 : i32 to i64
      %mm = arith.andi %gm, %mask : i64
      %on0 = arith.cmpi ne, %mm, %c0 : i64
      // No subtable's coverage can hold a glyph outside the digest.
      %g32 = layout.load %p, @shape_glyph::@gid : !llvm.ptr -> i32
      %g = arith.extui %g32 : i32 to i64
      %may = func.call @digest_has(%d4, %d0, %d9, %g) : (i64, i64, i64, i64) -> i1
      %on = arith.andi %on0, %may : i1
      %applied = scf.if %on -> (i1) {
        %okp = func.call @glyph_ok(%c, %idx, %h#2) : (!llvm.ptr, i64, i64) -> i1
        %a = scf.if %okp -> (i1) {
          %r = func.call @subtables(%c, %h#0, %h#1, %h#3) : (!llvm.ptr, i64, i64, i64) -> i1
          scf.yield %r : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %a : i1
      } else {
        scf.yield %false : i1
      }
      scf.if %applied {
      } else {
        func.call @adv_idx(%c, %c1) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %run : i64
    }
    cf.br ^done
  ^done:
    return
  }

  // Context for font f's table at offset to / length tn (table 0 GSUB,
  // 1 GPOS) on buffer b.
  func.func private @ctx_init(%c: !llvm.ptr, %f: !llvm.ptr, %b: !llvm.ptr, %table: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %d = layout.load %f, @font::@data : !llvm.ptr -> !llvm.ptr
    %gso = layout.load %f, @font::@gsub : !llvm.ptr -> i64
    %gsl = layout.load %f, @font::@gsub_len : !llvm.ptr -> i64
    %gpo = layout.load %f, @font::@gpos : !llvm.ptr -> i64
    %gpl = layout.load %f, @font::@gpos_len : !llvm.ptr -> i64
    %gdo = layout.load %f, @font::@gdef : !llvm.ptr -> i64
    %gdl = layout.load %f, @font::@gdef_len : !llvm.ptr -> i64
    %pos = arith.cmpi ne, %table, %c0 : i64
    %to = arith.select %pos, %gpo, %gso : i64
    %tn = arith.select %pos, %gpl, %gsl : i64
    %t = llvm.getelementptr %d[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %gd = llvm.getelementptr %d[%gdo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %b, %c, @ot_ctx::@buf : !llvm.ptr, !llvm.ptr
    layout.store %t, %c, @ot_ctx::@t : !llvm.ptr, !llvm.ptr
    layout.store %tn, %c, @ot_ctx::@n : i64, !llvm.ptr
    layout.store %table, %c, @ot_ctx::@table : i64, !llvm.ptr
    layout.store %gd, %c, @ot_ctx::@gd : !llvm.ptr, !llvm.ptr
    layout.store %gdl, %c, @ot_ctx::@gdn : i64, !llvm.ptr
    %cd = func.call @r16(%gd, %gdl, %c4) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi ne, %cd, %c0 : i64
    %hc = arith.extui %has : i1 to i64
    layout.store %hc, %c, @ot_ctx::@classes : i64, !llvm.ptr
    layout.store %c0, %c, @ot_ctx::@depth : i64, !llvm.ptr
    layout.store %c0, %c, @ot_ctx::@err : i64, !llvm.ptr
    // HarfBuzz's limits: max_len = max(64 len, 16384) records, max_ops =
    // max(1024 len, 16384) nested lookups (hb-buffer.hh
    // HB_BUFFER_MAX_LEN_*, HB_BUFFER_MAX_OPS_*).
    %blen = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %c16384 = arith.constant 16384 : i64
    %ml0 = arith.muli %blen, %c64 : i64
    %ml = arith.maxsi %ml0, %c16384 : i64
    %mo0 = arith.muli %blen, %c1024 : i64
    %mo = arith.maxsi %mo0, %c16384 : i64
    layout.store %ml, %c, @ot_ctx::@max_len : i64, !llvm.ptr
    layout.store %mo, %c, @ot_ctx::@ops : i64, !llvm.ptr
    layout.store %c0, %c, @ot_ctx::@idx : i64, !llvm.ptr
    return
  }

  // The plan's entries of one table (@ot_entry), in order.
  func.func private @run_entries(%c: !llvm.ptr, %e: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %esz = layout.size @ot_entry
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %esz : i64
      %p = llvm.getelementptr %e[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %li32 = layout.load %p, @ot_entry::@lookup : !llvm.ptr -> i32
      %m32 = layout.load %p, @ot_entry::@mask : !llvm.ptr -> i32
      %f32 = layout.load %p, @ot_entry::@flags : !llvm.ptr -> i32
      %d4 = layout.load %p, @ot_entry::@d4 : !llvm.ptr -> i64
      %d0 = layout.load %p, @ot_entry::@d0 : !llvm.ptr -> i64
      %d9 = layout.load %p, @ot_entry::@d9 : !llvm.ptr -> i64
      %li = arith.extui %li32 : i32 to i64
      %m = arith.extui %m32 : i32 to i64
      %fl = arith.extui %f32 : i32 to i64
      func.call @apply_lookup(%c, %li, %m, %fl, %d4, %d0, %d9) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  //===-- glyph set digests (HarfBuzz hb_set_digest_t) ------------------===//

  // One 64-bit Bloom word of glyph bits g >> shift, with glyphs [a, b]
  // added (hb_set_digest_bits_pattern_t::add_range).
  func.func private @digest_word(%m: i64, %shift: i64, %a: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %all = arith.constant -1 : i64
    %ah = arith.shrui %a, %shift : i64
    %bh = arith.shrui %b, %shift : i64
    %span = arith.subi %bh, %ah : i64
    %wide = arith.cmpi uge, %span, %c63 : i64
    %ai = arith.andi %ah, %c63 : i64
    %bi = arith.andi %bh, %c63 : i64
    %ma = arith.shli %c1, %ai : i64
    %mb = arith.shli %c1, %bi : i64
    %d = arith.subi %mb, %ma : i64
    %s = arith.addi %mb, %d : i64
    %wrap = arith.cmpi ult, %mb, %ma : i64
    %w = arith.extui %wrap : i1 to i64
    %bits = arith.subi %s, %w : i64
    %r0 = arith.ori %m, %bits : i64
    %r = arith.select %wide, %all, %r0 : i64
    return %r : i64
  }
  // Adds glyphs [a, b] to the digest d (3 words: shifts 4, 0, 9).
  func.func private @digest_add(%d: !llvm.ptr, %a: i64, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %p1 = llvm.getelementptr %d[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %d[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w0 = llvm.load %d : !llvm.ptr -> i64
    %w1 = llvm.load %p1 : !llvm.ptr -> i64
    %w2 = llvm.load %p2 : !llvm.ptr -> i64
    %n0 = func.call @digest_word(%w0, %c4, %a, %b) : (i64, i64, i64, i64) -> i64
    %n1 = func.call @digest_word(%w1, %c0, %a, %b) : (i64, i64, i64, i64) -> i64
    %n2 = func.call @digest_word(%w2, %c9, %a, %b) : (i64, i64, i64, i64) -> i64
    llvm.store %n0, %d : i64, !llvm.ptr
    llvm.store %n1, %p1 : i64, !llvm.ptr
    llvm.store %n2, %p2 : i64, !llvm.ptr
    return
  }
  // Whether the digest (d4, d0, d9) may hold glyph g.
  func.func private @digest_has(%d4: i64, %d0: i64, %d9: i64, %g: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c63 = arith.constant 63 : i64
    %g4 = arith.shrui %g, %c4 : i64
    %g9 = arith.shrui %g, %c9 : i64
    %i4 = arith.andi %g4, %c63 : i64
    %i0 = arith.andi %g, %c63 : i64
    %i9 = arith.andi %g9, %c63 : i64
    %b4 = arith.shrui %d4, %i4 : i64
    %b0 = arith.shrui %d0, %i0 : i64
    %b9 = arith.shrui %d9, %i9 : i64
    %a = arith.andi %b4, %b0 : i64
    %a9 = arith.andi %a, %b9 : i64
    %bit = arith.andi %a9, %c1 : i64
    %r = arith.cmpi ne, %bit, %c0 : i64
    return %r : i1
  }
  // Adds the glyphs of the Coverage table at cov (0: none) to d.
  func.func private @coverage_digest(%t: !llvm.ptr, %n: i64, %cov: i64, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %some = arith.cmpi ne, %cov, %c0 : i64
    scf.if %some {
      %fmt = func.call @r16(%t, %n, %cov) : (!llvm.ptr, i64, i64) -> i64
      %cp = arith.addi %cov, %c2 : i64
      %cnt = func.call @r16(%t, %n, %cp) : (!llvm.ptr, i64, i64) -> i64
      %arr = arith.addi %cov, %c4 : i64
      %f1 = arith.cmpi eq, %fmt, %c1 : i64
      %f2 = arith.cmpi eq, %fmt, %c2 : i64
      scf.if %f1 {
        scf.for %i = %c0 to %cnt step %c1 : i64 {
          %i2 = arith.muli %i, %c2 : i64
          %o = arith.addi %arr, %i2 : i64
          %g = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
          func.call @digest_add(%d, %g, %g) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.if %f2 {
        scf.for %i = %c0 to %cnt step %c1 : i64 {
          %i6 = arith.muli %i, %c6 : i64
          %o = arith.addi %arr, %i6 : i64
          %o2 = arith.addi %o, %c2 : i64
          %a = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
          %b = func.call @r16(%t, %n, %o2) : (!llvm.ptr, i64, i64) -> i64
          %ok = arith.cmpi ule, %a, %b : i64
          scf.if %ok {
            func.call @digest_add(%d, %a, %b) : (!llvm.ptr, i64, i64) -> ()
          }
        }
      }
    }
    return
  }
  // s + the u16 offset at o of table (t, n), 0 for a null offset.
  func.func private @off16(%t: !llvm.ptr, %n: i64, %s: i64, %o: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    %z = arith.cmpi eq, %v, %c0 : i64
    %a = arith.addi %s, %v : i64
    %r = arith.select %z, %c0, %a : i64
    return %r : i64
  }
  // The Coverage a subtable (at s, lookup type ty of table 0 GSUB / 1
  // GPOS, extensions resolved) checks the current glyph against first:
  // its offset, or 0 when the subtable applies to nothing.
  func.func private @first_coverage(%t: !llvm.ptr, %n: i64, %table: i64, %ty: i64, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %pos = arith.cmpi eq, %table, %c1 : i64
    %s2 = arith.addi %s, %c2 : i64
    %plain = func.call @off16(%t, %n, %s, %s2) : (!llvm.ptr, i64, i64, i64) -> i64
    // GSUB 5 / 6 and GPOS 7 / 8 are (chained) contexts.
    %ctx_t = arith.select %pos, %c6, %c4 : i64
    %k = arith.subi %ty, %ctx_t : i64
    %isctx = arith.cmpi eq, %k, %c1 : i64
    %ischn = arith.cmpi eq, %k, %c2 : i64
    %fmt = func.call @r16(%t, %n, %s) : (!llvm.ptr, i64, i64) -> i64
    %f3 = arith.cmpi eq, %fmt, %c3 : i64
    cf.cond_br %isctx, ^ctx, ^n1
  ^n1:
    cf.cond_br %ischn, ^chn, ^simple
  ^ctx:
    cf.cond_br %f3, ^ctx3, ^done(%plain : i64)
  ^ctx3:
    %s6 = arith.addi %s, %c6 : i64
    %c3o = func.call @off16(%t, %n, %s, %s6) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^done(%c3o : i64)
  ^chn:
    cf.cond_br %f3, ^chn3, ^done(%plain : i64)
  ^chn3:
    %bc = func.call @r16(%t, %n, %s2) : (!llvm.ptr, i64, i64) -> i64
    %bc2 = arith.muli %bc, %c2 : i64
    %s4 = arith.addi %s, %c4 : i64
    %icp = arith.addi %s4, %bc2 : i64
    %ia0 = arith.addi %icp, %c2 : i64
    %c3c = func.call @off16(%t, %n, %s, %ia0) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^done(%c3c : i64)
  ^simple:
    // GSUB 1-4, GPOS 1, 2, 4-6; GSUB 8 and GPOS 3 are never applied.
    %g8 = arith.cmpi eq, %ty, %c3 : i64
    %curs = arith.andi %pos, %g8 : i1
    %c8 = arith.constant 8 : i64
    %r8 = arith.cmpi eq, %ty, %c8 : i64
    %npos = arith.xori %pos, %curs : i1
    %rev = arith.andi %r8, %npos : i1
    %never = arith.ori %curs, %rev : i1
    %v = arith.select %never, %c0, %plain : i64
    cf.br ^done(%v : i64)
  ^done(%r: i64):
    return %r : i64
  }
  // The digest of lookup li of table (t, n) (0 GSUB, 1 GPOS) into d.
  func.func private @lookup_digest(%t: !llvm.ptr, %n: i64, %table: i64, %li: i64, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %ll = func.call @r16(%t, %n, %c8) : (!llvm.ptr, i64, i64) -> i64
    %li2 = arith.muli %li, %c2 : i64
    %e0 = arith.addi %ll, %c2 : i64
    %ep = arith.addi %e0, %li2 : i64
    %lo = func.call @off16(%t, %n, %ll, %ep) : (!llvm.ptr, i64, i64, i64) -> i64
    %has = arith.cmpi ne, %lo, %c0 : i64
    scf.if %has {
      %type = func.call @r16(%t, %n, %lo) : (!llvm.ptr, i64, i64) -> i64
      %lo4 = arith.addi %lo, %c4 : i64
      %sc = func.call @r16(%t, %n, %lo4) : (!llvm.ptr, i64, i64) -> i64
      %pos = arith.cmpi eq, %table, %c1 : i64
      %ext_t = arith.select %pos, %c9, %c7 : i64
      scf.for %k = %c0 to %sc step %c1 : i64 {
        %k2 = arith.muli %k, %c2 : i64
        %o0 = arith.addi %lo, %c6 : i64
        %o = arith.addi %o0, %k2 : i64
        %s0 = func.call @off16(%t, %n, %lo, %o) : (!llvm.ptr, i64, i64, i64) -> i64
        %some = arith.cmpi ne, %s0, %c0 : i64
        scf.if %some {
          %isext = arith.cmpi eq, %type, %ext_t : i64
          %s2 = arith.addi %s0, %c2 : i64
          %s4 = arith.addi %s0, %c4 : i64
          %et = func.call @r16(%t, %n, %s2) : (!llvm.ptr, i64, i64) -> i64
          %eo = func.call @r32(%t, %n, %s4) : (!llvm.ptr, i64, i64) -> i64
          %es = arith.addi %s0, %eo : i64
          %ty = arith.select %isext, %et, %type : i64
          %s = arith.select %isext, %es, %s0 : i64
          %cov = func.call @first_coverage(%t, %n, %table, %ty, %s) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          func.call @coverage_digest(%t, %n, %cov, %d) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        }
      }
    }
    return
  }

  func.func @ot_substitute(%f: !llvm.ptr, %plan: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %csz = layout.size @ot_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @ctx_init(%ctx, %f, %b, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // GDEF properties; without GlyphClassDef the shaper's synthesised
    // classes stay.
    %classes = layout.load %ctx, @ot_ctx::@classes : !llvm.ptr -> i64
    %hc = arith.cmpi ne, %classes, %c0 : i64
    %len = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    scf.for %i = %c0 to %len step %c1 : i64 {
      %p = func.call @gp(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %z32 = arith.constant 0 : i32
      layout.store %z32, %p, @shape_glyph::@lig : i32, !llvm.ptr
      scf.if %hc {
        %g = func.call @gid(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %pr = func.call @gdef_props(%ctx, %g) : (!llvm.ptr, i64) -> i64
        %pr32 = arith.trunci %pr : i64 to i32
        layout.store %pr32, %p, @shape_glyph::@gprops : i32, !llvm.ptr
      }
    }
    %e = layout.load %plan, @ot_plan::@sub : !llvm.ptr -> !llvm.ptr
    %n = layout.load %plan, @ot_plan::@nsub : !llvm.ptr -> i64
    func.call @run_entries(%ctx, %e, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %err = layout.load %ctx, @ot_ctx::@err : !llvm.ptr -> i64
    return %err : i64
  }

  // HarfBuzz propagate_attachment_offsets for glyph i (bounded depth).
  func.func private @attach(%b: !llvm.ptr, %info: !llvm.ptr, %len: i64, %i: i64, %rtl: i1, %depth: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %sz = layout.size @shape_glyph
    %oi = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %info[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ch32 = layout.load %p, @shape_glyph::@chain : !llvm.ptr -> i32
    %ch = arith.extsi %ch32 : i32 to i64
    %has = arith.cmpi ne, %ch, %c0 : i64
    %live = arith.cmpi sgt, %depth, %c0 : i64
    %go0 = arith.andi %has, %live : i1
    cf.cond_br %go0, ^go, ^done
  ^go:
    layout.store %z32, %p, @shape_glyph::@chain : i32, !llvm.ptr
    %j = arith.addi %i, %ch : i64
    %jin0 = arith.cmpi sge, %j, %c0 : i64
    %jin1 = arith.cmpi slt, %j, %i : i64
    %jin = arith.andi %jin0, %jin1 : i1
    cf.cond_br %jin, ^prop, ^done
  ^prop:
    %d1 = arith.subi %depth, %c1 : i64
    func.call @attach(%b, %info, %len, %j, %rtl, %d1) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64) -> ()
    %oj = arith.muli %j, %sz : i64
    %q = llvm.getelementptr %info[%oj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %qx = layout.load %q, @shape_glyph::@xo : !llvm.ptr -> i32
    %qy = layout.load %q, @shape_glyph::@yo : !llvm.ptr -> i32
    %px = layout.load %p, @shape_glyph::@xo : !llvm.ptr -> i32
    %py = layout.load %p, @shape_glyph::@yo : !llvm.ptr -> i32
    %nx0 = arith.addi %px, %qx : i32
    %ny = arith.addi %py, %qy : i32
    // Advances between base and mark: LTR subtracts those of j .. i - 1,
    // RTL adds those of j + 1 .. i.
    %j1 = arith.addi %j, %c1 : i64
    %i1 = arith.addi %i, %c1 : i64
    %lo = arith.select %rtl, %j1, %j : i64
    %hi = arith.select %rtl, %i1, %i : i64
    %sum = scf.for %k = %lo to %hi step %c1 iter_args(%s = %z32) -> (i32) : i64 {
      %ok = arith.muli %k, %sz : i64
      %r = llvm.getelementptr %info[%ok] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xa = layout.load %r, @shape_glyph::@xa : !llvm.ptr -> i32
      %s1 = arith.addi %s, %xa : i32
      scf.yield %s1 : i32
    }
    %plus = arith.addi %nx0, %sum : i32
    %minus = arith.subi %nx0, %sum : i32
    %nx = arith.select %rtl, %plus, %minus : i32
    layout.store %nx, %p, @shape_glyph::@xo : i32, !llvm.ptr
    layout.store %ny, %p, @shape_glyph::@yo : i32, !llvm.ptr
    cf.br ^done
  ^done:
    return
  }

  func.func @ot_position(%f: !llvm.ptr, %plan: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %csz = layout.size @ot_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @ctx_init(%ctx, %f, %b, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %e = layout.load %plan, @ot_plan::@pos : !llvm.ptr -> !llvm.ptr
    %n = layout.load %plan, @ot_plan::@npos : !llvm.ptr -> i64
    func.call @run_entries(%ctx, %e, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @ot_attach_offsets(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %info = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    %len = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %rtl64 = layout.load %b, @shape_buf::@rtl : !llvm.ptr -> i64
    %rtl = arith.cmpi ne, %rtl64, %c0 : i64
    scf.for %i = %c0 to %len step %c1 : i64 {
      func.call @attach(%b, %info, %len, %i, %rtl, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64) -> ()
    }
    return
  }

  //===-- plans ---------------------------------------------------------===//

  // The LangSys offset for (script, lang) in the table (t, n), or -1.
  func.func private @langsys(%t: !llvm.ptr, %n: i64, %script: i64, %lang: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %t_DFLT = arith.constant 0x44464C54 : i64
    %t_dflt = arith.constant 0x64666C74 : i64
    %t_latn = arith.constant 0x6C61746E : i64
    %has = arith.cmpi sge, %n, %c6 : i64
    cf.cond_br %has, ^sl, ^none
  ^sl:
    %sl = func.call @r16(%t, %n, %c4) : (!llvm.ptr, i64, i64) -> i64
    %so1 = func.call @find_rec(%t, %n, %sl, %script) : (!llvm.ptr, i64, i64, i64) -> i64
    %so2 = func.call @find_rec(%t, %n, %sl, %t_DFLT) : (!llvm.ptr, i64, i64, i64) -> i64
    %so3 = func.call @find_rec(%t, %n, %sl, %t_dflt) : (!llvm.ptr, i64, i64, i64) -> i64
    %so4 = func.call @find_rec(%t, %n, %sl, %t_latn) : (!llvm.ptr, i64, i64, i64) -> i64
    %h1 = arith.cmpi sge, %so1, %c0 : i64
    %h2 = arith.cmpi sge, %so2, %c0 : i64
    %h3 = arith.cmpi sge, %so3, %c0 : i64
    %a34 = arith.select %h3, %so3, %so4 : i64
    %a234 = arith.select %h2, %so2, %a34 : i64
    %rel = arith.select %h1, %so1, %a234 : i64
    %found = arith.cmpi sge, %rel, %c0 : i64
    cf.cond_br %found, ^script, ^none
  ^script:
    %so = arith.addi %sl, %rel : i64
    %haslang = arith.cmpi ne, %lang, %c0 : i64
    %lo = scf.if %haslang -> (i64) {
      %so4b = arith.subi %so, %c2 : i64
      %r = func.call @find_rec(%t, %n, %so4b, %lang) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %cm1 : i64
    }
    %hl = arith.cmpi sge, %lo, %c0 : i64
    %dl = func.call @r16(%t, %n, %so) : (!llvm.ptr, i64, i64) -> i64
    %ls = arith.select %hl, %lo, %dl : i64
    %nz = arith.cmpi ne, %ls, %c0 : i64
    %abs = arith.addi %so, %ls : i64
    %res = arith.select %nz, %abs, %cm1 : i64
    return %res : i64
  ^none:
    return %cm1 : i64
  }

  // A tag record list at o (count, then (tag u32, offset u16) records):
  // the offset of tag, or -1.
  func.func private @find_rec(%t: !llvm.ptr, %n: i64, %o: i64, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %cnt = func.call @r16(%t, %n, %o) : (!llvm.ptr, i64, i64) -> i64
    %r = scf.for %i = %c0 to %cnt step %c1 iter_args(%res = %cm1) -> (i64) : i64 {
      %i6 = arith.muli %i, %c6 : i64
      %r0 = arith.addi %o, %c2 : i64
      %rec = arith.addi %r0, %i6 : i64
      %tg = func.call @r32(%t, %n, %rec) : (!llvm.ptr, i64, i64) -> i64
      %op = arith.addi %rec, %c4 : i64
      %off = func.call @r16(%t, %n, %op) : (!llvm.ptr, i64, i64) -> i64
      %eq = arith.cmpi eq, %tg, %tag : i64
      %unset = arith.cmpi slt, %res, %c0 : i64
      %take = arith.andi %eq, %unset : i1
      %nr = arith.select %take, %off, %res : i64
      scf.yield %nr : i64
    }
    return %r : i64
  }

  // Feature index of tag among the LangSys ls's features, or -1.
  func.func private @feature_index(%t: !llvm.ptr, %n: i64, %ls: i64, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %fl = func.call @r16(%t, %n, %c6) : (!llvm.ptr, i64, i64) -> i64
    %lc = arith.addi %ls, %c4 : i64
    %cnt = func.call @r16(%t, %n, %lc) : (!llvm.ptr, i64, i64) -> i64
    %r = scf.for %i = %c0 to %cnt step %c1 iter_args(%res = %cm1) -> (i64) : i64 {
      %i2 = arith.muli %i, %c2 : i64
      %a0 = arith.addi %ls, %c6 : i64
      %a = arith.addi %a0, %i2 : i64
      %fi = func.call @r16(%t, %n, %a) : (!llvm.ptr, i64, i64) -> i64
      %f6 = arith.muli %fi, %c6 : i64
      %r0 = arith.addi %fl, %c2 : i64
      %rec = arith.addi %r0, %f6 : i64
      %tg = func.call @r32(%t, %n, %rec) : (!llvm.ptr, i64, i64) -> i64
      %eq = arith.cmpi eq, %tg, %tag : i64
      %unset = arith.cmpi slt, %res, %c0 : i64
      %take = arith.andi %eq, %unset : i1
      %nr = arith.select %take, %fi, %res : i64
      scf.yield %nr : i64
    }
    return %r : i64
  }

  // Feature fi: (offset of its lookup index array, count).
  func.func private @feature_lookups(%t: !llvm.ptr, %n: i64, %fi: i64) -> (i64, i64) {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %fl = func.call @r16(%t, %n, %c6) : (!llvm.ptr, i64, i64) -> i64
    %f6 = arith.muli %fi, %c6 : i64
    %r0 = arith.addi %fl, %c2 : i64
    %rec = arith.addi %r0, %f6 : i64
    %op = arith.addi %rec, %c4 : i64
    %off = func.call @r16(%t, %n, %op) : (!llvm.ptr, i64, i64) -> i64
    %fo = arith.addi %fl, %off : i64
    %cp = arith.addi %fo, %c2 : i64
    %cnt = func.call @r16(%t, %n, %cp) : (!llvm.ptr, i64, i64) -> i64
    %arr = arith.addi %fo, %c4 : i64
    return %arr, %cnt : i64, i64
  }

  func.func private @q_set(%e: !llvm.ptr, %i: i64, %a: i64, %b: i64, %c: i64, %d: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %i4 = arith.muli %i, %c4 : i64
    %p0 = llvm.getelementptr %e[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %p1 = llvm.getelementptr %p0[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %p2 = llvm.getelementptr %p0[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %p3 = llvm.getelementptr %p0[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %c32 = arith.trunci %c : i64 to i32
    %d32 = arith.trunci %d : i64 to i32
    llvm.store %a32, %p0 : i32, !llvm.ptr
    llvm.store %b32, %p1 : i32, !llvm.ptr
    llvm.store %c32, %p2 : i32, !llvm.ptr
    llvm.store %d32, %p3 : i32, !llvm.ptr
    return
  }
  func.func private @q_get(%e: !llvm.ptr, %i: i64, %k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %i4 = arith.muli %i, %c4 : i64
    %o = arith.addi %i4, %k : i64
    %p = llvm.getelementptr %e[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // The lookups of one table: entries (lookup, mask, flags, stage) sorted
  // by (stage, lookup), duplicates merged; returns (entries, count) or
  // (null, -ENOMEM).
  func.func private @plan_table(%f: !llvm.ptr, %table: i64, %script: i64, %lang: i64, %feats: !llvm.ptr, %nf: i64, %rtl: i1) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %ffff = arith.constant 65535 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %f, @font::@data : !llvm.ptr -> !llvm.ptr
    %gso = layout.load %f, @font::@gsub : !llvm.ptr -> i64
    %gsl = layout.load %f, @font::@gsub_len : !llvm.ptr -> i64
    %gpo = layout.load %f, @font::@gpos : !llvm.ptr -> i64
    %gpl = layout.load %f, @font::@gpos_len : !llvm.ptr -> i64
    %pos = arith.cmpi ne, %table, %c0 : i64
    %to = arith.select %pos, %gpo, %gso : i64
    %n = arith.select %pos, %gpl, %gsl : i64
    %t = llvm.getelementptr %d[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ls = func.call @langsys(%t, %n, %script, %lang) : (!llvm.ptr, i64, i64, i64) -> i64
    %hls = arith.cmpi sge, %ls, %c0 : i64
    cf.cond_br %hls, ^count, ^empty
  ^count:
    %rqp = arith.addi %ls, %c2 : i64
    %rq = func.call @r16(%t, %n, %rqp) : (!llvm.ptr, i64, i64) -> i64
    %hrq = arith.cmpi ne, %rq, %ffff : i64
    %rql:2 = scf.if %hrq -> (i64, i64) {
      %v:2 = func.call @feature_lookups(%t, %n, %rq) : (!llvm.ptr, i64, i64) -> (i64, i64)
      scf.yield %v#0, %v#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    // Feature i's index (or -1) by direction, and the total lookups.
    %dirbit = arith.select %rtl, %c4, %c8 : i64
    %total = scf.for %i = %c0 to %nf step %c1 iter_args(%acc = %rql#1) -> (i64) : i64 {
      %tag = func.call @q_get(%feats, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
      %fl = func.call @q_get(%feats, %i, %c3) : (!llvm.ptr, i64, i64) -> i64
      %wrong0 = arith.andi %fl, %dirbit : i64
      %wrong = arith.cmpi ne, %wrong0, %c0 : i64
      %fi = func.call @feature_index(%t, %n, %ls, %tag) : (!llvm.ptr, i64, i64, i64) -> i64
      %hf = arith.cmpi sge, %fi, %c0 : i64
      %nw = arith.xori %wrong, %true : i1
      %use = arith.andi %hf, %nw : i1
      %add = scf.if %use -> (i64) {
        %v:2 = func.call @feature_lookups(%t, %n, %fi) : (!llvm.ptr, i64, i64) -> (i64, i64)
        scf.yield %v#1 : i64
      } else {
        scf.yield %c0 : i64
      }
      %a1 = arith.addi %acc, %add : i64
      scf.yield %a1 : i64
    }
    %bytes0 = arith.muli %total, %c16 : i64
    %bytes = arith.addi %bytes0, %c16 : i64
    %e = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %e, %null : !llvm.ptr
    cf.cond_br %got, ^fill, ^nomem
  ^fill:
    // The required feature joins the stage of its tag in the list, else 0.
    %fl0 = arith.constant 6 : i64
    %flo = func.call @r16(%t, %n, %fl0) : (!llvm.ptr, i64, i64) -> i64
    %rq6 = arith.muli %rq, %c6 : i64
    %rr0 = arith.addi %flo, %c2 : i64
    %rrec = arith.addi %rr0, %rq6 : i64
    %rtag = func.call @r32(%t, %n, %rrec) : (!llvm.ptr, i64, i64) -> i64
    %rstage = scf.for %i = %c0 to %nf step %c1 iter_args(%st = %c0) -> (i64) : i64 {
      %tag = func.call @q_get(%feats, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
      %sg = func.call @q_get(%feats, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
      %eq = arith.cmpi eq, %tag, %rtag : i64
      %ns = arith.select %eq, %sg, %st : i64
      scf.yield %ns : i64
    }
    %rst = arith.select %pos, %c0, %rstage : i64
    scf.for %k = %c0 to %rql#1 step %c1 : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %a = arith.addi %rql#0, %k2 : i64
      %li = func.call @r16(%t, %n, %a) : (!llvm.ptr, i64, i64) -> i64
      func.call @q_set(%e, %k, %li, %c1, %c3, %rst) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    %cnt = scf.for %i = %c0 to %nf step %c1 iter_args(%m = %rql#1) -> (i64) : i64 {
      %tag = func.call @q_get(%feats, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
      %sg0 = func.call @q_get(%feats, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
      %mask = func.call @q_get(%feats, %i, %c2) : (!llvm.ptr, i64, i64) -> i64
      %fl = func.call @q_get(%feats, %i, %c3) : (!llvm.ptr, i64, i64) -> i64
      %sg = arith.select %pos, %c0, %sg0 : i64
      %zf = arith.andi %fl, %c3 : i64
      %wrong0 = arith.andi %fl, %dirbit : i64
      %wrong = arith.cmpi ne, %wrong0, %c0 : i64
      %fi = func.call @feature_index(%t, %n, %ls, %tag) : (!llvm.ptr, i64, i64, i64) -> i64
      %hf = arith.cmpi sge, %fi, %c0 : i64
      %nw = arith.xori %wrong, %true : i1
      %use = arith.andi %hf, %nw : i1
      %m2 = scf.if %use -> (i64) {
        %v:2 = func.call @feature_lookups(%t, %n, %fi) : (!llvm.ptr, i64, i64) -> (i64, i64)
        %mm = scf.for %k = %c0 to %v#1 step %c1 iter_args(%mk = %m) -> (i64) : i64 {
          %k2 = arith.muli %k, %c2 : i64
          %a = arith.addi %v#0, %k2 : i64
          %li = func.call @r16(%t, %n, %a) : (!llvm.ptr, i64, i64) -> i64
          func.call @q_set(%e, %mk, %li, %mask, %zf, %sg) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          %mk1 = arith.addi %mk, %c1 : i64
          scf.yield %mk1 : i64
        }
        scf.yield %mm : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m2 : i64
    }
    // Stable insertion sort by (stage, lookup).
    scf.for %i = %c1 to %cnt step %c1 : i64 {
      %li = func.call @q_get(%e, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
      %mi = func.call @q_get(%e, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
      %fi = func.call @q_get(%e, %i, %c2) : (!llvm.ptr, i64, i64) -> i64
      %si = func.call @q_get(%e, %i, %c3) : (!llvm.ptr, i64, i64) -> i64
      %ki = arith.shli %si, %c16 : i64
      %key = arith.ori %ki, %li : i64
      %j = scf.while (%j = %i) : (i64) -> i64 {
        %jp = arith.cmpi sgt, %j, %c0 : i64
        %gt = scf.if %jp -> (i1) {
          %j1 = arith.subi %j, %c1 : i64
          %lj = func.call @q_get(%e, %j1, %c0) : (!llvm.ptr, i64, i64) -> i64
          %sj = func.call @q_get(%e, %j1, %c3) : (!llvm.ptr, i64, i64) -> i64
          %kj0 = arith.shli %sj, %c16 : i64
          %kj = arith.ori %kj0, %lj : i64
          %g = arith.cmpi ugt, %kj, %key : i64
          scf.yield %g : i1
        } else {
          %fls = arith.constant false
          scf.yield %fls : i1
        }
        scf.condition(%gt) %j : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.subi %j, %c1 : i64
        %a = func.call @q_get(%e, %j1, %c0) : (!llvm.ptr, i64, i64) -> i64
        %b = func.call @q_get(%e, %j1, %c1) : (!llvm.ptr, i64, i64) -> i64
        %cc = func.call @q_get(%e, %j1, %c2) : (!llvm.ptr, i64, i64) -> i64
        %dd = func.call @q_get(%e, %j1, %c3) : (!llvm.ptr, i64, i64) -> i64
        func.call @q_set(%e, %j, %a, %b, %cc, %dd) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
        scf.yield %j1 : i64
      }
      func.call @q_set(%e, %j, %li, %mi, %fi, %si) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    // Merge equal (stage, lookup): masks or'ed, joiner flags and'ed.
    %hasany = arith.cmpi sgt, %cnt, %c0 : i64
    %outn = scf.if %hasany -> (i64) {
      %w = scf.for %i = %c1 to %cnt step %c1 iter_args(%o = %c0) -> (i64) : i64 {
        %li = func.call @q_get(%e, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
        %mi = func.call @q_get(%e, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
        %fi = func.call @q_get(%e, %i, %c2) : (!llvm.ptr, i64, i64) -> i64
        %si = func.call @q_get(%e, %i, %c3) : (!llvm.ptr, i64, i64) -> i64
        %lo = func.call @q_get(%e, %o, %c0) : (!llvm.ptr, i64, i64) -> i64
        %mo = func.call @q_get(%e, %o, %c1) : (!llvm.ptr, i64, i64) -> i64
        %fo = func.call @q_get(%e, %o, %c2) : (!llvm.ptr, i64, i64) -> i64
        %so = func.call @q_get(%e, %o, %c3) : (!llvm.ptr, i64, i64) -> i64
        %sl = arith.cmpi eq, %li, %lo : i64
        %ss = arith.cmpi eq, %si, %so : i64
        %same = arith.andi %sl, %ss : i1
        %no = scf.if %same -> (i64) {
          %mm = arith.ori %mo, %mi : i64
          %ff = arith.andi %fo, %fi : i64
          func.call @q_set(%e, %o, %lo, %mm, %ff, %so) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          scf.yield %o : i64
        } else {
          %o1 = arith.addi %o, %c1 : i64
          func.call @q_set(%e, %o1, %li, %mi, %fi, %si) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          scf.yield %o1 : i64
        }
        scf.yield %no : i64
      }
      %w1 = arith.addi %w, %c1 : i64
      scf.yield %w1 : i64
    } else {
      scf.yield %c0 : i64
    }
    // The plan's entries, each with its lookup's coverage digest.
    %esz = layout.size @ot_entry
    %eb0 = arith.muli %outn, %esz : i64
    %eb = arith.addi %eb0, %esz : i64
    %ent = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
    %eok = llvm.icmp "ne" %ent, %null : !llvm.ptr
    cf.cond_br %eok, ^entries, ^nomem_e
  ^entries:
    %dg = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %dg1 = llvm.getelementptr %dg[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %dg2 = llvm.getelementptr %dg[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    scf.for %i = %c0 to %outn step %c1 : i64 {
      %li = func.call @q_get(%e, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
      %mi = func.call @q_get(%e, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
      %fi = func.call @q_get(%e, %i, %c2) : (!llvm.ptr, i64, i64) -> i64
      %si = func.call @q_get(%e, %i, %c3) : (!llvm.ptr, i64, i64) -> i64
      llvm.store %c0, %dg : i64, !llvm.ptr
      llvm.store %c0, %dg1 : i64, !llvm.ptr
      llvm.store %c0, %dg2 : i64, !llvm.ptr
      func.call @lookup_digest(%t, %n, %table, %li, %dg) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      %o = arith.muli %i, %esz : i64
      %p = llvm.getelementptr %ent[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l32 = arith.trunci %li : i64 to i32
      %m32 = arith.trunci %mi : i64 to i32
      %f32 = arith.trunci %fi : i64 to i32
      %s32 = arith.trunci %si : i64 to i32
      layout.store %l32, %p, @ot_entry::@lookup : i32, !llvm.ptr
      layout.store %m32, %p, @ot_entry::@mask : i32, !llvm.ptr
      layout.store %f32, %p, @ot_entry::@flags : i32, !llvm.ptr
      layout.store %s32, %p, @ot_entry::@stage : i32, !llvm.ptr
      %w4 = llvm.load %dg : !llvm.ptr -> i64
      %w0 = llvm.load %dg1 : !llvm.ptr -> i64
      %w9 = llvm.load %dg2 : !llvm.ptr -> i64
      layout.store %w4, %p, @ot_entry::@d4 : i64, !llvm.ptr
      layout.store %w0, %p, @ot_entry::@d0 : i64, !llvm.ptr
      layout.store %w9, %p, @ot_entry::@d9 : i64, !llvm.ptr
    }
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return %ent, %outn : !llvm.ptr, i64
  ^nomem_e:
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return %null, %enomem : !llvm.ptr, i64
  ^empty:
    %e0 = llvm.call @alloc(%c16) : (i64) -> !llvm.ptr
    %g0 = llvm.icmp "ne" %e0, %null : !llvm.ptr
    %r0 = arith.select %g0, %c0, %enomem : i64
    return %e0, %r0 : !llvm.ptr, i64
  ^nomem:
    return %null, %enomem : !llvm.ptr, i64
  }

  // The cached plan of (script, lang, kind, rtl) in font f's list, or
  // null.
  func.func private @plan_find(%head: !llvm.ptr, %script: i64, %lang: i64, %kind: i64, %rtl: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %r:2 = scf.while (%p = %head, %hit = %null) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
      %more = llvm.icmp "ne" %p, %null : !llvm.ptr
      %open = llvm.icmp "eq" %hit, %null : !llvm.ptr
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %p, %hit : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%p: !llvm.ptr, %hit: !llvm.ptr):
      %ps = layout.load %p, @ot_plan::@script : !llvm.ptr -> i64
      %pl = layout.load %p, @ot_plan::@lang : !llvm.ptr -> i64
      %pk = layout.load %p, @ot_plan::@kind : !llvm.ptr -> i64
      %pr = layout.load %p, @ot_plan::@rtl : !llvm.ptr -> i64
      %e1 = arith.cmpi eq, %ps, %script : i64
      %e2 = arith.cmpi eq, %pl, %lang : i64
      %e3 = arith.cmpi eq, %pk, %kind : i64
      %e4 = arith.cmpi eq, %pr, %rtl : i64
      %a = arith.andi %e1, %e2 : i1
      %b = arith.andi %e3, %e4 : i1
      %eq = arith.andi %a, %b : i1
      %nx = layout.load %p, @ot_plan::@next : !llvm.ptr -> !llvm.ptr
      %h = arith.select %eq, %p, %hit : !llvm.ptr
      scf.yield %nx, %h : !llvm.ptr, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  func.func @ot_plan(%f: !llvm.ptr, %script: i64, %lang: i64, %kind: i64, %rtl64: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c0b = arith.constant 0 : i64
    %rtln = arith.cmpi ne, %rtl64, %c0b : i64
    %rtlk = arith.extui %rtln : i1 to i64
    %lp = layout.addr %f, @font::@plans : !llvm.ptr
    %head = llvm.load %lp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hit = func.call @plan_find(%head, %script, %lang, %kind, %rtlk) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
    %have = llvm.icmp "ne" %hit, %null : !llvm.ptr
    cf.cond_br %have, ^done(%hit : !llvm.ptr), ^build
  ^build:
    %c2 = arith.constant 2 : i64
    %n_def = arith.constant 19 : i64
    %n_arab = arith.constant 26 : i64
    %n_hang = arith.constant 21 : i64
    %rtl = arith.cmpi ne, %rtl64, %c0 : i64
    %arab = arith.cmpi eq, %kind, %c1 : i64
    %hang = arith.cmpi eq, %kind, %c2 : i64
    %fd = llvm.mlir.addressof @feat_default : !llvm.ptr
    %fa = llvm.mlir.addressof @feat_arabic : !llvm.ptr
    %fh = llvm.mlir.addressof @feat_hangul : !llvm.ptr
    %feats0 = arith.select %arab, %fa, %fd : !llvm.ptr
    %nf0 = arith.select %arab, %n_arab, %n_def : i64
    %feats = arith.select %hang, %fh, %feats0 : !llvm.ptr
    %nf = arith.select %hang, %n_hang, %nf0 : i64
    %s:2 = func.call @plan_table(%f, %c0, %script, %lang, %feats, %nf, %rtl) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
    %p:2 = func.call @plan_table(%f, %c1, %script, %lang, %feats, %nf, %rtl) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
    %sok = arith.cmpi sge, %s#1, %c0 : i64
    %pok = arith.cmpi sge, %p#1, %c0 : i64
    %psz = layout.size @ot_plan
    %rec = llvm.call @alloc(%psz) : (i64) -> !llvm.ptr
    %rok = llvm.icmp "ne" %rec, %null : !llvm.ptr
    %ok0 = arith.andi %sok, %pok : i1
    %ok = arith.andi %ok0, %rok : i1
    cf.cond_br %ok, ^fill, ^fail
  ^fill:
    layout.store %script, %rec, @ot_plan::@script : i64, !llvm.ptr
    layout.store %lang, %rec, @ot_plan::@lang : i64, !llvm.ptr
    layout.store %kind, %rec, @ot_plan::@kind : i64, !llvm.ptr
    layout.store %rtlk, %rec, @ot_plan::@rtl : i64, !llvm.ptr
    layout.store %s#0, %rec, @ot_plan::@sub : !llvm.ptr, !llvm.ptr
    layout.store %s#1, %rec, @ot_plan::@nsub : i64, !llvm.ptr
    layout.store %p#0, %rec, @ot_plan::@pos : !llvm.ptr, !llvm.ptr
    layout.store %p#1, %rec, @ot_plan::@npos : i64, !llvm.ptr
    // Publish at the list's head; a plan another CPU published for the
    // same key meanwhile wins and this one goes.
    %res = scf.while (%done = %null) : (!llvm.ptr) -> !llvm.ptr {
      %open = llvm.icmp "eq" %done, %null : !llvm.ptr
      scf.condition(%open) %done : !llvm.ptr
    } do {
    ^bb0(%done: !llvm.ptr):
      %cur = llvm.load %lp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %twin = func.call @plan_find(%cur, %script, %lang, %kind, %rtlk) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
      %dup = llvm.icmp "ne" %twin, %null : !llvm.ptr
      %r = scf.if %dup -> (!llvm.ptr) {
        func.call @plan_drop(%rec) : (!llvm.ptr) -> ()
        scf.yield %twin : !llvm.ptr
      } else {
        layout.store %cur, %rec, @ot_plan::@next : !llvm.ptr, !llvm.ptr
        %pair = llvm.cmpxchg %lp, %cur, %rec acq_rel acquire : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
        %v = arith.select %won, %rec, %null : !llvm.ptr
        scf.yield %v : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    cf.br ^done(%res : !llvm.ptr)
  ^fail:
    scf.if %sok {
      llvm.call @free(%s#0) : (!llvm.ptr) -> ()
    }
    scf.if %pok {
      llvm.call @free(%p#0) : (!llvm.ptr) -> ()
    }
    scf.if %rok {
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
    }
    cf.br ^done(%null : !llvm.ptr)
  ^done(%out: !llvm.ptr):
    return %out : !llvm.ptr
  }

  // Frees an unpublished plan.
  func.func private @plan_drop(%plan: !llvm.ptr) {
    %s = layout.load %plan, @ot_plan::@sub : !llvm.ptr -> !llvm.ptr
    %p = layout.load %plan, @ot_plan::@pos : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%plan) : (!llvm.ptr) -> ()
    return
  }
}
