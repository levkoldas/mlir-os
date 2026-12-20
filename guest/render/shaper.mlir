// Text shaping: code points to positioned glyphs, HarfBuzz-compatible.
//
// shape_font shapes one run of text (one font, one script, one direction)
// the way HarfBuzz 11.3.2's hb_shape() does with the OpenType shapers
// "default" (Latin, Greek, Cyrillic, Hebrew, Han, kana, ...), "arabic"
// and "hangul" (hb-ot-shape.cc, hb-ot-shaper-arabic.cc,
// hb-ot-shaper-hangul.cc, hb-ot-shape-fallback.cc,
// hb-ot-shape-normalize.cc), at cluster level 0 (monotone graphemes),
// with font units as positions (an hb_font at its unitsPerEm scale):
//   1. Unicode properties (lib/text/ucd.mlir): general category,
//      HarfBuzz's default-ignorable set (ZWNJ, ZWJ, hidden CGJ, tags,
//      Mongolian FVS), HarfBuzz's modified combining classes (Hebrew and
//      Arabic points renumbered, hb-unicode.cc), grapheme continuations
//      (marks, ZWJ and an Extended_Pictographic after it, emoji modifiers,
//      the second regional indicator of a pair); every glyph of a grapheme
//      takes the grapheme's first cluster value (byte offset).
//   2. Right-to-left runs mirror a character (Bidi_Mirroring_Glyph, UAX #9
//      L4) when the font has the mirrored glyph, else mark it for 'rtlm'.
//   3. Normalisation (hb-ot-shape-normalize.cc, mode COMPOSED_DIACRITICS;
//      canonical mappings of UAX #15 from lib/text/ucd.mlir ucd_decompose
//      and ucd_compose): (a) a character the font lacks is replaced by
//      the shortest canonical decomposition the font maps; in a cluster of
//      a base and its marks every character is decomposed as far as the
//      font maps the parts (clusters holding a variation selector are left
//      alone); (b) when the run has marks, each run of non-zero modified
//      combining classes (at most 32) is stably sorted by class (canonical
//      reordering), and in Arabic the modifier combining marks of UTR #53
//      (U+0654 ...) move to the run's start (HarfBuzz
//      reorder_marks_arabic); a CGJ that blocks no reordering is unhidden;
//      (c) each mark composes with the preceding starter, unless blocked by
//      a mark of equal or higher class, into the primary composite when the
//      font maps it.  So "e" U+0301 becomes the font's "é" glyph, and a
//      precomposed letter the font lacks becomes its base and marks,
//      positioned by GPOS.  A character the font neither maps nor splits
//      takes HarfBuzz's fallback: a space with a fallback type (U+00A0,
//      U+2000..U+200A, U+202F, U+205F, U+3000) the space glyph, later
//      given its typed width (em / k, the figure or punctuation width,
//      half the space), U+2011 the glyph of U+2010.  The Hebrew shaper's
//      presentation-form composition is not needed: it applies only to
//      fonts without GPOS mark positioning for Hebrew (Noto Sans Hebrew
//      has it; no other embedded font has Hebrew letters).
//   3a. Hangul runs first compose conjoining jamo <L,V,T?> and <LV,T>
//      into precomposed syllables the font maps, decompose syllables it
//      lacks into jamo it maps (those take the masks of 'ljmo', 'vjmo',
//      'tjmo'), and move a tone mark in front of its syllable (or give it
//      a dotted circle); they normalise in HarfBuzz's mode NONE (no
//      recomposition), skip 'calt', keep their marks' advances and have no
//      fallback mark positioning (hb-ot-shaper-hangul.cc).
//   4. Arabic joining (Unicode §9.2, ArabicShaping.txt joining types; C
//      joins as D, unlisted Mn/Me/Cf are T): HarfBuzz's state machine
//      assigns isol, fina, medi, init to each character, looking past the
//      run's ends into the surrounding text for the pre- and post-context.
//   5. Glyphs by cmap; without a GDEF GlyphClassDef the glyph classes are
//      synthesised (non-spacing marks that are not default ignorables are
//      marks, the rest bases); GSUB (render/otlayout.mlir); default
//      ignorables GSUB did not substitute then show the space glyph (or
//      are removed when the font has no space).
//   6. Advances from hmtx (fallback spaces their typed width), GPOS,
//      marks (GDEF class) zeroed after GPOS (not in Hangul runs), and when
//      the font has no GPOS shifted by their advance in LTR runs; default
//      ignorables zeroed; mark attachment offsets resolved.
//   7. A font without GPOS positions combining marks by HarfBuzz's fallback
//      (hb-ot-shape-fallback.cc): marks' combining classes are mapped to
//      positions (above, below, ...; Hebrew and Arabic points to theirs),
//      and each mark is placed against the extents of its base (the
//      advance as width) or ligature component, stacking marks of a class
//      with a gap of unitsPerEm / 16.
//   8. Right-to-left runs are reversed into visual order.
// GSUB lookup type 8 (reverse chaining single substitution) and GPOS
// lookup type 3 (cursive attachment) are not implemented: no embedded font
// has such a lookup (tools/font_subset.sh checks every cut: Geist's GSUB
// uses types 1, 2, 3, 4 and 6 and its GPOS types 2, 4, 5 and 6; the Noto
// fallbacks' GSUB types 1, 3, 4, 6 and 7, their GPOS types 1, 2, 4, 5, 6
// and 8; Noto Sans CJK has no GPOS), and render/otlayout.mlir skips
// lookups of other types.
// Output records (@run_glyph): glyph, font id, cluster (byte offset of the
// grapheme in the text), advance, x and y offset; their order is visual
// and, in each run direction, clusters are monotone.
//
// shape_run shapes a run of one script and direction in a face, an
// ordered font chain (render/font.mlir, guest/layout/text.mlir): font
// fallback is per grapheme cluster (lib/text/segment.mlir gc_next), as in
// Chromium's HarfBuzzShaper (blink/renderer/platform/fonts/shaping:
// clusters the current font lacks are reshaped with the next font of the
// fallback list):
//   - a cluster of only Common and Inherited code points (spaces,
//     punctuation, digits, joiners) keeps the previous cluster's font when
//     that font maps it: Pango's itemizer (pango/itemize.c) never selects a
//     font just to render a space, so a space between two Arabic words is
//     the Arabic font's and the run is shaped in one piece;
//   - otherwise it uses the first font of the chain that maps every one of
//     its code points (default ignorables need no glyph), else the chain's
//     first font (its .notdef).
// Consecutive clusters with the same font are shaped together by
// shape_font, with the rest of the text as joining context (up to 5 code
// points each side, HarfBuzz's buffer context).  Positions are converted
// to 1/64 pixel at px pixels per em, each value rounded to nearest (v px
// 64 / unitsPerEm, halves up; HarfBuzz scales each value alike).  Results
// are cached in a bounded SIEVE text cache (render/textcache.mlir; 512
// runs, 1 MiB) keyed by the face, px, script, direction, language, the
// joining context (Arabic: the joining types of the 5 code points each
// side) and the run's bytes (FNV-1a 64 hash, full key compared), so an
// unchanged label is shaped once.
//
//   shape_font(font, text, len, start, end, script, rtl, lang, &glyphs)
//       -> n glyphs (an allocated array of @run_glyph, font units, freed
//       with free) | -ENOMEM | -ENOSPC (GSUB would grow the run past
//       render/otlayout.mlir's limit); script is a UCD Script value
//       (guest/layout/ucd.mlir @UCD_SC_*), lang an OpenType language tag
//       (0: the default)
//   shape_run(text, len, start, end, script, rtl, lang, face, px, &run)
//       -> slot >= 0 (a cached @shaped_run, pinned), -1 (a private run: the
//       cache had no room) | -EINVAL (face not a @FACE_*, px <= 0) |
//       -ENOMEM | -ENOSPC (as shape_font)
//   shape_run_release(slot, run)
// Time: O(n log n) for n code points (cmap and coverage searches,
// decomposition and composition lookups) plus the layout lookups
// (render/otlayout.mlir); mark runs sort in O(k^2), k <= 32.  Space: the
// buffer holds at most 4 records per code point after decomposition.
module {
  llvm.mlir.global internal @shape_cache() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // HarfBuzz _hb_modified_combining_class for 10..36 (Hebrew, Arabic,
  // Syriac); other classes keep their value except 84, 91, 103, 130, 132.
  llvm.mlir.global internal constant @mcc_tab(dense<[22, 15, 16, 17, 23, 18, 19, 20, 21, 14, 24, 12, 25, 13, 10, 11, 26, 28, 29, 30, 31, 32, 33, 27, 34, 35, 36]> : tensor<27xi8>) : !llvm.array<27 x i8>
  // The OpenType script tag of every UCD Script value (guest/layout/
  // ucd.mlir @UCD_SC_*, in their order; see @script_tag).
  llvm.mlir.global internal constant @script_tags(dense<[
      0x61646C6D, 0x61676862, 0x61686F6D, 0x61726162, 0x61726D69, 0x61726D6E, 0x61767374, 0x62616C69,
      0x62616D75, 0x62617373, 0x6261746B, 0x62656E67, 0x62657266, 0x62686B73, 0x626F706F, 0x62726168,
      0x62726169, 0x62756769, 0x62756864, 0x63616B6D, 0x63616E73, 0x63617269, 0x6368616D, 0x63686572,
      0x63687273, 0x636F7074, 0x63706D6E, 0x63707274, 0x6379726C, 0x64657661, 0x6469616B, 0x646F6772,
      0x64737274, 0x6475706C, 0x65677970, 0x656C6261, 0x656C796D, 0x65746869, 0x67617261, 0x67656F72,
      0x676C6167, 0x676F6E67, 0x676F6E6D, 0x676F7468, 0x6772616E, 0x6772656B, 0x67756A72, 0x67756B68,
      0x67757275, 0x68616E67, 0x68616E69, 0x68616E6F, 0x68617472, 0x68656272, 0x6B616E61, 0x686C7577,
      0x686D6E67, 0x686D6E70, 0x68726B74, 0x68756E67, 0x6974616C, 0x6A617661, 0x6A757263, 0x6B616C69,
      0x6B616E61, 0x6B617769, 0x6B686172, 0x6B686D72, 0x6B686F6A, 0x6B697473, 0x6B6E6461, 0x6B726169,
      0x6B746869, 0x6C616E61, 0x6C616F20, 0x6C61746E, 0x6C657063, 0x6C696D62, 0x6C696E61, 0x6C696E62,
      0x6C697375, 0x6C796369, 0x6C796469, 0x6D61686A, 0x6D616B61, 0x6D616E64, 0x6D616E69, 0x6D617263,
      0x6D656466, 0x6D656E64, 0x6D657263, 0x6D65726F, 0x6D6C796D, 0x6D6F6469, 0x6D6F6E67, 0x6D726F6F,
      0x6D746569, 0x6D756C74, 0x6D796D72, 0x6E61676D, 0x6E616E64, 0x6E617262, 0x6E626174, 0x6E657761,
      0x6E6B6F20, 0x6E736875, 0x6F67616D, 0x6F6C636B, 0x6F6E616F, 0x6F726B68, 0x6F727961, 0x6F736765,
      0x6F736D61, 0x6F756772, 0x70616C6D, 0x70617563, 0x7063756E, 0x7065726D, 0x70686167, 0x70686C69,
      0x70686C70, 0x70686E78, 0x706C7264, 0x70727469, 0x726A6E67, 0x726F6867, 0x72756E72, 0x73616D72,
      0x73617262, 0x73617572, 0x7365616C, 0x73676E77, 0x73686177, 0x73687264, 0x73696464, 0x73696474,
      0x73696E64, 0x73696E68, 0x736F6764, 0x736F676F, 0x736F7261, 0x736F796F, 0x73756E64, 0x73756E75,
      0x73796C6F, 0x73797263, 0x74616762, 0x74616B72, 0x74616C65, 0x74616C75, 0x74616D6C, 0x74616E67,
      0x74617674, 0x7461796F, 0x74656C75, 0x74666E67, 0x74676C67, 0x74686161, 0x74686169, 0x74696274,
      0x74697268, 0x746E7361, 0x746F6472, 0x746F6C73, 0x746F746F, 0x74757467, 0x75676172, 0x76616920,
      0x76697468, 0x77617261, 0x7763686F, 0x7870656F, 0x78737578, 0x79657A69, 0x79692020, 0x7A616E62,
      0x7A696E68, 0x7A797979, 0x7A7A7A7A]> : tensor<179xi32>) {alignment = 16 : i64} : !llvm.array<179 x i32>
  // UTR #53 modifier combining marks (HarfBuzz modifier_combining_marks).
  llvm.mlir.global internal constant @mcm_tab(dense<[1620, 1621, 1624, 1756, 1763, 1767, 1768, 2250, 2251, 2253, 2254, 2255, 2259, 2291]> : tensor<14xi32>) : !llvm.array<14 x i32>
  // HarfBuzz arabic_state_table: [state][type] = prev action, current
  // action, next state; types U, L, R, D (no Syriac joining groups);
  // actions 0 isol, 1 fina, 4 medi, 6 init, 7 none.
  llvm.mlir.global internal constant @arab_sm(dense<[
      7, 7, 0,  7, 0, 2,  7, 0, 1,  7, 0, 2,
      7, 7, 0,  7, 0, 2,  7, 0, 1,  7, 0, 2,
      7, 7, 0,  7, 0, 2,  6, 1, 1,  6, 1, 3,
      7, 7, 0,  7, 0, 2,  4, 1, 1,  4, 1, 3,
      7, 7, 0,  7, 0, 2,  5, 0, 1,  5, 0, 2,
      7, 7, 0,  7, 0, 2,  0, 0, 1,  0, 0, 2,
      7, 7, 0,  7, 0, 2,  7, 0, 1,  7, 0, 2]> : tensor<84xi8>) : !llvm.array<84 x i8>
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @utf8_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @ucd_props(i64) -> i64
  func.func private @ucd_mirror(i64) -> i64
  func.func private @ucd_decompose(i64, !llvm.ptr) -> i64
  func.func private @ucd_compose(i64, i64) -> i64
  func.func private @gc_next(!llvm.ptr, i64, i64) -> i64
  func.func private @fnv1a64(!llvm.ptr, i64) -> i64
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @font_face_id(i64, i64) -> i64
  func.func private @font_glyph_index(!llvm.ptr, i64) -> i64
  func.func private @font_advance(!llvm.ptr, i64) -> i64
  func.func private @font_glyph_extents(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ot_plan(!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @ot_substitute(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @ot_position(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @ot_attach_offsets(!llvm.ptr)
  func.func private @text_cache_new(i64, i64) -> !llvm.ptr
  func.func private @text_cache_get(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_cache_put(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @text_cache_release(!llvm.ptr, i64)

  func.func private @g(%b: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %info = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @shape_glyph
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %info[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @ld(%p: !llvm.ptr, %k: i64) -> i64 {
    %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @st(%p: !llvm.ptr, %k: i64, %v: i64) {
    %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }
  // Field indices of @shape_glyph (i32 words): gid 0, cp 1, cluster 2,
  // mask 3, gprops 4, lig 5, gc 6, flags 7, mcc 8, action 9, xa 10, space
  // 11, xo 12, yo 13, chain 14, atype 15.

  //===-- Unicode properties --------------------------------------------===//

  // HarfBuzz is_default_ignorable (hb-unicode.hh).
  func.func private @ignorable(%u: i64) -> i1 {
    %ad = arith.constant 0xAD : i64
    %x34f = arith.constant 0x34F : i64
    %x61c = arith.constant 0x61C : i64
    %feff = arith.constant 0xFEFF : i64
    %e1 = arith.cmpi eq, %u, %ad : i64
    %e2 = arith.cmpi eq, %u, %x34f : i64
    %e3 = arith.cmpi eq, %u, %x61c : i64
    %e4 = arith.cmpi eq, %u, %feff : i64
    %lo = arith.constant 0x17B4 : i64
    %hi = arith.constant 0x17B5 : i64
    %a1 = func.call @between(%u, %lo, %hi) : (i64, i64, i64) -> i1
    %lo2 = arith.constant 0x180B : i64
    %hi2 = arith.constant 0x180E : i64
    %a2 = func.call @between(%u, %lo2, %hi2) : (i64, i64, i64) -> i1
    %lo3 = arith.constant 0x200B : i64
    %hi3 = arith.constant 0x200F : i64
    %a3 = func.call @between(%u, %lo3, %hi3) : (i64, i64, i64) -> i1
    %lo4 = arith.constant 0x202A : i64
    %hi4 = arith.constant 0x202E : i64
    %a4 = func.call @between(%u, %lo4, %hi4) : (i64, i64, i64) -> i1
    %lo5 = arith.constant 0x2060 : i64
    %hi5 = arith.constant 0x206F : i64
    %a5 = func.call @between(%u, %lo5, %hi5) : (i64, i64, i64) -> i1
    %lo6 = arith.constant 0xFE00 : i64
    %hi6 = arith.constant 0xFE0F : i64
    %a6 = func.call @between(%u, %lo6, %hi6) : (i64, i64, i64) -> i1
    %lo7 = arith.constant 0xFFF0 : i64
    %hi7 = arith.constant 0xFFF8 : i64
    %a7 = func.call @between(%u, %lo7, %hi7) : (i64, i64, i64) -> i1
    %lo8 = arith.constant 0x1D173 : i64
    %hi8 = arith.constant 0x1D17A : i64
    %a8 = func.call @between(%u, %lo8, %hi8) : (i64, i64, i64) -> i1
    %lo9 = arith.constant 0xE0000 : i64
    %hi9 = arith.constant 0xE0FFF : i64
    %a9 = func.call @between(%u, %lo9, %hi9) : (i64, i64, i64) -> i1
    %o1 = arith.ori %e1, %e2 : i1
    %o2 = arith.ori %e3, %e4 : i1
    %o3 = arith.ori %a1, %a2 : i1
    %o4 = arith.ori %a3, %a4 : i1
    %o5 = arith.ori %a5, %a6 : i1
    %o6 = arith.ori %a7, %a8 : i1
    %p1 = arith.ori %o1, %o2 : i1
    %p2 = arith.ori %o3, %o4 : i1
    %p3 = arith.ori %o5, %o6 : i1
    %q1 = arith.ori %p1, %p2 : i1
    %q2 = arith.ori %p3, %a9 : i1
    %r = arith.ori %q1, %q2 : i1
    return %r : i1
  }
  func.func private @between(%u: i64, %lo: i64, %hi: i64) -> i1 {
    %a = arith.cmpi sge, %u, %lo : i64
    %b = arith.cmpi sle, %u, %hi : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }
  // HarfBuzz _hb_modified_combining_class.
  func.func private @mcc(%ccc: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c36 = arith.constant 36 : i64
    %c84 = arith.constant 84 : i64
    %c91 = arith.constant 91 : i64
    %c103 = arith.constant 103 : i64
    %c130 = arith.constant 130 : i64
    %c132 = arith.constant 132 : i64
    %v4 = arith.constant 4 : i64
    %v5 = arith.constant 5 : i64
    %v3 = arith.constant 3 : i64
    %v131 = arith.constant 131 : i64
    %in = func.call @between(%ccc, %c10, %c36) : (i64, i64, i64) -> i1
    cf.cond_br %in, ^tab, ^rest
  ^tab:
    %k = arith.subi %ccc, %c10 : i64
    %t = llvm.mlir.addressof @mcc_tab : !llvm.ptr
    %p = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v8 = llvm.load %p : !llvm.ptr -> i8
    %v = arith.extui %v8 : i8 to i64
    return %v : i64
  ^rest:
    %e84 = arith.cmpi eq, %ccc, %c84 : i64
    %e91 = arith.cmpi eq, %ccc, %c91 : i64
    %e103 = arith.cmpi eq, %ccc, %c103 : i64
    %e130 = arith.cmpi eq, %ccc, %c130 : i64
    %e132 = arith.cmpi eq, %ccc, %c132 : i64
    %r1 = arith.select %e84, %v4, %ccc : i64
    %r2 = arith.select %e91, %v5, %r1 : i64
    %r3 = arith.select %e103, %v3, %r2 : i64
    %r4 = arith.select %e130, %c132, %r3 : i64
    %r5 = arith.select %e132, %v131, %r4 : i64
    return %r5 : i64
  }

  // HarfBuzz recategorize_combining_class: modified classes of Hebrew,
  // Arabic and Thai/Lao/Tibetan points to the positional classes the
  // fallback positions by.
  func.func private @recat(%u: i64, %k: i64) -> i64 {
    %c200 = arith.constant 200 : i64
    %below = arith.constant 220 : i64
    %above = arith.constant 230 : i64
    %att_above = arith.constant 214 : i64
    %above_right = arith.constant 232 : i64
    %above_left = arith.constant 228 : i64
    %below_right = arith.constant 222 : i64
    %high = arith.cmpi sge, %k, %c200 : i64
    cf.cond_br %high, ^keep, ^map
  ^map:
    cf.switch %k : i64, [
      default: ^keep,
      22: ^b, 15: ^b, 16: ^b, 17: ^b, 23: ^b, 18: ^b, 19: ^b, 20: ^b,
      21: ^b, 24: ^b, 25: ^b,
      13: ^aa,
      10: ^ar,
      11: ^al, 14: ^al,
      26: ^a,
      28: ^a, 29: ^a, 31: ^a, 32: ^a, 27: ^a, 34: ^a, 35: ^a, 36: ^a,
      30: ^b, 33: ^b,
      3: ^br,
      107: ^ar,
      118: ^b,
      122: ^a,
      129: ^b,
      132: ^a,
      131: ^b
    ]
  ^b:
    return %below : i64
  ^aa:
    return %att_above : i64
  ^ar:
    return %above_right : i64
  ^al:
    return %above_left : i64
  ^a:
    return %above : i64
  ^br:
    return %below_right : i64
  ^keep:
    return %k : i64
  }

  //===-- buffer setup --------------------------------------------------===//

  func.func private @prop(%cp: i64, %shift: i64, %mask: i64) -> i64 {
    %r = func.call @ucd_props(%cp) : (i64) -> i64
    %s = arith.shrui %r, %shift : i64
    %v = arith.andi %s, %mask : i64
    return %v : i64
  }

  // The Unicode properties of record p for code point cp (HarfBuzz
  // _hb_glyph_info_set_unicode_props; @clusters adds the continuations of
  // non-marks): cp, general category, flags (1 default ignorable, 2 ZWNJ,
  // 4 ZWJ, 8 hidden default ignorable, 16 mark, 32 non-spacing mark, 64
  // continuation) and a mark's modified combining class.
  func.func private @set_props(%p: !llvm.ptr, %cp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %gcs = layout.constant @UCD_GC_SHIFT
    %gcm = layout.constant @UCD_GC_MASK
    %ccs = layout.constant @UCD_CCC_SHIFT
    %ccm = layout.constant @UCD_CCC_MASK
    %mn = layout.constant @UCD_GC_Mn
    %me = layout.constant @UCD_GC_Me
    %x80 = arith.constant 128 : i64
    %zwnj = arith.constant 0x200C : i64
    %zwj = arith.constant 0x200D : i64
    %cgj = arith.constant 0x34F : i64
    %rec = func.call @ucd_props(%cp) : (i64) -> i64
    %gs = arith.shrui %rec, %gcs : i64
    %gc = arith.andi %gs, %gcm : i64
    %cs = arith.shrui %rec, %ccs : i64
    %ccc = arith.andi %cs, %ccm : i64
    %hi = arith.cmpi uge, %cp, %x80 : i64
    %ig0 = func.call @ignorable(%cp) : (i64) -> i1
    %ig = arith.andi %hi, %ig0 : i1
    %isznj = arith.cmpi eq, %cp, %zwnj : i64
    %iszj = arith.cmpi eq, %cp, %zwj : i64
    %l1 = arith.constant 0x180B : i64
    %h1 = arith.constant 0x180D : i64
    %fvs0 = func.call @between(%cp, %l1, %h1) : (i64, i64, i64) -> i1
    %fvs4 = arith.constant 0x180F : i64
    %fvs1 = arith.cmpi eq, %cp, %fvs4 : i64
    %l2 = arith.constant 0xE0020 : i64
    %h2 = arith.constant 0xE007F : i64
    %tag = func.call @between(%cp, %l2, %h2) : (i64, i64, i64) -> i1
    %iscgj = arith.cmpi eq, %cp, %cgj : i64
    %hd0 = arith.ori %fvs0, %fvs1 : i1
    %hd1 = arith.ori %hd0, %tag : i1
    %hd2 = arith.ori %hd1, %iscgj : i1
    %f_ign = arith.extui %ig : i1 to i64
    %znj = arith.andi %ig, %isznj : i1
    %zj = arith.andi %ig, %iszj : i1
    %hid = arith.andi %ig, %hd2 : i1
    %f_znj0 = arith.extui %znj : i1 to i64
    %f_zj0 = arith.extui %zj : i1 to i64
    %f_hid0 = arith.extui %hid : i1 to i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %f_znj = arith.muli %f_znj0, %c2 : i64
    %f_zj = arith.muli %f_zj0, %c4 : i64
    %f_hid = arith.muli %f_hid0, %c8 : i64
    %mk0 = arith.cmpi sge, %gc, %mn : i64
    %mk1 = arith.cmpi sle, %gc, %me : i64
    %mk2 = arith.andi %mk0, %mk1 : i1
    %mark = arith.andi %mk2, %hi : i1
    %nsm0 = arith.cmpi eq, %gc, %mn : i64
    %c32 = arith.constant 32 : i64
    %c80 = arith.constant 80 : i64
    %fm = arith.select %mark, %c80, %c0 : i64
    %fn = arith.select %nsm0, %c32, %c0 : i64
    %fl0 = arith.ori %f_ign, %f_znj : i64
    %fl1 = arith.ori %fl0, %f_zj : i64
    %fl2 = arith.ori %fl1, %f_hid : i64
    %fl3 = arith.ori %fl2, %fm : i64
    %fl = arith.ori %fl3, %fn : i64
    %m = scf.if %mark -> (i64) {
      %v = func.call @mcc(%ccc) : (i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @st(%p, %c1, %cp) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%p, %c6, %gc) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%p, %c7, %fl) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%p, %c8, %m) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Decodes text[start, end) into b (allocated, cap = bytes + 8): one
  // record per code point with its Unicode properties; returns the count
  // or -ENOMEM.
  func.func private @fill(%b: !llvm.ptr, %text: !llvm.ptr, %len: i64, %start: i64, %end: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = arith.subi %end, %start : i64
    %cap = arith.addi %n, %c8 : i64
    %sz = layout.size @shape_glyph
    %bytes = arith.muli %cap, %sz : i64
    %info = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %info, %null : !llvm.ptr
    cf.cond_br %ok, ^go, ^fail
  ^go:
    layout.store %info, %b, @shape_buf::@info : !llvm.ptr, !llvm.ptr
    layout.store %cap, %b, @shape_buf::@cap : i64, !llvm.ptr
    layout.store %c0, %b, @shape_buf::@serial : i64, !llvm.ptr
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.while (%pos = %start, %i = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %pos, %end : i64
      scf.condition(%more) %pos, %i : i64, i64
    } do {
    ^bb0(%pos: i64, %i: i64):
      %np = func.call @utf8_next(%text, %len, %pos, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpp : !llvm.ptr -> i64
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @st(%p, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_props(%p, %cp) : (!llvm.ptr, i64) -> ()
      func.call @st(%p, %c2, %pos) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c3, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c4, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c9, %c7) : (!llvm.ptr, i64, i64) -> ()
      %z32 = arith.constant 0 : i32
      layout.store %z32, %p, @shape_glyph::@space : i32, !llvm.ptr
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %np, %i1 : i64, i64
    }
    layout.store %r#1, %b, @shape_buf::@len : i64, !llvm.ptr
    return %r#1 : i64
  ^fail:
    return %enomem : i64
  }

  // Grapheme continuations beyond marks (HarfBuzz hb_set_unicode_props)
  // and the cluster merge of each grapheme (hb_form_clusters, level 0).
  func.func private @clusters(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %lu = layout.constant @UCD_GC_Lu
    %lo = layout.constant @UCD_GC_Lo
    %zs = layout.constant @UCD_GC_Zs
    %sk = layout.constant @UCD_GC_Sk
    %eps = layout.constant @UCD_EXTPICT_SHIFT
    %epm = layout.constant @UCD_EXTPICT_MASK
    %r = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cp = func.call @ld(%p, %c1) : (!llvm.ptr, i64) -> i64
      %gc = func.call @ld(%p, %c4) : (!llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %gcv = func.call @ld(%p, %c6) : (!llvm.ptr, i64) -> i64
      %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
      %letter = arith.cmpi sle, %gcv, %lo : i64
      %space = arith.cmpi eq, %gcv, %zs : i64
      %plain = arith.ori %letter, %space : i1
      %step = scf.if %plain -> (i64) {
        scf.yield %c1 : i64
      } else {
        %em_lo = arith.constant 0x1F3FB : i64
        %em_hi = arith.constant 0x1F3FF : i64
        %isem0 = func.call @between(%cp, %em_lo, %em_hi) : (i64, i64, i64) -> i1
        %issk = arith.cmpi eq, %gcv, %sk : i64
        %isem = arith.andi %isem0, %issk : i1
        %ri_lo = arith.constant 0x1F1E6 : i64
        %ri_hi = arith.constant 0x1F1FF : i64
        %isri = func.call @between(%cp, %ri_lo, %ri_hi) : (i64, i64, i64) -> i1
        %zjb = arith.andi %fl, %c4 : i64
        %iszj = arith.cmpi ne, %zjb, %c0 : i64
        %tg_lo = arith.constant 0xE0020 : i64
        %tg_hi = arith.constant 0xE007F : i64
        %istag = func.call @between(%cp, %tg_lo, %tg_hi) : (i64, i64, i64) -> i1
        %hasprev = arith.cmpi sgt, %i, %c0 : i64
        %ri_cont = scf.if %isri -> (i1) {
          %rr = scf.if %hasprev -> (i1) {
            %im1 = arith.subi %i, %c1 : i64
            %q = func.call @g(%b, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
            %qcp = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
            %qfl = func.call @ld(%q, %c7) : (!llvm.ptr, i64) -> i64
            %qri = func.call @between(%qcp, %ri_lo, %ri_hi) : (i64, i64, i64) -> i1
            %qc = arith.andi %qfl, %c64 : i64
            %qnc = arith.cmpi eq, %qc, %c0 : i64
            %x = arith.andi %qri, %qnc : i1
            scf.yield %x : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.yield %rr : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %c0a = arith.ori %isem, %ri_cont : i1
        %c0b = arith.ori %c0a, %iszj : i1
        %cont = arith.ori %c0b, %istag : i1
        scf.if %cont {
          %nf = arith.ori %fl, %c64 : i64
          func.call @st(%p, %c7, %nf) : (!llvm.ptr, i64, i64) -> ()
        }
        // ZWJ followed by an Extended_Pictographic: both continue.
        %i1 = arith.addi %i, %c1 : i64
        %hn = arith.cmpi slt, %i1, %n : i64
        %zn = arith.andi %iszj, %hn : i1
        %s = scf.if %zn -> (i64) {
          %q = func.call @g(%b, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
          %qcp = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
          %ep = func.call @prop(%qcp, %eps, %epm) : (i64, i64, i64) -> i64
          %isep = arith.cmpi ne, %ep, %c0 : i64
          %s2 = scf.if %isep -> (i64) {
            %qfl = func.call @ld(%q, %c7) : (!llvm.ptr, i64) -> i64
            %nq = arith.ori %qfl, %c64 : i64
            func.call @st(%q, %c7, %nq) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %c2 : i64
          } else {
            scf.yield %c1 : i64
          }
          scf.yield %s2 : i64
        } else {
          scf.yield %c1 : i64
        }
        scf.yield %s : i64
      }
      %ni = arith.addi %i, %step : i64
      scf.yield %ni : i64
    }
    // Each continuation takes its grapheme's (first) cluster.
    %c2i = arith.constant 2 : i64
    scf.for %i = %c1 to %n step %c1 : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
      %cb = arith.andi %fl, %c64 : i64
      %cont = arith.cmpi ne, %cb, %c0 : i64
      scf.if %cont {
        %im1 = arith.subi %i, %c1 : i64
        %q = func.call @g(%b, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
        %cl = func.call @ld(%q, %c2i) : (!llvm.ptr, i64) -> i64
        func.call @st(%p, %c2i, %cl) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Swaps records i and j.
  func.func private @swap(%b: !llvm.ptr, %i: i64, %j: i64) {
    %c1 = arith.constant 1 : i64
    %sz = layout.size @shape_glyph
    %t = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %pi = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %pj = func.call @g(%b, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = llvm.call @memcpy(%t, %pi, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b2 = llvm.call @memcpy(%pi, %pj, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %c = llvm.call @memcpy(%pj, %t, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func private @is_mcm(%cp: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %false = arith.constant false
    %t = llvm.mlir.addressof @mcm_tab : !llvm.ptr
    %r = scf.for %i = %c0 to %c14 step %c1 iter_args(%a = %false) -> (i1) : i64 {
      %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %v64 = arith.extui %v : i32 to i64
      %e = arith.cmpi eq, %v64, %cp : i64
      %o = arith.ori %a, %e : i1
      scf.yield %o : i1
    }
    return %r : i1
  }

  // HarfBuzz reorder_marks_arabic on the sorted mark run [start, end).
  func.func private @arabic_mcm(%b: !llvm.ptr, %start0: i64, %end: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c220 = arith.constant 220 : i64
    %c230 = arith.constant 230 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c10 = arith.constant 10 : i64
    // cc = 220, then 230.
    %s1:2 = func.call @mcm_pass(%b, %start0, %start0, %end, %c220, %c25) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64)
    %s2:2 = func.call @mcm_pass(%b, %s1#0, %s1#1, %end, %c230, %c26) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64)
    return
  }

  // One cc of reorder_marks_arabic: (i, start) -> (i, start); i = end
  // stops the remaining passes.
  func.func private @mcm_pass(%b: !llvm.ptr, %i0: i64, %start: i64, %end: i64, %cc: i64, %newcc: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %i = scf.while (%i = %i0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %end : i64
      %lt = scf.if %in -> (i1) {
        %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %m = func.call @ld(%p, %c8) : (!llvm.ptr, i64) -> i64
        %l = arith.cmpi slt, %m, %cc : i64
        scf.yield %l : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%lt) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %atend = arith.cmpi eq, %i, %end : i64
    cf.cond_br %atend, ^out(%i, %start : i64, i64), ^chk
  ^chk:
    %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = func.call @ld(%p, %c8) : (!llvm.ptr, i64) -> i64
    %gt = arith.cmpi sgt, %m, %cc : i64
    cf.cond_br %gt, ^out(%i, %start : i64, i64), ^run
  ^run:
    %j = scf.while (%j = %i) : (i64) -> i64 {
      %in = arith.cmpi slt, %j, %end : i64
      %go = scf.if %in -> (i1) {
        %q = func.call @g(%b, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %qm = func.call @ld(%q, %c8) : (!llvm.ptr, i64) -> i64
        %qcp = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %qm, %cc : i64
        %mc = func.call @is_mcm(%qcp) : (i64) -> i1
        %x = arith.andi %e, %mc : i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %j : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    %none = arith.cmpi eq, %i, %j : i64
    cf.cond_br %none, ^out(%i, %start : i64, i64), ^shift
  ^shift:
    // Rotate [start, j) right by j - i: the MCMs move to the front.
    %k = arith.subi %j, %i : i64
    scf.for %t = %c0 to %k step %c1 : i64 {
      %from = arith.addi %i, %t : i64
      %to = arith.addi %start, %t : i64
      // Bubble record `from` down to `to`.
      %w = scf.while (%x = %from) : (i64) -> i64 {
        %more = arith.cmpi sgt, %x, %to : i64
        scf.condition(%more) %x : i64
      } do {
      ^bb0(%x: i64):
        %x1 = arith.subi %x, %c1 : i64
        func.call @swap(%b, %x1, %x) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %x1 : i64
      }
    }
    %nstart = arith.addi %start, %k : i64
    scf.for %t = %start to %nstart step %c1 : i64 {
      %q = func.call @g(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @st(%q, %c8, %newcc) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^out(%j, %nstart : i64, i64)
  ^out(%ri: i64, %rs: i64):
    return %ri, %rs : i64, i64
  }

  //===-- Normalisation (HarfBuzz hb-ot-shape-normalize.cc) -------------===//

  // The font maps cp.
  func.func private @has(%f: !llvm.ptr, %cp: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %g = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
    %r = arith.cmpi ne, %g, %c0 : i64
    return %r : i1
  }

  // HarfBuzz is_variation_selector: Mongolian FVS1-3 and FVS4, VS1-16,
  // VS17-256.
  func.func private @is_vs(%u: i64) -> i1 {
    %l1 = arith.constant 0x180B : i64
    %h1 = arith.constant 0x180D : i64
    %f4 = arith.constant 0x180F : i64
    %l2 = arith.constant 0xFE00 : i64
    %h2 = arith.constant 0xFE0F : i64
    %l3 = arith.constant 0xE0100 : i64
    %h3 = arith.constant 0xE01EF : i64
    %a = func.call @between(%u, %l1, %h1) : (i64, i64, i64) -> i1
    %b = arith.cmpi eq, %u, %f4 : i64
    %c = func.call @between(%u, %l2, %h2) : (i64, i64, i64) -> i1
    %d = func.call @between(%u, %l3, %h3) : (i64, i64, i64) -> i1
    %ab = arith.ori %a, %b : i1
    %cd = arith.ori %c, %d : i1
    %r = arith.ori %ab, %cd : i1
    return %r : i1
  }

  // HarfBuzz decompose() of cp for font f.  HarfBuzz recurses over the
  // one-step canonical mappings cp -> (a, b): every split is a prefix
  // composite P_k of the full decomposition d[0, n) (lib/text/ucd.mlir
  // ucd_decompose) followed by d[k, n), with P_n the singleton target (or
  // cp itself) and P_k = ucd_compose(P_(k-1), d[k-1]).  A split is usable
  // when P_k is not cp, the font maps P_k and every one of d[k, n);
  // shortest takes the usable split with the largest k (fewest
  // characters), otherwise the smallest (the deepest).  Writes the split
  // (at most 4 code points) to out and returns its length, 0 when cp has
  // no usable split.  An intermediate that is a composition exclusion
  // (e.g. U+FB49 in U+FB2C's chain) has no P_k, so it is never chosen
  // (none of the embedded fonts maps one).
  func.func private @split(%f: !llvm.ptr, %cp: i64, %shortest: i1, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %d = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %pre = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %n = func.call @ucd_decompose(%cp, %d) : (i64, !llvm.ptr) -> i64
    %d0 = func.call @ld(%d, %c0) : (!llvm.ptr, i64) -> i64
    %one = arith.cmpi eq, %n, %c1 : i64
    %self = arith.cmpi eq, %d0, %cp : i64
    %none = arith.andi %one, %self : i1
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      // pre[k - 1] = P_k; -1 once a pair does not compose.
      llvm.store %d0, %pre : i64, !llvm.ptr
      %last = scf.for %k = %c1 to %n step %c1 iter_args(%acc = %d0) -> (i64) : i64 {
        %dk = func.call @ld(%d, %k) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi sge, %acc, %c0 : i64
        %v = scf.if %ok -> (i64) {
          %cv = func.call @ucd_compose(%acc, %dk) : (i64, i64) -> i64
          scf.yield %cv : i64
        } else {
          scf.yield %cm1 : i64
        }
        %pp = llvm.getelementptr %pre[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %pp : i64, !llvm.ptr
        scf.yield %v : i64
      }
      // lo: the start of the longest suffix d[lo, n) the font maps.
      %lo = scf.while (%j = %n) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %j, %c0 : i64
        %go = scf.if %pos -> (i1) {
          %jm1 = arith.subi %j, %c1 : i64
          %dj = func.call @ld(%d, %jm1) : (!llvm.ptr, i64) -> i64
          %h = func.call @has(%f, %dj) : (!llvm.ptr, i64) -> i1
          scf.yield %h : i1
        } else {
          %fl = arith.constant false
          scf.yield %fl : i1
        }
        scf.condition(%go) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm1 = arith.subi %j, %c1 : i64
        scf.yield %jm1 : i64
      }
      %kmin = arith.maxsi %lo, %c1 : i64
      %span0 = arith.subi %n, %kmin : i64
      %span = arith.addi %span0, %c1 : i64
      // The first usable k in the preferred order; 0: none.
      %found:2 = scf.while (%t = %c0, %got = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %t, %span : i64
        %open = arith.cmpi eq, %got, %c0 : i64
        %go = arith.andi %more, %open : i1
        scf.condition(%go) %t, %got : i64, i64
      } do {
      ^bb0(%t: i64, %got: i64):
        %down = arith.subi %n, %t : i64
        %up = arith.addi %kmin, %t : i64
        %k = arith.select %shortest, %down, %up : i64
        %km1 = arith.subi %k, %c1 : i64
        %pp = llvm.getelementptr %pre[%km1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cand = llvm.load %pp : !llvm.ptr -> i64
        %valid = arith.cmpi sge, %cand, %c0 : i64
        %other = arith.cmpi ne, %cand, %cp : i64
        %v0 = arith.andi %valid, %other : i1
        %use = scf.if %v0 -> (i1) {
          %h = func.call @has(%f, %cand) : (!llvm.ptr, i64) -> i1
          scf.yield %h : i1
        } else {
          %fl = arith.constant false
          scf.yield %fl : i1
        }
        %ng = arith.select %use, %k, %c0 : i64
        %t1 = arith.addi %t, %c1 : i64
        scf.yield %t1, %ng : i64, i64
      }
      %hit = arith.cmpi sgt, %found#1, %c0 : i64
      %m = scf.if %hit -> (i64) {
        %km1 = arith.subi %found#1, %c1 : i64
        %pp = llvm.getelementptr %pre[%km1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cand = llvm.load %pp : !llvm.ptr -> i64
        func.call @st(%out, %c0, %cand) : (!llvm.ptr, i64, i64) -> ()
        scf.for %j = %found#1 to %n step %c1 : i64 {
          %dj = func.call @ld(%d, %j) : (!llvm.ptr, i64) -> i64
          %o = arith.subi %j, %km1 : i64
          func.call @st(%out, %o, %dj) : (!llvm.ptr, i64, i64) -> ()
        }
        %len = arith.subi %n, %km1 : i64
        scf.yield %len : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %m : i64
    }
    return %r : i64
  }

  // HarfBuzz's space fallback type of u (hb-unicode.hh
  // space_fallback_type): 1..6 and 16 an em / that, 17 4/18 em, 18 a
  // space, 19 a figure space, 20 a punctuation space, 21 a narrow space;
  // 0 for anything else.
  func.func private @space_type(%u: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    cf.switch %u : i64, [
      default: ^r(%c0 : i64),
      32: ^r(%c18 : i64),
      160: ^r(%c18 : i64),
      8192: ^r(%c2 : i64),
      8193: ^r(%c1 : i64),
      8194: ^r(%c2 : i64),
      8195: ^r(%c1 : i64),
      8196: ^r(%c3 : i64),
      8197: ^r(%c4 : i64),
      8198: ^r(%c6 : i64),
      8199: ^r(%c19 : i64),
      8200: ^r(%c20 : i64),
      8201: ^r(%c5 : i64),
      8202: ^r(%c16 : i64),
      8239: ^r(%c21 : i64),
      8287: ^r(%c17 : i64),
      12288: ^r(%c1 : i64)
    ]
  ^r(%t: i64):
    return %t : i64
  }

  // The fallback for a character u font f neither maps nor splits: (1,
  // space type) with U+0020 in out[0] for a space with a fallback type
  // when f maps U+0020, (1, 0) with U+2010 for U+2011 when f maps U+2010,
  // else (0, 0).
  func.func private @fallback_char(%f: !llvm.ptr, %u: i64, %out: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sp = arith.constant 32 : i64
    %nbh = arith.constant 0x2011 : i64
    %hy = arith.constant 0x2010 : i64
    %t = func.call @space_type(%u) : (i64) -> i64
    %isp = arith.cmpi ne, %t, %c0 : i64
    cf.cond_br %isp, ^space, ^hyphen
  ^space:
    %hs = func.call @has(%f, %sp) : (!llvm.ptr, i64) -> i1
    cf.cond_br %hs, ^use(%sp, %t : i64, i64), ^none
  ^hyphen:
    %ish = arith.cmpi eq, %u, %nbh : i64
    cf.cond_br %ish, ^hy2, ^none
  ^hy2:
    %hh = func.call @has(%f, %hy) : (!llvm.ptr, i64) -> i1
    cf.cond_br %hh, ^use(%hy, %c0 : i64, i64), ^none
  ^use(%v: i64, %ty: i64):
    func.call @st(%out, %c0, %v) : (!llvm.ptr, i64, i64) -> ()
    return %c1, %ty : i64, i64
  ^none:
    return %c0, %c0 : i64, i64
  }

  // Round 1 of _hb_ot_shape_normalize (mode COMPOSED_DIACRITICS, or NONE
  // when deep_marks is false) over b: a character outside a mark cluster
  // is kept when the font maps it, else replaced by its shortest split; in
  // a mark cluster (a base and the marks after it) every character is
  // replaced by its deepest split (its shortest in mode NONE), except in a
  // cluster holding a variation selector, which is kept as it is (none of
  // the embedded fonts has a cmap format 14 subtable).  A character the
  // font neither maps nor splits takes HarfBuzz's fallback
  // (decompose_current_character): a space (GC Zs with a fallback type,
  // @fallback_char) becomes U+0020 with its type in @space, U+2011 becomes
  // U+2010.  The records go to dst (null: only counted); a replacement's
  // records copy the original's cluster and masks and take their code
  // point's properties.  Returns the record count and whether any
  // character was replaced.
  func.func private @decompose_walk(%b: !llvm.ptr, %f: !llvm.ptr, %deep_marks: i1, %dst: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %write = llvm.icmp "ne" %dst, %null : !llvm.ptr
    %sz = layout.size @shape_glyph
    %parts = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %r:3 = scf.while (%i = %c0, %w = %c0, %ch = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i, %w, %ch : i64, i64, i1
    } do {
    ^bb0(%i: i64, %w: i64, %ch: i1):
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %mi = func.call @is_umark(%p) : (!llvm.ptr) -> i1
      %i1 = arith.addi %i, %c1 : i64
      %hn = arith.cmpi slt, %i1, %n : i64
      %mn = scf.if %hn -> (i1) {
        %q = func.call @g(%b, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
        %m = func.call @is_umark(%q) : (!llvm.ptr) -> i1
        scf.yield %m : i1
      } else {
        scf.yield %false : i1
      }
      %multi = arith.ori %mi, %mn : i1
      // The cluster [i, e): one record, or a base and its marks.
      %e = scf.if %multi -> (i64) {
        %x = scf.while (%k = %i1) : (i64) -> i64 {
          %in = arith.cmpi slt, %k, %n : i64
          %go = scf.if %in -> (i1) {
            %q = func.call @g(%b, %k) : (!llvm.ptr, i64) -> !llvm.ptr
            %m = func.call @is_umark(%q) : (!llvm.ptr) -> i1
            scf.yield %m : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%go) %k : i64
        } do {
        ^bb0(%k: i64):
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %k1 : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %i1 : i64
      }
      %vs = scf.for %k = %i to %e step %c1 iter_args(%acc = %false) -> (i1) : i64 {
        %q = func.call @g(%b, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %cp = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
        %v = func.call @is_vs(%cp) : (i64) -> i1
        %a = arith.ori %acc, %v : i1
        scf.yield %a : i1
      }
      // Deepest splits in a mark cluster, unless the shaper normalises
      // nothing (HarfBuzz mode NONE: shortest everywhere).
      %deep = arith.andi %multi, %deep_marks : i1
      %res:2 = scf.for %k = %i to %e step %c1 iter_args(%w1 = %w, %ch1 = %ch) -> (i64, i1) : i64 {
        %q = func.call @g(%b, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %cp = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
        // (records, space fallback type): a split, a fallback character
        // (one record), or the character kept (0).
        %m:2 = scf.if %vs -> (i64, i64) {
          scf.yield %c0, %c0 : i64, i64
        } else {
          %mm:2 = scf.if %deep -> (i64, i64) {
            %s = func.call @split(%f, %cp, %false, %parts) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
            %none = arith.cmpi eq, %s, %c0 : i64
            %r:2 = scf.if %none -> (i64, i64) {
              %h = func.call @has(%f, %cp) : (!llvm.ptr, i64) -> i1
              %x:2 = scf.if %h -> (i64, i64) {
                scf.yield %c0, %c0 : i64, i64
              } else {
                %y:2 = func.call @fallback_char(%f, %cp, %parts) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
                scf.yield %y#0, %y#1 : i64, i64
              }
              scf.yield %x#0, %x#1 : i64, i64
            } else {
              scf.yield %s, %c0 : i64, i64
            }
            scf.yield %r#0, %r#1 : i64, i64
          } else {
            %h = func.call @has(%f, %cp) : (!llvm.ptr, i64) -> i1
            %s:2 = scf.if %h -> (i64, i64) {
              scf.yield %c0, %c0 : i64, i64
            } else {
              %s1 = func.call @split(%f, %cp, %true, %parts) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
              %none = arith.cmpi eq, %s1, %c0 : i64
              %r:2 = scf.if %none -> (i64, i64) {
                %y:2 = func.call @fallback_char(%f, %cp, %parts) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
                scf.yield %y#0, %y#1 : i64, i64
              } else {
                scf.yield %s1, %c0 : i64, i64
              }
              scf.yield %r#0, %r#1 : i64, i64
            }
            scf.yield %s#0, %s#1 : i64, i64
          }
          scf.yield %mm#0, %mm#1 : i64, i64
        }
        %rep = arith.cmpi sgt, %m#0, %c0 : i64
        %cnt = arith.maxsi %m#0, %c1 : i64
        scf.if %write {
          scf.for %j = %c0 to %cnt step %c1 : i64 {
            %wj = arith.addi %w1, %j : i64
            %o = arith.muli %wj, %sz : i64
            %t = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %cpy = llvm.call @memcpy(%t, %q, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            scf.if %rep {
              %u = func.call @ld(%parts, %j) : (!llvm.ptr, i64) -> i64
              func.call @set_props(%t, %u) : (!llvm.ptr, i64) -> ()
              %st32 = arith.trunci %m#1 : i64 to i32
              layout.store %st32, %t, @shape_glyph::@space : i32, !llvm.ptr
            }
          }
        }
        %w2 = arith.addi %w1, %cnt : i64
        %ch2 = arith.ori %ch1, %rep : i1
        scf.yield %w2, %ch2 : i64, i1
      }
      scf.yield %e, %res#0, %res#1 : i64, i64, i1
    }
    return %r#1, %r#2 : i64, i1
  }

  // Round 1 in b's own storage when nothing is replaced, else into a new
  // array (the old one freed).  0 or -ENOMEM.
  func.func private @decompose(%b: !llvm.ptr, %f: !llvm.ptr, %deep_marks: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %count:2 = func.call @decompose_walk(%b, %f, %deep_marks, %null) : (!llvm.ptr, !llvm.ptr, i1, !llvm.ptr) -> (i64, i1)
    cf.cond_br %count#1, ^grow, ^done(%c0 : i64)
  ^grow:
    %cap = arith.addi %count#0, %c8 : i64
    %sz = layout.size @shape_glyph
    %bytes = arith.muli %cap, %sz : i64
    %new = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %new, %null : !llvm.ptr
    cf.cond_br %ok, ^copy, ^done(%enomem : i64)
  ^copy:
    %w:2 = func.call @decompose_walk(%b, %f, %deep_marks, %new) : (!llvm.ptr, !llvm.ptr, i1, !llvm.ptr) -> (i64, i1)
    %old = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    layout.store %new, %b, @shape_buf::@info : !llvm.ptr, !llvm.ptr
    layout.store %cap, %b, @shape_buf::@cap : i64, !llvm.ptr
    layout.store %w#0, %b, @shape_buf::@len : i64, !llvm.ptr
    cf.br ^done(%c0 : i64)
  ^done(%r: i64):
    return %r : i64
  }

  // A CGJ (U+034F) that blocks no reordering (the next mark's class is 0
  // or not below the previous one's) stops being hidden, so lookups may
  // skip it (HarfBuzz issue 554).
  func.func private @unhide_cgj(%b: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c0 = arith.constant 0 : i64
    %nothid = arith.constant -9 : i64
    %cgj = arith.constant 0x34F : i64
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    scf.for %i = %c1 to %last step %c1 : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cp = func.call @ld(%p, %c1) : (!llvm.ptr, i64) -> i64
      %is = arith.cmpi eq, %cp, %cgj : i64
      scf.if %is {
        %im1 = arith.subi %i, %c1 : i64
        %ip1 = arith.addi %i, %c1 : i64
        %qa = func.call @g(%b, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
        %qb = func.call @g(%b, %ip1) : (!llvm.ptr, i64) -> !llvm.ptr
        %ca = func.call @ld(%qa, %c8) : (!llvm.ptr, i64) -> i64
        %cb = func.call @ld(%qb, %c8) : (!llvm.ptr, i64) -> i64
        %z = arith.cmpi eq, %cb, %c0 : i64
        %le = arith.cmpi sle, %ca, %cb : i64
        %free = arith.ori %z, %le : i1
        scf.if %free {
          %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
          %nf = arith.andi %fl, %nothid : i64
          func.call @st(%p, %c7, %nf) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // Round 3, in place: a mark composes with the last starter (class 0)
  // when nothing between them has a class as high as its own (or it
  // follows the starter directly), ucd_compose gives the primary
  // composite and the font maps it.  The starter becomes the composite
  // and the mark goes.  The starter and the marks after it are one
  // grapheme (@clusters), so they already share one cluster value and
  // HarfBuzz's merge_out_clusters changes nothing.
  func.func private @recompose(%b: !llvm.ptr, %f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %sz = layout.size @shape_glyph
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %any = arith.cmpi sgt, %n, %c0 : i64
    scf.if %any {
      %r:2 = scf.for %i = %c1 to %n step %c1 iter_args(%w = %c1, %starter = %c0) -> (i64, i64) : i64 {
        %q = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %mark = func.call @is_umark(%q) : (!llvm.ptr) -> i1
        %comp = scf.if %mark -> (i64) {
          %wm1 = arith.subi %w, %c1 : i64
          %pv = func.call @g(%b, %wm1) : (!llvm.ptr, i64) -> !llvm.ptr
          %pcc = func.call @ld(%pv, %c8) : (!llvm.ptr, i64) -> i64
          %cc = func.call @ld(%q, %c8) : (!llvm.ptr, i64) -> i64
          %adj = arith.cmpi eq, %starter, %wm1 : i64
          %lower = arith.cmpi slt, %pcc, %cc : i64
          %open = arith.ori %adj, %lower : i1
          %cv = scf.if %open -> (i64) {
            %sp = func.call @g(%b, %starter) : (!llvm.ptr, i64) -> !llvm.ptr
            %a = func.call @ld(%sp, %c1) : (!llvm.ptr, i64) -> i64
            %u = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
            %ab = func.call @ucd_compose(%a, %u) : (i64, i64) -> i64
            %got = arith.cmpi sge, %ab, %c0 : i64
            %mapped = scf.if %got -> (i1) {
              %h = func.call @has(%f, %ab) : (!llvm.ptr, i64) -> i1
              scf.yield %h : i1
            } else {
              %fl = arith.constant false
              scf.yield %fl : i1
            }
            %v = arith.select %mapped, %ab, %cm1 : i64
            scf.yield %v : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %cv : i64
        } else {
          scf.yield %cm1 : i64
        }
        %composed = arith.cmpi sge, %comp, %c0 : i64
        %next:2 = scf.if %composed -> (i64, i64) {
          %sp = func.call @g(%b, %starter) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @set_props(%sp, %comp) : (!llvm.ptr, i64) -> ()
          scf.yield %w, %starter : i64, i64
        } else {
          %moved = arith.cmpi ne, %w, %i : i64
          %t = func.call @g(%b, %w) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.if %moved {
            %cpy = llvm.call @memcpy(%t, %q, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          %tcc = func.call @ld(%t, %c8) : (!llvm.ptr, i64) -> i64
          %zero = arith.cmpi eq, %tcc, %c0 : i64
          %ns = arith.select %zero, %w, %starter : i64
          %w1 = arith.addi %w, %c1 : i64
          scf.yield %w1, %ns : i64, i64
        }
        scf.yield %next#0, %next#1 : i64, i64
      }
      layout.store %r#0, %b, @shape_buf::@len : i64, !llvm.ptr
    }
    return
  }

  // _hb_ot_shape_normalize: decompose (round 1), then, when the run had
  // marks, reorder (round 2, @reorder), unhide CGJs and recompose
  // (round 3).  The Hangul shaper normalises in HarfBuzz's mode NONE:
  // shortest splits everywhere and no recomposition.  0 or -ENOMEM.
  func.func private @normalize(%b: !llvm.ptr, %f: !llvm.ptr, %arabic: i1, %hangul: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %marks = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %false) -> (i1) : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @is_umark(%p) : (!llvm.ptr) -> i1
      %a = arith.ori %acc, %m : i1
      scf.yield %a : i1
    }
    %true = arith.constant true
    %composed = arith.xori %hangul, %true : i1
    %r = func.call @decompose(%b, %f, %composed) : (!llvm.ptr, !llvm.ptr, i1) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^rest, ^done
  ^rest:
    scf.if %marks {
      func.call @reorder(%b, %arabic) : (!llvm.ptr, i1) -> ()
    }
    func.call @unhide_cgj(%b) : (!llvm.ptr) -> ()
    %recompose = arith.andi %marks, %composed : i1
    scf.if %recompose {
      func.call @recompose(%b, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^done
  ^done:
    return %r : i64
  }

  // Stable sort of each mark run by modified combining class (HarfBuzz
  // normalisation round 2), then the Arabic MCM rule.
  func.func private @reorder(%b: !llvm.ptr, %arabic: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %r = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @ld(%p, %c8) : (!llvm.ptr, i64) -> i64
      %zero = arith.cmpi eq, %m, %c0 : i64
      %next = scf.if %zero -> (i64) {
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      } else {
        %i1 = arith.addi %i, %c1 : i64
        %end = scf.while (%e = %i1) : (i64) -> i64 {
          %in = arith.cmpi slt, %e, %n : i64
          %go = scf.if %in -> (i1) {
            %q = func.call @g(%b, %e) : (!llvm.ptr, i64) -> !llvm.ptr
            %qm = func.call @ld(%q, %c8) : (!llvm.ptr, i64) -> i64
            %nz = arith.cmpi ne, %qm, %c0 : i64
            scf.yield %nz : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%go) %e : i64
        } do {
        ^bb0(%e: i64):
          %e1 = arith.addi %e, %c1 : i64
          scf.yield %e1 : i64
        }
        %span = arith.subi %end, %i : i64
        %short = arith.cmpi sle, %span, %c32 : i64
        scf.if %short {
          // Insertion sort: stable.
          scf.for %k = %i1 to %end step %c1 : i64 {
            %w = scf.while (%x = %k) : (i64) -> i64 {
              %above = arith.cmpi sgt, %x, %i : i64
              %go = scf.if %above -> (i1) {
                %x1 = arith.subi %x, %c1 : i64
                %qa = func.call @g(%b, %x1) : (!llvm.ptr, i64) -> !llvm.ptr
                %qb = func.call @g(%b, %x) : (!llvm.ptr, i64) -> !llvm.ptr
                %ma = func.call @ld(%qa, %c8) : (!llvm.ptr, i64) -> i64
                %mb = func.call @ld(%qb, %c8) : (!llvm.ptr, i64) -> i64
                %gt = arith.cmpi sgt, %ma, %mb : i64
                scf.yield %gt : i1
              } else {
                %f = arith.constant false
                scf.yield %f : i1
              }
              scf.condition(%go) %x : i64
            } do {
            ^bb0(%x: i64):
              %x1 = arith.subi %x, %c1 : i64
              func.call @swap(%b, %x1, %x) : (!llvm.ptr, i64, i64) -> ()
              scf.yield %x1 : i64
            }
          }
          scf.if %arabic {
            func.call @arabic_mcm(%b, %i, %end) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        scf.yield %end : i64
      }
      scf.yield %next : i64
    }
    return
  }

  //===-- Arabic joining ------------------------------------------------===//

  // HarfBuzz joining type of cp: 0 U, 1 L, 2 R, 3 D (C joins as D), 6 T.
  func.func private @jtype(%cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %s = layout.constant @UCD_JT_SHIFT
    %m = layout.constant @UCD_JT_MASK
    %jt = func.call @prop(%cp, %s, %m) : (i64, i64, i64) -> i64
    %vl = layout.constant @UCD_JT_L
    %vr = layout.constant @UCD_JT_R
    %vd = layout.constant @UCD_JT_D
    %vc = layout.constant @UCD_JT_C
    %vt = layout.constant @UCD_JT_T
    %il = arith.cmpi eq, %jt, %vl : i64
    %ir = arith.cmpi eq, %jt, %vr : i64
    %id = arith.cmpi eq, %jt, %vd : i64
    %ic = arith.cmpi eq, %jt, %vc : i64
    %it = arith.cmpi eq, %jt, %vt : i64
    %idc = arith.ori %id, %ic : i1
    %r0 = arith.select %il, %c1, %c0 : i64
    %r1 = arith.select %ir, %c2, %r0 : i64
    %r2 = arith.select %idc, %c3, %r1 : i64
    %r3 = arith.select %it, %c6, %r2 : i64
    return %r3 : i64
  }

  // State machine entry (state, type): (prev action, action, next state).
  func.func private @sm(%state: i64, %type: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %t = llvm.mlir.addressof @arab_sm : !llvm.ptr
    %s12 = arith.muli %state, %c12 : i64
    %t3 = arith.muli %type, %c3 : i64
    %o = arith.addi %s12, %t3 : i64
    %p0 = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p1 = llvm.getelementptr %p0[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %p0[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = llvm.load %p0 : !llvm.ptr -> i8
    %b = llvm.load %p1 : !llvm.ptr -> i8
    %c = llvm.load %p2 : !llvm.ptr -> i8
    %a64 = arith.extui %a : i8 to i64
    %b64 = arith.extui %b : i8 to i64
    %c64 = arith.extui %c : i8 to i64
    return %a64, %b64, %c64 : i64, i64, i64
  }

  // The joining context of text[start, end): the joining types (@jtype)
  // of the first non-transparent character among the 5 code points before
  // start and among the 5 from end (HarfBuzz's buffer context,
  // HB_BUFFER_CONTEXT_LENGTH), 6 (T) where there is none.
  func.func private @join_context(%text: !llvm.ptr, %len: i64, %start: i64, %end: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pre:3 = scf.while (%pos = %start, %ty = %c6, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi sgt, %pos, %c0 : i64
      %tt = arith.cmpi eq, %ty, %c6 : i64
      %room = arith.cmpi slt, %k, %c5 : i64
      %go0 = arith.andi %more, %tt : i1
      %go = arith.andi %go0, %room : i1
      scf.condition(%go) %pos, %ty, %k : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %ty: i64, %k: i64):
      %pp = func.call @utf8_prev(%text, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
      %np = func.call @utf8_next(%text, %len, %pp, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpp : !llvm.ptr -> i64
      %t = func.call @jtype(%cp) : (i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %pp, %t, %k1 : i64, i64, i64
    }
    %post:3 = scf.while (%pos = %end, %ty = %c6, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %pos, %len : i64
      %tt = arith.cmpi eq, %ty, %c6 : i64
      %room = arith.cmpi slt, %k, %c5 : i64
      %go0 = arith.andi %more, %tt : i1
      %go = arith.andi %go0, %room : i1
      scf.condition(%go) %pos, %ty, %k : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %ty: i64, %k: i64):
      %np = func.call @utf8_next(%text, %len, %pos, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpp : !llvm.ptr -> i64
      %t = func.call @jtype(%cp) : (i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %np, %t, %k1 : i64, i64, i64
    }
    return %pre#1, %post#1 : i64, i64
  }

  // The joining types (@jtype, 3 bits each; 7: past the text) of the 5
  // code points before start (nearest first) and the 5 from end: all of
  // the context @arabic_join can read for any part of [start, end), so
  // the shape cache keys an Arabic run by it.
  func.func private @context_key(%text: !llvm.ptr, %len: i64, %start: i64, %end: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pre:2 = scf.for %k = %c0 to %c5 step %c1 iter_args(%pos = %start, %acc = %c0) -> (i64, i64) : i64 {
      %more = arith.cmpi sgt, %pos, %c0 : i64
      %r:2 = scf.if %more -> (i64, i64) {
        %pp = func.call @utf8_prev(%text, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
        %np = func.call @utf8_next(%text, %len, %pp, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %cp = llvm.load %cpp : !llvm.ptr -> i64
        %t = func.call @jtype(%cp) : (i64) -> i64
        scf.yield %pp, %t : i64, i64
      } else {
        scf.yield %pos, %c7 : i64, i64
      }
      %sh = arith.muli %k, %c3 : i64
      %v = arith.shli %r#1, %sh : i64
      %a = arith.ori %acc, %v : i64
      scf.yield %r#0, %a : i64, i64
    }
    %post:2 = scf.for %k = %c0 to %c5 step %c1 iter_args(%pos = %end, %acc = %pre#1) -> (i64, i64) : i64 {
      %more = arith.cmpi slt, %pos, %len : i64
      %r:2 = scf.if %more -> (i64, i64) {
        %np = func.call @utf8_next(%text, %len, %pos, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %cp = llvm.load %cpp : !llvm.ptr -> i64
        %t = func.call @jtype(%cp) : (i64) -> i64
        scf.yield %np, %t : i64, i64
      } else {
        scf.yield %pos, %c7 : i64, i64
      }
      %k5 = arith.addi %k, %c5 : i64
      %sh = arith.muli %k5, %c3 : i64
      %v = arith.shli %r#1, %sh : i64
      %a = arith.ori %acc, %v : i64
      scf.yield %r#0, %a : i64, i64
    }
    return %post#1 : i64
  }

  // HarfBuzz arabic_joining with the text around [start, end) as context
  // (@join_context); each glyph's mask gains its form's bit (2 << action).
  func.func private @arabic_join(%b: !llvm.ptr, %text: !llvm.ptr, %len: i64, %start: i64, %end: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %cm1 = arith.constant -1 : i64
    %ctx:2 = func.call @join_context(%text, %len, %start, %end) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %hasctx = arith.cmpi ne, %ctx#0, %c6 : i64
    %st0 = scf.if %hasctx -> (i64) {
      %e:3 = func.call @sm(%c0, %ctx#0) : (i64, i64) -> (i64, i64, i64)
      scf.yield %e#2 : i64
    } else {
      scf.yield %c0 : i64
    }
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %fin:2 = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %cm1, %state = %st0) -> (i64, i64) : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cp = func.call @ld(%p, %c1) : (!llvm.ptr, i64) -> i64
      %t = func.call @jtype(%cp) : (i64) -> i64
      %ist = arith.cmpi eq, %t, %c6 : i64
      %res:2 = scf.if %ist -> (i64, i64) {
        func.call @st(%p, %c9, %c7) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %prev, %state : i64, i64
      } else {
        %e:3 = func.call @sm(%state, %t) : (i64, i64) -> (i64, i64, i64)
        %pa = arith.cmpi ne, %e#0, %c7 : i64
        %hp = arith.cmpi sge, %prev, %c0 : i64
        %setp = arith.andi %pa, %hp : i1
        scf.if %setp {
          %q = func.call @g(%b, %prev) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @st(%q, %c9, %e#0) : (!llvm.ptr, i64, i64) -> ()
        }
        func.call @st(%p, %c9, %e#1) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %i, %e#2 : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    %haspost = arith.cmpi ne, %ctx#1, %c6 : i64
    scf.if %haspost {
      %e:3 = func.call @sm(%fin#1, %ctx#1) : (i64, i64) -> (i64, i64, i64)
      %pa = arith.cmpi ne, %e#0, %c7 : i64
      %hp = arith.cmpi sge, %fin#0, %c0 : i64
      %setp = arith.andi %pa, %hp : i1
      scf.if %setp {
        %q = func.call @g(%b, %fin#0) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @st(%q, %c9, %e#0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %c3m = arith.constant 3 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = func.call @ld(%p, %c9) : (!llvm.ptr, i64) -> i64
      %some = arith.cmpi ne, %a, %c7 : i64
      scf.if %some {
        %a1 = arith.addi %a, %c1 : i64
        %bit = arith.shli %c1, %a1 : i64
        %m = func.call @ld(%p, %c3m) : (!llvm.ptr, i64) -> i64
        %nm = arith.ori %m, %bit : i64
        func.call @st(%p, %c3m, %nm) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  //===-- fallback mark positioning -------------------------------------===//

  // Glyph extents (x bearing, y bearing, width, height) of glyph g.
  func.func private @ext(%f: !llvm.ptr, %g: i64, %e: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %rc = func.call @font_glyph_extents(%f, %g, %e) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %e[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %e[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    %a0 = llvm.load %e : !llvm.ptr -> i64
    %a1 = llvm.load %p1 : !llvm.ptr -> i64
    %a2 = llvm.load %p2 : !llvm.ptr -> i64
    %a3 = llvm.load %p3 : !llvm.ptr -> i64
    %b0 = arith.select %ok, %a0, %c0 : i64
    %b1 = arith.select %ok, %a1, %c0 : i64
    %b2 = arith.select %ok, %a2, %c0 : i64
    %b3 = arith.select %ok, %a3, %c0 : i64
    return %b0, %b1, %b2, %b3 : i64, i64, i64, i64
  }

  // HarfBuzz position_mark of mark i against cluster extents ce (x
  // bearing, y bearing, width, height; updated in place) for class k.
  func.func private @position_mark(%f: !llvm.ptr, %b: !llvm.ptr, %ce: !llvm.ptr, %i: i64, %k: i64, %rtl: i1, %gap: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %e = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e4 = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %gid = func.call @ld(%p, %c0) : (!llvm.ptr, i64) -> i64
    %m:4 = func.call @ext(%f, %gid, %e4) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64, i64)
    %q1 = llvm.getelementptr %ce[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %ce[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %ce[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %bx = llvm.load %ce : !llvm.ptr -> i64
    %bw = llvm.load %q2 : !llvm.ptr -> i64
    // X: double marks at the base's end (LTR) or start (RTL); left and
    // right aligned classes; everything else centred.
    %mw2 = arith.divsi %m#2, %c2 : i64
    %xd_l0 = arith.addi %bx, %bw : i64
    %xd_l1 = arith.subi %xd_l0, %mw2 : i64
    %xd_l = arith.subi %xd_l1, %m#0 : i64
    %xd_r0 = arith.subi %bx, %mw2 : i64
    %xd_r = arith.subi %xd_r0, %m#0 : i64
    %xd = arith.select %rtl, %xd_r, %xd_l : i64
    %dw = arith.subi %bw, %m#2 : i64
    %dw2 = arith.divsi %dw, %c2 : i64
    %xc0 = arith.addi %bx, %dw2 : i64
    %xc = arith.subi %xc0, %m#0 : i64
    %xl = arith.subi %bx, %m#0 : i64
    %xr0 = arith.addi %bx, %bw : i64
    %xr1 = arith.subi %xr0, %m#2 : i64
    %xr = arith.subi %xr1, %m#0 : i64
    %dbl0 = arith.constant 233 : i64
    %dbl1 = arith.constant 234 : i64
    %isd0 = arith.cmpi eq, %k, %dbl0 : i64
    %isd1 = arith.cmpi eq, %k, %dbl1 : i64
    %isd = arith.ori %isd0, %isd1 : i1
    %k200 = arith.constant 200 : i64
    %k218 = arith.constant 218 : i64
    %k228 = arith.constant 228 : i64
    %k216 = arith.constant 216 : i64
    %k222 = arith.constant 222 : i64
    %k232 = arith.constant 232 : i64
    %il0 = arith.cmpi eq, %k, %k200 : i64
    %il1 = arith.cmpi eq, %k, %k218 : i64
    %il2 = arith.cmpi eq, %k, %k228 : i64
    %il01 = arith.ori %il0, %il1 : i1
    %isl = arith.ori %il01, %il2 : i1
    %ir0 = arith.cmpi eq, %k, %k216 : i64
    %ir1 = arith.cmpi eq, %k, %k222 : i64
    %ir2 = arith.cmpi eq, %k, %k232 : i64
    %ir01 = arith.ori %ir0, %ir1 : i1
    %isr = arith.ori %ir01, %ir2 : i1
    %x1 = arith.select %isr, %xr, %xc : i64
    %x2 = arith.select %isl, %xl, %x1 : i64
    %xo = arith.select %isd, %xd, %x2 : i64
    func.call @st(%p, %c12, %xo) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%p, %c13, %c0) : (!llvm.ptr, i64, i64) -> ()
    // Y.
    %k202 = arith.constant 202 : i64
    %k214 = arith.constant 214 : i64
    %k220 = arith.constant 220 : i64
    %k230 = arith.constant 230 : i64
    %by = llvm.load %q1 : !llvm.ptr -> i64
    %bh = llvm.load %q3 : !llvm.ptr -> i64
    %gb0 = arith.cmpi eq, %k, %dbl0 : i64
    %gb1 = arith.cmpi eq, %k, %k218 : i64
    %gb2 = arith.cmpi eq, %k, %k220 : i64
    %gb3 = arith.cmpi eq, %k, %k222 : i64
    %gb01 = arith.ori %gb0, %gb1 : i1
    %gb23 = arith.ori %gb2, %gb3 : i1
    %below_gap = arith.ori %gb01, %gb23 : i1
    %ab0 = arith.cmpi eq, %k, %k200 : i64
    %ab1 = arith.cmpi eq, %k, %k202 : i64
    %att_below = arith.ori %ab0, %ab1 : i1
    %ga0 = arith.cmpi eq, %k, %dbl1 : i64
    %ga1 = arith.cmpi eq, %k, %k228 : i64
    %ga2 = arith.cmpi eq, %k, %k230 : i64
    %ga3 = arith.cmpi eq, %k, %k232 : i64
    %ga01 = arith.ori %ga0, %ga1 : i1
    %ga23 = arith.ori %ga2, %ga3 : i1
    %above_gap = arith.ori %ga01, %ga23 : i1
    %aa0 = arith.cmpi eq, %k, %k214 : i64
    %aa1 = arith.cmpi eq, %k, %k216 : i64
    %att_above = arith.ori %aa0, %aa1 : i1
    %below = arith.ori %below_gap, %att_below : i1
    %above = arith.ori %above_gap, %att_above : i1
    cf.cond_br %below, ^below, ^nb
  ^nb:
    cf.cond_br %above, ^above, ^done
  ^below:
    %bh1 = arith.subi %bh, %gap : i64
    %bh2 = arith.select %below_gap, %bh1, %bh : i64
    %yo0a = arith.addi %by, %bh2 : i64
    %yo0 = arith.subi %yo0a, %m#1 : i64
    // Never shift "below" marks up.
    %gp = arith.cmpi sgt, %gap, %c0 : i64
    %yp = arith.cmpi sgt, %yo0, %c0 : i64
    %same = arith.cmpi eq, %gp, %yp : i1
    %bh3a = arith.subi %bh2, %yo0 : i64
    %bh3 = arith.select %same, %bh3a, %bh2 : i64
    %yo = arith.select %same, %c0, %yo0 : i64
    %bh4 = arith.addi %bh3, %m#3 : i64
    llvm.store %bh4, %q3 : i64, !llvm.ptr
    func.call @st(%p, %c13, %yo) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^above:
    %by1 = arith.addi %by, %gap : i64
    %bh5 = arith.subi %bh, %gap : i64
    %by2 = arith.select %above_gap, %by1, %by : i64
    %bh6 = arith.select %above_gap, %bh5, %bh : i64
    %my = arith.addi %m#1, %m#3 : i64
    %ya = arith.subi %by2, %my : i64
    // Don't shift "above" marks down too much.
    %gp2 = arith.cmpi sgt, %gap, %c0 : i64
    %yp2 = arith.cmpi sgt, %ya, %c0 : i64
    %diff = arith.cmpi ne, %gp2, %yp2 : i1
    %nya = arith.subi %c0, %ya : i64
    %corr0 = arith.divsi %nya, %c2 : i64
    %corr = arith.select %diff, %corr0, %c0 : i64
    %by3 = arith.addi %by2, %corr : i64
    %bh7 = arith.subi %bh6, %corr : i64
    %yb = arith.addi %ya, %corr : i64
    %by4 = arith.subi %by3, %m#3 : i64
    %bh8 = arith.addi %bh7, %m#3 : i64
    llvm.store %by4, %q1 : i64, !llvm.ptr
    llvm.store %bh8, %q3 : i64, !llvm.ptr
    func.call @st(%p, %c13, %yb) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^done:
    return
  }

  func.func private @is_umark(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
    %m = arith.andi %fl, %c16 : i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }
  func.func private @is_hid_ign(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
    %m = arith.andi %fl, %c9 : i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }

  // HarfBuzz position_around_base for base and its marks up to end.
  func.func private @around_base(%f: !llvm.ptr, %b: !llvm.ptr, %base: i64, %end: i64, %rtl: i1, %gap: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %e4 = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ce = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %pb = func.call @g(%b, %base) : (!llvm.ptr, i64) -> !llvm.ptr
    %bgid = func.call @ld(%pb, %c0) : (!llvm.ptr, i64) -> i64
    %be:4 = func.call @ext(%f, %bgid, %e4) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64, i64)
    %byo = func.call @ld(%pb, %c13) : (!llvm.ptr, i64) -> i64
    %by = arith.addi %be#1, %byo : i64
    %bw = func.call @font_advance(%f, %bgid) : (!llvm.ptr, i64) -> i64
    %blig = func.call @ld(%pb, %c5) : (!llvm.ptr, i64) -> i64
    %bgp = func.call @ld(%pb, %c4) : (!llvm.ptr, i64) -> i64
    %lid = arith.shrui %blig, %c5 : i64
    %isbase = arith.andi %blig, %c16 : i64
    %isligc = arith.andi %bgp, %c4 : i64
    %k1 = arith.cmpi ne, %isbase, %c0 : i64
    %k2 = arith.cmpi ne, %isligc, %c0 : i64
    %k12 = arith.andi %k1, %k2 : i1
    %nc0 = arith.andi %blig, %c15 : i64
    %ncomp = arith.select %k12, %nc0, %c1 : i64
    %bxa = func.call @ld(%pb, %c10) : (!llvm.ptr, i64) -> i64
    %nbxa = arith.subi %c0, %bxa : i64
    %x0 = arith.select %rtl, %c0, %nbxa : i64
    %b1 = arith.addi %base, %c1 : i64
    // Loop state: x_offset, last component, last class; the component
    // extents live in ce (x, y, w, h) per component, copied into the
    // cluster extents when the class changes.
    %comp = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %cp1 = llvm.getelementptr %comp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %cp2 = llvm.getelementptr %comp[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %cp3 = llvm.getelementptr %comp[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %c0, %comp : i64, !llvm.ptr
    llvm.store %by, %cp1 : i64, !llvm.ptr
    llvm.store %bw, %cp2 : i64, !llvm.ptr
    llvm.store %be#3, %cp3 : i64, !llvm.ptr
    %c32 = arith.constant 32 : i64
    %ok = llvm.call @memcpy(%ce, %comp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %st:3 = scf.for %i = %b1 to %end step %c1 iter_args(%xoff = %x0, %lastc = %cm1, %lastk = %c255) -> (i64, i64, i64) : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = func.call @ld(%p, %c8) : (!llvm.ptr, i64) -> i64
      %mk = arith.cmpi ne, %k, %c0 : i64
      %res:3 = scf.if %mk -> (i64, i64, i64) {
        %multi = arith.cmpi sgt, %ncomp, %c1 : i64
        %lc:2 = scf.if %multi -> (i64, i64) {
          %ml = func.call @ld(%p, %c5) : (!llvm.ptr, i64) -> i64
          %mid = arith.shrui %ml, %c5 : i64
          %mbase = arith.andi %ml, %c16 : i64
          %mbz = arith.cmpi eq, %mbase, %c0 : i64
          %mc0 = arith.andi %ml, %c15 : i64
          %mc = arith.select %mbz, %mc0, %c0 : i64
          %tc0 = arith.subi %mc, %c1 : i64
          %nolid = arith.cmpi eq, %lid, %c0 : i64
          %other = arith.cmpi ne, %lid, %mid : i64
          %past = arith.cmpi sge, %tc0, %ncomp : i64
          %o1 = arith.ori %nolid, %other : i1
          %o2 = arith.ori %o1, %past : i1
          %lastcomp = arith.subi %ncomp, %c1 : i64
          %tc = arith.select %o2, %lastcomp, %tc0 : i64
          %changed = arith.cmpi ne, %tc, %lastc : i64
          %nk = arith.select %changed, %c255, %lastk : i64
          scf.if %changed {
            // Component extents: base extents narrowed to component tc.
            %idx = arith.select %rtl, %lastcomp, %c0 : i64
            %fwd = arith.subi %lastcomp, %tc : i64
            %which = arith.select %rtl, %fwd, %tc : i64
            %num = arith.muli %which, %bw : i64
            %dx = arith.divsi %num, %ncomp : i64
            %w1 = arith.divsi %bw, %ncomp : i64
            llvm.store %dx, %comp : i64, !llvm.ptr
            llvm.store %by, %cp1 : i64, !llvm.ptr
            llvm.store %w1, %cp2 : i64, !llvm.ptr
            llvm.store %be#3, %cp3 : i64, !llvm.ptr
          }
          scf.yield %tc, %nk : i64, i64
        } else {
          scf.yield %lastc, %lastk : i64, i64
        }
        %kchg = arith.cmpi ne, %k, %lc#1 : i64
        scf.if %kchg {
          %cc = llvm.call @memcpy(%ce, %comp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        func.call @position_mark(%f, %b, %ce, %i, %k, %rtl, %gap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1, i64) -> ()
        func.call @st(%p, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
        %xo = func.call @ld(%p, %c12) : (!llvm.ptr, i64) -> i64
        %nxo = arith.addi %xo, %xoff : i64
        func.call @st(%p, %c12, %nxo) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %xoff, %lc#0, %k : i64, i64, i64
      } else {
        %xa = func.call @ld(%p, %c10) : (!llvm.ptr, i64) -> i64
        %plus = arith.addi %xoff, %xa : i64
        %minus = arith.subi %xoff, %xa : i64
        %nx = arith.select %rtl, %plus, %minus : i64
        scf.yield %nx, %lastc, %lastk : i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i64, i64
    }
    return
  }

  // HarfBuzz position_cluster over [start, end).
  func.func private @position_cluster(%f: !llvm.ptr, %b: !llvm.ptr, %start: i64, %end: i64, %rtl: i1, %gap: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %span = arith.subi %end, %start : i64
    %some = arith.cmpi sge, %span, %c2 : i64
    cf.cond_br %some, ^go, ^done
  ^go:
    %r = scf.while (%i = %start) : (i64) -> i64 {
      %more = arith.cmpi slt, %i, %end : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %um = func.call @is_umark(%p) : (!llvm.ptr) -> i1
      %ni = scf.if %um -> (i64) {
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      } else {
        %i1 = arith.addi %i, %c1 : i64
        %j = scf.while (%j = %i1) : (i64) -> i64 {
          %in = arith.cmpi slt, %j, %end : i64
          %go = scf.if %in -> (i1) {
            %q = func.call @g(%b, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %hi = func.call @is_hid_ign(%q) : (!llvm.ptr) -> i1
            %qm = func.call @is_umark(%q) : (!llvm.ptr) -> i1
            %g2 = arith.ori %hi, %qm : i1
            scf.yield %g2 : i1
          } else {
            %f2 = arith.constant false
            scf.yield %f2 : i1
          }
          scf.condition(%go) %j : i64
        } do {
        ^bb0(%j: i64):
          %j1 = arith.addi %j, %c1 : i64
          scf.yield %j1 : i64
        }
        func.call @around_base(%f, %b, %i, %j, %rtl, %gap) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64) -> ()
        scf.yield %j : i64
      }
      scf.yield %ni : i64
    }
    cf.br ^done
  ^done:
    return
  }

  func.func private @fallback_marks(%f: !llvm.ptr, %b: !llvm.ptr, %rtl: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %upem = layout.load %f, @font::@upem : !llvm.ptr -> i64
    %gap = arith.divsi %upem, %c16 : i64
    %last = scf.for %i = %c1 to %n step %c1 iter_args(%start = %c0) -> (i64) : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %um = func.call @is_umark(%p) : (!llvm.ptr) -> i1
      %hi = func.call @is_hid_ign(%p) : (!llvm.ptr) -> i1
      %x = arith.ori %um, %hi : i1
      %base = arith.xori %x, %true : i1
      %ns = scf.if %base -> (i64) {
        func.call @position_cluster(%f, %b, %start, %i, %rtl, %gap) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64) -> ()
        scf.yield %i : i64
      } else {
        scf.yield %start : i64
      }
      scf.yield %ns : i64
    }
    func.call @position_cluster(%f, %b, %last, %n, %rtl, %gap) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64) -> ()
    return
  }

  // HarfBuzz _hb_glyph_info_is_default_ignorable: a default ignorable
  // that GSUB has not substituted.
  func.func private @is_dign(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %x10 = arith.constant 16 : i64
    %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
    %gp = layout.load %p, @shape_glyph::@gprops : !llvm.ptr -> i32
    %gp64 = arith.extui %gp : i32 to i64
    %ig = arith.andi %fl, %c1 : i64
    %sub = arith.andi %gp64, %x10 : i64
    %a = arith.cmpi ne, %ig, %c0 : i64
    %b = arith.cmpi eq, %sub, %c0 : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // The advance of record p, adv from hmtx, after HarfBuzz's space
  // fallback (_hb_ot_shape_fallback_spaces, font units at the em size):
  // a fallback space (@space_type t, not ligated) is em / t (t <= 16,
  // rounded), 4/18 em (17), the space's own advance (18), the first
  // digit's (19), the full stop's or comma's (20) or half the space's
  // (21).
  func.func private @space_advance(%f: !llvm.ptr, %p: !llvm.ptr, %adv: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %x20 = arith.constant 32 : i64
    %t32 = layout.load %p, @shape_glyph::@space : !llvm.ptr -> i32
    %t = arith.extui %t32 : i32 to i64
    %gp32 = layout.load %p, @shape_glyph::@gprops : !llvm.ptr -> i32
    %gp = arith.extui %gp32 : i32 to i64
    %lig = arith.andi %gp, %x20 : i64
    %some = arith.cmpi ne, %t, %c0 : i64
    %free = arith.cmpi eq, %lig, %c0 : i64
    %go = arith.andi %some, %free : i1
    cf.cond_br %go, ^kind, ^keep
  ^kind:
    %upem = layout.load %f, @font::@upem : !llvm.ptr -> i64
    %em = arith.cmpi sle, %t, %c16 : i64
    cf.cond_br %em, ^em, ^other
  ^em:
    %h = arith.divui %t, %c2 : i64
    %n = arith.addi %upem, %h : i64
    %v = arith.divsi %n, %t : i64
    return %v : i64
  ^other:
    cf.switch %t : i64, [
      default: ^keep,
      17: ^e418,
      19: ^figure,
      20: ^punct,
      21: ^narrow
    ]
  ^e418:
    %u4 = arith.muli %upem, %c4 : i64
    %v418 = arith.divsi %u4, %c18 : i64
    return %v418 : i64
  ^figure:
    %zero = arith.constant 48 : i64
    %fg = scf.for %k = %c0 to %c10 step %c1 iter_args(%g = %c0) -> (i64) : i64 {
      %none = arith.cmpi eq, %g, %c0 : i64
      %r = scf.if %none -> (i64) {
        %d = arith.addi %zero, %k : i64
        %gd = func.call @font_glyph_index(%f, %d) : (!llvm.ptr, i64) -> i64
        scf.yield %gd : i64
      } else {
        scf.yield %g : i64
      }
      scf.yield %r : i64
    }
    %hasfg = arith.cmpi ne, %fg, %c0 : i64
    cf.cond_br %hasfg, ^glyph(%fg : i64), ^keep
  ^punct:
    %dot = arith.constant 46 : i64
    %comma = arith.constant 44 : i64
    %gdot = func.call @font_glyph_index(%f, %dot) : (!llvm.ptr, i64) -> i64
    %hd = arith.cmpi ne, %gdot, %c0 : i64
    cf.cond_br %hd, ^glyph(%gdot : i64), ^comma
  ^comma:
    %gc = func.call @font_glyph_index(%f, %comma) : (!llvm.ptr, i64) -> i64
    %hc = arith.cmpi ne, %gc, %c0 : i64
    cf.cond_br %hc, ^glyph(%gc : i64), ^keep
  ^glyph(%g: i64):
    %a = func.call @font_advance(%f, %g) : (!llvm.ptr, i64) -> i64
    return %a : i64
  ^narrow:
    %half = arith.divsi %adv, %c2 : i64
    return %half : i64
  ^keep:
    return %adv : i64
  }

  //===-- Hangul (HarfBuzz hb-ot-shaper-hangul.cc) ----------------------===//

  func.func private @in2(%u: i64, %a: i64, %b: i64, %c: i64, %d: i64) -> i1 {
    %x = func.call @between(%u, %a, %b) : (i64, i64, i64) -> i1
    %y = func.call @between(%u, %c, %d) : (i64, i64, i64) -> i1
    %r = arith.ori %x, %y : i1
    return %r : i1
  }
  // Jamo classes: L (leading), V (vowel), T (trailing); the "combining"
  // ones compose algorithmically (Unicode §3.12).
  func.func private @is_l(%u: i64) -> i1 {
    %a = arith.constant 0x1100 : i64
    %b = arith.constant 0x115F : i64
    %c = arith.constant 0xA960 : i64
    %d = arith.constant 0xA97C : i64
    %r = func.call @in2(%u, %a, %b, %c, %d) : (i64, i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @is_v(%u: i64) -> i1 {
    %a = arith.constant 0x1160 : i64
    %b = arith.constant 0x11A7 : i64
    %c = arith.constant 0xD7B0 : i64
    %d = arith.constant 0xD7C6 : i64
    %r = func.call @in2(%u, %a, %b, %c, %d) : (i64, i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @is_t(%u: i64) -> i1 {
    %a = arith.constant 0x11A8 : i64
    %b = arith.constant 0x11FF : i64
    %c = arith.constant 0xD7CB : i64
    %d = arith.constant 0xD7FB : i64
    %r = func.call @in2(%u, %a, %b, %c, %d) : (i64, i64, i64, i64, i64) -> i1
    return %r : i1
  }
  // Glyph of u has zero advance (HarfBuzz is_zero_width_char).
  func.func private @zero_width(%f: !llvm.ptr, %u: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %g = func.call @font_glyph_index(%f, %u) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi ne, %g, %c0 : i64
    %r = scf.if %has -> (i1) {
      %a = func.call @font_advance(%f, %g) : (!llvm.ptr, i64) -> i64
      %z = arith.cmpi eq, %a, %c0 : i64
      scf.yield %z : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }
  // Record of out index k.
  func.func private @orec(%o: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %sz = layout.size @shape_glyph
    %off = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %o[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // out[k] = record i of b with code point u (its properties) and the
  // mask bits m added.
  func.func private @emit_cp(%b: !llvm.ptr, %i: i64, %o: !llvm.ptr, %k: i64, %u: i64, %m: i64) {
    %c3 = arith.constant 3 : i64
    %sz = layout.size @shape_glyph
    %src = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %dst = func.call @orec(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%dst, %src, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @set_props(%dst, %u) : (!llvm.ptr, i64) -> ()
    %mk = func.call @ld(%dst, %c3) : (!llvm.ptr, i64) -> i64
    %nm = arith.ori %mk, %m : i64
    func.call @st(%dst, %c3, %nm) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // out[k] = record i of b unchanged (mask bits m added).
  func.func private @emit_rec(%b: !llvm.ptr, %i: i64, %o: !llvm.ptr, %k: i64, %m: i64) {
    %c3 = arith.constant 3 : i64
    %sz = layout.size @shape_glyph
    %src = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %dst = func.call @orec(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%dst, %src, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %mk = func.call @ld(%dst, %c3) : (!llvm.ptr, i64) -> i64
    %nm = arith.ori %mk, %m : i64
    func.call @st(%dst, %c3, %nm) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // The clusters of out[s, e) merged to their smallest value (records of
  // b[i, j) merged the same way first for a composition).
  func.func private @merge_out(%o: !llvm.ptr, %s: i64, %e: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %big = arith.constant 9223372036854775807 : i64
    %m = scf.for %k = %s to %e step %c1 iter_args(%acc = %big) -> (i64) : i64 {
      %p = func.call @orec(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %cl = func.call @ld(%p, %c2) : (!llvm.ptr, i64) -> i64
      %mn = arith.minsi %acc, %cl : i64
      scf.yield %mn : i64
    }
    scf.for %k = %s to %e step %c1 : i64 {
      %p = func.call @orec(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @st(%p, %c2, %m) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  // The smallest cluster of b[i, j).
  func.func private @min_cluster(%b: !llvm.ptr, %i: i64, %j: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %big = arith.constant 9223372036854775807 : i64
    %m = scf.for %k = %i to %j step %c1 iter_args(%acc = %big) -> (i64) : i64 {
      %p = func.call @g(%b, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %cl = func.call @ld(%p, %c2) : (!llvm.ptr, i64) -> i64
      %mn = arith.minsi %acc, %cl : i64
      scf.yield %mn : i64
    }
    return %m : i64
  }

  // HarfBuzz preprocess_text_hangul over b, into a new array: a syllable
  // <L,V,T?> composes into its precomposed <LV> / <LVT> when the font maps
  // it, else its jamo take the masks of 'ljmo', 'vjmo', 'tjmo' (512,
  // 1024, 2048); <LV,T> composes into <LVT> when mapped; a precomposed
  // syllable the font lacks (or an <LV> before a non-combining T) is
  // decomposed into its jamo when the font maps them; a tone mark
  // (U+302E, U+302F) after a syllable moves in front of it unless its
  // glyph has no advance, and a tone mark without a syllable gets a
  // dotted circle (U+25CC) when the font maps one.  Replacements merge the
  // clusters of the syllable.  0 or -ENOMEM.
  func.func private @hangul_preprocess(%b: !llvm.ptr, %f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %ljmo = arith.constant 512 : i64
    %vjmo = arith.constant 1024 : i64
    %tjmo = arith.constant 2048 : i64
    %lbase = arith.constant 0x1100 : i64
    %vbase = arith.constant 0x1161 : i64
    %tbase = arith.constant 0x11A7 : i64
    %lcount = arith.constant 19 : i64
    %vcount = arith.constant 21 : i64
    %tcount = arith.constant 28 : i64
    %ncount = arith.constant 588 : i64
    %sbase = arith.constant 0xAC00 : i64
    %scount = arith.constant 11172 : i64
    %tone0 = arith.constant 0x302E : i64
    %tone1 = arith.constant 0x302F : i64
    %dotted = arith.constant 0x25CC : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    // Each record gives at most 3 (a syllable's jamo; a tone mark 2).
    %n3 = arith.muli %n, %c3 : i64
    %cap = arith.addi %n3, %c8 : i64
    %sz = layout.size @shape_glyph
    %bytes = arith.muli %cap, %sz : i64
    %o = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %o, %null : !llvm.ptr
    cf.cond_br %ok, ^walk, ^nomem
  ^nomem:
    return %enomem : i64
  ^walk:
    // State: input i, output w, the last syllable out[start, end).
    %r:4 = scf.while (%i = %c0, %w = %c0, %st = %c0, %en = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i, %w, %st, %en : i64, i64, i64, i64
    } do {
    ^bb0(%i: i64, %w: i64, %st: i64, %en: i64):
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %u = func.call @ld(%p, %c1) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %has1 = arith.cmpi slt, %i1, %n : i64
      %has2 = arith.cmpi slt, %i2, %n : i64
      %tone = func.call @between(%u, %tone0, %tone1) : (i64, i64, i64) -> i1
      %res:4 = scf.if %tone -> (i64, i64, i64, i64) {
        %valid0 = arith.cmpi slt, %st, %en : i64
        %valid1 = arith.cmpi eq, %en, %w : i64
        %valid = arith.andi %valid0, %valid1 : i1
        %w2 = scf.if %valid -> (i64) {
          func.call @emit_rec(%b, %i, %o, %w, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
          %zw = func.call @zero_width(%f, %u) : (!llvm.ptr, i64) -> i1
          scf.if %zw {
          } else {
            // Merge out[start, end + 1) and rotate the tone mark first.
            %e1 = arith.addi %en, %c1 : i64
            func.call @merge_out(%o, %st, %e1) : (!llvm.ptr, i64, i64) -> ()
            %tmp = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
            %pt = func.call @orec(%o, %en) : (!llvm.ptr, i64) -> !llvm.ptr
            %ps = func.call @orec(%o, %st) : (!llvm.ptr, i64) -> !llvm.ptr
            %s1 = arith.addi %st, %c1 : i64
            %pd = func.call @orec(%o, %s1) : (!llvm.ptr, i64) -> !llvm.ptr
            %span = arith.subi %en, %st : i64
            %nb = arith.muli %span, %sz : i64
            %a = llvm.call @memcpy(%tmp, %pt, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %m = llvm.call @memmove(%pd, %ps, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %c = llvm.call @memcpy(%ps, %tmp, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          %w1 = arith.addi %w, %c1 : i64
          scf.yield %w1 : i64
        } else {
          %hd = func.call @has(%f, %dotted) : (!llvm.ptr, i64) -> i1
          %wd = scf.if %hd -> (i64) {
            %zw = func.call @zero_width(%f, %u) : (!llvm.ptr, i64) -> i1
            %first = arith.select %zw, %dotted, %u : i64
            %second = arith.select %zw, %u, %dotted : i64
            %w1 = arith.addi %w, %c1 : i64
            // Both keep the tone mark's properties (replace_glyphs).
            func.call @emit_rec(%b, %i, %o, %w, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            func.call @emit_rec(%b, %i, %o, %w1, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            %q0 = func.call @orec(%o, %w) : (!llvm.ptr, i64) -> !llvm.ptr
            %q1 = func.call @orec(%o, %w1) : (!llvm.ptr, i64) -> !llvm.ptr
            func.call @st(%q0, %c1, %first) : (!llvm.ptr, i64, i64) -> ()
            func.call @st(%q1, %c1, %second) : (!llvm.ptr, i64, i64) -> ()
            %w2b = arith.addi %w, %c2 : i64
            scf.yield %w2b : i64
          } else {
            func.call @emit_rec(%b, %i, %o, %w, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            %w1 = arith.addi %w, %c1 : i64
            scf.yield %w1 : i64
          }
          scf.yield %wd : i64
        }
        scf.yield %i1, %w2, %w2, %w2 : i64, i64, i64, i64
      } else {
        // A syllable starts at out[w].
        %v = scf.if %has1 -> (i64) {
          %q = func.call @g(%b, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
          %x = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %t = scf.if %has2 -> (i64) {
          %q = func.call @g(%b, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
          %x = func.call @ld(%q, %c1) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %il = func.call @is_l(%u) : (i64) -> i1
        %iv = func.call @is_v(%v) : (i64) -> i1
        %lv0 = arith.andi %il, %has1 : i1
        %lv = arith.andi %lv0, %iv : i1
        %us = arith.subi %u, %sbase : i64
        %iss = arith.cmpi ult, %us, %scount : i64
        %r2:4 = scf.if %lv -> (i64, i64, i64, i64) {
          // <L,V> or <L,V,T>.
          %it0 = func.call @is_t(%t) : (i64) -> i1
          %it = arith.andi %has2, %it0 : i1
          %tv = arith.select %it, %t, %c0 : i64
          %li = arith.subi %u, %lbase : i64
          %vi = arith.subi %v, %vbase : i64
          %ti0 = arith.subi %t, %tbase : i64
          %ti = arith.select %it, %ti0, %c0 : i64
          %cl = arith.cmpi ult, %li, %lcount : i64
          %cv = arith.cmpi ult, %vi, %vcount : i64
          %ct0 = arith.cmpi sgt, %ti, %c0 : i64
          %ct1 = arith.cmpi slt, %ti, %tcount : i64
          %ct2 = arith.andi %ct0, %ct1 : i1
          %not = arith.xori %it, %true : i1
          %ct = arith.ori %not, %ct2 : i1
          %c01 = arith.andi %cl, %cv : i1
          %comb = arith.andi %c01, %ct : i1
          %l588 = arith.muli %li, %ncount : i64
          %v28 = arith.muli %vi, %tcount : i64
          %s0 = arith.addi %sbase, %l588 : i64
          %s1 = arith.addi %s0, %v28 : i64
          %s = arith.addi %s1, %ti : i64
          %hs = scf.if %comb -> (i1) {
            %h = func.call @has(%f, %s) : (!llvm.ptr, i64) -> i1
            scf.yield %h : i1
          } else {
            scf.yield %false : i1
          }
          %k = arith.select %it, %c3, %c2 : i64
          %ik = arith.addi %i, %k : i64
          %r3:4 = scf.if %hs -> (i64, i64, i64, i64) {
            %mc = func.call @min_cluster(%b, %i, %ik) : (!llvm.ptr, i64, i64) -> i64
            func.call @emit_cp(%b, %i, %o, %w, %s, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
            %po = func.call @orec(%o, %w) : (!llvm.ptr, i64) -> !llvm.ptr
            func.call @st(%po, %c2, %mc) : (!llvm.ptr, i64, i64) -> ()
            %w1 = arith.addi %w, %c1 : i64
            scf.yield %ik, %w1, %w, %w1 : i64, i64, i64, i64
          } else {
            %w1 = arith.addi %w, %c1 : i64
            %w2 = arith.addi %w, %c2 : i64
            func.call @emit_rec(%b, %i, %o, %w, %ljmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            func.call @emit_rec(%b, %i1, %o, %w1, %vjmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            scf.if %it {
              func.call @emit_rec(%b, %i2, %o, %w2, %tjmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            }
            %wk = arith.addi %w, %k : i64
            func.call @merge_out(%o, %w, %wk) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %ik, %wk, %w, %wk : i64, i64, i64, i64
          }
          scf.yield %r3#0, %r3#1, %r3#2, %r3#3 : i64, i64, i64, i64
        } else {
          %r4:4 = scf.if %iss -> (i64, i64, i64, i64) {
            // <LV>, <LVT> or <LV,T>.
            %hs = func.call @has(%f, %u) : (!llvm.ptr, i64) -> i1
            %li = arith.divui %us, %ncount : i64
            %ni = arith.remui %us, %ncount : i64
            %vi = arith.divui %ni, %tcount : i64
            %ti = arith.remui %ni, %tcount : i64
            %lv2 = arith.cmpi eq, %ti, %c0 : i64
            %vt = arith.subi %v, %tbase : i64
            %vct0 = arith.cmpi sgt, %vt, %c0 : i64
            %vct1 = arith.cmpi slt, %vt, %tcount : i64
            %vct = arith.andi %vct0, %vct1 : i1
            %ct1x = arith.andi %lv2, %has1 : i1
            %combt = arith.andi %ct1x, %vct : i1
            %news = arith.addi %u, %vt : i64
            %hn = scf.if %combt -> (i1) {
              %h = func.call @has(%f, %news) : (!llvm.ptr, i64) -> i1
              scf.yield %h : i1
            } else {
              scf.yield %false : i1
            }
            %r5:4 = scf.if %hn -> (i64, i64, i64, i64) {
              %mc = func.call @min_cluster(%b, %i, %i2) : (!llvm.ptr, i64, i64) -> i64
              func.call @emit_cp(%b, %i, %o, %w, %news, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
              %po = func.call @orec(%o, %w) : (!llvm.ptr, i64) -> !llvm.ptr
              func.call @st(%po, %c2, %mc) : (!llvm.ptr, i64, i64) -> ()
              %w1 = arith.addi %w, %c1 : i64
              scf.yield %i2, %w1, %w, %w1 : i64, i64, i64, i64
            } else {
              %itn0 = func.call @is_t(%v) : (i64) -> i1
              %itn1 = arith.andi %has1, %itn0 : i1
              %itn = arith.andi %lv2, %itn1 : i1
              %nhs = arith.xori %hs, %true : i1
              %dec = arith.ori %nhs, %itn : i1
              %dl = arith.addi %lbase, %li : i64
              %dv = arith.addi %vbase, %vi : i64
              %dt = arith.addi %tbase, %ti : i64
              %parts = scf.if %dec -> (i1) {
                %h1 = func.call @has(%f, %dl) : (!llvm.ptr, i64) -> i1
                %h2 = func.call @has(%f, %dv) : (!llvm.ptr, i64) -> i1
                %ntt = arith.xori %lv2, %true : i1
                %h3 = scf.if %ntt -> (i1) {
                  %h = func.call @has(%f, %dt) : (!llvm.ptr, i64) -> i1
                  scf.yield %h : i1
                } else {
                  scf.yield %true : i1
                }
                %h12 = arith.andi %h1, %h2 : i1
                %h123 = arith.andi %h12, %h3 : i1
                scf.yield %h123 : i1
              } else {
                scf.yield %false : i1
              }
              %r6:4 = scf.if %parts -> (i64, i64, i64, i64) {
                // Decomposed: L, V (, T), and an <LV>'s following T.
                %w1 = arith.addi %w, %c1 : i64
                %w2 = arith.addi %w, %c2 : i64
                func.call @emit_cp(%b, %i, %o, %w, %dl, %ljmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
                func.call @emit_cp(%b, %i, %o, %w1, %dv, %vjmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
                %ntt = arith.xori %lv2, %true : i1
                scf.if %ntt {
                  func.call @emit_cp(%b, %i, %o, %w2, %dt, %tjmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
                }
                %slen0 = arith.select %lv2, %c2, %c3 : i64
                %next = arith.andi %hs, %lv2 : i1
                %slen = scf.if %next -> (i64) {
                  func.call @emit_rec(%b, %i1, %o, %w2, %tjmo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
                  %x = arith.addi %slen0, %c1 : i64
                  scf.yield %x : i64
                } else {
                  scf.yield %slen0 : i64
                }
                %consumed = arith.select %next, %i2, %i1 : i64
                %we = arith.addi %w, %slen : i64
                func.call @merge_out(%o, %w, %we) : (!llvm.ptr, i64, i64) -> ()
                scf.yield %consumed, %we, %w, %we : i64, i64, i64, i64
              } else {
                func.call @emit_rec(%b, %i, %o, %w, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
                %w1 = arith.addi %w, %c1 : i64
                // A mapped syllable is a valid one (tone marks reorder).
                %en2 = arith.select %hs, %w1, %w : i64
                scf.yield %i1, %w1, %w, %en2 : i64, i64, i64, i64
              }
              scf.yield %r6#0, %r6#1, %r6#2, %r6#3 : i64, i64, i64, i64
            }
            scf.yield %r5#0, %r5#1, %r5#2, %r5#3 : i64, i64, i64, i64
          } else {
            func.call @emit_rec(%b, %i, %o, %w, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
            %w1 = arith.addi %w, %c1 : i64
            scf.yield %i1, %w1, %w, %w : i64, i64, i64, i64
          }
          scf.yield %r4#0, %r4#1, %r4#2, %r4#3 : i64, i64, i64, i64
        }
        scf.yield %r2#0, %r2#1, %r2#2, %r2#3 : i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, i64, i64
    }
    %old = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    layout.store %o, %b, @shape_buf::@info : !llvm.ptr, !llvm.ptr
    layout.store %cap, %b, @shape_buf::@cap : i64, !llvm.ptr
    layout.store %r#1, %b, @shape_buf::@len : i64, !llvm.ptr
    return %c0 : i64
  }

  //===-- shape_font ----------------------------------------------------===//

  // OpenType script tag of a UCD Script value (HarfBuzz
  // hb_ot_tag_from_script: the ISO 15924 code with its first letter in
  // lower case, except Hira 'kana', Laoo 'lao ', Yiii 'yi  ', Nkoo 'nko ',
  // Vaii 'vai '; @ot_plan falls back to 'DFLT', 'dflt', 'latn' when the
  // font lists no such script, so Zyyy / Zinh / Zzzz shape as 'DFLT').
  func.func private @script_tag(%sc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = arith.constant 179 : i64
    %t_dflt = arith.constant 0x44464C54 : i64
    %in = arith.cmpi ult, %sc, %n : i64
    cf.cond_br %in, ^tab, ^none
  ^tab:
    %t = llvm.mlir.addressof @script_tags : !llvm.ptr
    %p = llvm.getelementptr %t[%sc] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  ^none:
    return %t_dflt : i64
  }

  func.func @shape_font(%f: !llvm.ptr, %text: !llvm.ptr, %len: i64, %start: i64, %end: i64, %script: i64, %rtl64: i64, %lang: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %rtl = arith.cmpi ne, %rtl64, %c0 : i64
    %n0 = func.call @fill(%b, %text, %len, %start, %end) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %filled = arith.cmpi sge, %n0, %c0 : i64
    cf.cond_br %filled, ^setup, ^fail(%n0 : i64)
  ^setup:
    layout.store %rtl64, %b, @shape_buf::@rtl : i64, !llvm.ptr
    func.call @clusters(%b) : (!llvm.ptr) -> ()
    // Mirroring of right-to-left runs (or 'rtlm').
    scf.if %rtl {
      scf.for %i = %c0 to %n0 step %c1 : i64 {
        %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %cp = func.call @ld(%p, %c1) : (!llvm.ptr, i64) -> i64
        %m = func.call @ucd_mirror(%cp) : (i64) -> i64
        %diff = arith.cmpi ne, %m, %cp : i64
        %has = scf.if %diff -> (i1) {
          %gm = func.call @font_glyph_index(%f, %m) : (!llvm.ptr, i64) -> i64
          %nz = arith.cmpi ne, %gm, %c0 : i64
          scf.yield %nz : i1
        } else {
          %fl = arith.constant false
          scf.yield %fl : i1
        }
        scf.if %has {
          func.call @st(%p, %c1, %m) : (!llvm.ptr, i64, i64) -> ()
        } else {
          %mk = func.call @ld(%p, %c3) : (!llvm.ptr, i64) -> i64
          %nm = arith.ori %mk, %c256 : i64
          func.call @st(%p, %c3, %nm) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    // The shaper: HarfBuzz's "arabic" for Arabic, "hangul" for Hangul,
    // else "default".
    %arab_sc = layout.constant @UCD_SC_Arab
    %hang_sc = layout.constant @UCD_SC_Hang
    %arabic = arith.cmpi eq, %script, %arab_sc : i64
    %hangul = arith.cmpi eq, %script, %hang_sc : i64
    %pre = scf.if %hangul -> (i64) {
      %v = func.call @hangul_preprocess(%b, %f) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %preok = arith.cmpi eq, %pre, %c0 : i64
    cf.cond_br %preok, ^normalize, ^freebuf(%pre : i64)
  ^normalize:
    %nr = func.call @normalize(%b, %f, %arabic, %hangul) : (!llvm.ptr, !llvm.ptr, i1, i1) -> i64
    %nok = arith.cmpi eq, %nr, %c0 : i64
    cf.cond_br %nok, ^props, ^freebuf(%nr : i64)
  ^props:
    %n2 = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    scf.if %arabic {
      func.call @arabic_join(%b, %text, %len, %start, %end) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    }
    %gpl = layout.load %f, @font::@gpos_len : !llvm.ptr -> i64
    %has_gpos = arith.cmpi ne, %gpl, %c0 : i64
    %tt = arith.constant true
    // HarfBuzz's Hangul shaper zeroes no mark widths and has no fallback
    // mark positioning (zero_width_marks NONE, fallback_position false).
    %zero_marks = arith.xori %hangul, %tt : i1
    %nogpos0 = arith.xori %has_gpos, %tt : i1
    %fallback = arith.andi %nogpos0, %zero_marks : i1
    // Glyphs, synthesised classes, and the fallback's mark classes.
    scf.for %i = %c0 to %n2 step %c1 : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cp = func.call @ld(%p, %c1) : (!llvm.ptr, i64) -> i64
      %gid = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
      func.call @st(%p, %c0, %gid) : (!llvm.ptr, i64, i64) -> ()
      %fl = func.call @ld(%p, %c7) : (!llvm.ptr, i64) -> i64
      %nsm0 = arith.andi %fl, %c32 : i64
      %ign0 = arith.andi %fl, %c1 : i64
      %nsm = arith.cmpi ne, %nsm0, %c0 : i64
      %ign = arith.cmpi ne, %ign0, %c0 : i64
      %t = arith.constant true
      %nign = arith.xori %ign, %t : i1
      %mk = arith.andi %nsm, %nign : i1
      %cls = arith.select %mk, %c8, %c2 : i64
      func.call @st(%p, %c4, %cls) : (!llvm.ptr, i64, i64) -> ()
      %rc = arith.andi %fallback, %nsm : i1
      scf.if %rc {
        %k = func.call @ld(%p, %c8) : (!llvm.ptr, i64) -> i64
        %k2 = func.call @recat(%cp, %k) : (i64, i64) -> i64
        func.call @st(%p, %c8, %k2) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %tag = func.call @script_tag(%script) : (i64) -> i64
    %c2k = arith.constant 2 : i64
    %k1 = arith.extui %arabic : i1 to i64
    %kind = arith.select %hangul, %c2k, %k1 : i64
    %plan = func.call @ot_plan(%f, %tag, %lang, %kind, %rtl64) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
    %pok = llvm.icmp "ne" %plan, %null : !llvm.ptr
    cf.cond_br %pok, ^gsub, ^freebuf(%enomem : i64)
  ^gsub:
    %src = func.call @ot_substitute(%f, %plan, %b) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %src, %c0 : i64
    cf.cond_br %sok, ^hide, ^freebuf(%src : i64)
  ^hide:
    // Default ignorables show the space glyph, or go.
    %space = func.call @font_glyph_index(%f, %c32) : (!llvm.ptr, i64) -> i64
    %hasspace = arith.cmpi ne, %space, %c0 : i64
    %n1 = layout.load %b, @shape_buf::@len : !llvm.ptr -> i64
    %kept = scf.for %i = %c0 to %n1 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ig = func.call @is_dign(%p) : (!llvm.ptr) -> i1
      scf.if %ig {
        func.call @st(%p, %c0, %space) : (!llvm.ptr, i64, i64) -> ()
      }
      %t = arith.constant true
      %nhs = arith.xori %hasspace, %t : i1
      %drop = arith.andi %ig, %nhs : i1
      %nw = scf.if %drop -> (i64) {
        scf.yield %w : i64
      } else {
        %same = arith.cmpi eq, %w, %i : i64
        scf.if %same {
        } else {
          %q = func.call @g(%b, %w) : (!llvm.ptr, i64) -> !llvm.ptr
          %sz = layout.size @shape_glyph
          %cp2 = llvm.call @memcpy(%q, %p, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %w1 = arith.addi %w, %c1 : i64
        scf.yield %w1 : i64
      }
      scf.yield %nw : i64
    }
    layout.store %kept, %b, @shape_buf::@len : i64, !llvm.ptr
    // Positions: hmtx advances, those of fallback spaces adjusted
    // (HarfBuzz _hb_ot_shape_fallback_spaces).
    scf.for %i = %c0 to %kept step %c1 : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %gid = func.call @ld(%p, %c0) : (!llvm.ptr, i64) -> i64
      %adv0 = func.call @font_advance(%f, %gid) : (!llvm.ptr, i64) -> i64
      %adv = func.call @space_advance(%f, %p, %adv0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @st(%p, %c10, %adv) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c12, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c13, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c14, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%p, %c15, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @ot_position(%f, %plan, %b) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // Marks (GDEF) lose their advance after GPOS; without GPOS, in LTR,
    // they hang over the preceding glyph.
    %t2 = arith.constant true
    %nogpos = arith.xori %has_gpos, %t2 : i1
    %ltr = arith.xori %rtl, %t2 : i1
    %adjust = arith.andi %nogpos, %ltr : i1
    scf.for %i = %c0 to %kept step %c1 : i64 {
      %p = func.call @g(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %gp = func.call @ld(%p, %c4) : (!llvm.ptr, i64) -> i64
      %mb = arith.andi %gp, %c8 : i64
      %ism0 = arith.cmpi ne, %mb, %c0 : i64
      %ism = arith.andi %ism0, %zero_marks : i1
      scf.if %ism {
        scf.if %adjust {
          %xo = func.call @ld(%p, %c12) : (!llvm.ptr, i64) -> i64
          %xa = func.call @ld(%p, %c10) : (!llvm.ptr, i64) -> i64
          %nx = arith.subi %xo, %xa : i64
          func.call @st(%p, %c12, %nx) : (!llvm.ptr, i64, i64) -> ()
        }
        func.call @st(%p, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %ig = func.call @is_dign(%p) : (!llvm.ptr) -> i1
      scf.if %ig {
        func.call @st(%p, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
        func.call @st(%p, %c12, %c0) : (!llvm.ptr, i64, i64) -> ()
        func.call @st(%p, %c13, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    func.call @ot_attach_offsets(%b) : (!llvm.ptr) -> ()
    scf.if %fallback {
      func.call @fallback_marks(%f, %b, %rtl) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    }
    // Output in visual order.
    %rsz = layout.size @run_glyph
    %ob = arith.muli %kept, %rsz : i64
    %ob1 = arith.addi %ob, %rsz : i64
    %o = llvm.call @alloc(%ob1) : (i64) -> !llvm.ptr
    %ook = llvm.icmp "ne" %o, %null : !llvm.ptr
    cf.cond_br %ook, ^emit, ^freebuf(%enomem : i64)
  ^emit:
    %fid = layout.load %f, @font::@id : !llvm.ptr -> i64
    %last = arith.subi %kept, %c1 : i64
    scf.for %k = %c0 to %kept step %c1 : i64 {
      %rk = arith.subi %last, %k : i64
      %si = arith.select %rtl, %rk, %k : i64
      %p = func.call @g(%b, %si) : (!llvm.ptr, i64) -> !llvm.ptr
      %ko = arith.muli %k, %rsz : i64
      %q = llvm.getelementptr %o[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %gid = func.call @ld(%p, %c0) : (!llvm.ptr, i64) -> i64
      %cl = func.call @ld(%p, %c2) : (!llvm.ptr, i64) -> i64
      %xa = func.call @ld(%p, %c10) : (!llvm.ptr, i64) -> i64
      %xo = func.call @ld(%p, %c12) : (!llvm.ptr, i64) -> i64
      %yo = func.call @ld(%p, %c13) : (!llvm.ptr, i64) -> i64
      func.call @put_glyph(%q, %gid, %fid, %cl, %xa, %xo, %yo) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    llvm.store %o, %out : !llvm.ptr, !llvm.ptr
    cf.br ^freebuf(%kept : i64)

  ^freebuf(%r2: i64):
    %info = layout.load %b, @shape_buf::@info : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%info) : (!llvm.ptr) -> ()
    cf.br ^fail(%r2 : i64)
  ^fail(%r: i64):
    return %r : i64
  }

  func.func private @put_glyph(%q: !llvm.ptr, %gid: i64, %fid: i64, %cl: i64, %xa: i64, %xo: i64, %yo: i64) {
    %a = arith.trunci %gid : i64 to i32
    %b = arith.trunci %fid : i64 to i32
    %c = arith.trunci %cl : i64 to i32
    %d = arith.trunci %xa : i64 to i32
    %e = arith.trunci %xo : i64 to i32
    %f = arith.trunci %yo : i64 to i32
    layout.store %a, %q, @run_glyph::@gid : i32, !llvm.ptr
    layout.store %b, %q, @run_glyph::@font : i32, !llvm.ptr
    layout.store %c, %q, @run_glyph::@cluster : i32, !llvm.ptr
    layout.store %d, %q, @run_glyph::@xa : i32, !llvm.ptr
    layout.store %e, %q, @run_glyph::@xo : i32, !llvm.ptr
    layout.store %f, %q, @run_glyph::@yo : i32, !llvm.ptr
    return
  }

  //===-- the font chain, scaling and the shape cache -------------------===//

  // Whether font f maps every code point of text[a, b) (default
  // ignorables need no glyph).
  func.func private @covers(%f: !llvm.ptr, %text: !llvm.ptr, %len: i64, %a: i64, %b: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %true = arith.constant true
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %w:2 = scf.while (%pos = %a, %ok = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %pos, %b : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %pos, %ok : i64, i1
    } do {
    ^bb0(%pos: i64, %ok: i1):
      %np = func.call @utf8_next(%text, %len, %pos, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpp : !llvm.ptr -> i64
      %hi = arith.cmpi uge, %cp, %c128 : i64
      %ig0 = func.call @ignorable(%cp) : (i64) -> i1
      %ig = arith.andi %hi, %ig0 : i1
      %g = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi ne, %g, %c0 : i64
      %cov = arith.ori %ig, %has : i1
      scf.yield %np, %cov : i64, i1
    }
    return %w#1 : i1
  }

  // Whether every code point of text[a, b) has Script Common or Inherited.
  func.func private @neutral(%text: !llvm.ptr, %len: i64, %a: i64, %b: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %sh = layout.constant @UCD_SC_SHIFT
    %sm = layout.constant @UCD_SC_MASK
    %zyyy = layout.constant @UCD_SC_Zyyy
    %zinh = layout.constant @UCD_SC_Zinh
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %w:2 = scf.while (%pos = %a, %ok = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %pos, %b : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %pos, %ok : i64, i1
    } do {
    ^bb0(%pos: i64, %ok: i1):
      %np = func.call @utf8_next(%text, %len, %pos, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpp : !llvm.ptr -> i64
      %pr = func.call @ucd_props(%cp) : (i64) -> i64
      %s0 = arith.shrui %pr, %sh : i64
      %sc = arith.andi %s0, %sm : i64
      %a1 = arith.cmpi eq, %sc, %zyyy : i64
      %a2 = arith.cmpi eq, %sc, %zinh : i64
      %n = arith.ori %a1, %a2 : i1
      scf.yield %np, %n : i64, i1
    }
    return %w#1 : i1
  }

  // The font id for the cluster text[a, b) in face (see the header): the
  // previous cluster's font prev (-1: none) when the cluster is neutral
  // and prev maps it, else the first font of the chain mapping it, else
  // the chain's first font.
  func.func private @pick_font(%text: !llvm.ptr, %len: i64, %a: i64, %b: i64, %face: i64, %prev: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %nk = layout.constant @FACE_CHAIN_LEN
    %hasprev = arith.cmpi sge, %prev, %c0 : i64
    %keep = scf.if %hasprev -> (i1) {
      %nt = func.call @neutral(%text, %len, %a, %b) : (!llvm.ptr, i64, i64, i64) -> i1
      %r = scf.if %nt -> (i1) {
        %pf = func.call @font_get(%prev) : (i64) -> !llvm.ptr
        %pok = llvm.icmp "ne" %pf, %null : !llvm.ptr
        %c = scf.if %pok -> (i1) {
          %v = func.call @covers(%pf, %text, %len, %a, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
          scf.yield %v : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %c : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %r : i1
    } else {
      scf.yield %false : i1
    }
    cf.cond_br %keep, ^prev, ^chain
  ^prev:
    return %prev : i64
  ^chain:
    %r = scf.for %k = %c0 to %nk step %c1 iter_args(%best = %cm1) -> (i64) : i64 {
      %open = arith.cmpi slt, %best, %c0 : i64
      %nb = scf.if %open -> (i64) {
        %id = func.call @font_face_id(%face, %k) : (i64, i64) -> i64
        %f = func.call @font_get(%id) : (i64) -> !llvm.ptr
        %fok = llvm.icmp "ne" %f, %null : !llvm.ptr
        %all = scf.if %fok -> (i1) {
          %v = func.call @covers(%f, %text, %len, %a, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
          scf.yield %v : i1
        } else {
          scf.yield %false : i1
        }
        %v = arith.select %all, %id, %best : i64
        scf.yield %v : i64
      } else {
        scf.yield %best : i64
      }
      scf.yield %nb : i64
    }
    %none = arith.cmpi slt, %r, %c0 : i64
    %first = func.call @font_face_id(%face, %c0) : (i64, i64) -> i64
    %res = arith.select %none, %first, %r : i64
    return %res : i64
  }

  // round(v * s / upem) with s = 64 px, halves up (floor((2 v s + upem)
  // / (2 upem))).
  func.func private @scale(%v: i64, %s: i64, %upem: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %vs = arith.muli %v, %s : i64
    %vs2 = arith.muli %vs, %c2 : i64
    %num = arith.addi %vs2, %upem : i64
    %den = arith.muli %upem, %c2 : i64
    %r = arith.floordivsi %num, %den : i64
    return %r : i64
  }

  // Shapes text[start, end) in face into a new @shaped_run.
  func.func private @build(%text: !llvm.ptr, %len: i64, %start: i64, %end: i64, %script: i64, %rtl64: i64, %lang: i64, %face: i64, %px: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rtl = arith.cmpi ne, %rtl64, %c0 : i64
    // Sub-runs (glyph array, count, font): at most one per byte.
    %nbytes = arith.subi %end, %start : i64
    %cap = arith.addi %nbytes, %c1 : i64
    %lb = arith.muli %cap, %c24 : i64
    %list = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
    %lok = llvm.icmp "ne" %list, %null : !llvm.ptr
    cf.cond_br %lok, ^split, ^fail(%enomem : i64)
  ^split:
    // Graphemes grouped by font, each group shaped.
    %sr:5 = scf.while (%pos = %start, %gs = %start, %gf = %cm1, %ns = %c0, %err = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %le = arith.cmpi sle, %pos, %end : i64
      %go = arith.andi %ok, %le : i1
      %fin = arith.cmpi eq, %pos, %end : i64
      %more0 = arith.cmpi slt, %pos, %end : i64
      %more = arith.andi %go, %more0 : i1
      scf.condition(%more) %pos, %gs, %gf, %ns, %err : i64, i64, i64, i64, i64
    } do {
    ^bb0(%pos: i64, %gs: i64, %gf: i64, %ns: i64, %err: i64):
      %ge0 = func.call @gc_next(%text, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
      %ge = arith.minsi %ge0, %end : i64
      %fi = func.call @pick_font(%text, %len, %pos, %ge, %face, %gf) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %first = arith.cmpi eq, %pos, %start : i64
      %same = arith.cmpi eq, %fi, %gf : i64
      %cont = arith.ori %first, %same : i1
      %atend = arith.cmpi eq, %ge, %end : i64
      // Close the group [gs, pos) when the font changes.  Only groups
      // emit_group filled are counted: ^freelist frees exactly those.
      %r:3 = scf.if %cont -> (i64, i64, i64) {
        scf.yield %gs, %ns, %err : i64, i64, i64
      } else {
        %e = func.call @emit_group(%text, %len, %gs, %pos, %gf, %script, %rtl64, %lang, %list, %ns) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %filled = arith.cmpi eq, %e, %c0 : i64
        %one = arith.extui %filled : i1 to i64
        %ns1 = arith.addi %ns, %one : i64
        scf.yield %pos, %ns1, %e : i64, i64, i64
      }
      %r2:2 = scf.if %atend -> (i64, i64) {
        %ok2 = arith.cmpi eq, %r#2, %c0 : i64
        %e2 = scf.if %ok2 -> (i64) {
          %e = func.call @emit_group(%text, %len, %r#0, %end, %fi, %script, %rtl64, %lang, %list, %r#1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %e : i64
        } else {
          scf.yield %r#2 : i64
        }
        %filled2 = arith.cmpi eq, %e2, %c0 : i64
        %one2 = arith.extui %filled2 : i1 to i64
        %ns2 = arith.addi %r#1, %one2 : i64
        scf.yield %ns2, %e2 : i64, i64
      } else {
        scf.yield %r#1, %r#2 : i64, i64
      }
      scf.yield %ge, %r#0, %fi, %r2#0, %r2#1 : i64, i64, i64, i64, i64
    }
    %ngroups = arith.addi %sr#3, %c0 : i64
    %gerr = arith.cmpi ne, %sr#4, %c0 : i64
    cf.cond_br %gerr, ^freelist(%ngroups, %sr#4 : i64, i64), ^count
  ^count:
    %total = scf.for %k = %c0 to %ngroups step %c1 iter_args(%t = %c0) -> (i64) : i64 {
      %n = func.call @list_n(%list, %k) : (!llvm.ptr, i64) -> i64
      %t1 = arith.addi %t, %n : i64
      scf.yield %t1 : i64
    }
    %hsz = layout.size @shaped_run
    %rsz = layout.size @run_glyph
    %gb = arith.muli %total, %rsz : i64
    %rb = arith.addi %hsz, %gb : i64
    %run = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %rok = llvm.icmp "ne" %run, %null : !llvm.ptr
    cf.cond_br %rok, ^fillrun, ^freelist(%ngroups, %enomem : i64, i64)
  ^fillrun:
    %s64 = arith.muli %px, %c64 : i64
    %last = arith.subi %ngroups, %c1 : i64
    %fin:2 = scf.for %k = %c0 to %ngroups step %c1 iter_args(%w = %c0, %width = %c0) -> (i64, i64) : i64 {
      %rk = arith.subi %last, %k : i64
      %gi = arith.select %rtl, %rk, %k : i64
      %arr = func.call @list_ptr(%list, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = func.call @list_n(%list, %gi) : (!llvm.ptr, i64) -> i64
      %fid = func.call @list_font(%list, %gi) : (!llvm.ptr, i64) -> i64
      %f = func.call @font_get(%fid) : (i64) -> !llvm.ptr
      %upem = layout.load %f, @font::@upem : !llvm.ptr -> i64
      %r:2 = scf.for %j = %c0 to %n step %c1 iter_args(%ww = %w, %wd = %width) -> (i64, i64) : i64 {
        %jo = arith.muli %j, %rsz : i64
        %src = llvm.getelementptr %arr[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %wo0 = arith.muli %ww, %rsz : i64
        %wo = arith.addi %hsz, %wo0 : i64
        %dst = llvm.getelementptr %run[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %gid32 = layout.load %src, @run_glyph::@gid : !llvm.ptr -> i32
        %cl32 = layout.load %src, @run_glyph::@cluster : !llvm.ptr -> i32
        %xa32 = layout.load %src, @run_glyph::@xa : !llvm.ptr -> i32
        %xo32 = layout.load %src, @run_glyph::@xo : !llvm.ptr -> i32
        %yo32 = layout.load %src, @run_glyph::@yo : !llvm.ptr -> i32
        %gid = arith.extsi %gid32 : i32 to i64
        %cl = arith.extsi %cl32 : i32 to i64
        %xa = arith.extsi %xa32 : i32 to i64
        %xo = arith.extsi %xo32 : i32 to i64
        %yo = arith.extsi %yo32 : i32 to i64
        %sxa = func.call @scale(%xa, %s64, %upem) : (i64, i64, i64) -> i64
        %sxo = func.call @scale(%xo, %s64, %upem) : (i64, i64, i64) -> i64
        %syo = func.call @scale(%yo, %s64, %upem) : (i64, i64, i64) -> i64
        func.call @put_glyph(%dst, %gid, %fid, %cl, %sxa, %sxo, %syo) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
        %ww1 = arith.addi %ww, %c1 : i64
        %wd1 = arith.addi %wd, %sxa : i64
        scf.yield %ww1, %wd1 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    layout.store %total, %run, @shaped_run::@n : i64, !llvm.ptr
    layout.store %fin#1, %run, @shaped_run::@width : i64, !llvm.ptr
    llvm.store %run, %out : !llvm.ptr, !llvm.ptr
    cf.br ^freelist(%ngroups, %c0 : i64, i64)
  ^freelist(%ng: i64, %rc: i64):
    scf.for %k = %c0 to %ng step %c1 : i64 {
      %arr = func.call @list_ptr(%list, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%list) : (!llvm.ptr) -> ()
    cf.br ^fail(%rc : i64)
  ^fail(%e: i64):
    return %e : i64
  }

  // Group k of the sub-run list: (glyphs ptr, count, font) in 24 bytes.
  func.func private @list_ptr(%l: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %i = arith.muli %k, %c3 : i64
    %p = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @list_n(%l: !llvm.ptr, %k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %i0 = arith.muli %k, %c3 : i64
    %i = arith.addi %i0, %c1 : i64
    %p = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @list_font(%l: !llvm.ptr, %k: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %i0 = arith.muli %k, %c3 : i64
    %i = arith.addi %i0, %c2 : i64
    %p = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Shapes group [a, b) with font id fi into list entry k; 0 or -errno.
  func.func private @emit_group(%text: !llvm.ptr, %len: i64, %a: i64, %b: i64, %fi: i64, %script: i64, %rtl64: i64, %lang: i64, %l: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = func.call @font_get(%fi) : (i64) -> !llvm.ptr
    %fok = llvm.icmp "ne" %f, %null : !llvm.ptr
    cf.cond_br %fok, ^shape, ^fail(%enomem : i64)
  ^shape:
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @shape_font(%f, %text, %len, %a, %b, %script, %rtl64, %lang, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %n, %c0 : i64
    cf.cond_br %ok, ^store, ^fail(%n : i64)
  ^store:
    %arr = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %i0 = arith.muli %k, %c3 : i64
    %i1 = arith.addi %i0, %c1 : i64
    %i2 = arith.addi %i0, %c2 : i64
    %p0 = llvm.getelementptr %l[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %l[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %l[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %arr, %p0 : !llvm.ptr, !llvm.ptr
    llvm.store %n, %p1 : i64, !llvm.ptr
    llvm.store %fi, %p2 : i64, !llvm.ptr
    return %c0 : i64
  ^fail(%e: i64):
    return %e : i64
  }

  // The shared shape cache (null when out of memory).
  func.func private @cache() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = arith.constant 512 : i64
    %bytes = arith.constant 1048576 : i64
    %g = llvm.mlir.addressof @shape_cache : !llvm.ptr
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

  func.func @shape_run(%text: !llvm.ptr, %len: i64, %start: i64, %end: i64, %script: i64, %rtl64: i64, %lang: i64, %face: i64, %px: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c48 = arith.constant 48 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %einval = arith.constant -22 : i64
    %nface = layout.constant @FACE_COUNT
    %f0 = arith.cmpi sge, %face, %c0 : i64
    %f1 = arith.cmpi slt, %face, %nface : i64
    %p0 = arith.cmpi sgt, %px, %c0 : i64
    %fok = arith.andi %f0, %f1 : i1
    %args = arith.andi %fok, %p0 : i1
    cf.cond_br %args, ^alloc, ^fail(%einval : i64)
  ^alloc:
    // Key: px, script, direction, language, face, the joining context
    // (Arabic shapes [start, end) against the text around it), then the
    // bytes.
    %n = arith.subi %end, %start : i64
    %klen = arith.addi %n, %c48 : i64
    %key = llvm.call @alloc(%klen) : (i64) -> !llvm.ptr
    %kok = llvm.icmp "ne" %key, %null : !llvm.ptr
    cf.cond_br %kok, ^key, ^fail(%enomem : i64)
  ^key:
    %k1 = llvm.getelementptr %key[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k2 = llvm.getelementptr %key[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k3 = llvm.getelementptr %key[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k4 = llvm.getelementptr %key[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %px, %key {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %script, %k1 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %rtl64, %k2 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %lang, %k3 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %face, %k4 {alignment = 1 : i64} : i64, !llvm.ptr
    %arab_sc = layout.constant @UCD_SC_Arab
    %arabic = arith.cmpi eq, %script, %arab_sc : i64
    %jc = scf.if %arabic -> (i64) {
      %v = func.call @context_key(%text, %len, %start, %end) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %k5 = llvm.getelementptr %key[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %jc, %k5 {alignment = 1 : i64} : i64, !llvm.ptr
    %kt = llvm.getelementptr %key[%c48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %text[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%kt, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %h = func.call @fnv1a64(%key, %klen) : (!llvm.ptr, i64) -> i64
    %c = func.call @cache() : () -> !llvm.ptr
    %hc = llvm.icmp "ne" %c, %null : !llvm.ptr
    cf.cond_br %hc, ^look, ^miss
  ^look:
    %s = func.call @text_cache_get(%c, %h, %key, %klen, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi sge, %s, %c0 : i64
    cf.cond_br %hit, ^done(%s : i64), ^miss
  ^miss:
    %rc = func.call @build(%text, %len, %start, %end, %script, %rtl64, %lang, %face, %px, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %bok, ^put, ^done(%rc : i64)
  ^put:
    cf.cond_br %hc, ^store, ^done(%cm1 : i64)
  ^store:
    %run = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %ng = layout.load %run, @shaped_run::@n : !llvm.ptr -> i64
    %hsz = layout.size @shaped_run
    %rsz = layout.size @run_glyph
    %gb = arith.muli %ng, %rsz : i64
    %vb = arith.addi %hsz, %gb : i64
    %ps = func.call @text_cache_put(%c, %h, %key, %klen, %run, %vb, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %cached = arith.cmpi sge, %ps, %c0 : i64
    %r = arith.select %cached, %ps, %cm1 : i64
    cf.br ^done(%r : i64)
  ^done(%res: i64):
    llvm.call @free(%key) : (!llvm.ptr) -> ()
    return %res : i64
  ^fail(%e: i64):
    return %e : i64
  }

  func.func @shape_run_release(%slot: i64, %run: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cached = arith.cmpi sge, %slot, %c0 : i64
    scf.if %cached {
      %c = func.call @cache() : () -> !llvm.ptr
      func.call @text_cache_release(%c, %slot) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @free(%run) : (!llvm.ptr) -> ()
    }
    return
  }
}
