// Text faces and the embedded fonts of the outline text renderer
// (render/font.mlir).
//
// A font id is the font's position in `r0-gen tables`' command line
// (build/build.sh; tools/font_subset.sh makes the files): it selects the
// embedded data (@FONT_TTF_<id>) and is part of every glyph cache key
// (outlines, atlas pages, masks), so glyphs of different fonts never share
// an entry.
//
// A face is what callers name: an ordered fallback chain of
// @FACE_CHAIN_LEN fonts (render/font.mlir font_face_font), its Geist font
// first, then the script fallbacks in the face's weight, then the CJK
// font.  Shaping takes the first font of the chain mapping a whole
// grapheme cluster (render/shaper.mlir); shaped runs are cached per face.
// The face's first font gives its line metrics (ascender, descender, line
// gap).
module {
  // Faces (docs/DESIGN.md "Typography").
  layout.const @FACE_SANS = 0              // Geist 400
  layout.const @FACE_SANS_SEMIBOLD = 1     // Geist 600
  layout.const @FACE_MONO = 2              // Geist Mono 400
  layout.const @FACE_COUNT = 3
  layout.const @FACE_CHAIN_LEN = 7

  // Embedded fonts by id (guest/render/fonts/).
  layout.const @FONT_GEIST = 0             // Geist Regular 1.10.0
  layout.const @FONT_GEIST_SEMIBOLD = 1    // Geist SemiBold 1.10.0
  layout.const @FONT_GEIST_MONO = 2        // Geist Mono Regular 1.10.0
  layout.const @FONT_NOTO_SANS = 3         // Noto Sans Regular 2.015
  layout.const @FONT_NOTO_SANS_SEMIBOLD = 4
  layout.const @FONT_NOTO_HEBREW = 5       // Noto Sans Hebrew Regular 3.001
  layout.const @FONT_NOTO_HEBREW_SEMIBOLD = 6
  layout.const @FONT_NOTO_ARABIC = 7       // Noto Sans Arabic UI Regular 2.011
  layout.const @FONT_NOTO_ARABIC_SEMIBOLD = 8
  layout.const @FONT_NOTO_COPTIC = 9       // Noto Sans Coptic Regular 2.004
  layout.const @FONT_NOTO_MATH = 10        // Noto Sans Math Regular 3.000
  layout.const @FONT_NOTO_CJK = 11         // Noto Sans CJK SC Regular 2.004
  layout.const @FONT_EMBEDDED = 12
}
