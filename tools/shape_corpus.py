#!/usr/bin/env python3
"""Generates guest/test/render/shape_corpus_test.mlir: render/shaper.mlir's
shape_font against HarfBuzz on a corpus of runs over every embedded font.

Each run (font, script, direction, text) is shaped here with HarfBuzz
(uharfbuzz 0.51.0, which bundles HarfBuzz 11.3.2: python3 -m venv /tmp/v &&
/tmp/v/bin/pip install fonttools uharfbuzz==0.51.0) at the font's
unitsPerEm scale; the guest test shapes the same run with shape_font and
compares glyph, cluster (UTF-8 byte offset), x advance, x and y offset of
every glyph in output order.

Usage: tools/shape_corpus.py > guest/test/render/shape_corpus_test.mlir
"""
import re
import sys
from pathlib import Path

import uharfbuzz as hb

ROOT = Path(__file__).resolve().parent.parent
FONTS = ["Geist-Regular", "Geist-SemiBold", "GeistMono-Regular", "NotoSans-Regular",
         "NotoSans-SemiBold", "NotoSansHebrew-Regular", "NotoSansHebrew-SemiBold",
         "NotoSansArabicUI-Regular", "NotoSansArabicUI-SemiBold", "NotoSansCoptic-Regular",
         "NotoSansMath-Regular", "NotoSansCJKsc-subset"]

LATIN = [
    "Hello, World! AV To Ta Wa Yo LT P. F, r. y.",
    "office affluent fjord ffi ffl fi fl",
    "Ünïcödé façade naïve résumé Ångström Øre œuvre",
    "e\u0301 a\u0308 o\u0302\u0323 n\u0303 q\u0301 x\u0323\u0302 i\u0307\u0301",
    "\u1ea1\u0301 \u1ec7 \u01d6 \u1e69 a\u0328\u0301",
    "0123456789 1/2 10:30 3\u00d74 \u2212 \u2013 \u2014 \u2026",
    "a\u200db a\u200cb soft\u00adhyphen a\u2060b a\ufe0fb a\u034f\u0301b",
    "\u201cquoted\u201d \u2018single\u2019 \u00abguillemets\u00bb \u2039\u203a",
    "Привет, мир! ёЁ йЙ щ Ґ",
    "WAVE Tj fi\u0301 f\u0131 \u0131\u0307",
    " \t leading and trailing  ",
    "\u00a0nbsp\u2009thin\u200aair\u3000ideo",
    "\u2000a\u2001b\u2002c\u2003d\u2004e\u2005f\u2006g\u2007h\u2008i\u202fj\u205fk non\u2011breaking",
]
MONO = LATIN + ["-> => <= >= != == === !== www || && :: ... /* */ <!-- --> |> <|"]
GREEK = ["Καλημέρα κόσμε ά ΐ ϊ ῆ ὦ ᾳ", "ΑΒΓ Δ ΆΈΉ α\u0301 ω\u0342\u0345"]
ARABIC = [
    "مرحبا بالعالم",
    "لا إله إلا الله",
    "بِسْمِ ٱللَّٰهِ ٱلرَّحْمَٰنِ",
    "ـبـ ب\u200d \u200dب ب\u200cب",
    "لأ لإ لآ ﻻ",
    "١٢٣ ٤٥٦ 123",
    "(مرحبا) [سلام] {نعم} «لا»",
    "سَلاَم عَلَيْكُم",
    "پچژگ کی ہے",
    "\u0627\u0654 \u064a\u0654 \u0648\u0654 \u0647\u0670",
]
HEBREW = ["שָׁלוֹם עוֹלָם", "בְּרֵאשִׁית בָּרָא", "וּ זּ שׁ שׂ", "(שלום) [עולם]", "אֱלֹהִים ﬠ"]
CJK = ["漢字かなカナ한국어", "ＡＢＣ！？、。「」", "日本語の文章です。", "漢\u0301字!a"]
COPTIC = ["\u2c80\u2c81\u2c82\u2c83 \u03e2\u03e3"]
MATH = ["\U0001d538\U0001d539\U0001d53b \U0001d552\U0001d553"]

# (font ids, script, rtl, texts)
RUNS = [
    ([0, 1, 3, 4], "Latn", False, LATIN),
    ([2], "Latn", False, MONO),
    ([0, 3], "Cyrl", False, ["Привет, мир! ёЁ йЙ щ Ґ", "Съешь же ещё этих мягких булок"]),
    ([3, 4], "Grek", False, GREEK),
    ([7, 8], "Arab", True, ARABIC),
    ([5, 6], "Hebr", True, HEBREW),
    ([11], "Hani", False, CJK),
    ([11], "Hira", False, ["かなカナ ひらがな"]),
    ([11], "Hang", False, ["한국어 문장", "\u1100\u1161\u11a8 \uac00\u11a8 \u1100\u1161 \ud55c\u302e \u302e",
                           "\u1112\u1161\u11ab\u1100\u1173\u11af \uac01\u11a8 \ud7b0\u1161"]),
    ([9], "Copt", False, COPTIC),
    ([10], "Zyyy", False, MATH),
    ([3], "Zyyy", False, ["1+2=3 (a) [b] {c} <d>"]),
    ([7], "Zyyy", True, ["(1) [2] <3>"]),
]


def ucd_scripts():
    text = (ROOT / "guest/layout/ucd.mlir").read_text()
    return {m.group(1): int(m.group(2))
            for m in re.finditer(r"layout\.const @UCD_SC_([A-Z][a-z]{3}) = (\d+)", text)}


def shape(font, script, rtl, text):
    buf = hb.Buffer()
    buf.add_utf8(text.encode("utf-8"))
    buf.direction = "rtl" if rtl else "ltr"
    buf.script = script
    hb.shape(font, buf)
    return [(i.codepoint, i.cluster, p.x_advance, p.x_offset, p.y_offset)
            for i, p in zip(buf.glyph_infos, buf.glyph_positions, strict=True)]


def mlir_bytes(b):
    return "".join(chr(c) if 32 <= c < 127 and c not in (34, 92) else "\\%02X" % c for c in b)


def dense(name, ty, vals):
    rows = []
    for k in range(0, len(vals), 16):
        rows.append("      " + ", ".join(str(v) for v in vals[k:k + 16]))
    body = ",\n".join(rows)
    return (f"  llvm.mlir.global internal constant @{name}(dense<[\n{body}]> : tensor<{len(vals)}x{ty}>)"
            f" {{alignment = 16 : i64}} : !llvm.array<{len(vals)} x {ty}>")


def main():
    scripts = ucd_scripts()
    fonts = [hb.Font(hb.Face(hb.Blob.from_file_path(str(ROOT / f"guest/render/fonts/{n}.ttf"))))
             for n in FONTS]
    text = bytearray()
    cases, exp = [], []
    for ids, script, rtl, texts in RUNS:
        for t in texts:
            b = t.encode("utf-8")
            off = len(text)
            text += b
            for fid in ids:
                rows = shape(fonts[fid], script, rtl, t)
                cases += [fid, scripts[script], int(rtl), off, len(b), len(exp) // 5, len(rows)]
                exp += [v for r in rows for v in r]
    n = len(cases) // 7
    out = sys.stdout
    out.write(f"""// render/shaper.mlir shape_font against HarfBuzz 11.3.2 on a corpus of
// {n} runs over every embedded font: Latin (kerning, ligatures, precomposed
// and combining letters, normalisation, default ignorables, spaces) in
// Geist, Geist SemiBold, Noto Sans and its SemiBold; Geist Mono's coding
// ligatures; Cyrillic; Greek with polytonic marks; Arabic (joining, lam-
// alef, harakat, tatweel, joiners, digits, mirrored brackets, UTR #53
// modifier marks) in both Arabic UI weights; Hebrew with points; CJK, kana
// and Hangul; Coptic; the double-struck math letters; Common runs.
// Generated by tools/shape_corpus.py (do not edit): the expected glyph,
// cluster (byte offset), x advance, x and y offset (font units) per glyph
// in output order.  test_shape_corpus prints each differing glyph
//   shape corpus: case C glyph K got G CL XA XO YO want G CL XA XO YO
// (or the glyph counts) and fails with the number of differing runs.
module {{
  llvm.mlir.global internal constant @sc_text("{mlir_bytes(bytes(text))}")
{dense("sc_cases", "i32", cases)}
{dense("sc_exp", "i32", exp)}
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @shape_font(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_case("shape corpus: case \\00")
  llvm.mlir.global internal constant @m_glyph(" glyph \\00")
  llvm.mlir.global internal constant @m_got(" got\\00")
  llvm.mlir.global internal constant @m_want(" want\\00")
  llvm.mlir.global internal constant @m_count(" glyphs got \\00")

  func.func private @w(%t: !llvm.ptr, %i: i64) -> i64 {{
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }}
  // " v" with v signed decimal.
  func.func private @put_sv(%v: i64) {{
    %c0 = arith.constant 0 : i64
    %sp = arith.constant 32 : i8
    %minus = arith.constant 45 : i8
    llvm.call @putc(%sp) : (i8) -> ()
    %neg = arith.cmpi slt, %v, %c0 : i64
    scf.if %neg {{
      llvm.call @putc(%minus) : (i8) -> ()
    }}
    %nv = arith.subi %c0, %v : i64
    %a = arith.select %neg, %nv, %v : i64
    llvm.call @putu64(%a) : (i64) -> ()
    return
  }}
  // The five fields of a glyph record (5 i32 words at t[i]).
  func.func private @put5(%t: !llvm.ptr, %i: i64) {{
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    scf.for %f = %c0 to %c5 step %c1 : i64 {{
      %k = arith.addi %i, %f : i64
      %v = func.call @w(%t, %k) : (!llvm.ptr, i64) -> i64
      func.call @put_sv(%v) : (i64) -> ()
    }}
    return
  }}
  func.func private @head(%c: i64) {{
    %m = llvm.mlir.addressof @m_case : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%c) : (i64) -> ()
    return
  }}

  // Case c: 0 when shape_font matches HarfBuzz, else 1 (reported).
  func.func private @run_case(%c: i64) -> i64 {{
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %nl = arith.constant 10 : i8
    %cases = llvm.mlir.addressof @sc_cases : !llvm.ptr
    %exp = llvm.mlir.addressof @sc_exp : !llvm.ptr
    %text = llvm.mlir.addressof @sc_text : !llvm.ptr
    %b = arith.muli %c, %c7 : i64
    %i1 = arith.addi %b, %c1 : i64
    %i2 = arith.addi %b, %c2 : i64
    %i3 = arith.addi %b, %c3 : i64
    %i4 = arith.addi %b, %c4 : i64
    %i5 = arith.addi %b, %c5 : i64
    %i6 = arith.addi %b, %c6 : i64
    %fid = func.call @w(%cases, %b) : (!llvm.ptr, i64) -> i64
    %sc = func.call @w(%cases, %i1) : (!llvm.ptr, i64) -> i64
    %rtl = func.call @w(%cases, %i2) : (!llvm.ptr, i64) -> i64
    %toff = func.call @w(%cases, %i3) : (!llvm.ptr, i64) -> i64
    %tlen = func.call @w(%cases, %i4) : (!llvm.ptr, i64) -> i64
    %eoff = func.call @w(%cases, %i5) : (!llvm.ptr, i64) -> i64
    %en = func.call @w(%cases, %i6) : (!llvm.ptr, i64) -> i64
    %t = llvm.getelementptr %text[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f = func.call @font_get(%fid) : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @shape_font(%f, %t, %tlen, %c0, %tlen, %sc, %rtl, %c0, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %same_n = arith.cmpi eq, %n, %en : i64
    cf.cond_br %same_n, ^cmp, ^count
  ^count:
    func.call @head(%c) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_count : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    func.call @put_sv(%n) : (i64) -> ()
    %mw = llvm.mlir.addressof @m_want : !llvm.ptr
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    func.call @put_sv(%en) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %ok = arith.cmpi sge, %n, %c0 : i64
    scf.if %ok {{
      %g = llvm.load %op : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%g) : (!llvm.ptr) -> ()
    }}
    return %c1 : i64
  ^cmp:
    %g = llvm.load %op : !llvm.ptr -> !llvm.ptr
    // Got: @run_glyph is gid, font, cluster, xa, xo, yo (i32 each).
    %bad = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {{
      %k6 = arith.muli %k, %c6 : i64
      %k5 = arith.muli %k, %c5 : i64
      %e0 = arith.addi %eoff, %k : i64
      %e5 = arith.muli %e0, %c5 : i64
      %diff = scf.for %fld = %c0 to %c5 step %c1 iter_args(%d = %c0) -> (i64) : i64 {{
        %z = arith.cmpi eq, %fld, %c0 : i64
        %fp1 = arith.addi %fld, %c1 : i64
        %col = arith.select %z, %c0, %fp1 : i64
        %gi = arith.addi %k6, %col : i64
        %got = func.call @w(%g, %gi) : (!llvm.ptr, i64) -> i64
        %wi = arith.addi %e5, %fld : i64
        %want = func.call @w(%exp, %wi) : (!llvm.ptr, i64) -> i64
        %ne = arith.cmpi ne, %got, %want : i64
        %ni = arith.extui %ne : i1 to i64
        %d1 = arith.ori %d, %ni : i64
        scf.yield %d1 : i64
      }}
      %isbad = arith.cmpi ne, %diff, %c0 : i64
      scf.if %isbad {{
        func.call @head(%c) : (i64) -> ()
        %mg = llvm.mlir.addressof @m_glyph : !llvm.ptr
        llvm.call @puts(%mg) : (!llvm.ptr) -> ()
        llvm.call @putu64(%k) : (i64) -> ()
        %mgot = llvm.mlir.addressof @m_got : !llvm.ptr
        llvm.call @puts(%mgot) : (!llvm.ptr) -> ()
        %g0 = func.call @w(%g, %k6) : (!llvm.ptr, i64) -> i64
        func.call @put_sv(%g0) : (i64) -> ()
        %k62 = arith.addi %k6, %c2 : i64
        scf.for %fld = %c0 to %c4 step %c1 : i64 {{
          %gi = arith.addi %k62, %fld : i64
          %v = func.call @w(%g, %gi) : (!llvm.ptr, i64) -> i64
          func.call @put_sv(%v) : (i64) -> ()
        }}
        %mw2 = llvm.mlir.addressof @m_want : !llvm.ptr
        llvm.call @puts(%mw2) : (!llvm.ptr) -> ()
        func.call @put5(%exp, %e5) : (!llvm.ptr, i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }}
      %a1 = arith.ori %acc, %diff : i64
      scf.yield %a1 : i64
    }}
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    return %bad : i64
  }}

  func.func @test_shape_corpus() -> i64 attributes {{test.pure}} {{
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant {n} : i64
    %r = scf.for %c = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {{
      %b = func.call @run_case(%c) : (i64) -> i64
      %a = arith.addi %acc, %b : i64
      scf.yield %a : i64
    }}
    return %r : i64
  }}
}}
""")


if __name__ == "__main__":
    main()
