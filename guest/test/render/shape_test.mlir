// render/shaper.mlir against HarfBuzz.  The expected glyphs, clusters
// (UTF-8 byte offsets), advances and offsets (font units) were generated
// on the host with HarfBuzz 11.3.2 (uharfbuzz 0.51.0) from the committed
// fonts by
//   tools/shape_expect.py guest/render/fonts/FONT.ttf SCRIPT DIRECTION TEXT
// one table per test, each shaped by shape_font with the font named:
//   - Latin, LTR, "AV Ta office" in Geist (font 0): GPOS pair kerning of
//     A-V and T-a, the 'liga' ligature "ff" (glyph 487, cluster 7);
//   - Latin, LTR, "e" U+030A "q" U+0301 in Geist: GPOS mark-to-base
//     attachment of combining marks (offsets (-400, -2) and -394);
//   - Arabic, RTL, "سلام عليكم" in Noto Sans Arabic UI (font 7): joining
//     forms (init, medi, fina, isol), the 'rlig' lam-alef ligature, visual
//     order with decreasing clusters;
//   - Hebrew, RTL, "שָׁלוֹם" in Noto Sans Hebrew (font 5): points as
//     zero-advance marks in their base's cluster, marks reordered by
//     modified combining class;
//   - normalisation, Latin, LTR, in Noto Sans (font 3): "e" U+0301
//     composes to the font's "eacute" (glyph 169); U+1EA1, which the font
//     lacks, decomposes to "a" and U+0323, attached by GPOS (offset 18);
//     "x" U+0301 U+0323 is reordered by combining class (dot below 220
//     before acute 230); U+1EA1 U+0301 decomposes, reorders and recomposes
//     "a" with the acute past the dot below into "aacute" (glyph 161) and
//     U+0323;
//   - fallback: the run "漢" U+0301 "字!a" in FACE_SANS at 16 px
//     (shape_run): the Han clusters go to Noto Sans CJK (font 11), whose
//     lack of GPOS gives the combining acute HarfBuzz's fallback mark
//     position (-800, 510 units); "!" (Common) keeps the CJK font, which
//     maps it, and "a" goes to Geist (font 0); positions are the HarfBuzz
//     values in 1/64 pixel, round(v * 1024 / unitsPerEm);
//   - cache: the same run shaped twice is one cached run (same slot and
//     pointer); another size is another run, and so is another face;
//   - joining context: U+0628 shaped as bytes [0, 2) of "بب" (shape_run,
//     FACE_SANS) is the initial form (glyph 533, HarfBuzz with the
//     following beh as post-context), and then alone it is the isolated
//     form (glyph 258): the cache keys an Arabic run by its context, the
//     same bytes in another context are another run.
module {
  llvm.mlir.global internal constant @t_lat("AV Ta office")
  llvm.mlir.global internal constant @x_lat(dense<[1, 0, 562, 0, 0, 157, 1, 667, 0, 0, 737, 2, 250, 0, 0, 133, 3, 482, 0, 0, 227, 4, 551, 0, 0, 737, 5, 250, 0, 0, 324, 6, 543, 0, 0, 487, 7, 643, 0, 0, 292, 9, 234, 0, 0, 252, 10, 536, 0, 0, 262, 11, 561, 0, 0]> : tensor<55xi32>) {alignment = 16 : i64} : !llvm.array<55 x i32>
  llvm.mlir.global internal constant @t_mrk("e\CC\8Aq\CC\81")
  llvm.mlir.global internal constant @x_mrk(dense<[262, 0, 551, 0, 0, 924, 0, 0, -400, -2, 349, 3, 595, 0, 0, 918, 3, 0, -394, 0]> : tensor<20xi32>) {alignment = 16 : i64} : !llvm.array<20 x i32>
  llvm.mlir.global internal constant @t_nfc("e\CC\81")
  llvm.mlir.global internal constant @x_nfc(dense<[169, 0, 564, 0, 0]> : tensor<5xi32>) {alignment = 16 : i64} : !llvm.array<5 x i32>
  llvm.mlir.global internal constant @t_dec("\E1\BA\A1")
  llvm.mlir.global internal constant @x_dec(dense<[66, 0, 561, 0, 0, 1110, 0, 0, 18, 0]> : tensor<10xi32>) {alignment = 16 : i64} : !llvm.array<10 x i32>
  llvm.mlir.global internal constant @t_ord("x\CC\81\CC\A3")
  llvm.mlir.global internal constant @x_ord(dense<[89, 0, 529, 0, 0, 1110, 0, 0, 34, 0, 1079, 0, 0, 6, 0]> : tensor<15xi32>) {alignment = 16 : i64} : !llvm.array<15 x i32>
  llvm.mlir.global internal constant @t_mix("\E1\BA\A1\CC\81")
  llvm.mlir.global internal constant @x_mix(dense<[161, 0, 561, 0, 0, 1110, 0, 0, 18, 0]> : tensor<10xi32>) {alignment = 16 : i64} : !llvm.array<10 x i32>
  llvm.mlir.global internal constant @t_ara("\D8\B3\D9\84\D8\A7\D9\85 \D8\B9\D9\84\D9\8A\D9\83\D9\85")
  llvm.mlir.global internal constant @x_ara(dense<[69, 17, 562, 0, 0, 56, 15, 508, 0, 0, 575, 13, 373, 0, 0, 66, 11, 300, 0, 0, 53, 9, 503, 0, 0, 1, 8, 260, 0, 0, 68, 6, 484, 0, 0, 532, 2, 599, 0, 0, 41, 0, 784, 0, 0]> : tensor<45xi32>) {alignment = 16 : i64} : !llvm.array<45 x i32>
  llvm.mlir.global internal constant @t_heb("\D7\A9\D6\B8\D7\81\D7\9C\D7\95\D6\B9\D7\9D")
  llvm.mlir.global internal constant @x_heb(dense<[12, 12, 684, 0, 0, 28, 8, 0, 82, 0, 80, 8, 291, -10, 0, 33, 6, 522, 0, 0, 51, 0, 0, 227, 0, 65, 0, 0, 539, 0, 64, 0, 730, 0, 0]> : tensor<35xi32>) {alignment = 16 : i64} : !llvm.array<35 x i32>
  llvm.mlir.global internal constant @t_beh2("\D8\A8\D8\A8")
  llvm.mlir.global internal constant @t_cjk("\E6\BC\A2\CC\81\E5\AD\97!a")
  llvm.mlir.global internal constant @x_cjk(dense<[1841, 11, 0, 1024, 0, 0, 97, 11, 0, 0, -819, 522, 901, 11, 5, 1024, 0, 0, 2, 11, 8, 331, 0, 0, 227, 0, 9, 564, 0, 0]> : tensor<30xi32>) {alignment = 16 : i64} : !llvm.array<30 x i32>
  llvm.func @free(!llvm.ptr)
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @shape_font(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @shape_run(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @shape_run_release(i64, !llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @w(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  // Fields of glyph k of a @run_glyph array differing from the expected
  // table (stride entries per glyph: gid, [font,] cluster, xa, xo, yo).
  func.func private @diff(%g: !llvm.ptr, %n: i64, %want: !llvm.ptr, %stride: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %withfont = arith.cmpi eq, %stride, %c6 : i64
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %k6 = arith.muli %k, %c6 : i64
      %ks = arith.muli %k, %stride : i64
      %ok = scf.for %f = %c0 to %c6 step %c1 iter_args(%b = %bad) -> (i64) : i64 {
        // Table column of field f (the font column only with stride 6).
        %isfont = arith.cmpi eq, %f, %c1 : i64
        %t = arith.constant true
        %nf = arith.xori %withfont, %t : i1
        %skip = arith.andi %nf, %isfont : i1
        %after = arith.cmpi sgt, %f, %c1 : i64
        %shift = arith.andi %nf, %after : i1
        %fm1 = arith.subi %f, %c1 : i64
        %col = arith.select %shift, %fm1, %f : i64
        %b2 = scf.if %skip -> (i64) {
          scf.yield %b : i64
        } else {
          %gi = arith.addi %k6, %f : i64
          %got = func.call @w(%g, %gi) : (!llvm.ptr, i64) -> i64
          %wi = arith.addi %ks, %col : i64
          %want_v = func.call @w(%want, %wi) : (!llvm.ptr, i64) -> i64
          %ne = arith.cmpi ne, %got, %want_v : i64
          %ni = arith.extui %ne : i1 to i64
          %s = arith.addi %b, %ni : i64
          scf.yield %s : i64
        }
        scf.yield %b2 : i64
      }
      scf.yield %ok : i64
    }
    return %r : i64
  }

  // shape_font on font id of text t (n bytes) against want (k glyphs);
  // 0, or code (glyph count) / code + 1 (glyph fields).
  func.func private @check(%acc: i64, %id: i64, %t: !llvm.ptr, %n: i64, %script: i64, %rtl: i64, %want: !llvm.ptr, %k: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %f = func.call @font_get(%id) : (i64) -> !llvm.ptr
    %got = func.call @shape_font(%f, %t, %n, %c0, %n, %script, %rtl, %c0, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%acc, %got, %k, %code) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %got, %k : i64
    %code1 = arith.addi %code, %c1 : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.load %op : !llvm.ptr -> !llvm.ptr
      %d = func.call @diff(%g, %k, %want, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%g) : (!llvm.ptr) -> ()
      %e2 = func.call @t_expect_eq(%e1, %d, %c0, %code1) : (i64, i64, i64, i64) -> i64
      scf.yield %e2 : i64
    } else {
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  func.func @test_shape_latin() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %latn = layout.constant @UCD_SC_Latn
    %t1 = llvm.mlir.addressof @t_lat : !llvm.ptr
    %x1 = llvm.mlir.addressof @x_lat : !llvm.ptr
    %t2 = llvm.mlir.addressof @t_mrk : !llvm.ptr
    %x2 = llvm.mlir.addressof @x_mrk : !llvm.ptr
    %geist = layout.constant @FONT_GEIST
    %c11 = arith.constant 11 : i64
    %e1 = func.call @check(%c0, %geist, %t1, %c12, %latn, %c0, %x1, %c11, %c1) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @check(%e1, %geist, %t2, %c6, %latn, %c0, %x2, %c4, %c3) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %e2 : i64
  }

  func.func @test_shape_normalize() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %latn = layout.constant @UCD_SC_Latn
    %t1 = llvm.mlir.addressof @t_nfc : !llvm.ptr
    %x1 = llvm.mlir.addressof @x_nfc : !llvm.ptr
    %t2 = llvm.mlir.addressof @t_dec : !llvm.ptr
    %x2 = llvm.mlir.addressof @x_dec : !llvm.ptr
    %t3 = llvm.mlir.addressof @t_ord : !llvm.ptr
    %x3 = llvm.mlir.addressof @x_ord : !llvm.ptr
    %t4 = llvm.mlir.addressof @t_mix : !llvm.ptr
    %x4 = llvm.mlir.addressof @x_mix : !llvm.ptr
    %noto = layout.constant @FONT_NOTO_SANS
    %e1 = func.call @check(%c0, %noto, %t1, %c3, %latn, %c0, %x1, %c1, %c1) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @check(%e1, %noto, %t2, %c3, %latn, %c0, %x2, %c2, %c3) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e3 = func.call @check(%e2, %noto, %t3, %c5, %latn, %c0, %x3, %c3, %c5) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e4 = func.call @check(%e3, %noto, %t4, %c5, %latn, %c0, %x4, %c2, %c7) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %e4 : i64
  }

  func.func @test_shape_arabic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c19 = arith.constant 19 : i64
    %arab = layout.constant @UCD_SC_Arab
    %t = llvm.mlir.addressof @t_ara : !llvm.ptr
    %x = llvm.mlir.addressof @x_ara : !llvm.ptr
    %font = layout.constant @FONT_NOTO_ARABIC
    %e = func.call @check(%c0, %font, %t, %c19, %arab, %c1, %x, %c9, %c1) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %e : i64
  }

  func.func @test_shape_hebrew() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c14 = arith.constant 14 : i64
    %hebr = layout.constant @UCD_SC_Hebr
    %t = llvm.mlir.addressof @t_heb : !llvm.ptr
    %x = llvm.mlir.addressof @x_heb : !llvm.ptr
    %font = layout.constant @FONT_NOTO_HEBREW
    %e = func.call @check(%c0, %font, %t, %c14, %hebr, %c1, %x, %c7, %c1) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %e : i64
  }

  func.func @test_shape_fallback() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %hani = layout.constant @UCD_SC_Hani
    %t = llvm.mlir.addressof @t_cjk : !llvm.ptr
    %x = llvm.mlir.addressof @x_cjk : !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %sans = layout.constant @FACE_SANS
    %s = func.call @shape_run(%t, %c10, %c0, %c10, %hani, %c0, %c0, %sans, %c16, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %s, %cm1 : i64
    %e1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %ok, ^cmp, ^done(%e1 : i64)
  ^cmp:
    %run = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %n = layout.load %run, @shaped_run::@n : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %n, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %hsz = layout.size @shaped_run
    %gl = llvm.getelementptr %run[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = arith.minsi %n, %c5 : i64
    %d = func.call @diff(%gl, %m, %x, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %d, %c0, %c3) : (i64, i64, i64, i64) -> i64
    func.call @shape_run_release(%s, %run) : (i64, !llvm.ptr) -> ()
    cf.br ^done(%e3 : i64)
  ^done(%r: i64):
    return %r : i64
  }

  func.func @test_shape_cache() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %einval = arith.constant -22 : i64
    %latn = layout.constant @UCD_SC_Latn
    %sans = layout.constant @FACE_SANS
    %mono = layout.constant @FACE_MONO
    %nface = layout.constant @FACE_COUNT
    %t = llvm.mlir.addressof @t_lat : !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %s1 = func.call @shape_run(%t, %c12, %c0, %c12, %latn, %c0, %c0, %sans, %c16, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %r1 = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %s2 = func.call @shape_run(%t, %c12, %c0, %c12, %latn, %c0, %c0, %sans, %c16, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %r2 = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %s3 = func.call @shape_run(%t, %c12, %c0, %c12, %latn, %c0, %c0, %sans, %c20, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %r3 = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %s4 = func.call @shape_run(%t, %c12, %c0, %c12, %latn, %c0, %c0, %mono, %c16, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %r4 = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %s5 = func.call @shape_run(%t, %c12, %c0, %c12, %latn, %c0, %c0, %nface, %c16, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %k1 = arith.cmpi sge, %s1, %c0 : i64
    %e1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %s2, %s1, %c2) : (i64, i64, i64, i64) -> i64
    %same = llvm.icmp "eq" %r1, %r2 : !llvm.ptr
    %e3 = func.call @t_expect(%e2, %same, %c3) : (i64, i1, i64) -> i64
    %other = llvm.icmp "ne" %r3, %r1 : !llvm.ptr
    %e4 = func.call @t_expect(%e3, %other, %c4) : (i64, i1, i64) -> i64
    // Another face: another run, of Geist Mono glyphs (font 2).
    %k4 = arith.cmpi sge, %s4, %c0 : i64
    %e5 = scf.if %k4 -> (i64) {
      %hsz = layout.size @shaped_run
      %g0 = llvm.getelementptr %r4[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %f32 = layout.load %g0, @run_glyph::@font : !llvm.ptr -> i32
      %fid = arith.extsi %f32 : i32 to i64
      %want = layout.constant @FONT_GEIST_MONO
      %ne = llvm.icmp "ne" %r4, %r1 : !llvm.ptr
      %fe = arith.cmpi eq, %fid, %want : i64
      %ok = arith.andi %ne, %fe : i1
      %v = func.call @t_expect(%e4, %ok, %c5) : (i64, i1, i64) -> i64
      func.call @shape_run_release(%s4, %r4) : (i64, !llvm.ptr) -> ()
      scf.yield %v : i64
    } else {
      %v = func.call @t_expect(%e4, %k4, %c5) : (i64, i1, i64) -> i64
      scf.yield %v : i64
    }
    %e6 = func.call @t_expect_eq(%e5, %s5, %einval, %c6) : (i64, i64, i64, i64) -> i64
    func.call @shape_run_release(%s1, %r1) : (i64, !llvm.ptr) -> ()
    func.call @shape_run_release(%s2, %r2) : (i64, !llvm.ptr) -> ()
    func.call @shape_run_release(%s3, %r3) : (i64, !llvm.ptr) -> ()
    return %e6 : i64
  }

  // The first glyph of shape_run(text[0, 2) of n bytes) in FACE_SANS, RTL
  // Arabic at 16 px, or -1.
  func.func private @first_gid(%t: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %arab = layout.constant @UCD_SC_Arab
    %sans = layout.constant @FACE_SANS
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %s = func.call @shape_run(%t, %n, %c0, %c2, %arab, %c1, %c0, %sans, %c16, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %s, %cm1 : i64
    %r = scf.if %ok -> (i64) {
      %run = llvm.load %op : !llvm.ptr -> !llvm.ptr
      %hsz = layout.size @shaped_run
      %g0 = llvm.getelementptr %run[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g32 = layout.load %g0, @run_glyph::@gid : !llvm.ptr -> i32
      %g = arith.extsi %g32 : i32 to i64
      func.call @shape_run_release(%s, %run) : (i64, !llvm.ptr) -> ()
      scf.yield %g : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @test_shape_join_context() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %init = arith.constant 533 : i64
    %isol = arith.constant 258 : i64
    %t = llvm.mlir.addressof @t_beh2 : !llvm.ptr
    %g1 = func.call @first_gid(%t, %c4) : (!llvm.ptr, i64) -> i64
    %g2 = func.call @first_gid(%t, %c2) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %g1, %init, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %g2, %isol, %c2) : (i64, i64, i64, i64) -> i64
    return %e2 : i64
  }
}
