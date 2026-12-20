// Text stack costs, best of 5 rounds, TSC cycles per operation:
//   plan      ot_plan of Geist Mono (Latin, LTR), cached after the first
//   mono      shape_font of an 80-byte line of code in Geist Mono
//   latin     shape_font of a 64-byte sentence in Geist
//   arabic    shape_font of a 47-byte sentence in Noto Sans Arabic UI
//   raster    go_raster of a cached outline, 'a'..'z' at 16 px, per glyph
//   layout    text_layout_new of a 270-byte paragraph wrapped at 300 px
//             (its runs already in the shape cache)
//   visit     text_layout_glyphs of that paragraph with a counting
//             callback (atlas warm), per glyph
//   cull      the same with the clip x < 1 (every glyph but the first of
//             each line culled), per glyph
// printed as
//   bench: text plan P mono M latin L arabic A raster R layout Y visit V cull C cycles
// Every operation must succeed.
module {
  llvm.mlir.global internal constant @b_mono("    for (int i = 0; i < n; i++) { if (a[i] != b[i]) return -1; } // => ok\00")
  llvm.mlir.global internal constant @b_latin("The quick brown fox jumps over the lazy dog; office affluence AV.\00")
  llvm.mlir.global internal constant @b_arab("\D9\85\D8\B1\D8\AD\D8\A8\D8\A7 \D8\A8\D8\A7\D9\84\D8\B9\D8\A7\D9\84\D9\85 \D8\B3\D9\84\D8\A7\D9\85 \D8\B9\D9\84\D9\8A\D9\83\D9\85\00")
  llvm.mlir.global internal constant @b_para("Text layout shapes each item of a paragraph, breaks it into lines at the opportunities of UAX 14, reorders every line by UAX 9 and places the visual runs; the shaped runs come from a cache, so laying out unchanged text again costs only the line breaking and the bidi pass.\00")
  llvm.mlir.global internal constant @m_bench("bench: text plan \00")
  llvm.mlir.global internal constant @m_mono(" mono \00")
  llvm.mlir.global internal constant @m_latin(" latin \00")
  llvm.mlir.global internal constant @m_arab(" arabic \00")
  llvm.mlir.global internal constant @m_raster(" raster \00")
  llvm.mlir.global internal constant @m_layout(" layout \00")
  llvm.mlir.global internal constant @m_visit(" visit \00")
  llvm.mlir.global internal constant @m_cull(" cull \00")
  llvm.mlir.global internal constant @m_unit(" cycles\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @font_glyph_index(!llvm.ptr, i64) -> i64
  func.func private @ot_plan(!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @shape_font(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @go_outline_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @go_outline_release(i64, !llvm.ptr)
  func.func private @go_bounds(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @go_raster(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @text_layout_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @text_layout_release(!llvm.ptr)
  func.func private @text_layout_glyphs(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  // shape_font of t[0, n) in font id with script sc, direction rtl: the
  // glyph count (the glyphs freed).
  func.func private @shape(%id: i64, %t: !llvm.ptr, %n: i64, %sc: i64, %rtl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = func.call @font_get(%id) : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = func.call @shape_font(%f, %t, %n, %c0, %n, %sc, %rtl, %c0, %op) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    scf.if %ok {
      %g = llvm.load %op : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%g) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Rasterises 'a'..'z' of Geist at 16 px; the number that failed.
  func.func private @raster_az(%acc: !llvm.ptr, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %ca = arith.constant 97 : i64
    %cm1 = arith.constant -1 : i64
    %den = arith.constant 1000 : i64
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %b = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %bad = scf.for %k = %c0 to %c26 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %cp = arith.addi %ca, %k : i64
      %g = func.call @font_glyph_index(%f, %cp) : (!llvm.ptr, i64) -> i64
      %s = func.call @go_outline_get(%f, %g, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %got = arith.cmpi sge, %s, %cm1 : i64
      %r = scf.if %got -> (i64) {
        %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
        %rc = func.call @go_bounds(%o, %c16, %den, %c0, %c0, %b) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %rc, %c0 : i64
        scf.if %ok {
          %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %w = llvm.load %p2 : !llvm.ptr -> i64
          func.call @go_raster(%o, %c16, %den, %c0, %c0, %b, %dst, %w, %acc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
        }
        func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
        %e = arith.extui %ok : i1 to i64
        %ne = arith.subi %c1, %e : i64
        scf.yield %ne : i64
      } else {
        scf.yield %c1 : i64
      }
      %n1 = arith.addi %n, %r : i64
      scf.yield %n1 : i64
    }
    return %bad : i64
  }

  // Counting callback: *n += 1.
  func.func @text_bench_count(%n: !llvm.ptr, %key: i64, %m: !llvm.ptr, %x: i64, %y: i64) {
    %c1 = arith.constant 1 : i64
    %v = llvm.load %n : !llvm.ptr -> i64
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %n : i64, !llvm.ptr
    return
  }

  func.func @test_text_bench() -> i64 attributes {test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n_mono = arith.constant 80 : i64
    %n_latin = arith.constant 64 : i64
    %n_arab = arith.constant 47 : i64
    %n_para = arith.constant 270 : i64
    %px = arith.constant 16 : i64
    %w300 = arith.constant 300 : i64
    %cm1 = arith.constant -1 : i64
    %latn = layout.constant @UCD_SC_Latn
    %arab = layout.constant @UCD_SC_Arab
    %t_latn = arith.constant 0x6C61746E : i64
    %mono_id = layout.constant @FONT_GEIST_MONO
    %arab_id = layout.constant @FONT_NOTO_ARABIC
    %sans = layout.constant @FACE_SANS
    %tm = llvm.mlir.addressof @b_mono : !llvm.ptr
    %tl = llvm.mlir.addressof @b_latin : !llvm.ptr
    %ta = llvm.mlir.addressof @b_arab : !llvm.ptr
    %tp = llvm.mlir.addressof @b_para : !llvm.ptr
    %fm = func.call @font_get(%mono_id) : (i64) -> !llvm.ptr
    %accb = arith.constant 65536 : i64
    %acc = llvm.call @alloc(%accb) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%accb) : (i64) -> !llvm.ptr
    // Warm: fonts opened, outlines decoded, runs of the paragraph cached.
    %w1 = func.call @raster_az(%acc, %dst) : (!llvm.ptr, !llvm.ptr) -> i64
    %wl = func.call @text_layout_new(%tp, %n_para, %sans, %px, %c0, %w300, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cnt : i64, !llvm.ptr
    %vfn = work.fn_addr @text_bench_count
    %nullc = llvm.mlir.zero : !llvm.ptr
    %v0 = func.call @text_layout_glyphs(%wl, %c0, %c0, %nullc, %c0, %vfn, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %nglyphs = llvm.load %cnt : !llvm.ptr -> i64
    %clip = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %q1 = llvm.getelementptr %clip[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %clip[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %clip[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %tall = arith.constant 100000 : i64
    llvm.store %c0, %clip : i64, !llvm.ptr
    llvm.store %c0, %q1 : i64, !llvm.ptr
    llvm.store %c1, %q2 : i64, !llvm.ptr
    llvm.store %tall, %q3 : i64, !llvm.ptr
    %best:9 = scf.for %round = %c0 to %c5 step %c1 iter_args(%bp = %max, %bm = %max, %bl = %max, %ba = %max, %br = %max, %by = %max, %bv = %max, %bc = %max, %fails = %w1) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %t0 = native.rdtsc
      %pl = func.call @ot_plan(%fm, %t_latn, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
      %t1 = native.rdtsc
      %nullp = llvm.mlir.zero : !llvm.ptr
      %plok = llvm.icmp "ne" %pl, %nullp : !llvm.ptr
      %pr = arith.extui %plok : i1 to i64
      %t2 = native.rdtsc
      %nm = func.call @shape(%mono_id, %tm, %n_mono, %latn, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %t3 = native.rdtsc
      %nl = func.call @shape(%c0, %tl, %n_latin, %latn, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %t4 = native.rdtsc
      %na = func.call @shape(%arab_id, %ta, %n_arab, %arab, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
      %t5 = native.rdtsc
      %rf = func.call @raster_az(%acc, %dst) : (!llvm.ptr, !llvm.ptr) -> i64
      %t6 = native.rdtsc
      %l = func.call @text_layout_new(%tp, %n_para, %sans, %px, %c0, %w300, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %t7 = native.rdtsc
      %vr = func.call @text_layout_glyphs(%wl, %c0, %c0, %nullc, %c0, %vfn, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %t8 = native.rdtsc
      %cr = func.call @text_layout_glyphs(%wl, %c0, %c0, %clip, %c0, %vfn, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %t9 = native.rdtsc
      %dv0 = arith.subi %t8, %t7 : i64
      %dv = arith.divui %dv0, %nglyphs : i64
      %bv1 = arith.minui %bv, %dv : i64
      %dc0 = arith.subi %t9, %t8 : i64
      %dc = arith.divui %dc0, %nglyphs : i64
      %bc1 = arith.minui %bc, %dc : i64
      %vbad0 = arith.cmpi ne, %vr, %c0 : i64
      %cbad = arith.cmpi ne, %cr, %c0 : i64
      %vbad = arith.ori %vbad0, %cbad : i1
      %null = llvm.mlir.zero : !llvm.ptr
      %lok = llvm.icmp "ne" %l, %null : !llvm.ptr
      scf.if %lok {
        func.call @text_layout_release(%l) : (!llvm.ptr) -> ()
      }
      %dp = arith.subi %t1, %t0 : i64
      %dm = arith.subi %t3, %t2 : i64
      %dl = arith.subi %t4, %t3 : i64
      %da = arith.subi %t5, %t4 : i64
      %dr0 = arith.subi %t6, %t5 : i64
      %dr = arith.divui %dr0, %c26 : i64
      %dy = arith.subi %t7, %t6 : i64
      %f1 = arith.cmpi eq, %pr, %c0 : i64
      %f2 = arith.cmpi sle, %nm, %c0 : i64
      %f3 = arith.cmpi sle, %nl, %c0 : i64
      %f4 = arith.cmpi sle, %na, %c0 : i64
      %true = arith.constant true
      %f5 = arith.xori %lok, %true : i1
      %f12 = arith.ori %f1, %f2 : i1
      %f34 = arith.ori %f3, %f4 : i1
      %f1234 = arith.ori %f12, %f34 : i1
      %anyf0 = arith.ori %f1234, %f5 : i1
      %anyf = arith.ori %anyf0, %vbad : i1
      %fi = arith.extui %anyf : i1 to i64
      %fails1 = arith.addi %fails, %fi : i64
      %fails2 = arith.addi %fails1, %rf : i64
      %bp1 = arith.minui %bp, %dp : i64
      %bm1 = arith.minui %bm, %dm : i64
      %bl1 = arith.minui %bl, %dl : i64
      %ba1 = arith.minui %ba, %da : i64
      %br1 = arith.minui %br, %dr : i64
      %by1 = arith.minui %by, %dy : i64
      scf.yield %bp1, %bm1, %bl1, %ba1, %br1, %by1, %bv1, %bc1, %fails2 : i64, i64, i64, i64, i64, i64, i64, i64, i64
    }
    func.call @text_layout_release(%wl) : (!llvm.ptr) -> ()
    %m0 = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#0) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_mono : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#1) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_latin : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#2) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_arab : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#3) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_raster : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#4) : (i64) -> ()
    %m5 = llvm.mlir.addressof @m_layout : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#5) : (i64) -> ()
    %m7 = llvm.mlir.addressof @m_visit : !llvm.ptr
    llvm.call @puts(%m7) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#6) : (i64) -> ()
    %m8 = llvm.mlir.addressof @m_cull : !llvm.ptr
    llvm.call @puts(%m8) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#7) : (i64) -> ()
    %m6 = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%m6) : (!llvm.ptr) -> ()
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    %v0ok = arith.cmpi eq, %v0, %c0 : i64
    %some = arith.cmpi sgt, %nglyphs, %c0 : i64
    %clean = arith.cmpi eq, %best#8, %c0 : i64
    %ok0 = arith.andi %v0ok, %some : i1
    %ok = arith.andi %ok0, %clean : i1
    %r = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    return %r : i64
  }
}
