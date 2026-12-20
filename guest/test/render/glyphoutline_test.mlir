// render/glyphoutline on the embedded fonts.  Expected values were
// computed offline from the committed subsets with fontTools 4.60.1:
// coverage as the exact area of the outline in each pixel (or subpixel
// column) by rational polygon clipping (Sutherland-Hodgman against each
// pixel with exact fractions); Geist's 'A' and 'I' are straight-edged, so
// their values are exact; composite points from Glyph.getCoordinates.
//   - raster: Geist's 'A' (glyph 1) at 16 / 1000: bounds (0, -12, 11, 12),
//     every byte within 1 of the exact coverage; Noto Sans CJK's U+6F22 at
//     32 / 1000: total coverage within 2% of 87777 (font-rs flattening by
//     chords differs slightly); space (glyph 737) has no outline
//     (-ENOENT), glyph 5000 does not exist (-EINVAL);
//   - composites: 'eacute' (glyph 263 = 'e' + 'acutecomb' offset
//     (206, -2)) decodes to the 35 points of getCoordinates with contour
//     ends 23, 30, 34 and the record's box (44, -12, 517, 724) (no
//     embedded font has a nested composite);
//   - subpixel: 'I' (66) at 16 / 1000 in R, G, B order: bounds (0, -12,
//     4, 12) and every byte within 1 of the exact subpixel coverage
//     filtered by FreeType's {8, 77, 86, 77, 8} / 256; in B, G, R order
//     each pixel's bytes are the R, G, B ones reversed;
//   - cache: a second lookup of a glyph returns the same cached outline.
// Returns 0 or the number of the first failed check.
module {
  llvm.mlir.global internal constant @a_exact(dense<[0, 0, 0, 0, 60, 92, 31, 0, 0, 0, 0, 0, 0, 0, 2, 226, 253, 148, 0, 0, 0, 0, 0, 0, 0, 65, 254, 140, 235, 5, 0, 0, 0, 0, 0, 0, 157, 197, 25, 252, 77, 0, 0, 0, 0, 0, 9, 240, 109, 0, 189, 169, 0, 0, 0, 0, 0, 86, 252, 25, 0, 101, 246, 15, 0, 0, 0, 0, 178, 189, 0, 0, 19, 250, 98, 0, 0, 0, 20, 250, 201, 147, 147, 147, 234, 190, 0, 0, 0, 107, 250, 196, 196, 196, 196, 210, 253, 29, 0, 0, 199, 179, 0, 0, 0, 0, 13, 246, 119, 0, 36, 254, 90, 0, 0, 0, 0, 0, 169, 211, 0, 127, 244, 11, 0, 0, 0, 0, 0, 79, 255, 48]> : tensor<132xi16>) {alignment = 16 : i64} : !llvm.array<132 x i16>
  llvm.mlir.global internal constant @i_lcd(dense<[0, 0, 2, 19, 48, 77, 89, 76, 47, 18, 2, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0, 0, 0, 5, 53, 135, 215, 248, 212, 131, 50, 4, 0]> : tensor<144xi16>) {alignment = 16 : i64} : !llvm.array<144 x i16>
  llvm.mlir.global internal constant @e_coords(dense<[287, -12, 212, -12, 103, 56, 44, 181, 44, 265, 44, 349, 103, 473, 210, 542, 283, 542, 352, 542, 458, 477, 517, 353, 517, 264, 517, 239, 132, 239, 137, 154, 218, 68, 287, 68, 339, 68, 406, 117, 419, 157, 509, 150, 488, 79, 371, -12, 132, 313, 425, 313, 419, 390, 342, 462, 283, 462, 222, 462, 143, 387, 250, 596, 316, 724, 410, 724, 320, 596]> : tensor<70xi16>) {alignment = 16 : i64} : !llvm.array<70 x i16>
  llvm.mlir.global internal constant @e_flags(dense<[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1]> : tensor<35xi8>) {alignment = 16 : i64} : !llvm.array<35 x i8>
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @font_glyph_index(!llvm.ptr, i64) -> i64
  func.func private @go_outline_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @go_outline_release(i64, !llvm.ptr)
  func.func private @go_bounds(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @go_raster(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @at(%b: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Bounds (b) and a fresh mask of outline o at num / den in format lcd,
  // or null when it has no pixels.
  func.func private @raster(%o: !llvm.ptr, %num: i64, %den: i64, %lcd: i64, %b: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rc = func.call @go_bounds(%o, %num, %den, %lcd, %c0, %b) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^draw, ^none
  ^draw:
    %w = func.call @at(%b, %c2) : (!llvm.ptr, i64) -> i64
    %h = func.call @at(%b, %c3) : (!llvm.ptr, i64) -> i64
    %sub = arith.cmpi ne, %lcd, %c0 : i64
    %k = arith.select %sub, %c3, %c1 : i64
    %stride = arith.muli %w, %k : i64
    %n = arith.muli %stride, %h : i64
    %na = arith.addi %n, %c4 : i64
    %nab = arith.muli %na, %c4 : i64
    %m = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %acc = llvm.call @alloc(%nab) : (i64) -> !llvm.ptr
    func.call @go_raster(%o, %num, %den, %lcd, %c0, %b, %m, %stride, %acc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    return %m : !llvm.ptr
  ^none:
    return %null : !llvm.ptr
  }

  // Bytes of m[0..n) differing by more than 1 from the i16 table want.
  func.func private @diffs(%m: !llvm.ptr, %want: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %m[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v8 = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      %wp = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %w16 = llvm.load %wp : !llvm.ptr -> i16
      %w = arith.extsi %w16 : i16 to i64
      %d0 = arith.subi %v, %w : i64
      %d = math.absi %d0 : i64
      %bad = arith.cmpi sgt, %d, %c1 : i64
      %bi = arith.extui %bad : i1 to i64
      %t = arith.addi %s, %bi : i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  // Sum of the n bytes of m.
  func.func private @sum(%m: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %m[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v8 = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      %t = arith.addi %s, %v : i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  // Points of o differing from the n (x, y) i16 pairs at want.
  func.func private @pt_diffs(%o: !llvm.ptr, %want: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pts = layout.load %o, @glyph_outline::@pts : !llvm.ptr -> !llvm.ptr
    %n2 = arith.muli %n, %c2 : i64
    %r = scf.for %i = %c0 to %n2 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %pts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %v = llvm.load %p : !llvm.ptr -> f32
      %vi = arith.fptosi %v : f32 to i64
      %wp = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %w16 = llvm.load %wp : !llvm.ptr -> i16
      %w = arith.extsi %w16 : i16 to i64
      %wf = arith.sitofp %w : i64 to f32
      %ne = arith.cmpf une, %v, %wf : f32
      %bi = arith.extui %ne : i1 to i64
      %t = arith.addi %s, %bi : i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  func.func private @end_at(%o: !llvm.ptr, %i: i64) -> i64 {
    %e = layout.load %o, @glyph_outline::@ends : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %e[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  // Releases an outline go_outline_get returned (slot >= -1); a failed
  // get (slot < -1) holds nothing.
  func.func private @release_slot(%s: i64, %o: !llvm.ptr) {
    %cm1 = arith.constant -1 : i64
    %got = arith.cmpi sge, %s, %cm1 : i64
    scf.if %got {
      func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    }
    return
  }
  // release_slot of the outline a get with slot s stored in *op.
  func.func private @release_got(%s: i64, %op: !llvm.ptr) {
    %cm1 = arith.constant -1 : i64
    %got = arith.cmpi sge, %s, %cm1 : i64
    scf.if %got {
      %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
      func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    }
    return
  }

  func.func @test_glyphoutline_raster() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c132 = arith.constant 132 : i64
    %cm12 = arith.constant -12 : i64
    %u1000 = arith.constant 1000 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %f0 = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %cjk = layout.constant @FONT_NOTO_CJK
    %f1 = func.call @font_get(%cjk) : (i64) -> !llvm.ptr
    // 'A' at 16 px per em; without its outline or mask the checks that
    // need them fail (1, then 2).
    %sa = func.call @go_outline_get(%f0, %c1, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ga = arith.cmpi sge, %sa, %cm1 : i64
    cf.cond_br %ga, ^a, ^done(%c1 : i64)
  ^a:
    %oa = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %ma = func.call @raster(%oa, %c16, %u1000, %c0, %b) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %mak = llvm.icmp "ne" %ma, %null : !llvm.ptr
    cf.cond_br %mak, ^amask, ^release(%sa, %oa, %c2 : i64, !llvm.ptr, i64)
  ^amask:
    %bl = func.call @at(%b, %c0) : (!llvm.ptr, i64) -> i64
    %bt = func.call @at(%b, %c1) : (!llvm.ptr, i64) -> i64
    %bw = func.call @at(%b, %c2) : (!llvm.ptr, i64) -> i64
    %bh = func.call @at(%b, %c3) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%c0, %bl, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %bt, %cm12, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %bw, %c11, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %bh, %c12, %c5) : (i64, i64, i64, i64) -> i64
    %ax = llvm.mlir.addressof @a_exact : !llvm.ptr
    %da = func.call @diffs(%ma, %ax, %c132) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %da, %c0, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%ma) : (!llvm.ptr) -> ()
    func.call @go_outline_release(%sa, %oa) : (i64, !llvm.ptr) -> ()
    // U+6F22 in Noto Sans CJK at 32 px per em (check 7 needs its outline and mask).
    %han = arith.constant 0x6F22 : i64
    %gh = func.call @font_glyph_index(%f1, %han) : (!llvm.ptr, i64) -> i64
    %sh = func.call @go_outline_get(%f1, %gh, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %gk = arith.cmpi sge, %sh, %cm1 : i64
    %e7g = func.call @t_expect(%e6, %gk, %c7) : (i64, i1, i64) -> i64
    cf.cond_br %gk, ^h, ^done(%e7g : i64)
  ^h:
    %oh = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %mh = func.call @raster(%oh, %c32, %u1000, %c0, %b) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %mhk = llvm.icmp "ne" %mh, %null : !llvm.ptr
    %e7m = func.call @t_expect(%e6, %mhk, %c7) : (i64, i1, i64) -> i64
    cf.cond_br %mhk, ^hmask, ^release(%sh, %oh, %e7m : i64, !llvm.ptr, i64)
  ^hmask:
    %hw = func.call @at(%b, %c2) : (!llvm.ptr, i64) -> i64
    %hh = func.call @at(%b, %c3) : (!llvm.ptr, i64) -> i64
    %hn = arith.muli %hw, %hh : i64
    %hs = func.call @sum(%mh, %hn) : (!llvm.ptr, i64) -> i64
    %want = arith.constant 87777 : i64
    %c50 = arith.constant 50 : i64
    %dd0 = arith.subi %hs, %want : i64
    %dd = math.absi %dd0 : i64
    %tol = arith.divsi %want, %c50 : i64
    %near = arith.cmpi sle, %dd, %tol : i64
    %e7 = func.call @t_expect(%e6, %near, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%mh) : (!llvm.ptr) -> ()
    func.call @go_outline_release(%sh, %oh) : (i64, !llvm.ptr) -> ()
    // No outline / no glyph (a get that unexpectedly succeeds is released).
    %g737 = arith.constant 737 : i64
    %ss = func.call @go_outline_get(%f0, %g737, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @release_got(%ss, %op) : (i64, !llvm.ptr) -> ()
    %g5000 = arith.constant 5000 : i64
    %sn = func.call @go_outline_get(%f0, %g5000, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @release_got(%sn, %op) : (i64, !llvm.ptr) -> ()
    %e8 = func.call @t_expect_eq(%e7, %ss, %enoent, %c8) : (i64, i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect_eq(%e8, %sn, %einval, %c9) : (i64, i64, i64, i64) -> i64
    cf.br ^done(%e9 : i64)
  ^release(%rs: i64, %ro: !llvm.ptr, %rcode: i64):
    func.call @go_outline_release(%rs, %ro) : (i64, !llvm.ptr) -> ()
    cf.br ^done(%rcode : i64)
  ^done(%r: i64):
    return %r : i64
  }

  func.func @test_glyphoutline_composite() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c23 = arith.constant 23 : i64
    %c30 = arith.constant 30 : i64
    %c34 = arith.constant 34 : i64
    %c35 = arith.constant 35 : i64
    %cm1 = arith.constant -1 : i64
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %f0 = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %ge = arith.constant 263 : i64
    %se = func.call @go_outline_get(%f0, %ge, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %se, %cm1 : i64
    %e1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %ok, ^eacute, ^done(%e1 : i64)
  ^eacute:
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %np = layout.load %o, @glyph_outline::@npts : !llvm.ptr -> i64
    %nc = layout.load %o, @glyph_outline::@ncont : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %np, %c35, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %nc, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %x0 = func.call @end_at(%o, %c0) : (!llvm.ptr, i64) -> i64
    %x1 = func.call @end_at(%o, %c1) : (!llvm.ptr, i64) -> i64
    %x2 = func.call @end_at(%o, %c2) : (!llvm.ptr, i64) -> i64
    %k0 = arith.cmpi eq, %x0, %c23 : i64
    %k1 = arith.cmpi eq, %x1, %c30 : i64
    %k2 = arith.cmpi eq, %x2, %c34 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %kends = arith.andi %k01, %k2 : i1
    %e4 = func.call @t_expect(%e3, %kends, %c4) : (i64, i1, i64) -> i64
    %ec = llvm.mlir.addressof @e_coords : !llvm.ptr
    %dp = func.call @pt_diffs(%o, %ec, %c35) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %dp, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %ef = llvm.mlir.addressof @e_flags : !llvm.ptr
    %fl = layout.load %o, @glyph_outline::@flags : !llvm.ptr -> !llvm.ptr
    %fd = scf.for %i = %c0 to %c35 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %a = llvm.getelementptr %fl[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.getelementptr %ef[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %av = llvm.load %a : !llvm.ptr -> i8
      %bv = llvm.load %b : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %av, %bv : i8
      %ni = arith.extui %ne : i1 to i64
      %t = arith.addi %s, %ni : i64
      scf.yield %t : i64
    }
    %e6 = func.call @t_expect_eq(%e5, %fd, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %xmin = layout.load %o, @glyph_outline::@xmin : !llvm.ptr -> i64
    %ymin = layout.load %o, @glyph_outline::@ymin : !llvm.ptr -> i64
    %xmax = layout.load %o, @glyph_outline::@xmax : !llvm.ptr -> i64
    %ymax = layout.load %o, @glyph_outline::@ymax : !llvm.ptr -> i64
    %v113 = arith.constant 44 : i64
    %vm29 = arith.constant -12 : i64
    %v1151 = arith.constant 517 : i64
    %v1638 = arith.constant 724 : i64
    %b0 = arith.cmpi eq, %xmin, %v113 : i64
    %b1 = arith.cmpi eq, %ymin, %vm29 : i64
    %b2 = arith.cmpi eq, %xmax, %v1151 : i64
    %b3 = arith.cmpi eq, %ymax, %v1638 : i64
    %b01 = arith.andi %b0, %b1 : i1
    %b23 = arith.andi %b2, %b3 : i1
    %box = arith.andi %b01, %b23 : i1
    %e7 = func.call @t_expect(%e6, %box, %c7) : (i64, i1, i64) -> i64
    func.call @go_outline_release(%se, %o) : (i64, !llvm.ptr) -> ()
    cf.br ^done(%e7 : i64)
  ^done(%r: i64):
    return %r : i64
  }

  func.func @test_glyphoutline_lcd() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c66 = arith.constant 66 : i64
    %c144 = arith.constant 144 : i64
    %cm12 = arith.constant -12 : i64
    %u1000 = arith.constant 1000 : i64
    %b = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %f0 = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %cm1 = arith.constant -1 : i64
    // Without the outline or its masks the first check fails.
    %s = func.call @go_outline_get(%f0, %c66, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %got = arith.cmpi sge, %s, %cm1 : i64
    cf.cond_br %got, ^outline, ^fail
  ^fail:
    return %c1 : i64
  ^outline:
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %mr = func.call @raster(%o, %c16, %u1000, %c1, %b) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %mb = func.call @raster(%o, %c16, %u1000, %c2, %b) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %kr = llvm.icmp "ne" %mr, %null : !llvm.ptr
    %kb = llvm.icmp "ne" %mb, %null : !llvm.ptr
    %both = arith.andi %kr, %kb : i1
    cf.cond_br %both, ^masks, ^nomask
  ^nomask:
    scf.if %kr {
      llvm.call @free(%mr) : (!llvm.ptr) -> ()
    }
    scf.if %kb {
      llvm.call @free(%mb) : (!llvm.ptr) -> ()
    }
    func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    return %c1 : i64
  ^masks:
    %bl = func.call @at(%b, %c0) : (!llvm.ptr, i64) -> i64
    %bt = func.call @at(%b, %c1) : (!llvm.ptr, i64) -> i64
    %bw = func.call @at(%b, %c2) : (!llvm.ptr, i64) -> i64
    %bh = func.call @at(%b, %c3) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %bl, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %bt, %cm12, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %bw, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %bh, %c12, %c4) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @i_lcd : !llvm.ptr
    %d = func.call @diffs(%mr, %want, %c144) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %d, %c0, %c5) : (i64, i64, i64, i64) -> i64
    // B, G, R order (%mb, rastered above with the same bounds).
    %c48 = arith.constant 48 : i64
    %sw = scf.for %p = %c0 to %c48 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p3 = arith.muli %p, %c3 : i64
      %t = scf.for %ch = %c0 to %c3 step %c1 iter_args(%a2 = %acc) -> (i64) : i64 {
        %i = arith.addi %p3, %ch : i64
        %rch = arith.subi %c2, %ch : i64
        %j = arith.addi %p3, %rch : i64
        %pa = llvm.getelementptr %mr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %mb[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %va = llvm.load %pa : !llvm.ptr -> i8
        %vb = llvm.load %pb : !llvm.ptr -> i8
        %ne = arith.cmpi ne, %va, %vb : i8
        %ni = arith.extui %ne : i1 to i64
        %a3 = arith.addi %a2, %ni : i64
        scf.yield %a3 : i64
      }
      scf.yield %t : i64
    }
    %e6 = func.call @t_expect_eq(%e5, %sw, %c0, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%mr) : (!llvm.ptr) -> ()
    llvm.call @free(%mb) : (!llvm.ptr) -> ()
    func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    return %e6 : i64
  }

  func.func @test_glyphoutline_cache() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %g = arith.constant 846 : i64
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %f0 = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    llvm.store %null, %op : !llvm.ptr, !llvm.ptr
    %s1 = func.call @go_outline_get(%f0, %g, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %o1 = llvm.load %op : !llvm.ptr -> !llvm.ptr
    llvm.store %null, %op : !llvm.ptr, !llvm.ptr
    %s2 = func.call @go_outline_get(%f0, %g, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %o2 = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %k1 = arith.cmpi sge, %s1, %c0 : i64
    %e1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %s2, %s1, %c2) : (i64, i64, i64, i64) -> i64
    %same = llvm.icmp "eq" %o1, %o2 : !llvm.ptr
    %e3 = func.call @t_expect(%e2, %same, %c3) : (i64, i1, i64) -> i64
    func.call @release_slot(%s1, %o1) : (i64, !llvm.ptr) -> ()
    func.call @release_slot(%s2, %o2) : (i64, !llvm.ptr) -> ()
    return %e3 : i64
  }
}
