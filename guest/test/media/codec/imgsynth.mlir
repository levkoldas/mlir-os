// Deterministic synthetic test images for the image encoder tests
// (pngenc_test, jpegenc_test, gifenc_test, qoienc_test, bmpenc_test,
// imgenc_host_test, apps/cmd_encode_test).
//
//   t_img_synth(px, w, h, kind)  fills w * h words 0xAARRGGBB:
//     red ramp along x, green ramp along y, blue along x + y, plus xorshift
//     noise in -12..12 (seeded with kind), dark vertical strokes (text-like
//     edges) in rows 8..19 and a light bar in rows 30..33.  kind 0 opaque
//     colour; 1 alpha ramp along x; 2 opaque grey (r = g = b); 3 grey with
//     an alpha ramp along y; 4 five flat colours in diagonal bands; 5 three
//     flat colours with every pixel where (x + y) mod 11 = 0 fully
//     transparent black; 6 like 0 but shifted by w / 8 along x (a second
//     animation frame); 7 like 0 without the noise (smooth, for PSNR
//     bounds of lossy codecs).
// O(w * h).
module {
  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %t1 = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %t1 : i64
    %t2 = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %t2 : i64
    %t3 = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %t3 : i64
    return %x3 : i64
  }
  func.func private @clamp(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %a = arith.maxsi %v, %c0 : i64
    %b = arith.minsi %a, %c255 : i64
    return %b : i64
  }
  // Flat palette colour k of kind 4 (5 colours) or 5 (3 colours).
  func.func private @flat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %red = arith.constant 16711680 : i64
    %blue = arith.constant 255 : i64
    %green = arith.constant 51200 : i64
    %dark = arith.constant 1315860 : i64
    %white = arith.constant 16777215 : i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %is2 = arith.cmpi eq, %k, %c2 : i64
    %is3 = arith.cmpi eq, %k, %c3 : i64
    %v3 = arith.select %is3, %dark, %white : i64
    %v2 = arith.select %is2, %green, %v3 : i64
    %v1 = arith.select %is1, %blue, %v2 : i64
    %v0 = arith.select %is0, %red, %v1 : i64
    return %v0 : i64
  }

  func.func @t_img_synth(%px: !llvm.ptr, %w: i64, %h: i64, %kind: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c30 = arith.constant 30 : i64
    %c34 = arith.constant 34 : i64
    %c33 = arith.constant 33 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c90 = arith.constant 90 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c240 = arith.constant 240 : i64
    %c250 = arith.constant 250 : i64
    %seed0 = arith.constant 2463534242 : i64
    %wm1 = arith.subi %w, %c1 : i64
    %hm1 = arith.subi %h, %c1 : i64
    %wd = arith.maxui %wm1, %c1 : i64
    %hd = arith.maxui %hm1, %c1 : i64
    %wh = arith.addi %w, %h : i64
    %shift = arith.divui %w, %c8 : i64
    %is6 = arith.cmpi eq, %kind, %c6 : i64
    %off = arith.select %is6, %shift, %c0 : i64
    %ks = arith.muli %kind, %c7 : i64
    %seed = arith.addi %seed0, %ks : i64
    %u = scf.for %y = %c0 to %h step %c1 iter_args(%rs = %seed) -> (i64) : i64 {
      %r2 = scf.for %x = %c0 to %w step %c1 iter_args(%s = %rs) -> (i64) : i64 {
        %s1 = func.call @xs(%s) : (i64) -> i64
        %sx = arith.addi %x, %off : i64
        %r0 = arith.muli %sx, %c255 : i64
        %r1 = arith.divui %r0, %wd : i64
        %g0 = arith.muli %y, %c255 : i64
        %g1 = arith.divui %g0, %hd : i64
        %xy = arith.addi %sx, %y : i64
        %b0 = arith.muli %xy, %c128 : i64
        %b1 = arith.divui %b0, %wh : i64
        %b2 = arith.addi %b1, %c64 : i64
        %nr = arith.shrui %s1, %c40 : i64
        %nm = arith.remui %nr, %c25 : i64
        %n0 = arith.subi %nm, %c12 : i64
        %smooth = arith.cmpi eq, %kind, %c7 : i64
        %n = arith.select %smooth, %c0, %n0 : i64
        %rn = arith.addi %r1, %n : i64
        %gn = arith.subi %g1, %n : i64
        %n2 = arith.divsi %n, %c2 : i64
        %bn = arith.addi %b2, %n2 : i64
        %r = func.call @clamp(%rn) : (i64) -> i64
        %g = func.call @clamp(%gn) : (i64) -> i64
        %b = func.call @clamp(%bn) : (i64) -> i64
        // Strokes and bar.
        %y8 = arith.cmpi uge, %y, %c8 : i64
        %y20 = arith.cmpi ult, %y, %c20 : i64
        %x3 = arith.divui %x, %c3 : i64
        %x34 = arith.remui %x3, %c4 : i64
        %col0 = arith.cmpi eq, %x34, %c0 : i64
        %x80 = arith.cmpi ult, %x, %c80 : i64
        %st0 = arith.andi %y8, %y20 : i1
        %st1 = arith.andi %col0, %x80 : i1
        %stroke = arith.andi %st0, %st1 : i1
        %y30 = arith.cmpi uge, %y, %c30 : i64
        %y34 = arith.cmpi ult, %y, %c34 : i64
        %x10 = arith.cmpi ugt, %x, %c10 : i64
        %x90 = arith.cmpi ult, %x, %c90 : i64
        %ba0 = arith.andi %y30, %y34 : i1
        %ba1 = arith.andi %x10, %x90 : i1
        %bar = arith.andi %ba0, %ba1 : i1
        %c10b = arith.constant 10 : i64
        %rs1 = arith.select %stroke, %c10b, %r : i64
        %gs1 = arith.select %stroke, %c10b, %g : i64
        %bs1 = arith.select %stroke, %c10b, %b : i64
        %rr = arith.select %bar, %c250, %rs1 : i64
        %gg = arith.select %bar, %c250, %gs1 : i64
        %bb = arith.select %bar, %c240, %bs1 : i64
        // Grey variants: (3r + 6g + b) / 10.
        %r3 = arith.muli %rr, %c3 : i64
        %g6 = arith.muli %gg, %c6 : i64
        %sum0 = arith.addi %r3, %g6 : i64
        %sum = arith.addi %sum0, %bb : i64
        %grey = arith.divui %sum, %c10 : i64
        %isgrey2 = arith.cmpi eq, %kind, %c2 : i64
        %isgrey3 = arith.cmpi eq, %kind, %c3 : i64
        %isgrey = arith.ori %isgrey2, %isgrey3 : i1
        %fr = arith.select %isgrey, %grey, %rr : i64
        %fg = arith.select %isgrey, %grey, %gg : i64
        %fb = arith.select %isgrey, %grey, %bb : i64
        %rs16 = arith.shli %fr, %c16 : i64
        %gs8 = arith.shli %fg, %c8 : i64
        %rgb0 = arith.ori %rs16, %gs8 : i64
        %rgb = arith.ori %rgb0, %fb : i64
        // Alpha.
        %ax0 = arith.muli %x, %c255 : i64
        %ax = arith.divui %ax0, %wd : i64
        %is1 = arith.cmpi eq, %kind, %c1 : i64
        %a1 = arith.select %is1, %ax, %c255 : i64
        %a3 = arith.select %isgrey3, %g1, %a1 : i64
        // Flat kinds.
        %x7 = arith.divui %x, %c7 : i64
        %y5 = arith.divui %y, %c5 : i64
        %band = arith.addi %x7, %y5 : i64
        %k5 = arith.remui %band, %c5 : i64
        %k3 = arith.remui %band, %c3 : i64
        %f5 = func.call @flat(%k5) : (i64) -> i64
        %f3 = func.call @flat(%k3) : (i64) -> i64
        %is4 = arith.cmpi eq, %kind, %c4 : i64
        %is5 = arith.cmpi eq, %kind, %c5 : i64
        %d11 = arith.remui %xy, %c11 : i64
        %hole0 = arith.cmpi eq, %d11, %c0 : i64
        %hole = arith.andi %hole0, %is5 : i1
        %c1b = arith.select %is4, %f5, %rgb : i64
        %c2b = arith.select %is5, %f3, %c1b : i64
        %c3b = arith.select %hole, %c0, %c2b : i64
        %a4 = arith.select %hole, %c0, %a3 : i64
        %as = arith.shli %a4, %c24 : i64
        %word = arith.ori %as, %c3b : i64
        %row = arith.muli %y, %w : i64
        %i = arith.addi %row, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %wv = arith.trunci %word : i64 to i32
        llvm.store %wv, %p : i32, !llvm.ptr
        scf.yield %s1 : i64
      }
      scf.yield %r2 : i64
    }
    return
  }
}
