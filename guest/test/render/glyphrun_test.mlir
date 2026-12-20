// render/glyphrun glyph_visit with Geist (font 0): 'A' (glyph 1) at 16 px
// per em with its pen at (2, 14), drawn through the canvas callback
// glyph_blend on a black 32 x 32 canvas, equals the 'A' mask (go_raster
// of the same outline, 16 / 1000) composited by canvas_fill_mask at
// (2 + left, 14 + top) on a second canvas, pixel for pixel; with the clip
// x < 6 the columns left of 6 match the reference and every other pixel
// stays black; a pen far outside the clip calls nothing.  A recording
// callback sees the atlas key 1 | 16 << 18 | 1000 << 40 | font id << 56,
// the mask's size and (2 + left, 14 + top), once.
// test_glyph_visit_phase: the pen at 2.75 px (x4 = 11) is pixel 2 with
// phase 3: the callback gets the key with phase 3 << 16, the position
// (2 + left, 14 + top) of go_bounds with phase 3 (left 1: the box starts
// at 20 units = 0.32 px, shifted by 0.75 px to 1.07 px) and the mask of
// go_raster with phase 3, which differs from the phase 0 mask.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_clip(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @font_get(i64) -> !llvm.ptr
  func.func private @glyph_visit(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @glyph_key(!llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @glyph_blend(!llvm.ptr, i64, !llvm.ptr, i64, i64)
  func.func private @go_outline_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @go_outline_release(i64, !llvm.ptr)
  func.func private @go_bounds(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @go_raster(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // A black 32 x 32 canvas in c; returns its pixels.
  func.func private @mk(%c: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %n = arith.constant 4096 : i64
    %black = arith.constant 0xFF000000 : i64
    %px = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%c, %px, %c32, %c32, %c128) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%c, %c0, %c0, %c32, %c32, %black) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return %px : !llvm.ptr
  }

  // Pixels of a differing from b among columns [x0, x1), plus pixels of
  // a outside those columns that are not black.
  func.func private @diff(%a: !llvm.ptr, %b: !llvm.ptr, %x0: i64, %x1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %black = arith.constant -16777216 : i32
    %true = arith.constant true
    %n = scf.for %y = %c0 to %c32 step %c1 iter_args(%a0 = %c0) -> (i64) : i64 {
      %r = scf.for %x = %c0 to %c32 step %c1 iter_args(%a1 = %a0) -> (i64) : i64 {
        %y32 = arith.muli %y, %c32 : i64
        %i = arith.addi %y32, %x : i64
        %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %va = llvm.load %pa : !llvm.ptr -> i32
        %vb = llvm.load %pb : !llvm.ptr -> i32
        %k1 = arith.cmpi sge, %x, %x0 : i64
        %k2 = arith.cmpi slt, %x, %x1 : i64
        %in = arith.andi %k1, %k2 : i1
        %want = arith.select %in, %vb, %black : i32
        %ne = arith.cmpi ne, %va, %want : i32
        %ni = arith.extui %ne : i1 to i64
        %s = arith.addi %a1, %ni : i64
        scf.yield %s : i64
      }
      scf.yield %r : i64
    }
    return %n : i64
  }

  // Glyph g at pen (x, base) drawn into canvas cv within its clip.
  func.func private @draw(%cv: !llvm.ptr, %f: !llvm.ptr, %g: i64, %size: i64, %x: i64, %base: i64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %csz = layout.size @glyph_blend_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %clip = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    layout.store %cv, %ctx, @glyph_blend_ctx::@canvas : !llvm.ptr, !llvm.ptr
    layout.store %color, %ctx, @glyph_blend_ctx::@color : i64, !llvm.ptr
    layout.store %c0, %ctx, @glyph_blend_ctx::@format : i64, !llvm.ptr
    %x0 = layout.load %cv, @canvas::@clip_x0 : !llvm.ptr -> i64
    %y0 = layout.load %cv, @canvas::@clip_y0 : !llvm.ptr -> i64
    %x1 = layout.load %cv, @canvas::@clip_x1 : !llvm.ptr -> i64
    %y1 = layout.load %cv, @canvas::@clip_y1 : !llvm.ptr -> i64
    %q1 = llvm.getelementptr %clip[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %clip[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %clip[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %x0, %clip : i64, !llvm.ptr
    llvm.store %y0, %q1 : i64, !llvm.ptr
    llvm.store %x1, %q2 : i64, !llvm.ptr
    llvm.store %y1, %q3 : i64, !llvm.ptr
    %fn = work.fn_addr @glyph_blend
    %c4 = arith.constant 4 : i64
    %x4 = arith.muli %x, %c4 : i64
    %r = func.call @glyph_visit(%f, %g, %size, %x4, %base, %clip, %c0, %fn, %ctx) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Recording callback: rec = {calls, key, dx, dy, w, h}.
  func.func @glyphrun_test_record(%rec: !llvm.ptr, %key: i64, %m: !llvm.ptr, %x: i64, %y: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %n = llvm.load %rec : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %rec : i64, !llvm.ptr
    %w = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
    %h = layout.load %m, @glyph_mask::@h : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %rec[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %rec[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %key, %p1 : i64, !llvm.ptr
    llvm.store %x, %p2 : i64, !llvm.ptr
    llvm.store %y, %p3 : i64, !llvm.ptr
    llvm.store %w, %p4 : i64, !llvm.ptr
    llvm.store %h, %p5 : i64, !llvm.ptr
    return
  }

  func.func @test_glyph_visit() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %ga = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %u1000 = arith.constant 1000 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %cvsz = layout.size @canvas
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %c6r = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %null0 = llvm.mlir.zero : !llvm.ptr
    %ref = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cc = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cn = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rec = llvm.alloca %c6r x i64 : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %b = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %null0, %op : !llvm.ptr, !llvm.ptr
    // Reference: the mask composited directly.  Without the outline or
    // its box there is no reference: check 1 fails.
    %s = func.call @go_outline_get(%f, %ga, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %got = arith.cmpi sge, %s, %cm1 : i64
    cf.cond_br %got, ^bounds, ^fail1
  ^fail1:
    return %c1 : i64
  ^bounds:
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %rc = func.call @go_bounds(%o, %c16, %u1000, %c0, %c0, %b) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %boxed = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %boxed, ^ref, ^nobox
  ^nobox:
    func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    return %c1 : i64
  ^ref:
    %rpx = func.call @mk(%ref) : (!llvm.ptr) -> !llvm.ptr
    %p1 = llvm.getelementptr %b[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %left = llvm.load %b : !llvm.ptr -> i64
    %top = llvm.load %p1 : !llvm.ptr -> i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %n4 = arith.addi %n, %c4 : i64
    %nb = arith.muli %n4, %c4 : i64
    %mask = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %acc = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @go_raster(%o, %c16, %u1000, %c0, %c0, %b, %mask, %w, %acc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %mx = arith.addi %c2, %left : i64
    %my = arith.addi %c14, %top : i64
    llvm.call @canvas_fill_mask(%ref, %mask, %w, %w, %h, %mx, %my, %white) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    // glyph_visit through glyph_blend.
    %cpx = func.call @mk(%cv) : (!llvm.ptr) -> !llvm.ptr
    %v1 = func.call @draw(%cv, %f, %ga, %c16, %c2, %c14, %white) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d1 = func.call @diff(%cpx, %rpx, %c0, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %rc, %c0 : i64
    %vok = arith.cmpi eq, %v1, %c0 : i64
    %ok = arith.andi %ok0, %vok : i1
    %e1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %d1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Clipped to x < 6.
    %ccpx = func.call @mk(%cc) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @canvas_clip(%cc, %c0, %c0, %c6, %c32) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v2 = func.call @draw(%cc, %f, %ga, %c16, %c2, %c14, %white) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d2 = func.call @diff(%ccpx, %rpx, %c0, %c6) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %d2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // Outside the clip entirely.
    %cnpx = func.call @mk(%cn) : (!llvm.ptr) -> !llvm.ptr
    %v3 = func.call @draw(%cn, %f, %ga, %c16, %c100, %c14, %white) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d3 = func.call @diff(%cnpx, %rpx, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %d3, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // The callback contract: one call with the atlas key, the mask's size
    // and the device position of its pixel (0, 0); no clip.
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %c0, %rec : i64, !llvm.ptr
    %fn = work.fn_addr @glyphrun_test_record
    %c8x = arith.constant 8 : i64
    %v4 = func.call @glyph_visit(%f, %ga, %c16, %c8x, %c14, %null, %c0, %fn, %rec) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %v4, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %calls = llvm.load %rec : !llvm.ptr -> i64
    %e6 = func.call @t_expect_eq(%e5, %calls, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %id = layout.load %f, @font::@id : !llvm.ptr -> i64
    %c18 = arith.constant 18 : i64
    %ks = arith.shli %c16, %c18 : i64
    %kd = arith.shli %u1000, %c40 : i64
    %ki = arith.shli %id, %c56 : i64
    %k0 = arith.ori %ga, %ks : i64
    %k1 = arith.ori %k0, %kd : i64
    %want = arith.ori %k1, %ki : i64
    %r1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r3 = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r4 = llvm.getelementptr %rec[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r5 = llvm.getelementptr %rec[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %gkey = llvm.load %r1 : !llvm.ptr -> i64
    %gx = llvm.load %r2 : !llvm.ptr -> i64
    %gy = llvm.load %r3 : !llvm.ptr -> i64
    %gw = llvm.load %r4 : !llvm.ptr -> i64
    %gh = llvm.load %r5 : !llvm.ptr -> i64
    %e7 = func.call @t_expect_eq(%e6, %gkey, %want, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %gx, %mx, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %gy, %my, %c9) : (i64, i64, i64, i64) -> i64
    %wh = arith.muli %gw, %gh : i64
    %e10 = func.call @t_expect_eq(%e9, %wh, %n, %c10) : (i64, i64, i64, i64) -> i64
    func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    llvm.call @free(%mask) : (!llvm.ptr) -> ()
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    llvm.call @free(%rpx) : (!llvm.ptr) -> ()
    llvm.call @free(%cpx) : (!llvm.ptr) -> ()
    llvm.call @free(%ccpx) : (!llvm.ptr) -> ()
    llvm.call @free(%cnpx) : (!llvm.ptr) -> ()
    return %e10 : i64
  }

  func.func @test_glyph_visit_phase() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %ga = arith.constant 1 : i64
    %u1000 = arith.constant 1000 : i64
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %rec = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %rec_m = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %b0 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %b3 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %c0, %rec : i64, !llvm.ptr
    %fn = work.fn_addr @glyphrun_test_capture
    llvm.store %null, %rec_m : !llvm.ptr, !llvm.ptr
    %r1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %rec_m, %r1 : !llvm.ptr, !llvm.ptr
    %v = func.call @glyph_visit(%f, %ga, %c16, %c11, %c14, %null, %c0, %fn, %rec) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %v, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // The phase 0 and phase 3 boxes and masks.
    %s = func.call @go_outline_get(%f, %ga, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %got = arith.cmpi sge, %s, %cm1 : i64
    cf.cond_br %got, ^cmp, ^none
  ^none:
    return %c2 : i64
  ^cmp:
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %rb0 = func.call @go_bounds(%o, %c16, %u1000, %c0, %c0, %b0) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %rb3 = func.call @go_bounds(%o, %c16, %u1000, %c0, %c3, %b3) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %m0 = func.call @mask_of(%o, %c0, %b0) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %m3 = func.call @mask_of(%o, %c3, %b3) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %l3 = llvm.load %b3 : !llvm.ptr -> i64
    %q1 = llvm.getelementptr %b3[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %b3[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %b3[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %t3 = llvm.load %q1 : !llvm.ptr -> i64
    %w3 = llvm.load %q2 : !llvm.ptr -> i64
    %h3 = llvm.load %q3 : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %l3, %c1, %c3) : (i64, i64, i64, i64) -> i64
    // The callback: key with phase 3, position and the phase 3 mask.
    %want = func.call @glyph_key(%f, %ga, %c16, %u1000, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %k = llvm.load %r1 : !llvm.ptr -> i64
    %r2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r3 = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r4 = llvm.getelementptr %rec[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %gx = llvm.load %r2 : !llvm.ptr -> i64
    %gy = llvm.load %r3 : !llvm.ptr -> i64
    %same = llvm.load %r4 : !llvm.ptr -> i64
    %c16k = arith.constant 16 : i64
    %ph = arith.shrui %k, %c16k : i64
    %ph3 = arith.andi %ph, %c3 : i64
    %e3 = func.call @t_expect_eq(%e2, %k, %want, %c4) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %ph3, %c3, %c5) : (i64, i64, i64, i64) -> i64
    %wx = arith.addi %c2, %l3 : i64
    %wy = arith.addi %c14, %t3 : i64
    %e5 = func.call @t_expect_eq(%e4, %gx, %wx, %c6) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %gy, %wy, %c7) : (i64, i64, i64, i64) -> i64
    // The callback compared the mask with the phase 3 one (rec[4] = 1).
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %e7 = func.call @t_expect_eq(%e6, %same, %c0, %c8) : (i64, i64, i64, i64) -> i64
    // Phase 3 is not phase 0 shifted by whole pixels: the masks differ.
    %q2b = llvm.getelementptr %b0[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3b = llvm.getelementptr %b0[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w0 = llvm.load %q2b : !llvm.ptr -> i64
    %h0 = llvm.load %q3b : !llvm.ptr -> i64
    %n0 = arith.muli %w0, %h0 : i64
    %n3 = arith.muli %w3, %h3 : i64
    %nmin = arith.minsi %n0, %n3 : i64
    %cmp = llvm.call @memcmp(%m0, %m3, %nmin) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %differ = arith.cmpi ne, %cmp, %z32 : i32
    %e8 = func.call @t_expect(%e7, %differ, %c9) : (i64, i1, i64) -> i64
    func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    llvm.call @free(%m0) : (!llvm.ptr) -> ()
    llvm.call @free(%m3) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  // The mask (w x h bytes) of outline o at 16 / 1000 with phase p, box b.
  func.func private @mask_of(%o: !llvm.ptr, %p: i64, %b: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %u1000 = arith.constant 1000 : i64
    %q2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w = llvm.load %q2 : !llvm.ptr -> i64
    %h = llvm.load %q3 : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %n4 = arith.addi %n, %c4 : i64
    %nb = arith.muli %n4, %c4 : i64
    %m = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %acc = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @go_raster(%o, %c16, %u1000, %c0, %p, %b, %m, %w, %acc) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    return %m : !llvm.ptr
  }

  // Capturing callback for test_glyph_visit_phase: rec = {calls, key, dx,
  // dy, mask differs from the phase 3 reference (count of bytes)}; the
  // reference is rebuilt here from the outline (go_raster, phase 3).
  func.func @glyphrun_test_capture(%rec: !llvm.ptr, %key: i64, %m: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %ga = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %u1000 = arith.constant 1000 : i64
    %n = llvm.load %rec : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %rec : i64, !llvm.ptr
    %p1 = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %rec[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %key, %p1 : i64, !llvm.ptr
    llvm.store %x, %p2 : i64, !llvm.ptr
    llvm.store %y, %p3 : i64, !llvm.ptr
    %f = func.call @font_get(%c0) : (i64) -> !llvm.ptr
    %op = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %b = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %s = func.call @go_outline_get(%f, %ga, %op) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
    %rc = func.call @go_bounds(%o, %c16, %u1000, %c0, %c3, %b) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ref = func.call @mask_of(%o, %c3, %b) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %q2 = llvm.getelementptr %b[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %b[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w = llvm.load %q2 : !llvm.ptr -> i64
    %h = llvm.load %q3 : !llvm.ptr -> i64
    %mw = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
    %mh = layout.load %m, @glyph_mask::@h : !llvm.ptr -> i64
    %ms = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
    %mp = layout.load %m, @glyph_mask::@px : !llvm.ptr -> !llvm.ptr
    %sw = arith.cmpi eq, %mw, %w : i64
    %sh = arith.cmpi eq, %mh, %h : i64
    %ss = arith.andi %sw, %sh : i1
    %d = scf.if %ss -> (i64) {
      %r = scf.for %yy = %c0 to %h step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %r2 = scf.for %xx = %c0 to %w step %c1 iter_args(%a2 = %acc) -> (i64) : i64 {
          %ro = arith.muli %yy, %ms : i64
          %io = arith.addi %ro, %xx : i64
          %rw = arith.muli %yy, %w : i64
          %ir = arith.addi %rw, %xx : i64
          %pa = llvm.getelementptr %mp[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pb = llvm.getelementptr %ref[%ir] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %va = llvm.load %pa : !llvm.ptr -> i8
          %vb = llvm.load %pb : !llvm.ptr -> i8
          %ne = arith.cmpi ne, %va, %vb : i8
          %ni = arith.extui %ne : i1 to i64
          %a3 = arith.addi %a2, %ni : i64
          scf.yield %a3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %cm1 : i64
    }
    llvm.store %d, %p4 : i64, !llvm.ptr
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    func.call @go_outline_release(%s, %o) : (i64, !llvm.ptr) -> ()
    return
  }
}
