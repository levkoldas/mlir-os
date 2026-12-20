// Canvas tests (guest/render/canvas.mlir): exact fills and clipping, the
// source-over and coverage arithmetic against the exact rounding formula,
// copies, the anti-aliased shapes (full inside, empty outside, coverage
// never increasing away from the shape, winding independence; triangle
// coverage sums equal to the pre-raster.mlir edge functions'), images at
// their own size and scaled bilinearly, and at an opacity (coverage: 0
// draws nothing, 128 of white over black is sRGB 188), anti-aliased
// clipped lines, the
// linear-light policy (a 50 % coverage of white over black is the linear
// midpoint, sRGB 188; every code survives a blend with itself: the decode
// and encode tables round-trip all 256 values) and LCD component-alpha
// masks.  Coverage tests draw white on a transparent canvas, where
// source-over stores the source at its effective alpha, so every channel
// is the coverage itself (over opaque black it would be the sRGB encoding
// of the coverage).  Failure codes name the first failing step.
// test_canvas_bands: on a 1000 x 700 canvas, a translucent fill_rect, a
// scaled translucent draw_image and a copy (render.blit) of 64-row bands
// run as parallel loops equal the same operations issued one row at a
// time through a one-row clip (each call a single band: the serial
// kernel).  Bench (best of 5 calls on the whole canvas):
//   bench: canvas_draw_image 970x650 us <t> fill_rect us <t> blit us <t>
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_clip(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @canvas_over(i64, i64) -> i64
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_circle(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @canvas_fill_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_triangle(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_mask_lcd(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_line(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_cb0("bench: canvas_draw_image 970x650 us \00")
  llvm.mlir.global internal constant @m_cb1(" fill_rect us \00")
  llvm.mlir.global internal constant @m_cb2(" blit us \00")
  llvm.mlir.global internal constant @m_cnl("\0A\00")
  llvm.mlir.global internal constant @img2x2(dense<[0xFF0000FF, 0x80000080, 0, 0xFFFFFFFF]> : tensor<4xi32>) {alignment = 16 : i64} : !llvm.array<4 x i32>
  llvm.mlir.global internal constant @img2x1(dense<[0xFF000000, 0xFFFFFFFF]> : tensor<2xi32>) {alignment = 16 : i64} : !llvm.array<2 x i32>

  // First failure wins: prev if set, else step when !ok.

  // Pixel (x, y) of canvas c, or -1 outside its surface.
  func.func private @pix(%c: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %w = layout.load %c, @canvas::@width : !llvm.ptr -> i64
    %h = layout.load %c, @canvas::@height : !llvm.ptr -> i64
    %a = arith.cmpi sge, %x, %c0 : i64
    %b = arith.cmpi slt, %x, %w : i64
    %d = arith.cmpi sge, %y, %c0 : i64
    %e = arith.cmpi slt, %y, %h : i64
    %ab = arith.andi %a, %b : i1
    %de = arith.andi %d, %e : i1
    %in = arith.andi %ab, %de : i1
    %r = scf.if %in -> (i64) {
      %px = layout.load %c, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
      %stride = layout.load %c, @canvas::@stride : !llvm.ptr -> i64
      %ro = arith.muli %y, %stride : i64
      %co = arith.muli %x, %c4 : i64
      %o = arith.addi %ro, %co : i64
      %p = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p : !llvm.ptr -> i32
      %v64 = arith.extui %v : i32 to i64
      scf.yield %v64 : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  // A w x h canvas over fresh zeroed pixels; returns the pixels.
  func.func private @mk(%c: !llvm.ptr, %w: i64, %h: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %stride = arith.muli %w, %c4 : i64
    %n = arith.muli %stride, %h : i64
    %px = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%c, %px, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return %px : !llvm.ptr
  }

  func.func private @px_is(%c: !llvm.ptr, %x: i64, %y: i64, %want: i64) -> i1 {
    %v = func.call @pix(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %r = arith.cmpi eq, %v, %want : i64
    return %r : i1
  }

  // Red channel: the coverage of white drawn on a transparent canvas.
  func.func private @red(%c: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %v = func.call @pix(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %s = arith.shrui %v, %c16 : i64
    %r = arith.andi %s, %c255 : i64
    return %r : i64
  }

  func.func private @black(%c: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %k = arith.constant 0xFF000000 : i64
    llvm.call @canvas_fill_rect(%c, %c0, %c0, %w, %h, %k) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // Every pixel of the w x h canvas transparent (0).
  func.func private @clear(%c: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i32
    %px = layout.load %c, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %stride = layout.load %c, @canvas::@stride : !llvm.ptr -> i64
    scf.for %y = %c0 to %h step %c1 : i64 {
      scf.for %x = %c0 to %w step %c1 : i64 {
        %ro = arith.muli %y, %stride : i64
        %co = arith.muli %x, %c4 : i64
        %o = arith.addi %ro, %co : i64
        %p = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %z, %p : i32, !llvm.ptr
      }
    }
    return
  }

  func.func @test_canvas_fill() -> i64 {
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
    %m1 = arith.constant -1 : i64
    %m5 = arith.constant -5 : i64
    %black = arith.constant 0xFF000000 : i64
    %col = arith.constant 0xFF112233 : i64
    %red = arith.constant 0xFFFF0000 : i64
    %green = arith.constant 0xFF00FF00 : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c16, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @black(%c, %c16, %c8) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%c, %c2, %c1, %c4, %c3, %col) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %a1 = func.call @px_is(%c, %c2, %c1, %col) : (!llvm.ptr, i64, i64, i64) -> i1
    %a2 = func.call @px_is(%c, %c5, %c3, %col) : (!llvm.ptr, i64, i64, i64) -> i1
    %a3 = func.call @px_is(%c, %c6, %c3, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a4 = func.call @px_is(%c, %c1, %c1, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a5 = func.call @px_is(%c, %c2, %c4, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %a2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %a3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %a4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %a5, %c5) : (i64, i1, i64) -> i64
    // Clip x in [8, 12): a full-surface fill writes only there.
    llvm.call @canvas_clip(%c, %c8, %c0, %c4, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%c, %c0, %c0, %c16, %c8, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %b1 = func.call @px_is(%c, %c7, %c0, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %b2 = func.call @px_is(%c, %c8, %c0, %red) : (!llvm.ptr, i64, i64, i64) -> i1
    %b3 = func.call @px_is(%c, %c11, %c7, %red) : (!llvm.ptr, i64, i64, i64) -> i1
    %b4 = func.call @px_is(%c, %c12, %c0, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %e6 = func.call @t_expect(%e5, %b1, %c6) : (i64, i1, i64) -> i64
    %e7 = func.call @t_expect(%e6, %b2, %c7) : (i64, i1, i64) -> i64
    %e8 = func.call @t_expect(%e7, %b3, %c8) : (i64, i1, i64) -> i64
    %s9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %b4, %s9) : (i64, i1, i64) -> i64
    // A second clip intersects: x in [10, 12) only.
    %blue = arith.constant 0xFF0000FF : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    llvm.call @canvas_clip(%c, %c10, %c0, %c100, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%c, %c0, %c0, %c16, %c8, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %i1 = func.call @px_is(%c, %c8, %c0, %red) : (!llvm.ptr, i64, i64, i64) -> i1
    %i2 = func.call @px_is(%c, %c10, %c0, %blue) : (!llvm.ptr, i64, i64, i64) -> i1
    %i3 = func.call @px_is(%c, %c12, %c0, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %i12 = arith.andi %i1, %i2 : i1
    %i123 = arith.andi %i12, %i3 : i1
    %s16 = arith.constant 16 : i64
    %e9b = func.call @t_expect(%e9, %i123, %s16) : (i64, i1, i64) -> i64
    // A rectangle hanging off the top-left corner; reads outside are -1.
    // canvas_init resets the clip to the whole surface.
    %stride16 = arith.constant 64 : i64
    llvm.call @canvas_init(%c, %px, %c16, %c8, %stride16) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%c, %m5, %m5, %c6, %c6, %green) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %d1 = func.call @px_is(%c, %c0, %c0, %green) : (!llvm.ptr, i64, i64, i64) -> i1
    %d2 = func.call @px_is(%c, %c1, %c1, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %d3 = func.call @px_is(%c, %m1, %c0, %m1) : (!llvm.ptr, i64, i64, i64) -> i1
    %d4 = func.call @px_is(%c, %c16, %c0, %m1) : (!llvm.ptr, i64, i64, i64) -> i1
    %d5 = func.call @px_is(%c, %c0, %c8, %m1) : (!llvm.ptr, i64, i64, i64) -> i1
    %s10 = arith.constant 10 : i64
    %s11 = arith.constant 11 : i64
    %s12 = arith.constant 12 : i64
    %s13 = arith.constant 13 : i64
    %s14 = arith.constant 14 : i64
    %e10 = func.call @t_expect(%e9b, %d1, %s10) : (i64, i1, i64) -> i64
    %e11 = func.call @t_expect(%e10, %d2, %s11) : (i64, i1, i64) -> i64
    %e12 = func.call @t_expect(%e11, %d3, %s12) : (i64, i1, i64) -> i64
    %e13 = func.call @t_expect(%e12, %d4, %s13) : (i64, i1, i64) -> i64
    %e14 = func.call @t_expect(%e13, %d5, %s14) : (i64, i1, i64) -> i64
    // Empty and negative sizes draw nothing.
    llvm.call @canvas_fill_rect(%c, %c3, %c3, %c0, %c4, %green) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%c, %c3, %c3, %m5, %c4, %green) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %f1 = func.call @px_is(%c, %c3, %c3, %col) : (!llvm.ptr, i64, i64, i64) -> i1
    %s15 = arith.constant 15 : i64
    %e15 = func.call @t_expect(%e14, %f1, %s15) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e15 : i64
  }

  func.func @test_canvas_blend() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c510 = arith.constant 510 : i64
    // Coverage scales alpha exactly: white at alpha a (premultiplied
    // 0xaaaaaaaa) through mask coverage k onto a transparent pixel stores
    // round(a * k / 255) in every channel, for all a and k (no ties: 2ak
    // is even, 255 (2m + 1) odd).
    %one_sz = layout.size @canvas
    %one = llvm.alloca %one_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %onepx = func.call @mk(%one, %c1, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %bad = scf.for %a = %c0 to %c256 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %inner = scf.for %k = %c0 to %c256 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %a8 = arith.shli %a, %c8 : i64
        %a16 = arith.shli %a, %c16 : i64
        %a24 = arith.shli %a, %c24 : i64
        %v0 = arith.ori %a, %a8 : i64
        %v1 = arith.ori %v0, %a16 : i64
        %v = arith.ori %v1, %a24 : i64
        %s = func.call @masked(%one, %c0, %k, %v) : (!llvm.ptr, i64, i64, i64) -> i64
        %ak = arith.muli %a, %k : i64
        %ak2 = arith.muli %ak, %c2 : i64
        %num = arith.addi %ak2, %c255 : i64
        %ref = arith.divui %num, %c510 : i64
        %r8 = arith.shli %ref, %c8 : i64
        %r16 = arith.shli %ref, %c16 : i64
        %r24 = arith.shli %ref, %c24 : i64
        %w0 = arith.ori %ref, %r8 : i64
        %w1 = arith.ori %w0, %r16 : i64
        %want = arith.ori %w1, %r24 : i64
        %ne = arith.cmpi ne, %s, %want : i64
        %ne64 = arith.extui %ne : i1 to i64
        %n = arith.addi %acc2, %ne64 : i64
        scf.yield %n : i64
      }
      scf.yield %inner : i64
    }
    %ok1 = arith.cmpi eq, %bad, %c0 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Premultiplied linear-light source-over: 0x80402010 over 0xFF0080FF.
    %src = arith.constant 0x80402010 : i64
    %dst = arith.constant 0xFF0080FF : i64
    %o = llvm.call @canvas_over(%src, %dst) : (i64, i64) -> i64
    %ow = arith.constant 0xFF5D66BC : i64
    %ok2 = arith.cmpi eq, %o, %ow : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Opaque source replaces; a fully transparent one leaves dst.
    %opq = arith.constant 0xFF123456 : i64
    %o3 = llvm.call @canvas_over(%opq, %dst) : (i64, i64) -> i64
    %ok3 = arith.cmpi eq, %o3, %opq : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %o4 = llvm.call @canvas_over(%c0, %dst) : (i64, i64) -> i64
    %ok4 = arith.cmpi eq, %o4, %dst : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // A translucent fill blends every pixel exactly as canvas_over.
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c4, %c4) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %base = arith.constant 0xFF336699 : i64
    llvm.call @canvas_fill_rect(%c, %c0, %c0, %c4, %c4, %base) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %tr = arith.constant 0x40201008 : i64
    llvm.call @canvas_fill_rect(%c, %c1, %c1, %c2, %c2, %tr) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %blend = arith.constant 0xFF4F5E87 : i64
    %b1 = func.call @px_is(%c, %c1, %c1, %blend) : (!llvm.ptr, i64, i64, i64) -> i1
    %b2 = func.call @px_is(%c, %c2, %c2, %blend) : (!llvm.ptr, i64, i64, i64) -> i1
    %b3 = func.call @px_is(%c, %c0, %c0, %base) : (!llvm.ptr, i64, i64, i64) -> i1
    %b12 = arith.andi %b1, %b2 : i1
    %b123 = arith.andi %b12, %b3 : i1
    %e5 = func.call @t_expect(%e4, %b123, %c5) : (i64, i1, i64) -> i64
    // White at coverage 100 over black: linear 100 / 255, sRGB 168.
    %white = arith.constant 0xFFFFFFFF : i64
    %black = arith.constant 0xFF000000 : i64
    %c100 = arith.constant 100 : i64
    %ov = func.call @masked(%one, %black, %c100, %white) : (!llvm.ptr, i64, i64, i64) -> i64
    %covw = arith.constant 0xFFA8A8A8 : i64
    %ok6 = arith.cmpi eq, %ov, %covw : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    llvm.call @free(%onepx) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  func.func @test_canvas_blit() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %black = arith.constant 0xFF000000 : i64
    %s_sz = layout.size @canvas
    %s = llvm.alloca %s_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %d_sz = layout.size @canvas
    %d = llvm.alloca %d_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %spx = func.call @mk(%s, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %dpx = func.call @mk(%d, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @black(%d, %c8, %c8) : (!llvm.ptr, i64, i64) -> ()
    // Source pixel (x, y) = 0xFF00yyxx.
    %base = arith.constant 0xFF000000 : i64
    scf.for %y = %c0 to %c8 step %c1 : i64 {
      scf.for %x = %c0 to %c8 step %c1 : i64 {
        %y8 = arith.shli %y, %c8 : i64
        %v0 = arith.ori %base, %y8 : i64
        %v = arith.ori %v0, %x : i64
        llvm.call @canvas_fill_rect(%s, %x, %y, %c1, %c1, %v) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
    }
    render.blit %d, %s, %c2, %c2, %c3, %c3
    %w22 = arith.constant 0xFF000202 : i64
    %w44 = arith.constant 0xFF000404 : i64
    %a1 = func.call @px_is(%d, %c2, %c2, %w22) : (!llvm.ptr, i64, i64, i64) -> i1
    %a2 = func.call @px_is(%d, %c4, %c4, %w44) : (!llvm.ptr, i64, i64, i64) -> i1
    %a3 = func.call @px_is(%d, %c5, %c5, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a4 = func.call @px_is(%d, %c1, %c2, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %a2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %a3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %a4, %c4) : (i64, i1, i64) -> i64
    // Destination clip x < 3; a rectangle reaching past the surface.
    llvm.call @canvas_clip(%d, %c0, %c0, %c3, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %c20 = arith.constant 20 : i64
    render.blit %d, %s, %c0, %c6, %c20, %c20
    %c7 = arith.constant 7 : i64
    %w27 = arith.constant 0xFF000702 : i64
    %w06 = arith.constant 0xFF000600 : i64
    %b1 = func.call @px_is(%d, %c2, %c7, %w27) : (!llvm.ptr, i64, i64, i64) -> i1
    %b2 = func.call @px_is(%d, %c0, %c6, %w06) : (!llvm.ptr, i64, i64, i64) -> i1
    %b3 = func.call @px_is(%d, %c3, %c6, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %b4 = func.call @px_is(%d, %c0, %c5, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %e5 = func.call @t_expect(%e4, %b1, %c5) : (i64, i1, i64) -> i64
    %e6 = func.call @t_expect(%e5, %b2, %c6) : (i64, i1, i64) -> i64
    %e7 = func.call @t_expect(%e6, %b3, %c7) : (i64, i1, i64) -> i64
    %e8 = func.call @t_expect(%e7, %b4, %c8) : (i64, i1, i64) -> i64
    llvm.call @free(%spx) : (!llvm.ptr) -> ()
    llvm.call @free(%dpx) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  // 1 when the red channel along a ray of n steps from (x, y) by
  // (dx, dy) ever increases, else 0.
  func.func private @ray(%c: !llvm.ptr, %x: i64, %y: i64, %dx: i64, %dy: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %c256, %up = %c0) -> (i64, i64) : i64 {
      %ox = arith.muli %i, %dx : i64
      %oy = arith.muli %i, %dy : i64
      %px = arith.addi %x, %ox : i64
      %py = arith.addi %y, %oy : i64
      %v = func.call @red(%c, %px, %py) : (!llvm.ptr, i64, i64) -> i64
      %inc = arith.cmpi sgt, %v, %prev : i64
      %inc64 = arith.extui %inc : i1 to i64
      %up2 = arith.ori %up, %inc64 : i64
      scf.yield %v, %up2 : i64, i64
    }
    return %r#1 : i64
  }

  // Pixels of a w x h canvas with partial coverage (red strictly between
  // 0 and 255): the anti-aliased rim.
  func.func private @partials(%c: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %n = scf.for %y = %c0 to %h step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rn = scf.for %x = %c0 to %w step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %v = func.call @red(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
        %gt0 = arith.cmpi sgt, %v, %c0 : i64
        %lt255 = arith.cmpi slt, %v, %c255 : i64
        %b = arith.andi %gt0, %lt255 : i1
        %b64 = arith.extui %b : i1 to i64
        %s = arith.addi %acc2, %b64 : i64
        scf.yield %s : i64
      }
      scf.yield %rn : i64
    }
    return %n : i64
  }

  func.func @test_canvas_circle() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %c255 = arith.constant 255 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @canvas_fill_circle(%c, %c32, %c32, %c20, %white) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %center = func.call @red(%c, %c32, %c32) : (!llvm.ptr, i64, i64) -> i64
    %corner = func.call @red(%c, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %a1 = arith.cmpi eq, %center, %c255 : i64
    %a2 = arith.cmpi eq, %corner, %c0 : i64
    %e1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %a2, %c2) : (i64, i1, i64) -> i64
    // Diagonal rays from the center: coverage never increases.
    %d1 = func.call @ray(%c, %c32, %c32, %c1, %c1, %c31) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d2 = func.call @ray(%c, %c31, %c31, %m1, %m1, %c31) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %d1, %c0 : i64
    %ok4 = arith.cmpi eq, %d2, %c0 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // Symmetry about the center (a pixel corner): (32+k, 32+j) mirrors
    // (31-k, 31-j).
    %asym = scf.for %j = %c0 to %c32 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %row = scf.for %k = %c0 to %c32 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %x0 = arith.addi %c32, %k : i64
        %y0 = arith.addi %c32, %j : i64
        %x1 = arith.subi %c31, %k : i64
        %y1 = arith.subi %c31, %j : i64
        %v0 = func.call @red(%c, %x0, %y0) : (!llvm.ptr, i64, i64) -> i64
        %v1 = func.call @red(%c, %x1, %y1) : (!llvm.ptr, i64, i64) -> i64
        %v2 = func.call @red(%c, %x1, %y0) : (!llvm.ptr, i64, i64) -> i64
        %n0 = arith.cmpi ne, %v0, %v1 : i64
        %n1 = arith.cmpi ne, %v0, %v2 : i64
        %n = arith.ori %n0, %n1 : i1
        %n64 = arith.extui %n : i1 to i64
        %s = arith.addi %acc2, %n64 : i64
        scf.yield %s : i64
      }
      scf.yield %row : i64
    }
    %ok5 = arith.cmpi eq, %asym, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Area: the coverage sum is pi r^2 = 1256.6 pixels within 1 %.
    %sum = scf.for %y = %c0 to %c64 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rs = scf.for %x = %c0 to %c64 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %v = func.call @red(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
        %s = arith.addi %acc2, %v : i64
        scf.yield %s : i64
      }
      scf.yield %rs : i64
    }
    %lo = arith.constant 317240 : i64
    %hi = arith.constant 323650 : i64
    %ge = arith.cmpi sge, %sum, %lo : i64
    %le = arith.cmpi sle, %sum, %hi : i64
    %ok6 = arith.andi %ge, %le : i1
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    // The rim is anti-aliased: about one partial pixel per unit of
    // circumference (2 pi r = 126).
    %np = func.call @partials(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> i64
    %c80 = arith.constant 80 : i64
    %ok7 = arith.cmpi sge, %np, %c80 : i64
    %c7 = arith.constant 7 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e7 : i64
  }

  func.func @test_canvas_round_rect() -> i64 {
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
    %c12 = arith.constant 12 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c55 = arith.constant 55 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %c255 = arith.constant 255 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    // (8, 8) 48 x 32, radius 10: x in [8, 56), y in [8, 40).
    llvm.call @canvas_fill_round_rect(%c, %c8, %c8, %c48, %c32, %c10, %white) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %v1 = func.call @red(%c, %c32, %c24) : (!llvm.ptr, i64, i64) -> i64
    %v2 = func.call @red(%c, %c8, %c8) : (!llvm.ptr, i64, i64) -> i64
    %v3 = func.call @red(%c, %c12, %c12) : (!llvm.ptr, i64, i64) -> i64
    %v4 = func.call @red(%c, %c8, %c24) : (!llvm.ptr, i64, i64) -> i64
    %v5 = func.call @red(%c, %c7, %c24) : (!llvm.ptr, i64, i64) -> i64
    %v6 = func.call @red(%c, %c55, %c24) : (!llvm.ptr, i64, i64) -> i64
    %a1 = arith.cmpi eq, %v1, %c255 : i64
    %a2 = arith.cmpi eq, %v2, %c0 : i64
    %a3 = arith.cmpi eq, %v3, %c255 : i64
    %a4 = arith.cmpi eq, %v4, %c255 : i64
    %a5 = arith.cmpi eq, %v5, %c0 : i64
    %a6 = arith.cmpi eq, %v6, %c255 : i64
    %e1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %a2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %a3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %a4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %a5, %c5) : (i64, i1, i64) -> i64
    %e6 = func.call @t_expect(%e5, %a6, %c6) : (i64, i1, i64) -> i64
    // From the top-left corner center (18, 18) outwards along the
    // diagonal: coverage never increases.
    %d = func.call @ray(%c, %c17, %c17, %m1, %m1, %c12) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok7 = arith.cmpi eq, %d, %c0 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    // Four anti-aliased quarter arcs (2 pi r = 63 pixels of rim).
    %np = func.call @partials(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> i64
    %c40 = arith.constant 40 : i64
    %ok8 = arith.cmpi sge, %np, %c40 : i64
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  func.func @test_canvas_triangle() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c50 = arith.constant 50 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c120 = arith.constant 120 : i64
    %c136 = arith.constant 136 : i64
    %c255 = arith.constant 255 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c2v_sz = layout.size @canvas
    %c2v = llvm.alloca %c2v_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %px2 = func.call @mk(%c2v, %c64, %c64) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    // (8, 8), (56, 8), (8, 56): the hypotenuse is x + y = 64.
    llvm.call @canvas_fill_triangle(%c, %c8, %c8, %c56, %c8, %c8, %c56, %white) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %v1 = func.call @red(%c, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %v2 = func.call @red(%c, %c50, %c50) : (!llvm.ptr, i64, i64) -> i64
    %v3 = func.call @red(%c, %c31, %c32) : (!llvm.ptr, i64, i64) -> i64
    %a1 = arith.cmpi eq, %v1, %c255 : i64
    %a2 = arith.cmpi eq, %v2, %c0 : i64
    // Pixel (31, 32) has its center on the hypotenuse: half coverage.
    %a3a = arith.cmpi sge, %v3, %c120 : i64
    %a3b = arith.cmpi sle, %v3, %c136 : i64
    %a3 = arith.andi %a3a, %a3b : i1
    %e1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %a2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %a3, %c3) : (i64, i1, i64) -> i64
    %d = func.call @ray(%c, %c20, %c20, %c1, %c1, %c20) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %np = func.call @partials(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> i64
    %c40 = arith.constant 40 : i64
    %rim = arith.cmpi sge, %np, %c40 : i64
    %ok4a = arith.cmpi eq, %d, %c0 : i64
    %ok4 = arith.andi %ok4a, %rim : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // The opposite winding gives the same pixels.
    llvm.call @canvas_fill_triangle(%c2v, %c8, %c8, %c8, %c56, %c56, %c8, %white) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %diff = scf.for %y = %c0 to %c64 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rd = scf.for %x = %c0 to %c64 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %p = func.call @pix(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
        %q = func.call @pix(%c2v, %x, %y) : (!llvm.ptr, i64, i64) -> i64
        %ne = arith.cmpi ne, %p, %q : i64
        %n64 = arith.extui %ne : i1 to i64
        %s = arith.addi %acc2, %n64 : i64
        scf.yield %s : i64
      }
      scf.yield %rd : i64
    }
    %ok5 = arith.cmpi eq, %diff, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Collinear vertices draw nothing.
    llvm.call @canvas_fill_triangle(%c, %c50, %c50, %c56, %c56, %c32, %c32, %white) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %v6 = func.call @red(%c, %c50, %c50) : (!llvm.ptr, i64, i64) -> i64
    %ok6 = arith.cmpi eq, %v6, %c0 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    // Translucent: half-alpha white over black is the linear midpoint
    // inside, sRGB 188.
    %half = arith.constant 0x80808080 : i64
    func.call @black(%c2v, %c64, %c64) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @canvas_fill_triangle(%c2v, %c8, %c8, %c56, %c8, %c8, %c56, %half) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %v7 = func.call @pix(%c2v, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %w7 = arith.constant 0xFFBCBCBC : i64
    %ok7 = arith.cmpi eq, %v7, %w7 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    // Coverage sums of the edge-function triangles before raster.mlir
    // (independently recomputed from the former canvas edge_cov): a skewed
    // triangle, and one reaching outside the surface (clipped).
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c58 = arith.constant 58 : i64
    %c60 = arith.constant 60 : i64
    func.call @clear(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @canvas_fill_triangle(%c, %c3, %c5, %c60, %c17, %c21, %c58, %white) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %sum8 = func.call @red_sum(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> i64
    %w8 = arith.constant 357783 : i64
    %ok8 = arith.cmpi eq, %sum8, %w8 : i64
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    %cm10 = arith.constant -10 : i64
    %c30 = arith.constant 30 : i64
    %c66 = arith.constant 66 : i64
    %c70 = arith.constant 70 : i64
    func.call @clear(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @canvas_fill_triangle(%c, %cm10, %c30, %c70, %c2, %c40, %c66, %white) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %sum9 = func.call @red_sum(%c, %c64, %c64) : (!llvm.ptr, i64, i64) -> i64
    %w9 = arith.constant 523017 : i64
    %ok9 = arith.cmpi eq, %sum9, %w9 : i64
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %ok9, %c9) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%px2) : (!llvm.ptr) -> ()
    return %e9 : i64
  }

  // Sum of the red channel over a w x h canvas.
  func.func private @red_sum(%c: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %y = %c0 to %h step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rr = scf.for %x = %c0 to %w step %c1 iter_args(%a2 = %acc) -> (i64) : i64 {
        %v = func.call @red(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
        %s = arith.addi %a2, %v : i64
        scf.yield %s : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @test_canvas_image() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %black = arith.constant 0xFF000000 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %blue = arith.constant 0xFF0000FF : i64
    %halfblue = arith.constant 0xFF0000BC : i64
    %c255 = arith.constant 255 : i64
    %img = llvm.mlir.addressof @img2x2 : !llvm.ptr
    %ramp = llvm.mlir.addressof @img2x1 : !llvm.ptr
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @black(%c, %c8, %c8) : (!llvm.ptr, i64, i64) -> ()
    // At its own size: exact source-over per pixel (a transparent pixel
    // leaves the destination, half-alpha blue blends in linear light).
    llvm.call @canvas_draw_image(%c, %img, %c2, %c2, %c1, %c1, %c2, %c2, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %a1 = func.call @px_is(%c, %c1, %c1, %blue) : (!llvm.ptr, i64, i64, i64) -> i1
    %a2 = func.call @px_is(%c, %c2, %c1, %halfblue) : (!llvm.ptr, i64, i64, i64) -> i1
    %a3 = func.call @px_is(%c, %c1, %c2, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a4 = func.call @px_is(%c, %c2, %c2, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %a5 = func.call @px_is(%c, %c3, %c3, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a12 = arith.andi %a1, %a2 : i1
    %a34 = arith.andi %a3, %a4 : i1
    %a1234 = arith.andi %a12, %a34 : i1
    %a = arith.andi %a1234, %a5 : i1
    %e1 = func.call @t_expect(%c0, %a, %c1) : (i64, i1, i64) -> i64
    // Clipped at the surface's top-left: only source pixel (1, 1) lands.
    llvm.call @canvas_draw_image(%c, %img, %c2, %c2, %cm1, %cm1, %c2, %c2, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %b1 = func.call @px_is(%c, %c0, %c0, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %e2 = func.call @t_expect(%e1, %b1, %c2) : (i64, i1, i64) -> i64
    // Black-white 2 x 1 scaled to 4 x 1: pixel centres sample u = -1/4
    // (clamped), 1/4, 3/4, 5/4 (clamped): 0, 64, 191, 255.
    llvm.call @canvas_draw_image(%c, %ramp, %c2, %c1, %c0, %c5, %c4, %c1, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %g64 = arith.constant 0xFF404040 : i64
    %g191 = arith.constant 0xFFBFBFBF : i64
    %d0 = func.call @px_is(%c, %c0, %c5, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %d1 = func.call @px_is(%c, %c1, %c5, %g64) : (!llvm.ptr, i64, i64, i64) -> i1
    %d2 = func.call @px_is(%c, %c2, %c5, %g191) : (!llvm.ptr, i64, i64, i64) -> i1
    %d3 = func.call @px_is(%c, %c3, %c5, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %d4 = func.call @px_is(%c, %c4, %c5, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %d0, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %d1, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %d2, %c5) : (i64, i1, i64) -> i64
    %e6 = func.call @t_expect(%e5, %d3, %c6) : (i64, i1, i64) -> i64
    %e7 = func.call @t_expect(%e6, %d4, %c7) : (i64, i1, i64) -> i64
    // Empty sizes draw nothing.
    llvm.call @canvas_draw_image(%c, %img, %c0, %c2, %c6, %c6, %c2, %c2, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_draw_image(%c, %img, %c2, %c2, %c6, %c6, %c2, %c0, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %f1 = func.call @px_is(%c, %c6, %c6, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %e8 = func.call @t_expect(%e7, %f1, %c8) : (i64, i1, i64) -> i64
    // Opacity is coverage: 0 draws nothing; 128 of white over black is
    // the linear-light mix (sRGB 188, like 50 % coverage).
    llvm.call @canvas_draw_image(%c, %ramp, %c2, %c1, %c0, %c7, %c2, %c1, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %h0 = func.call @px_is(%c, %c1, %c7, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %h0, %c9) : (i64, i1, i64) -> i64
    %c128 = arith.constant 128 : i64
    llvm.call @canvas_draw_image(%c, %ramp, %c2, %c1, %c0, %c7, %c2, %c1, %c128) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %mid = arith.constant 0xFFBCBCBC : i64
    %h1 = func.call @px_is(%c, %c1, %c7, %mid) : (!llvm.ptr, i64, i64, i64) -> i1
    %h2 = func.call @px_is(%c, %c0, %c7, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %h12 = arith.andi %h1, %h2 : i1
    %c10 = arith.constant 10 : i64
    %e10 = func.call @t_expect(%e9, %h12, %c10) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e10 : i64
  }

  func.func @test_canvas_line() -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %cm5 = arith.constant -5 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c16, %c16) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    // Horizontal: full coverage on the row, nothing beside it.
    llvm.call @canvas_draw_line(%c, %c2, %c3, %c10, %c3, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %h1 = func.call @red(%c, %c2, %c3) : (!llvm.ptr, i64, i64) -> i64
    %h2 = func.call @red(%c, %c10, %c3) : (!llvm.ptr, i64, i64) -> i64
    %h3 = func.call @red(%c, %c11, %c3) : (!llvm.ptr, i64, i64) -> i64
    %h4 = func.call @red(%c, %c5, %c4) : (!llvm.ptr, i64, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %h1, %c255, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %h2, %c255, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %h3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %h4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // Slope 1/2 from (0, 6) to (8, 10), drawn bottom-up: Wu splits the
    // odd columns 127 / 128 between two rows, even columns are exact.
    llvm.call @canvas_draw_line(%c, %c8, %c10, %c0, %c6, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %s1 = func.call @red(%c, %c1, %c6) : (!llvm.ptr, i64, i64) -> i64
    %s2 = func.call @red(%c, %c1, %c7) : (!llvm.ptr, i64, i64) -> i64
    %s3 = func.call @red(%c, %c2, %c7) : (!llvm.ptr, i64, i64) -> i64
    %s4 = func.call @red(%c, %c8, %c10) : (!llvm.ptr, i64, i64) -> i64
    %s5 = func.call @red(%c, %c0, %c6) : (!llvm.ptr, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %s1, %c127, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %s2, %c128, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %s3, %c255, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %s4, %c255, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %s5, %c255, %c9) : (i64, i64, i64, i64) -> i64
    // Clipped to x in [4, 12): exactly the pixels 4..11 of the row.
    llvm.call @canvas_clip(%c, %c4, %c0, %c8, %c16) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @canvas_draw_line(%c, %cm5, %c12, %c20, %c12, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %k1 = func.call @red(%c, %c3, %c12) : (!llvm.ptr, i64, i64) -> i64
    %k2 = func.call @red(%c, %c4, %c12) : (!llvm.ptr, i64, i64) -> i64
    %k3 = func.call @red(%c, %c11, %c12) : (!llvm.ptr, i64, i64) -> i64
    %k4 = func.call @red(%c, %c12, %c12) : (!llvm.ptr, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %k1, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %k2, %c255, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %k3, %c255, %c12) : (i64, i64, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e13 = func.call @t_expect_eq(%e12, %k4, %c0, %c13) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e13 : i64
  }

  // One pixel of a 1 x 1 canvas set to v, then mask coverage k of color
  // drawn over it with canvas_fill_mask; the resulting pixel.
  func.func private @masked(%c: !llvm.ptr, %v: i64, %k: i64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %px = layout.load %c, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %v32 = arith.trunci %v : i64 to i32
    llvm.store %v32, %px : i32, !llvm.ptr
    %m = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %k8 = arith.trunci %k : i64 to i8
    llvm.store %k8, %m : i8, !llvm.ptr
    llvm.call @canvas_fill_mask(%c, %m, %c1, %c1, %c1, %c0, %c0, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %r = func.call @pix(%c, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Gray 0xFFvvvvvv.
  func.func private @gray(%v: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %op = arith.constant 0xFF000000 : i64
    %g8 = arith.shli %v, %c8 : i64
    %g16 = arith.shli %v, %c16 : i64
    %a = arith.ori %op, %v : i64
    %b = arith.ori %a, %g8 : i64
    %r = arith.ori %b, %g16 : i64
    return %r : i64
  }

  func.func @test_canvas_linear() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %black = arith.constant 0xFF000000 : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c1, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    // 50 % coverage of white over black: linear 128 / 255, sRGB 188 (an
    // sRGB-space blend gives 128).
    %mid = func.call @masked(%c, %black, %c128, %white) : (!llvm.ptr, i64, i64, i64) -> i64
    %w1 = arith.constant 0xFFBCBCBC : i64
    %e1 = func.call @t_expect_eq(%c0, %mid, %w1, %c1) : (i64, i64, i64, i64) -> i64
    // And of black over white: linear 127 / 255, sRGB 187.
    %mid2 = func.call @masked(%c, %white, %c128, %black) : (!llvm.ptr, i64, i64, i64) -> i64
    %w2 = arith.constant 0xFFBBBBBB : i64
    %e2 = func.call @t_expect_eq(%e1, %mid2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    // Gray v over gray v at every coverage 1..254 stays v: the encode
    // table inverts the decode table for all 256 codes.
    %bad = scf.for %v = %c0 to %c256 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %g = func.call @gray(%v) : (i64) -> i64
      %inner = scf.for %k = %c1 to %c255 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %o = func.call @masked(%c, %g, %k, %g) : (!llvm.ptr, i64, i64, i64) -> i64
        %ne = arith.cmpi ne, %o, %g : i64
        %n64 = arith.extui %ne : i1 to i64
        %s = arith.addi %acc2, %n64 : i64
        scf.yield %s : i64
      }
      scf.yield %inner : i64
    }
    %e3 = func.call @t_expect_eq(%e2, %bad, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // Coverage 0 leaves the pixel; 255 stores the color.
    %z = func.call @masked(%c, %black, %c0, %white) : (!llvm.ptr, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %z, %black, %c4) : (i64, i64, i64, i64) -> i64
    %f = func.call @masked(%c, %black, %c255, %white) : (!llvm.ptr, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %f, %white, %c5) : (i64, i64, i64, i64) -> i64
    // A translucent destination: half-alpha white over 0x80204060 (alpha
    // 0x80), checked against the header's formula evaluated on the host.
    %half = arith.constant 0x80808080 : i64
    %tdst = arith.constant 0x80204060 : i64
    %t = llvm.call @canvas_over(%half, %tdst) : (i64, i64) -> i64
    %wt = arith.constant 0xC0A3A8B2 : i64
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect_eq(%e5, %t, %wt, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  func.func @test_canvas_lcd() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c256 = arith.constant 256 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %black = arith.constant 0xFF000000 : i64
    %c_sz = layout.size @canvas
    %c = llvm.alloca %c_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @mk(%c, %c4, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @black(%c, %c4, %c1) : (!llvm.ptr, i64, i64) -> ()
    // Four pixels of R, G, B subpixel coverage: (255, 128, 0), (0, 0, 0),
    // (255, 255, 255), (10, 200, 90).
    %m = llvm.alloca %c1 x !llvm.array<12 x i8> : (i64) -> !llvm.ptr
    %b0 = arith.constant 0 : i8
    %b10 = arith.constant 10 : i8
    %b90 = arith.constant 90 : i8
    %b128 = arith.constant 128 : i8
    %b200 = arith.constant 200 : i8
    %b255 = arith.constant 255 : i8
    %bytes = arith.constant 12 : i64
    scf.for %i = %c0 to %bytes step %c1 : i64 {
      %is0 = arith.cmpi eq, %i, %c0 : i64
      %is1 = arith.cmpi eq, %i, %c1 : i64
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c9 = arith.constant 9 : i64
      %c10 = arith.constant 10 : i64
      %c11 = arith.constant 11 : i64
      %full0 = arith.cmpi uge, %i, %c6 : i64
      %full1 = arith.cmpi ule, %i, %c8 : i64
      %full = arith.andi %full0, %full1 : i1
      %is9 = arith.cmpi eq, %i, %c9 : i64
      %is10 = arith.cmpi eq, %i, %c10 : i64
      %is11 = arith.cmpi eq, %i, %c11 : i64
      %v0 = arith.select %is0, %b255, %b0 : i8
      %v1 = arith.select %is1, %b128, %v0 : i8
      %v2 = arith.select %full, %b255, %v1 : i8
      %v3 = arith.select %is9, %b10, %v2 : i8
      %v4 = arith.select %is10, %b200, %v3 : i8
      %v5 = arith.select %is11, %b90, %v4 : i8
      %p = llvm.getelementptr %m[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v5, %p : i8, !llvm.ptr
    }
    %color = arith.constant 0xFF336699 : i64
    llvm.call @canvas_fill_mask_lcd(%c, %m, %bytes, %c4, %c1, %c0, %c0, %white) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    // Each channel blends alone in linear light: R full, G at the linear
    // midpoint (188), B untouched; no coverage leaves the pixel; full
    // coverage stores the color.
    %p0 = func.call @pix(%c, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %p1 = func.call @pix(%c, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @pix(%c, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
    %w0 = arith.constant 0xFFFFBC00 : i64
    %e1 = func.call @t_expect_eq(%c0, %p0, %w0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %p1, %black, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %p2, %white, %c3) : (i64, i64, i64, i64) -> i64
    // A colored source over gray 0x80 with uneven subpixel coverage,
    // against the header's formula evaluated on the host.
    %gray = arith.constant 0xFF808080 : i64
    %pp = layout.load %c, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %q3 = llvm.getelementptr %pp[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %g32 = arith.trunci %gray : i64 to i32
    llvm.store %g32, %q3 : i32, !llvm.ptr
    %m9 = llvm.getelementptr %m[9] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @canvas_fill_mask_lcd(%c, %m9, %bytes, %c1, %c1, %c3, %c0, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %p3b = func.call @pix(%c, %c3, %c0) : (!llvm.ptr, i64, i64) -> i64
    %w3 = arith.constant 0xFF7E6C89 : i64
    %e4 = func.call @t_expect_eq(%e3, %p3b, %w3, %c4) : (i64, i64, i64, i64) -> i64
    // Equal subpixel coverages are canvas_fill_mask's grayscale blend, for
    // every coverage over a mid-gray.
    %one = llvm.alloca %c1 x !llvm.array<3 x i8> : (i64) -> !llvm.ptr
    %c1p = llvm.getelementptr %one[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %c2p = llvm.getelementptr %one[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %bad = scf.for %k = %c0 to %c256 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k8 = arith.trunci %k : i64 to i8
      llvm.store %k8, %one : i8, !llvm.ptr
      llvm.store %k8, %c1p : i8, !llvm.ptr
      llvm.store %k8, %c2p : i8, !llvm.ptr
      llvm.store %g32, %pp : i32, !llvm.ptr
      llvm.call @canvas_fill_mask_lcd(%c, %one, %c3, %c1, %c1, %c0, %c0, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      %lv = func.call @pix(%c, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
      llvm.store %g32, %pp : i32, !llvm.ptr
      llvm.call @canvas_fill_mask(%c, %one, %c1, %c1, %c1, %c0, %c0, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      %gv = func.call @pix(%c, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
      %ne = arith.cmpi ne, %lv, %gv : i64
      %n64 = arith.extui %ne : i1 to i64
      %s = arith.addi %acc, %n64 : i64
      scf.yield %s : i64
    }
    %e5 = func.call @t_expect_eq(%e4, %bad, %c0, %c5) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e5 : i64
  }
  // The three operations of test_canvas_bands on canvas c (its clip as
  // set), the image img (333 x 177) and the source canvas src.
  func.func private @band_ops(%c: !llvm.ptr, %img: !llvm.ptr, %src: !llvm.ptr) {
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c200 = arith.constant 200 : i64
    %c120 = arith.constant 120 : i64
    %c700 = arith.constant 700 : i64
    %c650 = arith.constant 650 : i64
    %c970 = arith.constant 970 : i64
    %c333 = arith.constant 333 : i64
    %c177 = arith.constant 177 : i64
    %c500 = arith.constant 500 : i64
    %col = arith.constant 0x80406020 : i64
    llvm.call @canvas_fill_rect(%c, %c10, %c15, %c970, %c650, %col) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_draw_image(%c, %img, %c333, %c177, %c15, %c10, %c970, %c650, %c200) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    render.blit %c, %src, %c120, %c200, %c500, %c500
    return
  }

  func.func @test_canvas_bands() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c1000i = arith.constant 1000 : i64
    %W = arith.constant 1000 : i64
    %H = arith.constant 700 : i64
    %iw = arith.constant 333 : i64
    %ih = arith.constant 177 : i64
    %stride = arith.muli %W, %c4 : i64
    %fb = arith.muli %stride, %H : i64
    %pa = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %pb = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %ps = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %in = arith.muli %iw, %ih : i64
    %ib = arith.muli %in, %c4 : i64
    %img = llvm.call @alloc_zeroed(%ib) : (i64) -> !llvm.ptr
    // Premultiplied pseudo-random texels and source pixels.
    %mul = arith.constant 6364136223846793005 : i64
    %add = arith.constant 1442695040888963407 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %npx = arith.muli %W, %H : i64
    %tot = arith.addi %in, %npx : i64
    %seed = arith.constant 99 : i64
    %fin = scf.for %i = %c0 to %tot step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %add : i64
      %h = arith.shrui %x2, %c32 : i64
      %a = arith.andi %h, %c255 : i64
      %a1 = arith.addi %a, %c1 : i64
      %h8 = arith.shrui %h, %c8 : i64
      %r = arith.remui %h8, %a1 : i64
      %h16 = arith.shrui %h, %c16 : i64
      %g = arith.remui %h16, %a1 : i64
      %h24 = arith.shrui %h, %c24 : i64
      %b = arith.remui %h24, %a1 : i64
      %sa = arith.shli %a, %c24 : i64
      %sr = arith.shli %r, %c16 : i64
      %sg = arith.shli %g, %c8 : i64
      %v0 = arith.ori %sa, %sr : i64
      %v1 = arith.ori %v0, %sg : i64
      %v = arith.ori %v1, %b : i64
      %v32 = arith.trunci %v : i64 to i32
      %isimg = arith.cmpi slt, %i, %in : i64
      scf.if %isimg {
        %p = llvm.getelementptr %img[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %p : i32, !llvm.ptr
      } else {
        %j = arith.subi %i, %in : i64
        %p = llvm.getelementptr %ps[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %p : i32, !llvm.ptr
      }
      scf.yield %x2 : i64
    }
    %csz = layout.size @canvas
    %ca = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cs = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%ca, %pa, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cb, %pb, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cs, %ps, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @band_ops(%ca, %img, %cs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    scf.for %y = %c0 to %H step %c1 : i64 {
      %y1 = arith.addi %y, %c1 : i64
      layout.store %c0, %cb, @canvas::@clip_x0 : i64, !llvm.ptr
      layout.store %y, %cb, @canvas::@clip_y0 : i64, !llvm.ptr
      layout.store %W, %cb, @canvas::@clip_x1 : i64, !llvm.ptr
      layout.store %y1, %cb, @canvas::@clip_y1 : i64, !llvm.ptr
      func.call @band_ops(%cb, %img, %cs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %cmp = llvm.call @memcmp(%pa, %pb, %fb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %cmp64 = arith.extsi %cmp : i32 to i64
    %e1 = func.call @t_expect_eq(%c0, %cmp64, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Bench: each operation alone over the whole canvas, best of 5.
    %t:3 = scf.for %k = %c0 to %c5 step %c1 iter_args(%bi = %c0, %bf = %c0, %bb = %c0) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %c15 = arith.constant 15 : i64
      %c10 = arith.constant 10 : i64
      %c970 = arith.constant 970 : i64
      %c650 = arith.constant 650 : i64
      %c200 = arith.constant 200 : i64
      llvm.call @canvas_draw_image(%ca, %img, %iw, %ih, %c15, %c10, %c970, %c650, %c200) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %col = arith.constant 0x80406020 : i64
      llvm.call @canvas_fill_rect(%ca, %c0, %c0, %W, %H, %col) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %t2 = llvm.call @monotonic_ns() : () -> i64
      render.blit %ca, %cs, %c0, %c0, %W, %H
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %di = arith.subi %t1, %t0 : i64
      %df = arith.subi %t2, %t1 : i64
      %db = arith.subi %t3, %t2 : i64
      %first = arith.cmpi eq, %k, %c0 : i64
      %mi = arith.minui %bi, %di : i64
      %mf = arith.minui %bf, %df : i64
      %mb = arith.minui %bb, %db : i64
      %ni = arith.select %first, %di, %mi : i64
      %nf = arith.select %first, %df, %mf : i64
      %nb = arith.select %first, %db, %mb : i64
      scf.yield %ni, %nf, %nb : i64, i64, i64
    }
    %m0 = llvm.mlir.addressof @m_cb0 : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %u0 = arith.divui %t#0, %c1000i : i64
    llvm.call @putu64(%u0) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_cb1 : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    %u1 = arith.divui %t#1, %c1000i : i64
    llvm.call @putu64(%u1) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_cb2 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %u2 = arith.divui %t#2, %c1000i : i64
    llvm.call @putu64(%u2) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_cnl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%ps) : (!llvm.ptr) -> ()
    llvm.call @free(%img) : (!llvm.ptr) -> ()
    return %e1 : i64
  }
}
