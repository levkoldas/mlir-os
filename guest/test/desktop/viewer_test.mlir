// Image viewer core (desktop/viewer.mlir) over PPM images made here.
//   test_viewer_fit        fitted sizes and placement (scale-down contain:
//                          wide, tall, exact multiple, never enlarged),
//                          errors before loading and laying out, 100 %
//                          zoom about an anchor, clamped panning, back to
//                          fit, the source drawn scaled until viewer_fit,
//                          the fitted copy kept for an unchanged box and
//                          a copy for a superseded layout refused.
//   test_viewer_downscale  the fitted copy against a reference down-sample:
//                          a 4x shrink of noise equals the rounded 4 x 4
//                          block means exactly; a 1-pixel checkerboard
//                          averages to grey (no aliasing); a flat colour
//                          stays exact at a non-integer ratio.
//   test_viewer_decode     decode errors (unknown bytes, truncated image,
//                          empty and negative lengths) leave the viewer
//                          unchanged (a JPEG cut before its frame header, as words and
//                          as planar); the JPEG fixture as words and as
//                          planar Y'CbCr (no fitted copy: drawn scaled).
// Each test returns 0 or the number of the first failed check.
module {
  func.func private @viewer_new() -> !llvm.ptr
  func.func private @viewer_free(!llvm.ptr)
  func.func private @viewer_load_buf(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @viewer_layout(!llvm.ptr, i64, i64) -> i64
  func.func private @viewer_fit(!llvm.ptr) -> i64
  func.func private @viewer_fit_need(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @viewer_source(!llvm.ptr) -> !llvm.ptr
  func.func private @viewer_fit_make(!llvm.ptr, i64, i64) -> !llvm.ptr
  func.func private @viewer_fit_install(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_image_release(!llvm.ptr)
  func.func private @viewer_zoom(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @viewer_pan(!llvm.ptr, i64, i64) -> i64
  func.func private @viewer_place(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @viewer_info(!llvm.ptr, !llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.mlir.global external constant @jpeg_fixture_test() : !llvm.array<1449 x i8>

  // Netpbm P6 headers, 13 bytes each.
  llvm.mlir.global internal constant @h64x48("P6\0A64 48\0A255\0A")
  llvm.mlir.global internal constant @h32x32("P6\0A32 32\0A255\0A")
  llvm.mlir.global internal constant @h37x23("P6\0A37 23\0A255\0A")
  llvm.mlir.global internal constant @h99x20("P6\0A99 20\0A255\0A")
  llvm.mlir.global internal constant @h20x99("P6\0A20 99\0A255\0A")
  llvm.mlir.global internal constant @junk("definitely not an image")

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @b(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @w32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // Sample byte c of pixel i for pattern kind: 0 noise, 1 a 1-pixel
  // checkerboard (black / white), 2 the flat colour (200, 100, 50).
  func.func private @sample(%kind: i64, %w: i64, %i: i64, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %isn = arith.cmpi eq, %kind, %c0 : i64
    %isc = arith.cmpi eq, %kind, %c1 : i64
    %r = scf.if %isn -> (i64) {
      %k0 = arith.muli %i, %c3 : i64
      %k = arith.addi %k0, %c : i64
      %m = arith.constant 2654435761 : i64
      %h0 = arith.muli %k, %m : i64
      %h1 = arith.shrui %h0, %c8 : i64
      %v = arith.andi %h1, %c255 : i64
      scf.yield %v : i64
    } else {
      %v = scf.if %isc -> (i64) {
        %y = arith.divui %i, %w : i64
        %x = arith.remui %i, %w : i64
        %s = arith.addi %x, %y : i64
        %odd = arith.andi %s, %c1 : i64
        %on = arith.cmpi ne, %odd, %c0 : i64
        %z = arith.select %on, %c255, %c0 : i64
        scf.yield %z : i64
      } else {
        %c200 = arith.constant 200 : i64
        %c100 = arith.constant 100 : i64
        %c50 = arith.constant 50 : i64
        %is0 = arith.cmpi eq, %c, %c0 : i64
        %is1 = arith.cmpi eq, %c, %c1 : i64
        %z0 = arith.select %is1, %c100, %c50 : i64
        %z = arith.select %is0, %c200, %z0 : i64
        scf.yield %z : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // A w x h P6 image of pattern kind after header hdr (13 bytes).
  func.func private @ppm(%hdr: !llvm.ptr, %w: i64, %h: i64, %kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c3 : i64
    %len = arith.addi %nb, %c13 : i64
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %x = llvm.call @memcpy(%buf, %hdr, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      scf.for %c = %c0 to %c3 step %c1 : i64 {
        %v = func.call @sample(%kind, %w, %i, %c) : (i64, i64, i64, i64) -> i64
        %o0 = arith.muli %i, %c3 : i64
        %o1 = arith.addi %o0, %c : i64
        %o = arith.addi %o1, %c13 : i64
        %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = arith.trunci %v : i64 to i8
        llvm.store %v8, %p : i8, !llvm.ptr
      }
    }
    return %buf : !llvm.ptr
  }

  // viewer_place's rect against {x, y, w, h}; code k.
  func.func private @placed(%acc: i64, %v: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %img = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %some = llvm.icmp "ne" %img, %null : !llvm.ptr
    %a0 = func.call @t_expect(%acc, %some, %k) : (i64, i1, i64) -> i64
    %px = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
    %py = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
    %pw = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
    %ph = func.call @ld(%out, %c3) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %px, %x, %k) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %py, %y, %k) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %pw, %w, %k) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %ph, %h, %k) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }

  // Loads a w x h image of pattern kind and lays it out in bw x bh;
  // checks the placement {x, y, fw, fh}; code k.
  func.func private @fit_case(%acc: i64, %v: !llvm.ptr, %hdr: !llvm.ptr, %w: i64, %h: i64,
                              %bw: i64, %bh: i64, %x: i64, %y: i64, %fw: i64, %fh: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %buf = func.call @ppm(%hdr, %w, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c3 : i64
    %len = arith.addi %nb, %c13 : i64
    %r0 = func.call @viewer_load_buf(%v, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r1 = func.call @viewer_layout(%v, %bw, %bh) : (!llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%acc, %r0, %c0, %k) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %c0, %k) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @placed(%a1, %v, %x, %y, %fw, %fh, %k) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %a2 : i64
  }

  func.func @test_viewer_fit() -> i64 attributes {test.pure} {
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
    %c48 = arith.constant 48 : i64
    %c50 = arith.constant 50 : i64
    %c64 = arith.constant 64 : i64
    %c99 = arith.constant 99 : i64
    %einval = arith.constant -22 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v = func.call @viewer_new() : () -> !llvm.ptr
    // Nothing loaded.
    %e0 = func.call @viewer_layout(%v, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %e0, %enodata, %c1) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %p0 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %p0, %null : !llvm.ptr
    %a1 = func.call @t_expect(%a0, %none, %c1) : (i64, i1, i64) -> i64
    // Wide: 99 x 20 in 50 x 50 -> 50 x 10 (round(20 * 50 / 99)), centred.
    %h99 = llvm.mlir.addressof @h99x20 : !llvm.ptr
    %a2 = func.call @fit_case(%a1, %v, %h99, %c99, %c20, %c50, %c50, %c0, %c20, %c50, %c10, %c2) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    // Tall: 20 x 99 -> 10 x 50.
    %h20 = llvm.mlir.addressof @h20x99 : !llvm.ptr
    %a3 = func.call @fit_case(%a2, %v, %h20, %c20, %c99, %c50, %c50, %c20, %c0, %c10, %c50, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    // Smaller than the box: 100 %, centred, never enlarged.
    %h64 = llvm.mlir.addressof @h64x48 : !llvm.ptr
    %bw = arith.constant 800 : i64
    %bh = arith.constant 600 : i64
    %x0 = arith.constant 368 : i64
    %y0 = arith.constant 276 : i64
    %a4 = func.call @fit_case(%a3, %v, %h64, %c64, %c48, %bw, %bh, %x0, %y0, %c64, %c48, %c4) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    // Exact multiple: 64 x 48 in 16 x 16 -> 16 x 12 at (0, 2).
    %a5 = func.call @fit_case(%a4, %v, %h64, %c64, %c48, %c16, %c16, %c0, %c2, %c16, %c12, %c5) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %info = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    func.call @viewer_info(%v, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %f = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %sw = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %pl = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %fw = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %f, %c7, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %sw, %c64, %c6) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %pl, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %fw, %c16, %c6) : (i64, i64, i64, i64) -> i64
    // Before viewer_fit the source is drawn scaled; the fitted copy is
    // kept for the same box; a copy made for a layout that changed
    // meanwhile is refused (-ESTALE).
    %i0 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %w0 = layout.load %i0, @scene_image::@width : !llvm.ptr -> i64
    %a9b = func.call @t_expect_eq(%a9, %w0, %c64, %c7) : (i64, i64, i64, i64) -> i64
    %f0 = func.call @viewer_fit(%v) : (!llvm.ptr) -> i64
    %i1 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %r1 = func.call @viewer_layout(%v, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %i2 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %kept = llvm.icmp "eq" %i1, %i2 : !llvm.ptr
    %w1 = layout.load %i1, @scene_image::@width : !llvm.ptr -> i64
    %a10a = func.call @t_expect(%a9b, %kept, %c7) : (i64, i1, i64) -> i64
    %a10b = func.call @t_expect_eq(%a10a, %w1, %c16, %c7) : (i64, i64, i64, i64) -> i64
    %a10c = func.call @t_expect_eq(%a10b, %f0, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a10c, %r1, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %c24 = arith.constant 24 : i64
    %r1b = func.call @viewer_layout(%v, %c24, %c24) : (!llvm.ptr, i64, i64) -> i64
    %want = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %need = func.call @viewer_fit_need(%v, %want) : (!llvm.ptr, !llvm.ptr) -> i1
    %nw = func.call @ld(%want, %c0) : (!llvm.ptr, i64) -> i64
    %nh = func.call @ld(%want, %c1) : (!llvm.ptr, i64) -> i64
    %src = func.call @viewer_source(%v) : (!llvm.ptr) -> !llvm.ptr
    %mk = func.call @viewer_fit_make(%src, %nw, %nh) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %r1c = func.call @viewer_layout(%v, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %ins = func.call @viewer_fit_install(%v, %mk) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @scene_image_release(%mk) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    %estale = arith.constant -116 : i64
    %c18 = arith.constant 18 : i64
    %a10d = func.call @t_expect(%a10, %need, %c7) : (i64, i1, i64) -> i64
    %a10e = func.call @t_expect_eq(%a10d, %nw, %c24, %c7) : (i64, i64, i64, i64) -> i64
    %a10f = func.call @t_expect_eq(%a10e, %nh, %c18, %c7) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10f, %ins, %estale, %c7) : (i64, i64, i64, i64) -> i64
    // 100 % about (8, 8): fitted pixel (8, 6) is source (32, 24), which
    // stays under the anchor: pan (24, 16).
    %act = layout.constant @VIEWER_ACTUAL
    %fitm = layout.constant @VIEWER_FIT
    %z0 = func.call @viewer_zoom(%v, %act, %c8, %c8) : (!llvm.ptr, i64, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %z0, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %m24 = arith.constant -24 : i64
    %m16 = arith.constant -16 : i64
    %a13 = func.call @placed(%a12, %v, %m24, %m16, %c64, %c48, %c8) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Panning clamps to the source minus the box: x at most 48, y at 0.
    %big = arith.constant 100 : i64
    %mbig = arith.constant -100 : i64
    %pn = func.call @viewer_pan(%v, %big, %mbig) : (!llvm.ptr, i64, i64) -> i64
    %m48 = arith.constant -48 : i64
    %a14 = func.call @t_expect_eq(%a13, %pn, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %a15 = func.call @placed(%a14, %v, %m48, %c0, %c64, %c48, %c9) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // A larger box (but smaller than the image) keeps the pan in range.
    %c40 = arith.constant 40 : i64
    %r2 = func.call @viewer_layout(%v, %c40, %c40) : (!llvm.ptr, i64, i64) -> i64
    %m24b = arith.constant -24 : i64
    %a16 = func.call @placed(%a15, %v, %m24b, %c0, %c64, %c48, %c10) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Back to fit (40 x 30 at (0, 5)); pan does nothing there.
    %z1 = func.call @viewer_zoom(%v, %fitm, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %pn2 = func.call @viewer_pan(%v, %c5, %c5) : (!llvm.ptr, i64, i64) -> i64
    %c30 = arith.constant 30 : i64
    %a17 = func.call @placed(%a16, %v, %c0, %c5, %c40, %c30, %c11) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %a18 = func.call @t_expect_eq(%a17, %z1, %c0, %c11) : (i64, i64, i64, i64) -> i64
    // Errors.
    %e1 = func.call @viewer_zoom(%v, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %e2 = func.call @viewer_layout(%v, %c0, %c16) : (!llvm.ptr, i64, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %e1, %einval, %c12) : (i64, i64, i64, i64) -> i64
    %a20 = func.call @t_expect_eq(%a19, %e2, %einval, %c12) : (i64, i64, i64, i64) -> i64
    // A new image is not laid out until viewer_layout.
    %buf = func.call @ppm(%h64, %c64, %c48, %c0) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %len = arith.constant 9229 : i64
    %r3 = func.call @viewer_load_buf(%v, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %e3 = func.call @viewer_zoom(%v, %act, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %e4 = func.call @viewer_pan(%v, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %a21 = func.call @t_expect_eq(%a20, %r3, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %a22 = func.call @t_expect_eq(%a21, %e3, %enodata, %c13) : (i64, i64, i64, i64) -> i64
    %a23 = func.call @t_expect_eq(%a22, %e4, %enodata, %c13) : (i64, i64, i64, i64) -> i64
    func.call @viewer_free(%v) : (!llvm.ptr) -> ()
    return %a23 : i64
  }

  //===-- downscale quality --------------------------------------------------===//

  // Fitted pixels of a w x h pattern-kind image in a bw x bh box.
  func.func private @fitted(%v: !llvm.ptr, %hdr: !llvm.ptr, %w: i64, %h: i64, %kind: i64, %bw: i64, %bh: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %buf = func.call @ppm(%hdr, %w, %h, %kind) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c3 : i64
    %len = arith.addi %nb, %c13 : i64
    %r0 = func.call @viewer_load_buf(%v, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r1 = func.call @viewer_layout(%v, %bw, %bh) : (!llvm.ptr, i64, i64) -> i64
    %r2 = func.call @viewer_fit(%v) : (!llvm.ptr) -> i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %img = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    return %px : !llvm.ptr
  }

  func.func @test_viewer_downscale() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c37 = arith.constant 37 : i64
    %c23 = arith.constant 23 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %v = func.call @viewer_new() : () -> !llvm.ptr
    // Noise 64 x 48 -> 16 x 12: each pixel the rounded mean of its 4 x 4
    // block, channel by channel, opaque.
    %h64 = llvm.mlir.addressof @h64x48 : !llvm.ptr
    %px = func.call @fitted(%v, %h64, %c64, %c48, %c0, %c16, %c16) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> !llvm.ptr
    %bad = scf.for %y = %c0 to %c12 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %e1 = scf.for %x = %c0 to %c16 step %c1 iter_args(%e2 = %e) -> (i64) : i64 {
        %r0 = arith.muli %y, %c16 : i64
        %di = arith.addi %r0, %x : i64
        %got = func.call @w32(%px, %di) : (!llvm.ptr, i64) -> i64
        %want = scf.for %c = %c0 to %c3 step %c1 iter_args(%wv = %c0) -> (i64) : i64 {
          %sum = scf.for %j = %c0 to %c16 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
            %jy = arith.divui %j, %c4 : i64
            %jx = arith.remui %j, %c4 : i64
            %y4 = arith.muli %y, %c4 : i64
            %x4 = arith.muli %x, %c4 : i64
            %sy = arith.addi %y4, %jy : i64
            %sx = arith.addi %x4, %jx : i64
            %row = arith.muli %sy, %c64 : i64
            %si = arith.addi %row, %sx : i64
            %val = func.call @sample(%c0, %c64, %si, %c) : (i64, i64, i64, i64) -> i64
            %s1 = arith.addi %s, %val : i64
            scf.yield %s1 : i64
          }
          %r = arith.addi %sum, %c8 : i64
          %mean = arith.divui %r, %c16 : i64
          // Channel c is byte 2 - c of 0xAARRGGBB.
          %sh0 = arith.subi %c2, %c : i64
          %sh = arith.muli %sh0, %c8 : i64
          %placed = arith.shli %mean, %sh : i64
          %wv1 = arith.ori %wv, %placed : i64
          scf.yield %wv1 : i64
        }
        %alpha = arith.constant 4278190080 : i64
        %want2 = arith.ori %want, %alpha : i64
        %ne = arith.cmpi ne, %got, %want2 : i64
        %one = arith.extui %ne : i1 to i64
        %e3 = arith.addi %e2, %one : i64
        scf.yield %e3 : i64
      }
      scf.yield %e1 : i64
    }
    %a0 = func.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // A 1-pixel checkerboard 32 x 32 -> 8 x 8: every pixel 127.5 rounded
    // up (point sampling would keep pure black or white).
    %h32 = llvm.mlir.addressof @h32x32 : !llvm.ptr
    %px2 = func.call @fitted(%v, %h32, %c32, %c32, %c1, %c8, %c8) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> !llvm.ptr
    %grey = arith.constant 4286611584 : i64
    %bad2 = scf.for %i = %c0 to %c64 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %got = func.call @w32(%px2, %i) : (!llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %got, %grey : i64
      %one = arith.extui %ne : i1 to i64
      %e1 = arith.addi %e, %one : i64
      scf.yield %e1 : i64
    }
    %a1 = func.call @t_expect_eq(%a0, %bad2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Flat (200, 100, 50) 37 x 23 -> 10 x 6 (non-integer ratios): exact.
    %h37 = llvm.mlir.addressof @h37x23 : !llvm.ptr
    %px3 = func.call @fitted(%v, %h37, %c37, %c23, %c2, %c10, %c10) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> !llvm.ptr
    %flat = arith.constant 4291322930 : i64
    %c60 = arith.constant 60 : i64
    %bad3 = scf.for %i = %c0 to %c60 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %got = func.call @w32(%px3, %i) : (!llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %got, %flat : i64
      %one = arith.extui %ne : i1 to i64
      %e1 = arith.addi %e, %one : i64
      scf.yield %e1 : i64
    }
    %a2 = func.call @t_expect_eq(%a1, %bad3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    func.call @viewer_info(%v, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %c5 = arith.constant 5 : i64
    %fw = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
    %fh = func.call @ld(%info, %c6) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %fw, %c10, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %fh, %c6, %c4) : (i64, i64, i64, i64) -> i64
    func.call @viewer_free(%v) : (!llvm.ptr) -> ()
    return %a4 : i64
  }

  //===-- decode ------------------------------------------------------------===//

  func.func @test_viewer_decode() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v = func.call @viewer_new() : () -> !llvm.ptr
    %info = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    // The JPEG fixture (64 x 48 4:2:0) as words: a 16 x 12 fitted copy.
    %jpg = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %jl = arith.constant 1449 : i64
    %r0 = func.call @viewer_load_buf(%v, %jpg, %jl, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %l0 = func.call @viewer_layout(%v, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %fit0 = func.call @viewer_fit(%v) : (!llvm.ptr) -> i64
    %a0x = func.call @t_expect_eq(%c0, %fit0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%a0x, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %l0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %img0 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %w0 = layout.load %img0, @scene_image::@width : !llvm.ptr -> i64
    %a2 = func.call @t_expect_eq(%a1, %w0, %c16, %c1) : (i64, i64, i64, i64) -> i64
    func.call @viewer_info(%v, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %f0 = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %p0 = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %f0, %c3, %c2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %p0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Failed loads leave the image and its layout.
    %junk = llvm.mlir.addressof @junk : !llvm.ptr
    %c23 = arith.constant 23 : i64
    %e0 = func.call @viewer_load_buf(%v, %junk, %c23, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e1 = func.call @viewer_load_buf(%v, %jpg, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @viewer_load_buf(%v, %jpg, %cm1, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %half = arith.constant 100 : i64
    %e3 = func.call @viewer_load_buf(%v, %jpg, %half, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e4 = func.call @viewer_load_buf(%v, %jpg, %half, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %h64 = llvm.mlir.addressof @h64x48 : !llvm.ptr
    %pp = func.call @ppm(%h64, %c64, %c48, %c0) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %short = arith.constant 9000 : i64
    %e5 = func.call @viewer_load_buf(%v, %pp, %short, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%pp) : (!llvm.ptr) -> ()
    %a5 = func.call @t_expect_eq(%a4, %e0, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %e1, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %e2, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %e3, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e4, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %e5, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %img1 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %same = llvm.icmp "eq" %img1, %img0 : !llvm.ptr
    %a11 = func.call @t_expect(%a10, %same, %c6) : (i64, i1, i64) -> i64
    // Planar: the source-size Y'CbCr image itself, drawn at 16 x 12.
    %r1 = func.call @viewer_load_buf(%v, %jpg, %jl, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %l1 = func.call @viewer_layout(%v, %c16, %c16) : (!llvm.ptr, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %r1, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %l1, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %img2 = func.call @viewer_place(%v, %out) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %fmt = layout.load %img2, @scene_image::@format : !llvm.ptr -> i64
    %w2 = layout.load %img2, @scene_image::@width : !llvm.ptr -> i64
    %ycc = layout.constant @SCENE_IMAGE_YCBCR
    %a14 = func.call @t_expect_eq(%a13, %fmt, %ycc, %c8) : (i64, i64, i64, i64) -> i64
    %a15 = func.call @t_expect_eq(%a14, %w2, %c64, %c8) : (i64, i64, i64, i64) -> i64
    %pw = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
    %ph = func.call @ld(%out, %c3) : (!llvm.ptr, i64) -> i64
    %c9 = arith.constant 9 : i64
    %a16 = func.call @t_expect_eq(%a15, %pw, %c16, %c9) : (i64, i64, i64, i64) -> i64
    %a17 = func.call @t_expect_eq(%a16, %ph, %c12, %c9) : (i64, i64, i64, i64) -> i64
    func.call @viewer_info(%v, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %p1 = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %f1 = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %c10 = arith.constant 10 : i64
    %a18 = func.call @t_expect_eq(%a17, %p1, %c1, %c10) : (i64, i64, i64, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %f1, %c3, %c10) : (i64, i64, i64, i64) -> i64
    // A non-JPEG asked for planar decodes as words.
    %pp2 = func.call @ppm(%h64, %c64, %c48, %c0) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %full = arith.constant 9229 : i64
    %r2 = func.call @viewer_load_buf(%v, %pp2, %full, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%pp2) : (!llvm.ptr) -> ()
    func.call @viewer_info(%v, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %p2 = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %f2 = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %a20 = func.call @t_expect_eq(%a19, %r2, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %a21 = func.call @t_expect_eq(%a20, %p2, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %a22 = func.call @t_expect_eq(%a21, %f2, %c7, %c11) : (i64, i64, i64, i64) -> i64
    func.call @viewer_free(%v) : (!llvm.ptr) -> ()
    return %a22 : i64
  }
}
