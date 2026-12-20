// Blend-mode specialisation of the CPU canvas (guest/render/canvas.mlir
// header "Blend modes", spec §25.2), measured against the form it
// replaced.  The @dyn_* functions below are that form, kept here verbatim
// as the reference and the baseline: one general per-pixel kernel
// (dyn_plot) that tests the clip mask, the coverage and the source's
// opacity at every pixel and decodes a constant color's linear channels
// per blended pixel, and spans that pick their path per span.  The
// production entry points (canvas_fill_rect, ...) run the loops
// ring0-specialize copied per mode.
//
// test_canvas_blend_bench: twelve draws of 256 x 256 pixels covering the
// production modes - opaque and translucent rects (store, 8-wide blend),
// the same under a rounded-rect clip mask, an 8-bit coverage mask (glyph)
// in an opaque and a translucent color, an LCD mask, a same-size image at
// opacity 255 and 128, a translucent disc of radius 126 (its 254 x 254
// box), and an opaque same-size image (the wallpaper's and the frost's
// exact copy) without and under the clip mask, and the coverage mask of
// a disc of radius 120 (a path tile or a large glyph: a solid interior,
// an anti-aliased edge, nothing outside) in an opaque color - each first
// drawn by both
// forms over an opaque and over a translucent destination, the results
// compared bitwise; then 15 rounds of 2 draws per form over the opaque
// destination (the framebuffer's case), the form drawn first alternating
// between rounds, printing each form's rate in its fastest round and the
// ratio of the two fastest times (preemption on a loaded host only ever
// adds time, so the minimum is the robust estimate):
//   canvas blend: <draw> <dynamic> -> <specialised> Mpixel/s, speed-up <s>x
// test_canvas_clip_bench: canvas_clip_shape of a 256 x 256 rounded rect
// of radius 32, into a fresh mask and multiplied into an existing one
// (a rounded layer inside another), each checked byte for byte against
// the shape's per-pixel coverage (the disc coverage in the corner bands,
// 255 elsewhere; the nested mask its mul255 square) and timed as the
// fastest of 15 rounds:
//   canvas clip: rrect fresh <ns> ns, nested <ns> ns
// Coverage and image pixels are pseudo-random (a quarter of the coverage
// 0, a quarter 255, the rest partial; image alphas uniform), so the
// per-pixel tests see unpredictable data.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_clip_shape(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_circle(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @canvas_fill_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_mask_lcd(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.mlir.global external constant @SRGB_DEC_T() : !llvm.array<256 x i32>
  llvm.mlir.global external constant @SRGB_ENC_T() : !llvm.array<16384 x i8>
  func.func private @isqrt(i64) -> i64
  func.func private @sh_affine_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @sh_affine_map(!llvm.ptr, i64, i64) -> (i64, i64)
  func.func private @tex_bilinear(!llvm.ptr, i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @m_head("canvas blend: \00")
  llvm.mlir.global internal constant @m_clip("canvas clip: rrect fresh \00")
  llvm.mlir.global internal constant @m_nested(" ns, nested \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")
  llvm.mlir.global internal constant @m_arrow(" -> \00")
  llvm.mlir.global internal constant @m_unit(" Mpixel/s, speed-up \00")
  llvm.mlir.global internal constant @m_times("x\0A\00")
  llvm.mlir.global internal constant @names("rect_opaque\00\00\00\00\00\00\00\00\00\00\00\00\00rect_over\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00rect_mask_opaque\00\00\00\00\00\00\00\00rect_mask_over\00\00\00\00\00\00\00\00\00\00glyph_opaque\00\00\00\00\00\00\00\00\00\00\00\00glyph_over\00\00\00\00\00\00\00\00\00\00\00\00\00\00lcd_opaque\00\00\00\00\00\00\00\00\00\00\00\00\00\00image\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00image_alpha\00\00\00\00\00\00\00\00\00\00\00\00\00circle_over\00\00\00\00\00\00\00\00\00\00\00\00\00image_opaque\00\00\00\00\00\00\00\00\00\00\00\00image_mask\00\00\00\00\00\00\00\00\00\00\00\00\00\00mask_shape\00\00\00\00\00\00\00\00\00\00\00\00\00\00")

  //===-- the dynamic-dispatch form (canvas.mlir before ring0-specialize) --===//

  // Address of pixel (x, y); the caller has clipped.
  func.func private @dyn_pixel_at(%c: !llvm.ptr, %x: i64, %y: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %px = layout.load %c, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %stride = layout.load %c, @canvas::@stride : !llvm.ptr -> i64
    %ro = arith.muli %y, %stride : i64
    %co = arith.muli %x, %c4 : i64
    %o = arith.addi %ro, %co : i64
    %p = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // x * y / 255 rounded to nearest (Blinn), x and y in 0..255.
  func.func private @dyn_mul255(%x: i64, %y: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %m = arith.muli %x, %y : i64
    %t = arith.addi %m, %c128 : i64
    %t8 = arith.shrui %t, %c8 : i64
    %s = arith.addi %t, %t8 : i64
    %r = arith.shrui %s, %c8 : i64
    return %r : i64
  }

  // t / 255 through the reciprocal 257 / 2^16, rounded: (257 t + 2^15) >>
  // 16, for 0 <= t <= 16383 * 255 (below 2^31 in a 32-bit lane; within
  // 1/16 of t / 255).
  func.func private @dyn_div255(%t: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %k = arith.constant 257 : i64
    %h = arith.constant 32768 : i64
    %m = arith.muli %t, %k : i64
    %s = arith.addi %m, %h : i64
    %r = arith.shrui %s, %c16 : i64
    return %r : i64
  }

  // Linear light (0..16383) of the sRGB code v.
  func.func private @dyn_lin(%v: i64) -> i64 {
    %t = llvm.mlir.addressof @SRGB_DEC_T : !llvm.ptr
    %p = llvm.getelementptr %t[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %x = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %x : i32 to i64
    return %r : i64
  }

  // sRGB code of the linear level l (0..16383).
  func.func private @dyn_enc(%l: i64) -> i64 {
    %t = llvm.mlir.addressof @SRGB_ENC_T : !llvm.ptr
    %p = llvm.getelementptr %t[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.load %p : !llvm.ptr -> i8
    %r = arith.extui %x : i8 to i64
    return %r : i64
  }

  // The encoded channel of premultiplied channel p at alpha a (1..255):
  // round(255 p / a), at most 255.
  func.func private @dyn_unpremul(%p: i64, %a: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %opaque = arith.cmpi eq, %a, %c255 : i64
    %r = scf.if %opaque -> (i64) {
      scf.yield %p : i64
    } else {
      %n = arith.muli %p, %c255 : i64
      %h = arith.shrui %a, %c1 : i64
      %nh = arith.addi %n, %h : i64
      %q = arith.divui %nh, %a : i64
      %m = arith.minui %q, %c255 : i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  // Channel at bit `sh` of a 32-bit pixel.
  func.func private @dyn_chan(%v: i64, %sh: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %s = arith.shrui %v, %sh : i64
    %r = arith.andi %s, %c255 : i64
    return %r : i64
  }

  // Linear light of the unpremultiplied R, G, B of a premultiplied color
  // with alpha > 0.
  func.func private @dyn_src_lin(%color: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %a = arith.shrui %color, %c24 : i64
    %r = func.call @dyn_chan(%color, %c16) : (i64, i64) -> i64
    %g = func.call @dyn_chan(%color, %c8) : (i64, i64) -> i64
    %b = func.call @dyn_chan(%color, %c0) : (i64, i64) -> i64
    %er = func.call @dyn_unpremul(%r, %a) : (i64, i64) -> i64
    %eg = func.call @dyn_unpremul(%g, %a) : (i64, i64) -> i64
    %eb = func.call @dyn_unpremul(%b, %a) : (i64, i64) -> i64
    %lr = func.call @dyn_lin(%er) : (i64) -> i64
    %lg = func.call @dyn_lin(%eg) : (i64) -> i64
    %lb = func.call @dyn_lin(%eb) : (i64) -> i64
    return %lr, %lg, %lb : i64, i64, i64
  }

  // One channel over an opaque destination channel dc: source linear l at
  // alpha a, enc(div255(l a + lin(dc) (255 - a))).
  func.func private @dyn_chan_opaque(%dc: i64, %l: i64, %a: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %ia = arith.subi %c255, %a : i64
    %dl = func.call @dyn_lin(%dc) : (i64) -> i64
    %t0 = arith.muli %l, %a : i64
    %t1 = arith.muli %dl, %ia : i64
    %t = arith.addi %t0, %t1 : i64
    %q = func.call @dyn_div255(%t) : (i64) -> i64
    %o = func.call @dyn_enc(%q) : (i64) -> i64
    return %o : i64
  }

  // One channel over a destination channel dc of alpha da < 255, the
  // result alpha being ao > 0: premultiplied linear values (linear level
  // times alpha) P_d = lin(unpremul(dc, da)) da and
  // P_o = l a + round(P_d (255 - a) / 255), re-encoded unpremultiplied
  // and premultiplied again: mul255(ao, enc(min(round(P_o / ao), 16383))).
  func.func private @dyn_chan_general(%dc: i64, %da: i64, %l: i64, %a: i64, %ao: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c127 = arith.constant 127 : i64
    %c255 = arith.constant 255 : i64
    %top = arith.constant 16383 : i64
    %has = arith.cmpi ne, %da, %c0 : i64
    %pd = scf.if %has -> (i64) {
      %e = func.call @dyn_unpremul(%dc, %da) : (i64, i64) -> i64
      %dl = func.call @dyn_lin(%e) : (i64) -> i64
      %p = arith.muli %dl, %da : i64
      scf.yield %p : i64
    } else {
      scf.yield %c0 : i64
    }
    %ia = arith.subi %c255, %a : i64
    %kp = arith.muli %pd, %ia : i64
    %kr = arith.addi %kp, %c127 : i64
    %keep = arith.divui %kr, %c255 : i64
    %sp = arith.muli %l, %a : i64
    %po = arith.addi %sp, %keep : i64
    %h = arith.shrui %ao, %c1 : i64
    %ph = arith.addi %po, %h : i64
    %q = arith.divui %ph, %ao : i64
    %lo = arith.minui %q, %top : i64
    %e = func.call @dyn_enc(%lo) : (i64) -> i64
    %o = func.call @dyn_mul255(%ao, %e) : (i64, i64) -> i64
    return %o : i64
  }

  // Linear-light source-over of a source with linear channels (lr, lg, lb)
  // at per-channel alphas (ar, ag, ab), not all 0, onto the pixel d (header:
  // opaque and translucent destinations).
  func.func private @dyn_blend(%d: i64, %lr: i64, %lg: i64, %lb: i64, %ar: i64, %ag: i64, %ab: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %da = arith.shrui %d, %c24 : i64
    %dr = func.call @dyn_chan(%d, %c16) : (i64, i64) -> i64
    %dg = func.call @dyn_chan(%d, %c8) : (i64, i64) -> i64
    %db = func.call @dyn_chan(%d, %c0) : (i64, i64) -> i64
    %opaque = arith.cmpi eq, %da, %c255 : i64
    %r:4 = scf.if %opaque -> (i64, i64, i64, i64) {
      %or = func.call @dyn_chan_opaque(%dr, %lr, %ar) : (i64, i64, i64) -> i64
      %og = func.call @dyn_chan_opaque(%dg, %lg, %ag) : (i64, i64, i64) -> i64
      %ob = func.call @dyn_chan_opaque(%db, %lb, %ab) : (i64, i64, i64) -> i64
      scf.yield %c255, %or, %og, %ob : i64, i64, i64, i64
    } else {
      %m0 = arith.maxui %ar, %ag : i64
      %aa = arith.maxui %m0, %ab : i64
      %ia = arith.subi %c255, %aa : i64
      %dk = func.call @dyn_mul255(%da, %ia) : (i64, i64) -> i64
      %ao = arith.addi %aa, %dk : i64
      %or = func.call @dyn_chan_general(%dr, %da, %lr, %ar, %ao) : (i64, i64, i64, i64, i64) -> i64
      %og = func.call @dyn_chan_general(%dg, %da, %lg, %ag, %ao) : (i64, i64, i64, i64, i64) -> i64
      %ob = func.call @dyn_chan_general(%db, %da, %lb, %ab, %ao) : (i64, i64, i64, i64, i64) -> i64
      scf.yield %ao, %or, %og, %ob : i64, i64, i64, i64
    }
    %a24 = arith.shli %r#0, %c24 : i64
    %r16 = arith.shli %r#1, %c16 : i64
    %g8 = arith.shli %r#2, %c8 : i64
    %ar16 = arith.ori %a24, %r16 : i64
    %arg = arith.ori %ar16, %g8 : i64
    %o = arith.ori %arg, %r#3 : i64
    return %o : i64
  }

  func.func private @dyn_over(%src: i64, %dst: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %sa = arith.shrui %src, %c24 : i64
    %opaque = arith.cmpi eq, %sa, %c255 : i64
    %none = arith.cmpi eq, %sa, %c0 : i64
    %r = scf.if %opaque -> (i64) {
      scf.yield %src : i64
    } else {
      %r2 = scf.if %none -> (i64) {
        scf.yield %dst : i64
      } else {
        %l:3 = func.call @dyn_src_lin(%src) : (i64) -> (i64, i64, i64)
        %o = func.call @dyn_blend(%dst, %l#0, %l#1, %l#2, %sa, %sa, %sa) : (i64, i64, i64, i64, i64, i64, i64) -> i64
        scf.yield %o : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // One pixel of color at coverage cov (0..255): effective alpha
  // a = mul255(color alpha, cov); 255 stores the color, 0 leaves the
  // pixel, anything else blends.
  func.func private @dyn_plot(%p: !llvm.ptr, %color: i64, %cov: i64) {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %sa = arith.shrui %color, %c24 : i64
    %ea = func.call @dyn_mul255(%sa, %cov) : (i64, i64) -> i64
    %store = arith.cmpi eq, %ea, %c255 : i64
    scf.if %store {
      %s32 = arith.trunci %color : i64 to i32
      llvm.store %s32, %p : i32, !llvm.ptr
    } else {
      %some = arith.cmpi ne, %ea, %c0 : i64
      scf.if %some {
        %d = llvm.load %p : !llvm.ptr -> i32
        %d64 = arith.extui %d : i32 to i64
        // Full coverage is plain source-over of the color.
        %full = arith.cmpi eq, %cov, %c255 : i64
        %o = scf.if %full -> (i64) {
          %f = func.call @dyn_over(%color, %d64) : (i64, i64) -> i64
          scf.yield %f : i64
        } else {
          %l:3 = func.call @dyn_src_lin(%color) : (i64) -> (i64, i64, i64)
          %b = func.call @dyn_blend(%d64, %l#0, %l#1, %l#2, %ea, %ea, %ea) : (i64, i64, i64, i64, i64, i64, i64) -> i64
          scf.yield %b : i64
        }
        %o32 = arith.trunci %o : i64 to i32
        llvm.store %o32, %p : i32, !llvm.ptr
      }
    }
    return
  }

  // Clip-mask value (0..255) at pixel (x, y), or 255 without a mask.
  func.func private @dyn_mask_at(%c: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %m = layout.load %c, @canvas::@mask : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %m, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c255 : i64
    } else {
      %mx0 = layout.load %c, @canvas::@mask_x : !llvm.ptr -> i64
      %my0 = layout.load %c, @canvas::@mask_y : !llvm.ptr -> i64
      %ms = layout.load %c, @canvas::@mask_stride : !llvm.ptr -> i64
      %mx = arith.subi %x, %mx0 : i64
      %my = arith.subi %y, %my0 : i64
      %ro = arith.muli %my, %ms : i64
      %o = arith.addi %ro, %mx : i64
      %mp = llvm.getelementptr %m[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v8 = llvm.load %mp : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Pixel (x, y) (inside the clip) of color at coverage cov times the clip
  // mask there.
  func.func private @dyn_plot_at(%c: !llvm.ptr, %x: i64, %y: i64, %color: i64, %cov: i64) {
    %m = func.call @dyn_mask_at(%c, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %k = func.call @dyn_mul255(%cov, %m) : (i64, i64) -> i64
    %p = func.call @dyn_pixel_at(%c, %x, %y) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    func.call @dyn_plot(%p, %color, %k) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // One channel (bit sh) of 8 opaque destination pixels under a constant
  // source of linear level l at alpha a (ia = 255 - a), in 32-bit lanes:
  // chan_opaque's arithmetic with gathers from the two tables.
  func.func private @dyn_chan8(%d: vector<8xi32>, %sh: vector<8xi32>, %l: vector<8xi32>, %a: vector<8xi32>, %ia: vector<8xi32>, %dec: memref<?xi32>, %enc: memref<?xi8>) -> vector<8xi32> {
    %c0 = arith.constant 0 : index
    %m8 = arith.constant dense<255> : vector<8xi32>
    %k = arith.constant dense<257> : vector<8xi32>
    %h = arith.constant dense<32768> : vector<8xi32>
    %s16 = arith.constant dense<16> : vector<8xi32>
    %all = arith.constant dense<true> : vector<8xi1>
    %z32 = arith.constant dense<0> : vector<8xi32>
    %z8 = arith.constant dense<0> : vector<8xi8>
    %s = arith.shrui %d, %sh : vector<8xi32>
    %v = arith.andi %s, %m8 : vector<8xi32>
    %dl = vector.gather %dec[%c0][%v], %all, %z32 : memref<?xi32>, vector<8xi32>, vector<8xi1>, vector<8xi32> into vector<8xi32>
    %t0 = arith.muli %l, %a : vector<8xi32>
    %t1 = arith.muli %dl, %ia : vector<8xi32>
    %t = arith.addi %t0, %t1 : vector<8xi32>
    %tk = arith.muli %t, %k : vector<8xi32>
    %th = arith.addi %tk, %h : vector<8xi32>
    %q = arith.shrui %th, %s16 : vector<8xi32>
    %e8 = vector.gather %enc[%c0][%q], %all, %z8 : memref<?xi8>, vector<8xi32>, vector<8xi1>, vector<8xi8> into vector<8xi8>
    %e = arith.extui %e8 : vector<8xi8> to vector<8xi32>
    %o = arith.shli %e, %sh : vector<8xi32>
    return %o : vector<8xi32>
  }

  // Full-coverage span [x0, x1) of row y (clipped by the caller), 8 pixels
  // per step.  Opaque colors store without reading the destination (masked
  // store for the last partial step); translucent ones blend 8 pixels at
  // once when all 8 destinations are opaque (chan8: bitwise blend's opaque
  // path), else and in the last partial step per pixel.
  func.func private @dyn_span(%c: !llvm.ptr, %y: i64, %x0: i64, %x1: i64, %color: i64) {
    %m = layout.load %c, @canvas::@mask : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %masked = llvm.icmp "ne" %m, %z : !llvm.ptr
    scf.if %masked {
      // The complex-clip path: every pixel at its mask coverage.
      %one = arith.constant 1 : i64
      %full = arith.constant 255 : i64
      scf.for %x = %x0 to %x1 step %one : i64 {
        func.call @dyn_plot_at(%c, %x, %y, %color, %full) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    } else {
      func.call @dyn_span_fast(%c, %y, %x0, %x1, %color) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  // span without a clip mask.
  func.func private @dyn_span_fast(%c: !llvm.ptr, %y: i64, %x0: i64, %x1: i64, %color: i64) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %m8 = arith.constant -8 : index
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c16384 = arith.constant 16384 : i64
    %pad = arith.constant 0 : i32
    %n64 = arith.subi %x1, %x0 : i64
    %row = func.call @dyn_pixel_at(%c, %x0, %y) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %px = layout.view %row sizes(%n64) strides(%one) : memref<?xi32>
    %n = arith.index_cast %n64 : i64 to index
    %full = arith.andi %n, %m8 : index
    %partial = arith.cmpi ult, %full, %n : index
    %a = arith.shrui %color, %c24 : i64
    %opaque = arith.cmpi eq, %a, %c255 : i64
    %clear = arith.cmpi eq, %a, %zero : i64
    %s32 = arith.trunci %color : i64 to i32
    %sv = vector.broadcast %s32 : i32 to vector<8xi32>
    scf.if %opaque {
      scf.for %i = %c0 to %full step %c8 {
        vector.transfer_write %sv, %px[%i] {in_bounds = [true]} : vector<8xi32>, memref<?xi32>
      }
      scf.if %partial {
        vector.transfer_write %sv, %px[%full] : vector<8xi32>, memref<?xi32>
      }
    } else {
      scf.if %clear {
      } else {
        %l:3 = func.call @dyn_src_lin(%color) : (i64) -> (i64, i64, i64)
        %dp = llvm.mlir.addressof @SRGB_DEC_T : !llvm.ptr
        %ep = llvm.mlir.addressof @SRGB_ENC_T : !llvm.ptr
        %dec = layout.view %dp sizes(%c256) strides(%one) : memref<?xi32>
        %enc = layout.view %ep sizes(%c16384) strides(%one) : memref<?xi8>
        %lr32 = arith.trunci %l#0 : i64 to i32
        %lg32 = arith.trunci %l#1 : i64 to i32
        %lb32 = arith.trunci %l#2 : i64 to i32
        %a32 = arith.trunci %a : i64 to i32
        %ia64 = arith.subi %c255, %a : i64
        %ia32 = arith.trunci %ia64 : i64 to i32
        %lrv = vector.broadcast %lr32 : i32 to vector<8xi32>
        %lgv = vector.broadcast %lg32 : i32 to vector<8xi32>
        %lbv = vector.broadcast %lb32 : i32 to vector<8xi32>
        %av = vector.broadcast %a32 : i32 to vector<8xi32>
        %iav = vector.broadcast %ia32 : i32 to vector<8xi32>
        %sh16 = arith.constant dense<16> : vector<8xi32>
        %sh8 = arith.constant dense<8> : vector<8xi32>
        %sh0 = arith.constant dense<0> : vector<8xi32>
        %sh24 = arith.constant dense<24> : vector<8xi32>
        %ff = arith.constant dense<255> : vector<8xi32>
        %alpha = arith.constant dense<-16777216> : vector<8xi32>
        scf.for %i = %c0 to %full step %c8 {
          %d = vector.transfer_read %px[%i], %pad {in_bounds = [true]} : memref<?xi32>, vector<8xi32>
          %da = arith.shrui %d, %sh24 : vector<8xi32>
          %isop = arith.cmpi eq, %da, %ff : vector<8xi32>
          %allop = vector.reduction <and>, %isop : vector<8xi1> into i1
          scf.if %allop {
            %or = func.call @dyn_chan8(%d, %sh16, %lrv, %av, %iav, %dec, %enc) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, memref<?xi32>, memref<?xi8>) -> vector<8xi32>
            %og = func.call @dyn_chan8(%d, %sh8, %lgv, %av, %iav, %dec, %enc) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, memref<?xi32>, memref<?xi8>) -> vector<8xi32>
            %ob = func.call @dyn_chan8(%d, %sh0, %lbv, %av, %iav, %dec, %enc) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, memref<?xi32>, memref<?xi8>) -> vector<8xi32>
            %rg = arith.ori %or, %og : vector<8xi32>
            %rgb = arith.ori %rg, %ob : vector<8xi32>
            %o = arith.ori %rgb, %alpha : vector<8xi32>
            vector.transfer_write %o, %px[%i] {in_bounds = [true]} : vector<8xi32>, memref<?xi32>
          } else {
            %i64 = arith.index_cast %i : index to i64
            %xs = arith.addi %x0, %i64 : i64
            %c8i = arith.constant 8 : i64
            %xe = arith.addi %xs, %c8i : i64
            func.call @dyn_blend_run(%c, %y, %xs, %xe, %l#0, %l#1, %l#2, %a) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
          }
        }
        %f64 = arith.index_cast %full : index to i64
        %xt = arith.addi %x0, %f64 : i64
        func.call @dyn_blend_run(%c, %y, %xt, %x1, %l#0, %l#1, %l#2, %a) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
    }
    return
  }

  // Pixels [x0, x1) of row y blended one at a time (source linear
  // channels, alpha a in 1..254).
  func.func private @dyn_blend_run(%c: !llvm.ptr, %y: i64, %x0: i64, %x1: i64, %lr: i64, %lg: i64, %lb: i64, %a: i64) {
    %c1 = arith.constant 1 : i64
    scf.for %x = %x0 to %x1 step %c1 : i64 {
      %p = func.call @dyn_pixel_at(%c, %x, %y) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %d = llvm.load %p : !llvm.ptr -> i32
      %d64 = arith.extui %d : i32 to i64
      %o = func.call @dyn_blend(%d64, %lr, %lg, %lb, %a, %a, %a) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %o32 = arith.trunci %o : i64 to i32
      llvm.store %o32, %p : i32, !llvm.ptr
    }
    return
  }

  // Clip rectangle words 4..7 intersected with [x0, x1) x [y0, y1).
  func.func private @dyn_clipped(%c: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64) -> (i64, i64, i64, i64) {
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %cx0 = layout.load %c, @canvas::@clip_x0 : !llvm.ptr -> i64
    %cy0 = layout.load %c, @canvas::@clip_y0 : !llvm.ptr -> i64
    %cx1 = layout.load %c, @canvas::@clip_x1 : !llvm.ptr -> i64
    %cy1 = layout.load %c, @canvas::@clip_y1 : !llvm.ptr -> i64
    %a0 = arith.maxsi %x0, %cx0 : i64
    %b0 = arith.maxsi %y0, %cy0 : i64
    %a1 = arith.minsi %x1, %cx1 : i64
    %b1 = arith.minsi %y1, %cy1 : i64
    return %a0, %b0, %a1, %b1 : i64, i64, i64, i64
  }

  func.func private @dyn_fill_rect(%c: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %color: i64) {
    %c1 = arith.constant 1 : i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %r:4 = func.call @dyn_clipped(%c, %x, %y, %xe, %ye) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %wide = arith.cmpi slt, %r#0, %r#2 : i64
    scf.if %wide {
      scf.for %row = %r#1 to %r#3 step %c1 : i64 {
        func.call @dyn_span(%c, %row, %r#0, %r#2, %color) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    return
  }

  // Coverage (0..255) of the pixel whose center is (dx2, dy2) half pixels
  // from a disc center, for radius r256 (1/256 pixel).  Distance d in 1/256
  // pixel is sqrt(dx2^2 + dy2^2) * 128; coverage clamp(r - d + 128, 0, 255).
  func.func private @dyn_disc_cov(%dx2: i64, %dy2: i64, %r256: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %k = arith.constant 16384 : i64
    %xx = arith.muli %dx2, %dx2 : i64
    %yy = arith.muli %dy2, %dy2 : i64
    %q = arith.addi %xx, %yy : i64
    %qs = arith.muli %q, %k : i64
    %inner = arith.subi %r256, %c128 : i64
    %outer = arith.addi %r256, %c128 : i64
    %ii = arith.muli %inner, %inner : i64
    %oo = arith.muli %outer, %outer : i64
    %ipos = arith.cmpi sgt, %inner, %c0 : i64
    %iin = arith.cmpi sle, %qs, %ii : i64
    %full = arith.andi %ipos, %iin : i1
    %none = arith.cmpi sge, %qs, %oo : i64
    %r = scf.if %full -> (i64) {
      scf.yield %c255 : i64
    } else {
      %r2 = scf.if %none -> (i64) {
        scf.yield %c0 : i64
      } else {
        %d = func.call @isqrt(%qs) : (i64) -> i64
        %v = arith.subi %outer, %d : i64
        %v0 = arith.maxsi %v, %c0 : i64
        %v1 = arith.minsi %v0, %c255 : i64
        scf.yield %v1 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func private @dyn_fill_circle(%c: !llvm.ptr, %cx: i64, %cy: i64, %r: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %pos = arith.cmpi sgt, %r, %c0 : i64
    scf.if %pos {
      %r1 = arith.addi %r, %c1 : i64
      %bx0 = arith.subi %cx, %r1 : i64
      %by0 = arith.subi %cy, %r1 : i64
      %bx1 = arith.addi %cx, %r1 : i64
      %by1 = arith.addi %cy, %r1 : i64
      %b:4 = func.call @dyn_clipped(%c, %bx0, %by0, %bx1, %by1) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %r256 = arith.muli %r, %c256 : i64
      %cx2 = arith.muli %cx, %c2 : i64
      %cy2 = arith.muli %cy, %c2 : i64
      scf.for %py = %b#1 to %b#3 step %c1 : i64 {
        %py2 = arith.muli %py, %c2 : i64
        %py2c = arith.addi %py2, %c1 : i64
        %dy2 = arith.subi %py2c, %cy2 : i64
        scf.for %px = %b#0 to %b#2 step %c1 : i64 {
          %px2 = arith.muli %px, %c2 : i64
          %px2c = arith.addi %px2, %c1 : i64
          %dx2 = arith.subi %px2c, %cx2 : i64
          %cov = func.call @dyn_disc_cov(%dx2, %dy2, %r256) : (i64, i64, i64) -> i64
          %has = arith.cmpi ne, %cov, %c0 : i64
          scf.if %has {
            func.call @dyn_plot_at(%c, %px, %py, %color, %cov) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          }
        }
      }
    }
    return
  }

  func.func private @dyn_fill_mask(%c: !llvm.ptr, %mask: !llvm.ptr, %stride: i64, %w: i64, %h: i64, %x: i64, %y: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %b:4 = func.call @dyn_clipped(%c, %x, %y, %xe, %ye) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    scf.for %py = %b#1 to %b#3 step %c1 : i64 {
      %my = arith.subi %py, %y : i64
      %row = arith.muli %my, %stride : i64
      scf.for %qx = %b#0 to %b#2 step %c1 : i64 {
        %mx = arith.subi %qx, %x : i64
        %i = arith.addi %row, %mx : i64
        %mp = llvm.getelementptr %mask[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m8 = llvm.load %mp : !llvm.ptr -> i8
        %cov = arith.extui %m8 : i8 to i64
        %has = arith.cmpi ne, %cov, %c0 : i64
        scf.if %has {
          func.call @dyn_plot_at(%c, %qx, %py, %color, %cov) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        }
      }
    }
    return
  }

  func.func private @dyn_fill_mask_lcd(%c: !llvm.ptr, %mask: !llvm.ptr, %stride: i64, %w: i64, %h: i64, %x: i64, %y: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %sa = arith.shrui %color, %c24 : i64
    %visible = arith.cmpi ne, %sa, %c0 : i64
    scf.if %visible {
      %l:3 = func.call @dyn_src_lin(%color) : (i64) -> (i64, i64, i64)
      %xe = arith.addi %x, %w : i64
      %ye = arith.addi %y, %h : i64
      %b:4 = func.call @dyn_clipped(%c, %x, %y, %xe, %ye) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      scf.for %py = %b#1 to %b#3 step %c1 : i64 {
        %my = arith.subi %py, %y : i64
        %row = arith.muli %my, %stride : i64
        scf.for %qx = %b#0 to %b#2 step %c1 : i64 {
          %mx = arith.subi %qx, %x : i64
          %mx3 = arith.muli %mx, %c3 : i64
          %i = arith.addi %row, %mx3 : i64
          %i1 = arith.addi %i, %c1 : i64
          %i2 = arith.addi %i, %c2 : i64
          %pr = llvm.getelementptr %mask[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pg = llvm.getelementptr %mask[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pb = llvm.getelementptr %mask[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %mr8 = llvm.load %pr : !llvm.ptr -> i8
          %mg8 = llvm.load %pg : !llvm.ptr -> i8
          %mb8 = llvm.load %pb : !llvm.ptr -> i8
          %mr = arith.extui %mr8 : i8 to i64
          %mg = arith.extui %mg8 : i8 to i64
          %mb = arith.extui %mb8 : i8 to i64
          %cm = func.call @dyn_mask_at(%c, %qx, %py) : (!llvm.ptr, i64, i64) -> i64
          %kr = func.call @dyn_mul255(%mr, %cm) : (i64, i64) -> i64
          %kg = func.call @dyn_mul255(%mg, %cm) : (i64, i64) -> i64
          %kb = func.call @dyn_mul255(%mb, %cm) : (i64, i64) -> i64
          %ar = func.call @dyn_mul255(%sa, %kr) : (i64, i64) -> i64
          %ag = func.call @dyn_mul255(%sa, %kg) : (i64, i64) -> i64
          %ab = func.call @dyn_mul255(%sa, %kb) : (i64, i64) -> i64
          %lo0 = arith.minui %ar, %ag : i64
          %lo = arith.minui %lo0, %ab : i64
          %hi0 = arith.maxui %ar, %ag : i64
          %hi = arith.maxui %hi0, %ab : i64
          %p = func.call @dyn_pixel_at(%c, %qx, %py) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %store = arith.cmpi eq, %lo, %c255 : i64
          scf.if %store {
            %s32 = arith.trunci %color : i64 to i32
            llvm.store %s32, %p : i32, !llvm.ptr
          } else {
            %some = arith.cmpi ne, %hi, %c0 : i64
            scf.if %some {
              %d = llvm.load %p : !llvm.ptr -> i32
              %d64 = arith.extui %d : i32 to i64
              %o = func.call @dyn_blend(%d64, %l#0, %l#1, %l#2, %ar, %ag, %ab) : (i64, i64, i64, i64, i64, i64, i64) -> i64
              %o32 = arith.trunci %o : i64 to i32
              llvm.store %o32, %p : i32, !llvm.ptr
            }
          }
        }
      }
    }
    return
  }

  func.func private @dyn_draw_image(%c: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64, %x: i64, %y: i64, %dw: i64, %dh: i64, %alpha: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %m = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %dwp = arith.cmpi sgt, %dw, %c0 : i64
    %dhp = arith.cmpi sgt, %dh, %c0 : i64
    %s1 = arith.andi %wp, %hp : i1
    %d1 = arith.andi %dwp, %dhp : i1
    %ok0 = arith.andi %s1, %d1 : i1
    %cov0 = arith.minui %alpha, %c255 : i64
    %vis = arith.cmpi ne, %cov0, %c0 : i64
    %ok = arith.andi %ok0, %vis : i1
    scf.if %ok {
      %xe = arith.addi %x, %dw : i64
      %ye = arith.addi %y, %dh : i64
      %b:4 = func.call @dyn_clipped(%c, %x, %y, %xe, %ye) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %sw = arith.cmpi eq, %w, %dw : i64
      %sh = arith.cmpi eq, %h, %dh : i64
      %same = arith.andi %sw, %sh : i1
      scf.if %same {
        scf.for %py = %b#1 to %b#3 step %c1 : i64 {
          %sy = arith.subi %py, %y : i64
          %row = arith.muli %sy, %w : i64
          scf.for %qx = %b#0 to %b#2 step %c1 : i64 {
            %sx = arith.subi %qx, %x : i64
            %i = arith.addi %row, %sx : i64
            %sp = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %s32 = llvm.load %sp : !llvm.ptr -> i32
            %src = arith.extui %s32 : i32 to i64
            func.call @dyn_plot_at(%c, %qx, %py, %src, %cov0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          }
        }
      } else {
        func.call @sh_affine_rect(%m, %x, %y, %dw, %dh, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
        scf.for %py = %b#1 to %b#3 step %c1 : i64 {
          scf.for %qx = %b#0 to %b#2 step %c1 : i64 {
            %uv:2 = func.call @sh_affine_map(%m, %qx, %py) : (!llvm.ptr, i64, i64) -> (i64, i64)
            %src = func.call @tex_bilinear(%px, %w, %h, %uv#0, %uv#1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            func.call @dyn_plot_at(%c, %qx, %py, %src, %cov0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          }
        }
      }
    }
    return
  }
  //===-- driver --------------------------------------------------------===//

  // n pseudo-random 32-bit words (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%b: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c32 : i64
      %w = arith.trunci %h : i64 to i32
      %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %w, %p : i32, !llvm.ptr
      scf.yield %x2 : i64
    }
    return
  }

  // The n words at b made valid premultiplied pixels: each channel at
  // most the alpha (opaque: alpha set to 255 first).
  func.func private @premul(%b: !llvm.ptr, %n: i64, %opaque: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %a255 = arith.constant 4278190080 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %p : !llvm.ptr -> i32
      %v0 = arith.extui %v32 : i32 to i64
      %vo = arith.ori %v0, %a255 : i64
      %v = arith.select %opaque, %vo, %v0 : i64
      %a = arith.shrui %v, %c24 : i64
      %r0 = arith.shrui %v, %c16 : i64
      %r1 = arith.andi %r0, %c255 : i64
      %g0 = arith.shrui %v, %c8 : i64
      %g1 = arith.andi %g0, %c255 : i64
      %b1 = arith.andi %v, %c255 : i64
      %r = arith.minui %r1, %a : i64
      %g = arith.minui %g1, %a : i64
      %bl = arith.minui %b1, %a : i64
      %as = arith.shli %a, %c24 : i64
      %rs = arith.shli %r, %c16 : i64
      %gs = arith.shli %g, %c8 : i64
      %o0 = arith.ori %as, %rs : i64
      %o1 = arith.ori %o0, %gs : i64
      %o = arith.ori %o1, %bl : i64
      %o32 = arith.trunci %o : i64 to i32
      llvm.store %o32, %p : i32, !llvm.ptr
    }
    return
  }

  // The n bytes at b as coverage: below 64 none, 192 and above full.
  func.func private @coverage(%b: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lo = arith.constant 64 : i8
    %hi = arith.constant 192 : i8
    %z = arith.constant 0 : i8
    %f = arith.constant -1 : i8
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p : !llvm.ptr -> i8
      %none = arith.cmpi ult, %v, %lo : i8
      %full = arith.cmpi uge, %v, %hi : i8
      %v1 = arith.select %full, %f, %v : i8
      %v2 = arith.select %none, %z, %v1 : i8
      llvm.store %v2, %p : i8, !llvm.ptr
    }
    return
  }

  // The 256 x 256 coverage of a disc of radius 120 centred at (128, 128)
  // into m (256 bytes per row).
  func.func private @disc_mask(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %ctr = arith.constant 256 : i64
    %r256 = arith.constant 30720 : i64
    scf.for %y = %c0 to %c256 step %c1 : i64 {
      %y2 = arith.muli %y, %c2 : i64
      %y2c = arith.addi %y2, %c1 : i64
      %dy2 = arith.subi %y2c, %ctr : i64
      scf.for %x = %c0 to %c256 step %c1 : i64 {
        %x2 = arith.muli %x, %c2 : i64
        %x2c = arith.addi %x2, %c1 : i64
        %dx2 = arith.subi %x2c, %ctr : i64
        %v = func.call @dyn_disc_cov(%dx2, %dy2, %r256) : (i64, i64, i64) -> i64
        %ro = arith.muli %y, %c256 : i64
        %o = arith.addi %ro, %x : i64
        %p = llvm.getelementptr %m[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = arith.trunci %v : i64 to i8
        llvm.store %v8, %p : i8, !llvm.ptr
      }
    }
    return
  }

  // Draw `kind` (header order) with the dynamic form (dyn) or production,
  // on canvas cv (cvm: the same pixels under the clip mask).
  func.func private @draw(%kind: i64, %dyn: i1, %cv: !llvm.ptr, %cvm: !llvm.ptr, %cov: !llvm.ptr, %lcd: !llvm.ptr, %img: !llvm.ptr, %imgo: !llvm.ptr, %shape: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c126 = arith.constant 126 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c768 = arith.constant 768 : i64
    %opq = arith.constant 0xFF3366CC : i64
    %half = arith.constant 0x80402010 : i64
    %tr = arith.constant 0xC0603018 : i64
    %k = arith.index_cast %kind : i64 to index
    scf.index_switch %k
    case 0 {
      scf.if %dyn {
        func.call @dyn_fill_rect(%cv, %c0, %c0, %c256, %c256, %opq) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_rect(%cv, %c0, %c0, %c256, %c256, %opq) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 1 {
      scf.if %dyn {
        func.call @dyn_fill_rect(%cv, %c0, %c0, %c256, %c256, %half) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_rect(%cv, %c0, %c0, %c256, %c256, %half) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 2 {
      scf.if %dyn {
        func.call @dyn_fill_rect(%cvm, %c0, %c0, %c256, %c256, %opq) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_rect(%cvm, %c0, %c0, %c256, %c256, %opq) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 3 {
      scf.if %dyn {
        func.call @dyn_fill_rect(%cvm, %c0, %c0, %c256, %c256, %half) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_rect(%cvm, %c0, %c0, %c256, %c256, %half) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 4 {
      scf.if %dyn {
        func.call @dyn_fill_mask(%cv, %cov, %c256, %c256, %c256, %c0, %c0, %opq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_mask(%cv, %cov, %c256, %c256, %c256, %c0, %c0, %opq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 5 {
      scf.if %dyn {
        func.call @dyn_fill_mask(%cv, %cov, %c256, %c256, %c256, %c0, %c0, %tr) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_mask(%cv, %cov, %c256, %c256, %c256, %c0, %c0, %tr) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 6 {
      scf.if %dyn {
        func.call @dyn_fill_mask_lcd(%cv, %lcd, %c768, %c256, %c256, %c0, %c0, %opq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_mask_lcd(%cv, %lcd, %c768, %c256, %c256, %c0, %c0, %opq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 7 {
      scf.if %dyn {
        func.call @dyn_draw_image(%cv, %img, %c256, %c256, %c0, %c0, %c256, %c256, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_draw_image(%cv, %img, %c256, %c256, %c0, %c0, %c256, %c256, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 8 {
      scf.if %dyn {
        func.call @dyn_draw_image(%cv, %img, %c256, %c256, %c0, %c0, %c256, %c256, %c128) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_draw_image(%cv, %img, %c256, %c256, %c0, %c0, %c256, %c256, %c128) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 9 {
      scf.if %dyn {
        func.call @dyn_fill_circle(%cv, %c128, %c128, %c126, %half) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_circle(%cv, %c128, %c128, %c126, %half) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 10 {
      scf.if %dyn {
        func.call @dyn_draw_image(%cv, %imgo, %c256, %c256, %c0, %c0, %c256, %c256, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_draw_image(%cv, %imgo, %c256, %c256, %c0, %c0, %c256, %c256, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    case 12 {
      scf.if %dyn {
        func.call @dyn_fill_mask(%cv, %shape, %c256, %c256, %c256, %c0, %c0, %opq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_fill_mask(%cv, %shape, %c256, %c256, %c256, %c0, %c0, %opq) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    default {
      scf.if %dyn {
        func.call @dyn_draw_image(%cvm, %imgo, %c256, %c256, %c0, %c0, %c256, %c256, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        llvm.call @canvas_draw_image(%cvm, %imgo, %c256, %c256, %c0, %c0, %c256, %c256, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
      scf.yield
    }
    return
  }

  // The smallest of the n words at t (the fastest round: preemption by
  // a loaded host only ever adds time).
  func.func private @least(%t: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant -1 : i64
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %max) -> (i64) : i64 {
      %pi = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %pi : !llvm.ptr -> i64
      %lo = arith.minui %acc, %v : i64
      scf.yield %lo : i64
    }
    return %m : i64
  }

  // v / 100 with two decimals.
  func.func private @put_cents(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %q = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%q) : (i64) -> ()
    %dot = arith.constant 46 : i8
    llvm.call @putc(%dot) : (i8) -> ()
    %t = arith.divui %r, %c10 : i64
    %o = arith.remui %r, %c10 : i64
    %t48 = arith.addi %t, %c48 : i64
    %o48 = arith.addi %o, %c48 : i64
    %t8 = arith.trunci %t48 : i64 to i8
    %o8 = arith.trunci %o48 : i64 to i8
    llvm.call @putc(%t8) : (i8) -> ()
    llvm.call @putc(%o8) : (i8) -> ()
    return
  }

  // Draws of `kind` per second, in Mpixel/s times 100, for draws of px
  // pixels taking ns nanoseconds each `reps` draws.
  func.func private @rate(%px: i64, %reps: i64, %ns: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %k = arith.constant 100000 : i64
    %a = arith.muli %px, %reps : i64
    %b = arith.muli %a, %k : i64
    %d = arith.maxui %ns, %c1 : i64
    %r = arith.divui %b, %d : i64
    return %r : i64
  }

  func.func @test_canvas_blend_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c100 = arith.constant 100 : i64
    %c13 = arith.constant 13 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %stride = arith.constant 1024 : i64
    %n = arith.constant 65536 : i64
    %bytes = arith.constant 262144 : i64
    %lcdn = arith.constant 196608 : i64
    %disc = arith.constant 64516 : i64
    %true = arith.constant true
    %false = arith.constant false
    %a = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %d0 = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %d1 = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %img = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %imgo = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %shape = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %cov = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %lcd = llvm.call @alloc_zeroed(%lcdn) : (i64) -> !llvm.ptr
    %ma = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %mb = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %s1 = arith.constant 11 : i64
    %s2 = arith.constant 22 : i64
    %s3 = arith.constant 33 : i64
    %s4 = arith.constant 44 : i64
    %s5 = arith.constant 55 : i64
    func.call @noise(%d0, %n, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @premul(%d0, %n, %true) : (!llvm.ptr, i64, i1) -> ()
    func.call @noise(%d1, %n, %s2) : (!llvm.ptr, i64, i64) -> ()
    func.call @premul(%d1, %n, %false) : (!llvm.ptr, i64, i1) -> ()
    func.call @noise(%img, %n, %s3) : (!llvm.ptr, i64, i64) -> ()
    func.call @premul(%img, %n, %false) : (!llvm.ptr, i64, i1) -> ()
    %s6 = arith.constant 66 : i64
    func.call @noise(%imgo, %n, %s6) : (!llvm.ptr, i64, i64) -> ()
    func.call @premul(%imgo, %n, %true) : (!llvm.ptr, i64, i1) -> ()
    func.call @disc_mask(%shape) : (!llvm.ptr) -> ()
    %covw = arith.constant 16384 : i64
    %lcdw = arith.constant 49152 : i64
    func.call @noise(%cov, %covw, %s4) : (!llvm.ptr, i64, i64) -> ()
    func.call @coverage(%cov, %n) : (!llvm.ptr, i64) -> ()
    func.call @noise(%lcd, %lcdw, %s5) : (!llvm.ptr, i64, i64) -> ()
    func.call @coverage(%lcd, %lcdn) : (!llvm.ptr, i64) -> ()
    %cv_sz = layout.size @canvas
    %cva = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cvb = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cvma = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cvmb = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cva, %a, %c256, %c256, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cvb, %b, %c256, %c256, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cvma, %a, %c256, %c256, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cvmb, %b, %c256, %c256, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    // A rounded-rect clip of radius 32 over the whole canvas.
    llvm.call @canvas_clip_shape(%cvma, %ma, %c256, %c2, %c0, %c0, %c256, %c256, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_clip_shape(%cvmb, %mb, %c256, %c2, %c0, %c0, %c256, %c256, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %td = llvm.alloca %c15 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c15 x i64 : (i64) -> !llvm.ptr
    %names = llvm.mlir.addressof @names : !llvm.ptr
    %r = scf.for %kind = %c0 to %c13 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      // Bitwise: both forms over an opaque and a translucent destination.
      %acc2 = scf.for %w = %c0 to %c2 step %c1 iter_args(%acc1 = %acc) -> (i64) : i64 {
        %first = arith.cmpi eq, %w, %c0 : i64
        %dst = llvm.select %first, %d0, %d1 : i1, !llvm.ptr
        %ca = llvm.call @memcpy(%a, %dst, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %cb = llvm.call @memcpy(%b, %dst, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        func.call @draw(%kind, %true, %cva, %cvma, %cov, %lcd, %img, %imgo, %shape) : (i64, i1, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        func.call @draw(%kind, %false, %cvb, %cvmb, %cov, %lcd, %img, %imgo, %shape) : (i64, i1, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %eq = func.call @t_memeq(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %k2 = arith.muli %kind, %c2 : i64
        %k3 = arith.addi %k2, %w : i64
        %code = arith.addi %k3, %c1 : i64
        %acc3 = func.call @t_expect(%acc1, %eq, %code) : (i64, i1, i64) -> i64
        scf.yield %acc3 : i64
      }
      // Timing: 15 rounds of 2 draws per form, the form drawn first
      // alternating between rounds.
      scf.for %round = %c0 to %c15 step %c1 : i64 {
        %odd = arith.andi %round, %c1 : i64
        %dynfirst = arith.cmpi eq, %odd, %c0 : i64
        %t:2 = scf.for %f = %c0 to %c2 step %c1 iter_args(%sd = %c0, %ss = %c0) -> (i64, i64) : i64 {
          %f0 = arith.cmpi eq, %f, %c0 : i64
          %dyn = arith.cmpi eq, %f0, %dynfirst : i1
          %buf = llvm.select %dyn, %a, %b : i1, !llvm.ptr
          %cv = llvm.select %dyn, %cva, %cvb : i1, !llvm.ptr
          %cvm = llvm.select %dyn, %cvma, %cvmb : i1, !llvm.ptr
          %cp = llvm.call @memcpy(%buf, %d0, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %t0 = llvm.call @monotonic_ns() : () -> i64
          scf.for %i = %c0 to %c2 step %c1 : i64 {
            func.call @draw(%kind, %dyn, %cv, %cvm, %cov, %lcd, %img, %imgo, %shape) : (i64, i1, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          }
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %dt = arith.subi %t1, %t0 : i64
          %sd1 = arith.select %dyn, %dt, %sd : i64
          %ss1 = arith.select %dyn, %ss, %dt : i64
          scf.yield %sd1, %ss1 : i64, i64
        }
        %pd = llvm.getelementptr %td[%round] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ps = llvm.getelementptr %ts[%round] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %t#0, %pd : i64, !llvm.ptr
        llvm.store %t#1, %ps : i64, !llvm.ptr
      }
      %md = func.call @least(%td, %c15) : (!llvm.ptr, i64) -> i64
      %ms = func.call @least(%ts, %c15) : (!llvm.ptr, i64) -> i64
      %md100 = arith.muli %md, %c100 : i64
      %ms1 = arith.maxui %ms, %c1 : i64
      %mq = arith.divui %md100, %ms1 : i64
      %isdisc = arith.cmpi eq, %kind, %c9 : i64
      %px = arith.select %isdisc, %disc, %n : i64
      %rd = func.call @rate(%px, %c2, %md) : (i64, i64, i64) -> i64
      %rs = func.call @rate(%px, %c2, %ms) : (i64, i64, i64) -> i64
      %mh = llvm.mlir.addressof @m_head : !llvm.ptr
      llvm.call @puts(%mh) : (!llvm.ptr) -> ()
      %no = arith.muli %kind, %c24 : i64
      %nm = llvm.getelementptr %names[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @puts(%nm) : (!llvm.ptr) -> ()
      %sp = arith.constant 32 : i8
      llvm.call @putc(%sp) : (i8) -> ()
      func.call @put_cents(%rd) : (i64) -> ()
      %ma2 = llvm.mlir.addressof @m_arrow : !llvm.ptr
      llvm.call @puts(%ma2) : (!llvm.ptr) -> ()
      func.call @put_cents(%rs) : (i64) -> ()
      %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
      llvm.call @puts(%mu) : (!llvm.ptr) -> ()
      func.call @put_cents(%mq) : (i64) -> ()
      %mx = llvm.mlir.addressof @m_times : !llvm.ptr
      llvm.call @puts(%mx) : (!llvm.ptr) -> ()
      scf.yield %acc2 : i64
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%d0) : (!llvm.ptr) -> ()
    llvm.call @free(%d1) : (!llvm.ptr) -> ()
    llvm.call @free(%img) : (!llvm.ptr) -> ()
    llvm.call @free(%imgo) : (!llvm.ptr) -> ()
    llvm.call @free(%shape) : (!llvm.ptr) -> ()
    llvm.call @free(%cov) : (!llvm.ptr) -> ()
    llvm.call @free(%lcd) : (!llvm.ptr) -> ()
    llvm.call @free(%ma) : (!llvm.ptr) -> ()
    llvm.call @free(%mb) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // The coverage canvas_clip_shape gives pixel (px, py) of the rounded
  // rect (0, 0, w, h) of radius r (r <= w / 2, h / 2): the disc coverage
  // in its corner bands, 255 elsewhere.
  func.func private @ref_rrect(%w: i64, %h: i64, %r: i64, %px: i64, %py: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %lo = arith.muli %r, %c2 : i64
    %wr = arith.subi %w, %r : i64
    %hr = arith.subi %h, %r : i64
    %hix = arith.muli %wr, %c2 : i64
    %hiy = arith.muli %hr, %c2 : i64
    %x2 = arith.muli %px, %c2 : i64
    %y2 = arith.muli %py, %c2 : i64
    %xc = arith.addi %x2, %c1 : i64
    %yc = arith.addi %y2, %c1 : i64
    %above = arith.cmpi slt, %yc, %lo : i64
    %below = arith.cmpi sgt, %yc, %hiy : i64
    %corner = arith.ori %above, %below : i1
    %r256 = arith.muli %r, %c256 : i64
    %v = scf.if %corner -> (i64) {
      %qy = arith.select %above, %lo, %hiy : i64
      %dy2 = arith.subi %yc, %qy : i64
      %qx0 = arith.maxsi %xc, %lo : i64
      %qx = arith.minsi %qx0, %hix : i64
      %dx2 = arith.subi %xc, %qx : i64
      %d = func.call @dyn_disc_cov(%dx2, %dy2, %r256) : (i64, i64, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %c255 : i64
    }
    return %v : i64
  }

  func.func @test_canvas_clip_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %stride = arith.constant 1024 : i64
    %n = arith.constant 65536 : i64
    %bytes = arith.constant 262144 : i64
    %max = arith.constant -1 : i64
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %mf = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %mn = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %cv_sz = layout.size @canvas
    %cv = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t:2 = scf.for %round = %c0 to %c15 step %c1 iter_args(%bf = %max, %bn = %max) -> (i64, i64) : i64 {
      llvm.call @canvas_init(%cv, %px, %c256, %c256, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @canvas_clip_shape(%cv, %mf, %c256, %c2, %c0, %c0, %c256, %c256, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      // The nested clip: the shape into a fresh mask, then again into it.
      llvm.call @canvas_init(%cv, %px, %c256, %c256, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      llvm.call @canvas_clip_shape(%cv, %mn, %c256, %c2, %c0, %c0, %c256, %c256, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %t2 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @canvas_clip_shape(%cv, %mn, %c256, %c2, %c0, %c0, %c256, %c256, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %df = arith.subi %t1, %t0 : i64
      %dn = arith.subi %t3, %t2 : i64
      %bf1 = arith.minui %bf, %df : i64
      %bn1 = arith.minui %bn, %dn : i64
      scf.yield %bf1, %bn1 : i64, i64
    }
    // Byte for byte: the fresh mask is the coverage, the nested one its
    // mul255 square.
    %bad:2 = scf.for %y = %c0 to %c256 step %c1 iter_args(%ef = %c0, %en = %c0) -> (i64, i64) : i64 {
      %row:2 = scf.for %x = %c0 to %c256 step %c1 iter_args(%af = %ef, %an = %en) -> (i64, i64) : i64 {
        %v = func.call @ref_rrect(%c256, %c256, %c32, %x, %y) : (i64, i64, i64, i64, i64) -> i64
        %v2 = func.call @dyn_mul255(%v, %v) : (i64, i64) -> i64
        %ro = arith.muli %y, %c256 : i64
        %o = arith.addi %ro, %x : i64
        %pf = llvm.getelementptr %mf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pn = llvm.getelementptr %mn[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %gf8 = llvm.load %pf : !llvm.ptr -> i8
        %gn8 = llvm.load %pn : !llvm.ptr -> i8
        %gf = arith.extui %gf8 : i8 to i64
        %gn = arith.extui %gn8 : i8 to i64
        %xf = arith.cmpi ne, %gf, %v : i64
        %xn = arith.cmpi ne, %gn, %v2 : i64
        %xf64 = arith.extui %xf : i1 to i64
        %xn64 = arith.extui %xn : i1 to i64
        %af1 = arith.addi %af, %xf64 : i64
        %an1 = arith.addi %an, %xn64 : i64
        scf.yield %af1, %an1 : i64, i64
      }
      scf.yield %row#0, %row#1 : i64, i64
    }
    %okf = arith.cmpi eq, %bad#0, %c0 : i64
    %okn = arith.cmpi eq, %bad#1, %c0 : i64
    %r1 = func.call @t_expect(%c0, %okf, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %okn, %c2) : (i64, i1, i64) -> i64
    %mh = llvm.mlir.addressof @m_clip : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#0) : (i64) -> ()
    %mm = llvm.mlir.addressof @m_nested : !llvm.ptr
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#1) : (i64) -> ()
    %me = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%mf) : (!llvm.ptr) -> ()
    llvm.call @free(%mn) : (!llvm.ptr) -> ()
    return %r2 : i64
  }
}
