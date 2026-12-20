// Image encoder output for the host (the codec-image case): every encoder
// and option on deterministic 97x61 t_img_synth images, each file printed
// as one console record
//   IMGENC:<fmt>:<variant>:<w>x<h>:<sha256 of the source RGBA bytes>:<hex>
// (assembled in one buffer and written with a single serial_out, like
// zstdenc_test).  tools/imgenc_check.py decodes every file with Pillow:
// lossless files (png, qoi, bmp, exact-palette gif) must reproduce the
// source's SHA-256; png:smooth and png:rgb are the references for the
// lossy JPEG and quantised GIF variants (PSNR bounds, chroma sampling,
// optimal tables and restart markers), gif:anim must carry 3 frames with
// 50, 100 and 200 ms and loop forever.  Variants and sources (kinds of
// t_img_synth):
//   png   rgba (1), rgb (0), grey (2), smooth (7); mark (4 at 512x600:
//         three mARK segments, media/codec/pngenc.mlir)
//   qoi   rgba (1), rgb (0)          bmp   rgba (1), rgb (0)
//   gif   exact (4), trans (5), wu (0), dither (0, GIF_DITHER),
//         anim (0, 6, 5; delays 5, 10, 20 cs; the source hash covers the
//         three frames in order)
//   jpeg  444, 420, 444opt, 420opt (7, quality 90), 420rst (7, quality 90,
//         4:2:0, optimal, restart every 4 MCUs), q50 (7, quality 50, 4:2:0)
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_encode(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode_anim(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @qoi_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bmp_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64

  llvm.mlir.global internal constant @M_TAG("IMGENC:\00")
  llvm.mlir.global internal constant @F_PNG("png\00")
  llvm.mlir.global internal constant @F_QOI("qoi\00")
  llvm.mlir.global internal constant @F_BMP("bmp\00")
  llvm.mlir.global internal constant @F_GIF("gif\00")
  llvm.mlir.global internal constant @F_JPEG("jpeg\00")
  llvm.mlir.global internal constant @V_RGBA("rgba\00")
  llvm.mlir.global internal constant @V_RGB("rgb\00")
  llvm.mlir.global internal constant @V_GREY("grey\00")
  llvm.mlir.global internal constant @V_SMOOTH("smooth\00")
  llvm.mlir.global internal constant @V_MARK("mark\00")
  llvm.mlir.global internal constant @V_EXACT("exact\00")
  llvm.mlir.global internal constant @V_TRANS("trans\00")
  llvm.mlir.global internal constant @V_WU("wu\00")
  llvm.mlir.global internal constant @V_DITHER("dither\00")
  llvm.mlir.global internal constant @V_ANIM("anim\00")
  llvm.mlir.global internal constant @V_444("444\00")
  llvm.mlir.global internal constant @V_420("420\00")
  llvm.mlir.global internal constant @V_444OPT("444opt\00")
  llvm.mlir.global internal constant @V_420OPT("420opt\00")
  llvm.mlir.global internal constant @V_420RST("420rst\00")
  llvm.mlir.global internal constant @V_Q50("q50\00")

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @hexdigit(%v: i64) -> i8 {
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c87 = arith.constant 87 : i64
    %lt = arith.cmpi ult, %v, %c10 : i64
    %d = arith.addi %v, %c48 : i64
    %l = arith.addi %v, %c87 : i64
    %r = arith.select %lt, %d, %l : i64
    %t = arith.trunci %r : i64 to i8
    return %t : i8
  }
  // p[0, n) as 2n hex digits at out; returns the end.
  func.func private @put_hex(%out: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
      %hi = arith.shrui %b, %c4 : i64
      %lo = arith.andi %b, %c15 : i64
      %dh = func.call @hexdigit(%hi) : (i64) -> i8
      %dl = func.call @hexdigit(%lo) : (i64) -> i8
      %o = arith.muli %i, %c2 : i64
      %ph = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %dh, %ph : i8, !llvm.ptr
      %pl = llvm.getelementptr %ph[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %dl, %pl : i8, !llvm.ptr
    }
    %len = arith.muli %n, %c2 : i64
    %e = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }
  // s, then the byte sep; returns the end.
  func.func private @put_str(%out: !llvm.ptr, %s: !llvm.ptr, %sep: i8) -> !llvm.ptr {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = llvm.call @memcpy(%out, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.getelementptr %out[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %sep, %e : i8, !llvm.ptr
    %e1 = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
    return %e1 : !llvm.ptr
  }
  func.func private @put_dec(%out: !llvm.ptr, %v: i64, %sep: i8) -> !llvm.ptr {
    %c24 = arith.constant 24 : i64
    %c10 = arith.constant 10 : i64
    %n = llvm.call @fmt_u64(%out, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %e = llvm.getelementptr %out[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %sep, %e : i8, !llvm.ptr
    %e1 = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
    return %e1 : !llvm.ptr
  }

  // The IMGENC record of file[0, len) encoded from n words 0xAARRGGBB at
  // px (all frames, w x h each).
  func.func private @emit(%fmt: !llvm.ptr, %var: !llvm.ptr, %w: i64, %h: i64, %px: !llvm.ptr, %n: i64,
                          %file: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %colon = arith.constant 58 : i8
    %x = arith.constant 120 : i8
    %nl = arith.constant 10 : i8
    // Source RGBA bytes and their digest.
    %nb = arith.muli %n, %c4 : i64
    %rgba = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %p : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %o = arith.muli %i, %c4 : i64
      %r = arith.shrui %v, %c16 : i64
      %g = arith.shrui %v, %c8 : i64
      %a = arith.shrui %v, %c24 : i64
      %q0 = llvm.getelementptr %rgba[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %q3 = llvm.getelementptr %q0[3] : (!llvm.ptr) -> !llvm.ptr, i8
      %r8 = arith.trunci %r : i64 to i8
      %g8 = arith.trunci %g : i64 to i8
      %b8 = arith.trunci %v : i64 to i8
      %a8 = arith.trunci %a : i64 to i8
      llvm.store %r8, %q0 : i8, !llvm.ptr
      llvm.store %g8, %q1 : i8, !llvm.ptr
      llvm.store %b8, %q2 : i8, !llvm.ptr
      llvm.store %a8, %q3 : i8, !llvm.ptr
    }
    %dg = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    algo.hash sha256 %dg, %rgba, %nb
    llvm.call @free(%rgba) : (!llvm.ptr) -> ()
    %hexlen = arith.muli %len, %c2 : i64
    %cap = arith.addi %hexlen, %c256 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %tag = llvm.mlir.addressof @M_TAG : !llvm.ptr
    %tl = llvm.call @strlen(%tag) : (!llvm.ptr) -> i64
    %u = llvm.call @memcpy(%buf, %tag, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p0 = llvm.getelementptr %buf[%tl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p1 = func.call @put_str(%p0, %fmt, %colon) : (!llvm.ptr, !llvm.ptr, i8) -> !llvm.ptr
    %p2 = func.call @put_str(%p1, %var, %colon) : (!llvm.ptr, !llvm.ptr, i8) -> !llvm.ptr
    %p3 = func.call @put_dec(%p2, %w, %x) : (!llvm.ptr, i64, i8) -> !llvm.ptr
    %p4 = func.call @put_dec(%p3, %h, %colon) : (!llvm.ptr, i64, i8) -> !llvm.ptr
    %p5 = func.call @put_hex(%p4, %dg, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %colon, %p5 : i8, !llvm.ptr
    %p6 = llvm.getelementptr %p5[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p7 = func.call @put_hex(%p6, %file, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %nl, %p7 : i8, !llvm.ptr
    %p8 = llvm.getelementptr %p7[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b0 = llvm.ptrtoint %buf : !llvm.ptr to i64
    %b1 = llvm.ptrtoint %p8 : !llvm.ptr to i64
    %total = arith.subi %b1, %b0 : i64
    llvm.call @serial_out(%buf, %total) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }

  // Encodes kind with fmt code (0 png, 1 qoi, 2 bmp, 3 gif, 4 jpeg; a = gif
  // flags or jpeg quality, b = jpeg flags, c = jpeg restart) and emits it;
  // returns 0, or 1 when the encoder failed.
  func.func private @one(%f: i64, %kind: i64, %a: i64, %b: i64, %c: i64, %fmt: !llvm.ptr, %var: !llvm.ptr,
                         %px: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %n = arith.muli %c97, %c61 : i64
    func.call @t_img_synth(%px, %c97, %c61, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
    %fi = arith.index_cast %f : i64 to index
    %len = scf.index_switch %fi -> i64
    case 0 {
      %r = llvm.call @png_encode(%px, %c97, %c61, %c9, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    case 1 {
      %r = llvm.call @qoi_encode(%px, %c97, %c61, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    case 2 {
      %r = llvm.call @bmp_encode(%px, %c97, %c61, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    case 3 {
      %r = llvm.call @gif_encode(%px, %c97, %c61, %a, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    default {
      %r = llvm.call @jpeg_encode(%px, %c97, %c61, %a, %b, %c, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    %ok = arith.cmpi sgt, %len, %c0 : i64
    scf.if %ok {
      func.call @emit(%fmt, %var, %c97, %c61, %px, %n, %out, %len) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  func.func @test_imgenc_host() -> i64 attributes {test.cases = "codec-image", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c50 = arith.constant 50 : i64
    %c61 = arith.constant 61 : i64
    %c90 = arith.constant 90 : i64
    %c97 = arith.constant 97 : i64
    %cap = arith.constant 262144 : i64
    %n = arith.muli %c97, %c61 : i64
    %n3 = arith.muli %n, %c3 : i64
    %nb3 = arith.muli %n3, %c4 : i64
    %px = llvm.call @alloc(%nb3) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %png = llvm.mlir.addressof @F_PNG : !llvm.ptr
    %qoi = llvm.mlir.addressof @F_QOI : !llvm.ptr
    %bmp = llvm.mlir.addressof @F_BMP : !llvm.ptr
    %gif = llvm.mlir.addressof @F_GIF : !llvm.ptr
    %jpeg = llvm.mlir.addressof @F_JPEG : !llvm.ptr
    %vrgba = llvm.mlir.addressof @V_RGBA : !llvm.ptr
    %vrgb = llvm.mlir.addressof @V_RGB : !llvm.ptr
    %vgrey = llvm.mlir.addressof @V_GREY : !llvm.ptr
    %vsmooth = llvm.mlir.addressof @V_SMOOTH : !llvm.ptr
    %vexact = llvm.mlir.addressof @V_EXACT : !llvm.ptr
    %vtrans = llvm.mlir.addressof @V_TRANS : !llvm.ptr
    %vwu = llvm.mlir.addressof @V_WU : !llvm.ptr
    %vdither = llvm.mlir.addressof @V_DITHER : !llvm.ptr
    %vanim = llvm.mlir.addressof @V_ANIM : !llvm.ptr
    %v444 = llvm.mlir.addressof @V_444 : !llvm.ptr
    %v420 = llvm.mlir.addressof @V_420 : !llvm.ptr
    %v444o = llvm.mlir.addressof @V_444OPT : !llvm.ptr
    %v420o = llvm.mlir.addressof @V_420OPT : !llvm.ptr
    %v420r = llvm.mlir.addressof @V_420RST : !llvm.ptr
    %vq50 = llvm.mlir.addressof @V_Q50 : !llvm.ptr
    %e1 = func.call @one(%c0, %c1, %c0, %c0, %c0, %png, %vrgba, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e2 = func.call @one(%c0, %c0, %c0, %c0, %c0, %png, %vrgb, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e3 = func.call @one(%c0, %c2, %c0, %c0, %c0, %png, %vgrey, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e4 = func.call @one(%c0, %c7, %c0, %c0, %c0, %png, %vsmooth, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e5 = func.call @one(%c1, %c1, %c0, %c0, %c0, %qoi, %vrgba, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e6 = func.call @one(%c1, %c0, %c0, %c0, %c0, %qoi, %vrgb, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e7 = func.call @one(%c2, %c1, %c0, %c0, %c0, %bmp, %vrgba, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e8 = func.call @one(%c2, %c0, %c0, %c0, %c0, %bmp, %vrgb, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e9 = func.call @one(%c3, %c4, %c0, %c0, %c0, %gif, %vexact, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e10 = func.call @one(%c3, %c5, %c0, %c0, %c0, %gif, %vtrans, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e11 = func.call @one(%c3, %c0, %c0, %c0, %c0, %gif, %vwu, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e12 = func.call @one(%c3, %c0, %c1, %c0, %c0, %gif, %vdither, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e13 = func.call @one(%c4, %c7, %c90, %c0, %c0, %jpeg, %v444, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e14 = func.call @one(%c4, %c7, %c90, %c1, %c0, %jpeg, %v420, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e15 = func.call @one(%c4, %c7, %c90, %c2, %c0, %jpeg, %v444o, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e16 = func.call @one(%c4, %c7, %c90, %c3, %c0, %jpeg, %v420o, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e17 = func.call @one(%c4, %c7, %c90, %c3, %c4, %jpeg, %v420r, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e18 = func.call @one(%c4, %c7, %c50, %c1, %c0, %jpeg, %vq50, %px, %out, %cap) : (i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Animation: frames of kinds 0, 6 and 5 back to back in px.
    %nb = arith.muli %n, %c4 : i64
    %f1 = llvm.getelementptr %px[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nb2 = arith.muli %nb, %c2 : i64
    %f2 = llvm.getelementptr %px[%nb2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @t_img_synth(%px, %c97, %c61, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @t_img_synth(%f1, %c97, %c61, %c6) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @t_img_synth(%f2, %c97, %c61, %c5) : (!llvm.ptr, i64, i64, i64) -> ()
    %frames = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    %fp1 = llvm.getelementptr %frames[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %fp2 = llvm.getelementptr %frames[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %px, %frames : !llvm.ptr, !llvm.ptr
    llvm.store %f1, %fp1 : !llvm.ptr, !llvm.ptr
    llvm.store %f2, %fp2 : !llvm.ptr, !llvm.ptr
    %delays = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %dp1 = llvm.getelementptr %delays[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %dp2 = llvm.getelementptr %delays[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c5, %delays : i64, !llvm.ptr
    llvm.store %c10, %dp1 : i64, !llvm.ptr
    llvm.store %c20, %dp2 : i64, !llvm.ptr
    %alen = llvm.call @gif_encode_anim(%frames, %c3, %c97, %c61, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %aok = arith.cmpi sgt, %alen, %c0 : i64
    scf.if %aok {
      func.call @emit(%gif, %vanim, %c97, %c61, %px, %n3, %out, %alen) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %e19 = arith.select %aok, %c0, %c1 : i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    // png:mark: 512 x 600 kind 4, large enough for three mARK segments.
    %mw = arith.constant 512 : i64
    %mh = arith.constant 600 : i64
    %c9m = arith.constant 9 : i64
    %mn = arith.muli %mw, %mh : i64
    %mb = arith.muli %mn, %c4 : i64
    %mslack = arith.constant 65536 : i64
    %mcap = arith.addi %mb, %mslack : i64
    %mpx = llvm.call @alloc(%mb) : (i64) -> !llvm.ptr
    %mout = llvm.call @alloc(%mcap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%mpx, %mw, %mh, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %mlen = llvm.call @png_encode(%mpx, %mw, %mh, %c9m, %mout, %mcap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %mok = arith.cmpi sgt, %mlen, %c0 : i64
    %vmark = llvm.mlir.addressof @V_MARK : !llvm.ptr
    scf.if %mok {
      func.call @emit(%png, %vmark, %mw, %mh, %mpx, %mn, %mout, %mlen) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %e20 = arith.select %mok, %c0, %c1 : i64
    llvm.call @free(%mpx) : (!llvm.ptr) -> ()
    llvm.call @free(%mout) : (!llvm.ptr) -> ()
    // Every encoding must succeed; the code is the first failing one (1..20).
    %k1 = arith.constant 1 : i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %acc1 = func.call @t_expect(%c0, %ok1, %k1) : (i64, i1, i64) -> i64
    %k2 = arith.constant 2 : i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok2, %k2) : (i64, i1, i64) -> i64
    %k3 = arith.constant 3 : i64
    %ok3 = arith.cmpi eq, %e3, %c0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok3, %k3) : (i64, i1, i64) -> i64
    %k4 = arith.constant 4 : i64
    %ok4 = arith.cmpi eq, %e4, %c0 : i64
    %acc4 = func.call @t_expect(%acc3, %ok4, %k4) : (i64, i1, i64) -> i64
    %k5 = arith.constant 5 : i64
    %ok5 = arith.cmpi eq, %e5, %c0 : i64
    %acc5 = func.call @t_expect(%acc4, %ok5, %k5) : (i64, i1, i64) -> i64
    %k6 = arith.constant 6 : i64
    %ok6 = arith.cmpi eq, %e6, %c0 : i64
    %acc6 = func.call @t_expect(%acc5, %ok6, %k6) : (i64, i1, i64) -> i64
    %k7 = arith.constant 7 : i64
    %ok7 = arith.cmpi eq, %e7, %c0 : i64
    %acc7 = func.call @t_expect(%acc6, %ok7, %k7) : (i64, i1, i64) -> i64
    %k8 = arith.constant 8 : i64
    %ok8 = arith.cmpi eq, %e8, %c0 : i64
    %acc8 = func.call @t_expect(%acc7, %ok8, %k8) : (i64, i1, i64) -> i64
    %k9 = arith.constant 9 : i64
    %ok9 = arith.cmpi eq, %e9, %c0 : i64
    %acc9 = func.call @t_expect(%acc8, %ok9, %k9) : (i64, i1, i64) -> i64
    %k10 = arith.constant 10 : i64
    %ok10 = arith.cmpi eq, %e10, %c0 : i64
    %acc10 = func.call @t_expect(%acc9, %ok10, %k10) : (i64, i1, i64) -> i64
    %k11 = arith.constant 11 : i64
    %ok11 = arith.cmpi eq, %e11, %c0 : i64
    %acc11 = func.call @t_expect(%acc10, %ok11, %k11) : (i64, i1, i64) -> i64
    %k12 = arith.constant 12 : i64
    %ok12 = arith.cmpi eq, %e12, %c0 : i64
    %acc12 = func.call @t_expect(%acc11, %ok12, %k12) : (i64, i1, i64) -> i64
    %k13 = arith.constant 13 : i64
    %ok13 = arith.cmpi eq, %e13, %c0 : i64
    %acc13 = func.call @t_expect(%acc12, %ok13, %k13) : (i64, i1, i64) -> i64
    %k14 = arith.constant 14 : i64
    %ok14 = arith.cmpi eq, %e14, %c0 : i64
    %acc14 = func.call @t_expect(%acc13, %ok14, %k14) : (i64, i1, i64) -> i64
    %k15 = arith.constant 15 : i64
    %ok15 = arith.cmpi eq, %e15, %c0 : i64
    %acc15 = func.call @t_expect(%acc14, %ok15, %k15) : (i64, i1, i64) -> i64
    %k16 = arith.constant 16 : i64
    %ok16 = arith.cmpi eq, %e16, %c0 : i64
    %acc16 = func.call @t_expect(%acc15, %ok16, %k16) : (i64, i1, i64) -> i64
    %k17 = arith.constant 17 : i64
    %ok17 = arith.cmpi eq, %e17, %c0 : i64
    %acc17 = func.call @t_expect(%acc16, %ok17, %k17) : (i64, i1, i64) -> i64
    %k18 = arith.constant 18 : i64
    %ok18 = arith.cmpi eq, %e18, %c0 : i64
    %acc18 = func.call @t_expect(%acc17, %ok18, %k18) : (i64, i1, i64) -> i64
    %k19 = arith.constant 19 : i64
    %ok19 = arith.cmpi eq, %e19, %c0 : i64
    %acc19 = func.call @t_expect(%acc18, %ok19, %k19) : (i64, i1, i64) -> i64
    %k20 = arith.constant 20 : i64
    %ok20 = arith.cmpi eq, %e20, %c0 : i64
    %acc20 = func.call @t_expect(%acc19, %ok20, %k20) : (i64, i1, i64) -> i64
    return %acc20 : i64
  }
}
