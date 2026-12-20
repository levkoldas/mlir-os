// GIF encoder (media/codec/gifenc.mlir) through the guest decoder
// (gif_decode / gif_info, media/codec/gif.mlir).
//
// test_gif_encode_exact: t_img_synth kinds with at most 256 colours decode
// to exactly the source words: kind 4 (5 colours, 97x61; global table of 8
// entries, Logical Screen packed byte 0xF2), kind 5 (3 colours and
// transparent pixels, which decode as 0x00000000; a Graphic Control
// Extension), kind 2 (noisy grey ramp, <= 256 greys), a 1x1 image, and
// images of several LZW segments (kind 2 at 400x300, kind 4 at 640x480,
// 32769x1 whose last segment is one index); with and without GIF_DITHER
// (no effect on an exact palette).
// test_gif_encode_quantised: kind 0 at 97x61 and 160x100 (enough codes for
// LZW table resets: more than 4096 strings) quantised with Wu's algorithm
// must decode with PSNR >= 33 dB (sum of squared errors * 100 <= 3259 * 3 *
// pixels), with and without dithering.
// test_gif_encode_anim: three 97x61 frames (kinds 0, 6, 5) with delays 5,
// 10 and 20 cs, loop forever: gif_info reports 97x61, 3 images and loop 0;
// the first frame decodes with PSNR >= 33 dB; the NETSCAPE2.0 extension is
// present.  Errors: width 0, flags 2, no frames and a delay of 65536 ->
// -EINVAL; every cap below the file size -> -ENOSPC.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @gif_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode_anim(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @NETSCAPE("NETSCAPE2.0")

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sse(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ld32(%a, %i) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld32(%b, %i) : (!llvm.ptr, i64) -> i64
      %s = scf.for %k = %c0 to %c3 step %c1 iter_args(%t = %acc) -> (i64) : i64 {
        %sh = arith.muli %k, %c8 : i64
        %xs = arith.shrui %x, %sh : i64
        %ys = arith.shrui %y, %sh : i64
        %xv = arith.andi %xs, %c255 : i64
        %yv = arith.andi %ys, %c255 : i64
        %d = arith.subi %xv, %yv : i64
        %d2 = arith.muli %d, %d : i64
        %t1 = arith.addi %t, %d2 : i64
        scf.yield %t1 : i64
      }
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Encodes kind at w x h with flags and decodes it.  Returns 0 for an
  // exact round trip, 1 for an inexact one within 33 dB, 2 for a lower
  // PSNR, negative for a failure; *packed = the screen descriptor's packed
  // byte.
  func.func private @roundtrip(%w: i64, %h: i64, %kind: i64, %flags: i64, %packed: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c3259 = arith.constant 3259 : i64
    %c65536 = arith.constant 65536 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %cap0 = arith.muli %n, %c3 : i64
    %cap = arith.addi %cap0, %c65536 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
    %len = llvm.call @gif_encode(%px, %w, %h, %flags, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %len, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %pk = func.call @ld8(%out, %c10) : (!llvm.ptr, i64) -> i64
      llvm.store %pk, %packed : i64, !llvm.ptr
      %d = llvm.call @gif_decode(%out, %len, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dn = arith.cmpi eq, %d, %n : i64
      %r2 = scf.if %dn -> (i64) {
        %same = func.call @t_memeq(%px, %dec, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e = func.call @sse(%px, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %e100 = arith.muli %e, %c100 : i64
        %n3 = arith.muli %n, %c3 : i64
        %lim = arith.muli %n3, %c3259 : i64
        %good = arith.cmpi ule, %e100, %lim : i64
        %q = arith.select %good, %c1, %c2 : i64
        %v = arith.select %same, %c0, %q : i64
        scf.yield %v : i64
      } else {
        scf.yield %cm2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_gif_encode_exact() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %cf2 = arith.constant 242 : i64
    %pk = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %acc = scf.for %f = %c0 to %c2 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %base = arith.muli %f, %c10 : i64
      %r1 = func.call @roundtrip(%c97, %c61, %c4, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e1 = arith.cmpi eq, %r1, %c0 : i64
      %code1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect(%a, %e1, %code1) : (i64, i1, i64) -> i64
      %p = llvm.load %pk : !llvm.ptr -> i64
      %pe = arith.cmpi eq, %p, %cf2 : i64
      %code2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect(%a1, %pe, %code2) : (i64, i1, i64) -> i64
      %r3 = func.call @roundtrip(%c97, %c61, %c5, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e3 = arith.cmpi eq, %r3, %c0 : i64
      %c3 = arith.constant 3 : i64
      %code3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect(%a2, %e3, %code3) : (i64, i1, i64) -> i64
      %r4 = func.call @roundtrip(%c97, %c61, %c2, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e4 = arith.cmpi eq, %r4, %c0 : i64
      %code4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect(%a3, %e4, %code4) : (i64, i1, i64) -> i64
      %r5 = func.call @roundtrip(%c1, %c1, %c0, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e5 = arith.cmpi eq, %r5, %c0 : i64
      %code5 = arith.addi %base, %c5 : i64
      %a5 = func.call @t_expect(%a4, %e5, %code5) : (i64, i1, i64) -> i64
      // Several LZW segments (GIF_LZW_SEG indices each, coded in
      // parallel and joined at bit offsets): kind 2 at 400x300, kind 4 at
      // 640x480, and 32769 x 1 (a last segment of one index).
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c300 = arith.constant 300 : i64
      %c400 = arith.constant 400 : i64
      %c480 = arith.constant 480 : i64
      %c640 = arith.constant 640 : i64
      %c32769 = arith.constant 32769 : i64
      %r6 = func.call @roundtrip(%c400, %c300, %c2, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e6 = arith.cmpi eq, %r6, %c0 : i64
      %code6 = arith.addi %base, %c6 : i64
      %a6 = func.call @t_expect(%a5, %e6, %code6) : (i64, i1, i64) -> i64
      %r7 = func.call @roundtrip(%c640, %c480, %c4, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e7 = arith.cmpi eq, %r7, %c0 : i64
      %code7 = arith.addi %base, %c7 : i64
      %a7 = func.call @t_expect(%a6, %e7, %code7) : (i64, i1, i64) -> i64
      %r8 = func.call @roundtrip(%c32769, %c1, %c2, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e8 = arith.cmpi eq, %r8, %c0 : i64
      %code8 = arith.addi %base, %c8 : i64
      %a8 = func.call @t_expect(%a7, %e8, %code8) : (i64, i1, i64) -> i64
      scf.yield %a8 : i64
    }
    return %acc : i64
  }

  func.func @test_gif_encode_quantised() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %c100 = arith.constant 100 : i64
    %c160 = arith.constant 160 : i64
    %pk = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %acc = scf.for %f = %c0 to %c2 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %base = arith.muli %f, %c10 : i64
      %r1 = func.call @roundtrip(%c97, %c61, %c0, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e1 = arith.cmpi eq, %r1, %c1 : i64
      %code1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect(%a, %e1, %code1) : (i64, i1, i64) -> i64
      %r2 = func.call @roundtrip(%c160, %c100, %c0, %f, %pk) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %e2 = arith.cmpi eq, %r2, %c1 : i64
      %code2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect(%a1, %e2, %code2) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    return %acc : i64
  }

  func.func @test_gif_encode_anim() -> i64 attributes {test.pure} {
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
    %c20 = arith.constant 20 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %c100 = arith.constant 100 : i64
    %c3259 = arith.constant 3259 : i64
    %c65536 = arith.constant 65536 : i64
    %cap = arith.constant 262144 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %n = arith.muli %c97, %c61 : i64
    %nb = arith.muli %n, %c4 : i64
    %f0 = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %f1 = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %f2 = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%f0, %c97, %c61, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @t_img_synth(%f1, %c97, %c61, %c6) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @t_img_synth(%f2, %c97, %c61, %c5) : (!llvm.ptr, i64, i64, i64) -> ()
    %frames = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    %fp1 = llvm.getelementptr %frames[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %fp2 = llvm.getelementptr %frames[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %f0, %frames : !llvm.ptr, !llvm.ptr
    llvm.store %f1, %fp1 : !llvm.ptr, !llvm.ptr
    llvm.store %f2, %fp2 : !llvm.ptr, !llvm.ptr
    %delays = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %dp1 = llvm.getelementptr %delays[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %dp2 = llvm.getelementptr %delays[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c5, %delays : i64, !llvm.ptr
    llvm.store %c10, %dp1 : i64, !llvm.ptr
    llvm.store %c20, %dp2 : i64, !llvm.ptr
    %len = llvm.call @gif_encode_anim(%frames, %c3, %c97, %c61, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %len, %c0 : i64
    %a1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %lenp = arith.maxsi %len, %c1 : i64
    %info = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ri = llvm.call @gif_info(%out, %lenp, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %iw = func.call @ld64(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ih = func.call @ld64(%info, %c1) : (!llvm.ptr, i64) -> i64
    %in = func.call @ld64(%info, %c2) : (!llvm.ptr, i64) -> i64
    %il = func.call @ld64(%info, %c3) : (!llvm.ptr, i64) -> i64
    %i0 = arith.cmpi eq, %ri, %c0 : i64
    %i1 = arith.cmpi eq, %iw, %c97 : i64
    %i2 = arith.cmpi eq, %ih, %c61 : i64
    %i3 = arith.cmpi eq, %in, %c3 : i64
    %i4 = arith.cmpi eq, %il, %c0 : i64
    %j0 = arith.andi %i0, %i1 : i1
    %j1 = arith.andi %i2, %i3 : i1
    %j2 = arith.andi %j0, %j1 : i1
    %iok = arith.andi %j2, %i4 : i1
    %a2 = func.call @t_expect(%a1, %iok, %c2) : (i64, i1, i64) -> i64
    %d = llvm.call @gif_decode(%out, %lenp, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %dn = arith.cmpi eq, %d, %n : i64
    %e = func.call @sse(%f0, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e100 = arith.muli %e, %c100 : i64
    %n3 = arith.muli %n, %c3 : i64
    %lim = arith.muli %n3, %c3259 : i64
    %good = arith.cmpi ule, %e100, %lim : i64
    %dok = arith.andi %dn, %good : i1
    %a3 = func.call @t_expect(%a2, %dok, %c3) : (i64, i1, i64) -> i64
    // NETSCAPE2.0 right after the 13-byte header (no global table).
    %c16 = arith.constant 16 : i64
    %ns = llvm.getelementptr %out[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nsg = llvm.mlir.addressof @NETSCAPE : !llvm.ptr
    %nok = func.call @t_memeq(%ns, %nsg, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %nok, %c4) : (i64, i1, i64) -> i64
    // Errors.
    %r5 = llvm.call @gif_encode_anim(%frames, %c3, %c0, %c61, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %r6 = llvm.call @gif_encode_anim(%frames, %c3, %c97, %c61, %delays, %c0, %c2, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %r7 = llvm.call @gif_encode_anim(%frames, %c0, %c97, %c61, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.store %c65536, %dp2 : i64, !llvm.ptr
    %r8 = llvm.call @gif_encode_anim(%frames, %c3, %c97, %c61, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.store %c20, %dp2 : i64, !llvm.ptr
    %r9 = llvm.call @gif_encode(%f0, %c97, %c61, %c2, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %e5 = arith.cmpi eq, %r5, %einval : i64
    %e6 = arith.cmpi eq, %r6, %einval : i64
    %e7 = arith.cmpi eq, %r7, %einval : i64
    %e8 = arith.cmpi eq, %r8, %einval : i64
    %e9 = arith.cmpi eq, %r9, %einval : i64
    %a5 = func.call @t_expect(%a4, %e5, %c5) : (i64, i1, i64) -> i64
    %a6 = func.call @t_expect(%a5, %e6, %c6) : (i64, i1, i64) -> i64
    %a7 = func.call @t_expect(%a6, %e7, %c7) : (i64, i1, i64) -> i64
    %a8 = func.call @t_expect(%a7, %e8, %c8) : (i64, i1, i64) -> i64
    %a9 = func.call @t_expect(%a8, %e9, %c9) : (i64, i1, i64) -> i64
    %c101 = arith.constant 101 : i64
    %a10 = scf.for %k = %c0 to %len step %c101 iter_args(%a = %a9) -> (i64) : i64 {
      %r = llvm.call @gif_encode_anim(%frames, %c3, %c97, %c61, %delays, %c0, %c0, %out, %k) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %okc = arith.cmpi eq, %r, %enospc : i64
      %an = func.call @t_expect(%a, %okc, %c10) : (i64, i1, i64) -> i64
      scf.yield %an : i64
    }
    %lm1 = arith.subi %len, %c1 : i64
    %r11 = llvm.call @gif_encode_anim(%frames, %c3, %c97, %c61, %delays, %c0, %c0, %out, %lm1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e11 = arith.cmpi eq, %r11, %enospc : i64
    %a11 = func.call @t_expect(%a10, %e11, %c11) : (i64, i1, i64) -> i64
    llvm.call @free(%f0) : (!llvm.ptr) -> ()
    llvm.call @free(%f1) : (!llvm.ptr) -> ()
    llvm.call @free(%f2) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a11 : i64
  }
}
