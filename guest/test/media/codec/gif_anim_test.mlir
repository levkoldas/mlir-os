// media/codec/gif animation: gif_anim_new / gif_anim_unit and frames
// through gif_anim_decode_unit / gif_anim_compose (@next: one after the other),
// over tools/fixtures/video_fixtures.py's dispose.gif (16x12, 5 frames,
// NETSCAPE loop 3, disposal methods 1, 2, 3 and 0 (no GCE), transparency,
// a local colour table and an interlaced frame).  Expected canvases are
// the generator's GIF89a 23.c model (disposal 2 clears to transparent);
// each check is FNV-1a 64 over the canvas words' bytes.  Each test returns
// 0 or the number of the first failed check.
module {
  // python3 tools/fixtures/video_fixtures.py OUT: OUT/dispose.gif.
  llvm.mlir.global constant @vfx_dispose_gif("GIF89a\10\00\0C\00\82\00\00\00\00\00\FF\00\00\00\FF\00\00\00\FF\FF\FF\00\00\FF\FF\FF\00\FF\FF\FF\FF!\FF\0BNETSCAPE2.0\03\01\03\00\00!\F9\04\04\0A\00\00\00,\00\00\00\00\10\00\0C\00\00\08y\00\01\0C0\10\80\C0\01\01\05\04\124\88\B0@\80\02\06\04\1880\E0\00\00\02\00\1E\06\10 \E0@\80\01\00\04\10\F8X@\A4\81\01\05\0E\1CL8\B0\E0J\85\051\12p\08Q\22E\8B\18\03\040\10\D2#H\91$M.|\D9\92!\CB\8A\03d\D2\8C8\B1\22\00\00)w\F6\FC\18r$J\96C\11\C2d(Q\00R\A5\0F\99\AA$\C03*\CF\8ETE\06\04\00!\F9\04\09\14\00\00\00,\04\00\03\00\08\00\06\00\82\0A\14\1E\C8d22\C8dd2\C8\01\02\03\FA\FA\FA\80\80\80@\00@\080\00\0F\08(\00`\80\81\00\04\08\00 P @\01\03\02\02\18\00 \E0@\80\01\00\0E\12\10Hp\C0\80\03\03\142\0C\00\A0\80\C5\89\15\03\02\00!\F9\04\0D\05\00\07\00,\02\00\02\00\06\00\05\00\00\08!\00\0D\04 p@@\81\01\07\06\10\00\B0\B0\C0\81\00\06\00\14\000@ \01\01\06\04 \1C\10\10\00,\08\00\06\00\06\00\05\00@\08!\00\0B\00\18` \00\81\00\05\02\080 \E0\00\01\03\00\0A\1CX(`\C0\81\01\04&\0A\1C\10\10\00!\F9\04\05\1E\00\02\00,\00\00\00\00\05\00\04\00\82\0A\14\1E\C8d22\C8dd2\C8\01\02\03\FA\FA\FA\80\80\80@\00@\08\18\00\09\1C\10P\00@\80\02\01\04\1800\A0\C0\01\02\03\0C\04\10\18\10\00;")
  llvm.func @gif_anim_new(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @gif_anim_info(!llvm.ptr, !llvm.ptr)
  llvm.func @gif_anim_unit(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gif_anim_decode_unit(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gif_anim_compose(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gif_dec_new() -> !llvm.ptr
  llvm.func @gif_dec_free(!llvm.ptr)
  llvm.func @gif_anim_free(!llvm.ptr)
  llvm.func @gif_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode_anim(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global internal constant @m_ooo("gif: 8 frames 320x240 noise, best of 3: one decoder in order us \00")
  llvm.mlir.global internal constant @m_ooo2(", 8 units decoded at once then composed in order us \00")
  llvm.mlir.global internal constant @m_ooo3("\0A\00")
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Per frame: delay (1/100 s), key, canvas hash.
  llvm.mlir.global internal constant @ga_delay(dense<[10, 20, 5, 0, 30]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @ga_key(dense<[1, 0, 0, 0, 0]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @ga_hash(dense<[6085564656548981973, -6799965370879055636, -1612532730297800001, -8501675854342291675, 2797081243292115478]> : tensor<5xi64>) : !llvm.array<5 x i64>

  // A 2x2 screen (2 colours: black, red) with one 65535 x 65535 image at
  // (0, 0) whose LZW data (Clear, 1, 1, End) codes its first two pixels.
  llvm.mlir.global internal constant @gif_huge("GIF89a\02\00\02\00\80\00\00\00\00\00\FF\00\00,\00\00\00\00\FF\FF\FF\FF\00\02\02L\0A\00;")
  llvm.mlir.global internal constant @gif_huge_px(dense<[-65536, -65536, 0, 0]> : tensor<4xi32>) : !llvm.array<4 x i32>

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Frame unit [p, p + n) decoded on d, then composed into a: its delay or
  // the decode error.
  func.func private @next(%a: !llvm.ptr, %d: !llvm.ptr, %p: !llvm.ptr, %n: i64, %px: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = llvm.call @gif_anim_decode_unit(%a, %p, %n, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %dl = llvm.call @gif_anim_compose(%a, %d, %px) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %dl : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @test_gif_anim_frames() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c37 = arith.constant 37 : i64
    %c460 = arith.constant 460 : i64
    %c768 = arith.constant 768 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %buf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %len = arith.constant 461 : i64
    %a = llvm.call @gif_anim_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.call @gif_anim_info(%a, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %l = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %w, %c16, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %h, %c12, %c1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %n, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %l, %c3, %c3) : (i64, i64, i64, i64) -> i64
    // Units tile the stream from the end of the global colour table to the
    // trailer; delays and key flags as written.
    %u = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %dl = llvm.mlir.addressof @ga_delay : !llvm.ptr
    %ky = llvm.mlir.addressof @ga_key : !llvm.ptr
    %s:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %a4, %pos = %c37) -> (i64, i64) : i64 {
      %r = llvm.call @gif_anim_unit(%a, %i, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
      %ul = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
      %d = func.call @ld(%u, %c2) : (!llvm.ptr, i64) -> i64
      %k = func.call @ld(%u, %c3) : (!llvm.ptr, i64) -> i64
      %wd = func.call @ld(%dl, %i) : (!llvm.ptr, i64) -> i64
      %wk = func.call @ld(%ky, %i) : (!llvm.ptr, i64) -> i64
      %b1 = func.call @t_expect_eq(%acc, %r, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %c6 = arith.constant 6 : i64
      %b2 = func.call @t_expect_eq(%b1, %off, %pos, %c6) : (i64, i64, i64, i64) -> i64
      %c7 = arith.constant 7 : i64
      %b3 = func.call @t_expect_eq(%b2, %d, %wd, %c7) : (i64, i64, i64, i64) -> i64
      %c8 = arith.constant 8 : i64
      %b4 = func.call @t_expect_eq(%b3, %k, %wk, %c8) : (i64, i64, i64, i64) -> i64
      %end = arith.addi %off, %ul : i64
      scf.yield %b4, %end : i64, i64
    }
    %c9 = arith.constant 9 : i64
    %a5 = func.call @t_expect_eq(%s#0, %s#1, %c460, %c9) : (i64, i64, i64, i64) -> i64
    %r5 = llvm.call @gif_anim_unit(%a, %c5, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c10 = arith.constant 10 : i64
    %a6 = func.call @t_expect_eq(%a5, %r5, %einval, %c10) : (i64, i64, i64, i64) -> i64
    // Replay: a decoder made from the screen header alone composites each
    // unit fed in order.
    %b = llvm.call @gif_anim_new(%buf, %c37) : (!llvm.ptr, i64) -> !llvm.ptr
    %gd = llvm.call @gif_dec_new() : () -> !llvm.ptr
    llvm.call @gif_anim_info(%b, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %bn = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %a7 = func.call @t_expect_eq(%a6, %bn, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %px = llvm.call @alloc(%c768) : (i64) -> !llvm.ptr
    %hs = llvm.mlir.addressof @ga_hash : !llvm.ptr
    %a8 = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %a7) -> (i64) : i64 {
      %r = llvm.call @gif_anim_unit(%a, %i, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
      %ul = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dly = func.call @next(%b, %gd, %p, %ul, %px) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %wd = func.call @ld(%dl, %i) : (!llvm.ptr, i64) -> i64
      %c12b = arith.constant 12 : i64
      %b1 = func.call @t_expect_eq(%acc, %dly, %wd, %c12b) : (i64, i64, i64, i64) -> i64
      %hv = llvm.call @fnv1a64(%px, %c768) : (!llvm.ptr, i64) -> i64
      %wh = func.call @ld(%hs, %i) : (!llvm.ptr, i64) -> i64
      %c13 = arith.constant 13 : i64
      %b2 = func.call @t_expect_eq(%b1, %hv, %wh, %c13) : (i64, i64, i64, i64) -> i64
      scf.yield %b2 : i64
    }
    // Dropping frame 1 (composited, not copied out) leaves frame 2 right:
    // frame 1's disposal 2 still clears its rectangle.
    %c = llvm.call @gif_anim_new(%buf, %c37) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %a9 = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %a8) -> (i64) : i64 {
      %r = llvm.call @gif_anim_unit(%a, %i, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
      %ul = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %is1 = arith.cmpi eq, %i, %c1 : i64
      %out = arith.select %is1, %null, %px : !llvm.ptr
      %dly = func.call @next(%c, %gd, %p, %ul, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %wd = func.call @ld(%dl, %i) : (!llvm.ptr, i64) -> i64
      %c14 = arith.constant 14 : i64
      %b1 = func.call @t_expect_eq(%acc, %dly, %wd, %c14) : (i64, i64, i64, i64) -> i64
      scf.yield %b1 : i64
    }
    %hv2 = llvm.call @fnv1a64(%px, %c768) : (!llvm.ptr, i64) -> i64
    %wh2 = func.call @ld(%hs, %c2) : (!llvm.ptr, i64) -> i64
    %c15 = arith.constant 15 : i64
    %a10 = func.call @t_expect_eq(%a9, %hv2, %wh2, %c15) : (i64, i64, i64, i64) -> i64
    // A unit without an image is malformed.
    %c16b = arith.constant 16 : i64
    %rbad = func.call @next(%c, %gd, %buf, %c37, %px) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a11 = func.call @t_expect_eq(%a10, %rbad, %einval, %c16b) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
    llvm.call @gif_anim_free(%b) : (!llvm.ptr) -> ()
    llvm.call @gif_anim_free(%c) : (!llvm.ptr) -> ()
    llvm.call @gif_dec_free(%gd) : (!llvm.ptr) -> ()
    return %a11 : i64
  }
  // A 96x80 frame of pseudo-random pixels over 200 colours (exact palette,
  // 8-bit LZW) codes about one LZW code per pixel, so the decoder's table
  // fills past entry 2048 (6 bytes per entry, 24 KiB for 4096): written
  // through gif_encode_anim and played back through @next, every
  // pixel must come back.  Checks: 1 encode, 2 gif_anim_new, 3 unit,
  // 4 next, 5 pixels.
  func.func @test_gif_anim_large_lzw() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c200 = arith.constant 200 : i64
    %w = arith.constant 96 : i64
    %h = arith.constant 80 : i64
    %cap = arith.constant 65536 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %c33 = arith.constant 33 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %opaque = arith.constant 4278190080 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %src = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %fr = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %dl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %u = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %src, %fr : !llvm.ptr, !llvm.ptr
    llvm.store %c5, %dl : i64, !llvm.ptr
    %seed0 = arith.constant 12345 : i64
    %sf = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed0) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %hi = arith.shrui %x2, %c33 : i64
      %k = arith.remui %hi, %c200 : i64
      %g0 = arith.muli %k, %c7 : i64
      %g = arith.andi %g0, %c255 : i64
      %b0 = arith.muli %k, %c13 : i64
      %b = arith.andi %b0, %c255 : i64
      %r16 = arith.shli %k, %c16 : i64
      %g8 = arith.shli %g, %c8 : i64
      %rg = arith.ori %r16, %g8 : i64
      %rgb = arith.ori %rg, %b : i64
      %px = arith.ori %rgb, %opaque : i64
      %p32 = arith.trunci %px : i64 to i32
      %q = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %p32, %q : i32, !llvm.ptr
      scf.yield %x2 : i64
    }
    %len = llvm.call @gif_encode_anim(%fr, %c1, %w, %h, %dl, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi sgt, %len, %c0 : i64
    %r1 = func.call @t_expect(%c0, %eok, %c1) : (i64, i1, i64) -> i64
    %lenp = arith.select %eok, %len, %c0 : i64
    %a = llvm.call @gif_anim_new(%out, %lenp) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %aok = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r2 = func.call @t_expect(%r1, %aok, %c2) : (i64, i1, i64) -> i64
    %r5 = scf.if %aok -> (i64) {
      %ru = llvm.call @gif_anim_unit(%a, %c0, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %r3 = func.call @t_expect_eq(%r2, %ru, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
      %ulen = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
      %up = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %gd = llvm.call @gif_dec_new() : () -> !llvm.ptr
      %d = func.call @next(%a, %gd, %up, %ulen, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.call @gif_dec_free(%gd) : (!llvm.ptr) -> ()
      %r4 = func.call @t_expect_eq(%r3, %d, %c5, %c4) : (i64, i64, i64, i64) -> i64
      %hs = llvm.call @fnv1a64(%src, %nb) : (!llvm.ptr, i64) -> i64
      %hd = llvm.call @fnv1a64(%dst, %nb) : (!llvm.ptr, i64) -> i64
      %rr = func.call @t_expect_eq(%r4, %hd, %hs, %c5) : (i64, i64, i64, i64) -> i64
      llvm.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
      scf.yield %rr : i64
    } else {
      scf.yield %r2 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r5 : i64
  }

  // The player's GIF path: every unit decoded concurrently, the last
  // first, each on its own gif_dec (gif_anim_decode_unit), then composed
  // in frame order (gif_anim_compose) gives @next's delays and
  // canvases.  Checks: 1 decoder, 2 decode, 3 delay, 4 canvas.
  func.func @test_gif_anim_out_of_order() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c37 = arith.constant 37 : i64
    %c768 = arith.constant 768 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %len = arith.constant 461 : i64
    %a = llvm.call @gif_anim_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = llvm.call @gif_anim_new(%buf, %c37) : (!llvm.ptr, i64) -> !llvm.ptr
    %decs = llvm.alloca %c5 x !llvm.ptr : (i64) -> !llvm.ptr
    %res = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %c20 = arith.constant 20 : i64
    %us = llvm.alloca %c20 x i64 : (i64) -> !llvm.ptr
    %made = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %d = llvm.call @gif_dec_new() : () -> !llvm.ptr
      %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %d, %dp : !llvm.ptr, !llvm.ptr
      %ok = llvm.icmp "ne" %d, %null : !llvm.ptr
      %r = func.call @t_expect(%acc, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %r : i64
    }
    %all = arith.cmpi eq, %made, %c0 : i64
    %r0 = scf.if %all -> (i64) {
      work.parallel_for %c0 to %c5 grain %c1 {
      ^bb0(%k: i64):
        %i = arith.subi %c4, %k : i64
        %uo = arith.muli %i, %c4 : i64
        %u = llvm.getelementptr %us[%uo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ru = llvm.call @gif_anim_unit(%a, %i, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
        %ul = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
        %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
        %rd = llvm.call @gif_anim_decode_unit(%b, %p, %ul, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %rr = arith.ori %ru, %rd : i64
        %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %rr, %rp : i64, !llvm.ptr
        work.parallel_yield
      }
      %px = llvm.call @alloc(%c768) : (i64) -> !llvm.ptr
      %dl = llvm.mlir.addressof @ga_delay : !llvm.ptr
      %hs = llvm.mlir.addressof @ga_hash : !llvm.ptr
      %chk = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %r = func.call @ld(%res, %i) : (!llvm.ptr, i64) -> i64
        %b1 = func.call @t_expect_eq(%acc, %r, %c0, %c2) : (i64, i64, i64, i64) -> i64
        %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
        %dly = llvm.call @gif_anim_compose(%b, %d, %px) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %wd = func.call @ld(%dl, %i) : (!llvm.ptr, i64) -> i64
        %b2 = func.call @t_expect_eq(%b1, %dly, %wd, %c3) : (i64, i64, i64, i64) -> i64
        %hv = llvm.call @fnv1a64(%px, %c768) : (!llvm.ptr, i64) -> i64
        %wh = func.call @ld(%hs, %i) : (!llvm.ptr, i64) -> i64
        %b3 = func.call @t_expect_eq(%b2, %hv, %wh, %c4) : (i64, i64, i64, i64) -> i64
        scf.yield %b3 : i64
      }
      llvm.call @free(%px) : (!llvm.ptr) -> ()
      scf.yield %chk : i64
    } else {
      scf.yield %made : i64
    }
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %d, %null : !llvm.ptr
      scf.if %has {
        llvm.call @gif_dec_free(%d) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
    llvm.call @gif_anim_free(%b) : (!llvm.ptr) -> ()
    return %r0 : i64
  }

  // Playback cost of the out-of-order design (media/player.mlir): an
  // 8-frame 320x240 animation of 200-colour noise (about one LZW code per
  // pixel), written with gif_encode_anim, decoded and composed frame by
  // frame on one decoder (@next, the serial player) against every unit
  // decoded at once on its own decoder (a parallel loop) and then composed
  // in frame order (the player's path with K = 8); 3 alternating rounds,
  // the canvases of both paths equal; prints the best of each.
  func.func @test_gif_anim_ooo_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c200 = arith.constant 200 : i64
    %c1000 = arith.constant 1000 : i64
    %w = arith.constant 320 : i64
    %h = arith.constant 240 : i64
    %cap = arith.constant 4194304 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %c33 = arith.constant 33 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %opaque = arith.constant 4278190080 : i64
    %max = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %frames = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %delays = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %last = scf.for %f = %c0 to %c8 step %c1 iter_args(%x0 = %c1) -> (i64) : i64 {
      %src = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %fp = llvm.getelementptr %frames[%f] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %src, %fp : !llvm.ptr, !llvm.ptr
      %dp = llvm.getelementptr %delays[%f] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c4, %dp : i64, !llvm.ptr
      %xe = scf.for %i = %c0 to %n step %c1 iter_args(%x = %x0) -> (i64) : i64 {
        %x1 = arith.muli %x, %mul : i64
        %x2 = arith.addi %x1, %inc : i64
        %hi = arith.shrui %x2, %c33 : i64
        %k = arith.remui %hi, %c200 : i64
        %g0 = arith.muli %k, %c7 : i64
        %g = arith.andi %g0, %c255 : i64
        %b0 = arith.muli %k, %c13 : i64
        %b = arith.andi %b0, %c255 : i64
        %r16 = arith.shli %k, %c16 : i64
        %g8 = arith.shli %g, %c8 : i64
        %rg = arith.ori %r16, %g8 : i64
        %rgb = arith.ori %rg, %b : i64
        %px = arith.ori %rgb, %opaque : i64
        %p32 = arith.trunci %px : i64 to i32
        %q = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %p32, %q : i32, !llvm.ptr
        scf.yield %x2 : i64
      }
      scf.yield %xe : i64
    }
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %len = llvm.call @gif_encode_anim(%frames, %c8, %w, %h, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi sgt, %len, %c0 : i64
    %r1 = func.call @t_expect(%c0, %eok, %c1) : (i64, i1, i64) -> i64
    %lenp = arith.select %eok, %len, %c0 : i64
    %a = llvm.call @gif_anim_new(%out, %lenp) : (!llvm.ptr, i64) -> !llvm.ptr
    %aok = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r2 = func.call @t_expect(%r1, %aok, %c2) : (i64, i1, i64) -> i64
    %r3 = scf.if %aok -> (i64) {
      %c32 = arith.constant 32 : i64
      %us = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %ub = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %uo = arith.muli %i, %c4 : i64
        %u = llvm.getelementptr %us[%uo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ru = llvm.call @gif_anim_unit(%a, %i, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %acc1 = arith.ori %acc, %ru : i64
        scf.yield %acc1 : i64
      }
      %uok = arith.cmpi eq, %ub, %c0 : i64
      %decs = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
      %res = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %d = llvm.call @gif_dec_new() : () -> !llvm.ptr
        %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %d, %dp : !llvm.ptr, !llvm.ptr
      }
      %pxs = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %pxp = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      // (best serial ns, best parallel ns, failures)
      %bt:3 = scf.for %k = %c0 to %c3 step %c1 iter_args(%bs = %max, %bp = %max, %bad = %c0) -> (i64, i64, i64) : i64 {
        // Each path plays from a fresh animation state.
        %as = llvm.call @gif_anim_new(%out, %lenp) : (!llvm.ptr, i64) -> !llvm.ptr
        %ap = llvm.call @gif_anim_new(%out, %lenp) : (!llvm.ptr, i64) -> !llvm.ptr
        // Serial: one decoder, decode and compose each frame in turn.
        %d0 = llvm.load %decs : !llvm.ptr -> !llvm.ptr
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %sbad = scf.for %i = %c0 to %c8 step %c1 iter_args(%sb = %c0) -> (i64) : i64 {
          %uo = arith.muli %i, %c4 : i64
          %u = llvm.getelementptr %us[%uo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
          %ul = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
          %p = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dl = func.call @next(%as, %d0, %p, %ul, %pxs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %neg = arith.cmpi slt, %dl, %c0 : i64
          %x = arith.extui %neg : i1 to i64
          %sb1 = arith.addi %sb, %x : i64
          scf.yield %sb1 : i64
        }
        %t1 = llvm.call @monotonic_ns() : () -> i64
        // Out of order: every unit at once, then composed in order.
        work.parallel_for %c0 to %c8 grain %c1 {
        ^bb0(%i: i64):
          %uo = arith.muli %i, %c4 : i64
          %u = llvm.getelementptr %us[%uo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
          %ul = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
          %p = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
          %rd = llvm.call @gif_anim_decode_unit(%ap, %p, %ul, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %rd, %rp : i64, !llvm.ptr
          work.parallel_yield
        }
        %pbad = scf.for %i = %c0 to %c8 step %c1 iter_args(%pb = %sbad) -> (i64) : i64 {
          %rd = func.call @ld(%res, %i) : (!llvm.ptr, i64) -> i64
          %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
          %dl = llvm.call @gif_anim_compose(%ap, %d, %pxp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %bd = arith.cmpi ne, %rd, %c0 : i64
          %x = arith.extui %bd : i1 to i64
          %pb1 = arith.addi %pb, %x : i64
          scf.yield %pb1 : i64
        }
        %t2 = llvm.call @monotonic_ns() : () -> i64
        llvm.call @gif_anim_free(%as) : (!llvm.ptr) -> ()
        llvm.call @gif_anim_free(%ap) : (!llvm.ptr) -> ()
        %hs = llvm.call @fnv1a64(%pxs, %nb) : (!llvm.ptr, i64) -> i64
        %hp = llvm.call @fnv1a64(%pxp, %nb) : (!llvm.ptr, i64) -> i64
        %diff = arith.cmpi ne, %hs, %hp : i64
        %dx = arith.extui %diff : i1 to i64
        %bad1 = arith.addi %bad, %pbad : i64
        %bad2 = arith.addi %bad1, %dx : i64
        %ds = arith.subi %t1, %t0 : i64
        %dpar = arith.subi %t2, %t1 : i64
        %bs1 = arith.minui %bs, %ds : i64
        %bp1 = arith.minui %bp, %dpar : i64
        scf.yield %bs1, %bp1, %bad2 : i64, i64, i64
      }
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %dp = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %d, %null : !llvm.ptr
        scf.if %has {
          llvm.call @gif_dec_free(%d) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%pxs) : (!llvm.ptr) -> ()
      llvm.call @free(%pxp) : (!llvm.ptr) -> ()
      llvm.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
      %m0 = llvm.mlir.addressof @m_ooo : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      %su = arith.divui %bt#0, %c1000 : i64
      llvm.call @putu64(%su) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_ooo2 : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      %pu = arith.divui %bt#1, %c1000 : i64
      llvm.call @putu64(%pu) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_ooo3 : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      %e3 = func.call @t_expect(%r2, %uok, %c3) : (i64, i1, i64) -> i64
      %clean = arith.cmpi eq, %bt#2, %c0 : i64
      %e4 = func.call @t_expect(%e3, %clean, %c4) : (i64, i1, i64) -> i64
      scf.yield %e4 : i64
    } else {
      scf.yield %r2 : i64
    }
    scf.for %f = %c0 to %c8 step %c1 : i64 {
      %fp = llvm.getelementptr %frames[%f] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %src = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%src) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r3 : i64
  }

  // test_gif_huge_frame: an image descriptor of 65535 x 65535 on a 2 x 2
  // screen decodes (still and as an animation frame) to the screen's two
  // red pixels with the rest transparent: only the on-screen part of an
  // image is kept (the decoders used to allocate 5 x 65535^2 bytes of
  // scratch from the descriptor alone, failing with -ENOMEM or exhausting
  // memory).
  func.func @test_gif_huge_frame() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %len = arith.constant 35 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @gif_huge : !llvm.ptr
    %want = llvm.mlir.addressof @gif_huge_px : !llvm.ptr
    %px = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %n = llvm.call @gif_decode(%g, %len, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @t_memeq(%px, %want, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %e1, %c2) : (i64, i1, i64) -> i64
    %a = llvm.call @gif_anim_new(%g, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %anull = llvm.icmp "eq" %a, %null : !llvm.ptr
    %aok = arith.xori %anull, %true : i1
    %r3 = func.call @t_expect(%r2, %aok, %c3) : (i64, i1, i64) -> i64
    %res = scf.if %aok -> (i64) {
      %d = llvm.call @gif_dec_new() : () -> !llvm.ptr
      %u = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %ru = llvm.call @gif_anim_unit(%a, %c0, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
      %ulen = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
      %up = llvm.getelementptr %g[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%px, %z8, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %dl = func.call @next(%a, %d, %up, %ulen, %px) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %r4 = func.call @t_expect_eq(%r3, %dl, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @t_memeq(%px, %want, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %r5 = func.call @t_expect(%r4, %e2, %c5) : (i64, i1, i64) -> i64
      llvm.call @gif_dec_free(%d) : (!llvm.ptr) -> ()
      llvm.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
      scf.yield %r5 : i64
    } else {
      scf.yield %r3 : i64
    }
    return %res : i64
  }
}
