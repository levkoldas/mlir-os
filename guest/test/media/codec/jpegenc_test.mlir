// Baseline JPEG encoder (media/codec/jpegenc.mlir) through the guest
// decoder (jpeg_decode, media/codec/jpeg.mlir).
//
// test_jpeg_encode_quality: the smooth 97x61 t_img_synth image (kind 7) at
// quality 90 in all four modes (4:4:4 / 4:2:0, Annex K / optimal tables)
// must decode to PSNR >= 35 dB over R, G, B (sum of squared errors * 10^4 <=
// 205626 * 3 * pixels, 10 log10(255^2 / 20.5626) = 35.0 dB); optimal tables
// must not be larger than the Annex K ones, 4:2:0 must be smaller than
// 4:4:4 and quality 50 smaller than 90; jpeg_info must report 97x61, 3
// components, baseline.
// test_jpeg_encode_restart: with restart intervals of 1, 5 and 7 MCUs the
// file must carry DRI (FF DD 00 04 Ri) and exactly ceil(MCUs / Ri) - 1
// RSTn markers numbered 0, 1, ..., 7, 0, ... (FF D0+n in order), and decode
// to the same pixels as without restarts.
// test_jpeg_encode_errors: quality 0 and 101, width 0, flags 4, restart
// 65536 -> -EINVAL; every cap below the file size -> -ENOSPC; a 1x1 image
// encodes and decodes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @jpeg_encode(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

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
  // Sum of squared R, G, B differences of n words.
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
  // Encodes px (w x h) and decodes it into dec; returns the file size (or
  // the negative error, -1000 when decoding fails).
  func.func private @encdec(%px: !llvm.ptr, %w: i64, %h: i64, %q: i64, %flags: i64, %ri: i64,
                            %out: !llvm.ptr, %cap: i64, %dec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm = arith.constant -1000 : i64
    %n = arith.muli %w, %h : i64
    %len = llvm.call @jpeg_encode(%px, %w, %h, %q, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %len, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %d = llvm.call @jpeg_decode(%out, %len, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dok = arith.cmpi eq, %d, %n : i64
      %v = arith.select %dok, %len, %cm : i64
      scf.yield %v : i64
    } else {
      scf.yield %len : i64
    }
    return %r : i64
  }

  func.func @test_jpeg_encode_quality() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c50 = arith.constant 50 : i64
    %c61 = arith.constant 61 : i64
    %c90 = arith.constant 90 : i64
    %c97 = arith.constant 97 : i64
    %c10000 = arith.constant 10000 : i64
    %lim = arith.constant 205626 : i64
    %cap = arith.constant 262144 : i64
    %n = arith.muli %c97, %c61 : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %sizes = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %c97, %c61, %c7) : (!llvm.ptr, i64, i64, i64) -> ()
    %n3 = arith.muli %n, %c3 : i64
    %bound = arith.muli %n3, %lim : i64
    %acc = scf.for %f = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %len = func.call @encdec(%px, %c97, %c61, %c90, %f, %c0, %out, %cap, %dec) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sgt, %len, %c0 : i64
      %base = arith.muli %f, %c10 : i64
      %code1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect(%a, %ok, %code1) : (i64, i1, i64) -> i64
      %e = func.call @sse(%px, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e4 = arith.muli %e, %c10000 : i64
      %good = arith.cmpi ule, %e4, %bound : i64
      %code2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect(%a1, %good, %code2) : (i64, i1, i64) -> i64
      %sp = llvm.getelementptr %sizes[%f] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %len, %sp : i64, !llvm.ptr
      %info = llvm.alloca %c10 x i64 : (i64) -> !llvm.ptr
      %ri = llvm.call @jpeg_info(%out, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %iw = func.call @ld64(%info, %c0) : (!llvm.ptr, i64) -> i64
      %ih = func.call @ld64(%info, %c1) : (!llvm.ptr, i64) -> i64
      %inc = func.call @ld64(%info, %c2) : (!llvm.ptr, i64) -> i64
      %ip = func.call @ld64(%info, %c3) : (!llvm.ptr, i64) -> i64
      %i0 = arith.cmpi eq, %ri, %c0 : i64
      %i1 = arith.cmpi eq, %iw, %c97 : i64
      %i2 = arith.cmpi eq, %ih, %c61 : i64
      %i3 = arith.cmpi eq, %inc, %c3 : i64
      %i4 = arith.cmpi eq, %ip, %c0 : i64
      %j0 = arith.andi %i0, %i1 : i1
      %j1 = arith.andi %i2, %i3 : i1
      %j2 = arith.andi %j0, %j1 : i1
      %iok = arith.andi %j2, %i4 : i1
      %code3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect(%a2, %iok, %code3) : (i64, i1, i64) -> i64
      scf.yield %a3 : i64
    }
    %s0 = func.call @ld64(%sizes, %c0) : (!llvm.ptr, i64) -> i64
    %s1 = func.call @ld64(%sizes, %c1) : (!llvm.ptr, i64) -> i64
    %s2 = func.call @ld64(%sizes, %c2) : (!llvm.ptr, i64) -> i64
    %s3 = func.call @ld64(%sizes, %c3) : (!llvm.ptr, i64) -> i64
    %o1 = arith.cmpi ule, %s2, %s0 : i64
    %o2 = arith.cmpi ule, %s3, %s1 : i64
    %o3 = arith.cmpi ult, %s1, %s0 : i64
    %c41 = arith.constant 41 : i64
    %c42 = arith.constant 42 : i64
    %c43 = arith.constant 43 : i64
    %c44 = arith.constant 44 : i64
    %acc1 = func.call @t_expect(%acc, %o1, %c41) : (i64, i1, i64) -> i64
    %acc2 = func.call @t_expect(%acc1, %o2, %c42) : (i64, i1, i64) -> i64
    %acc3 = func.call @t_expect(%acc2, %o3, %c43) : (i64, i1, i64) -> i64
    %l50 = func.call @encdec(%px, %c97, %c61, %c50, %c0, %c0, %out, %cap, %dec) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %pos = arith.cmpi sgt, %l50, %c0 : i64
    %less = arith.cmpi ult, %l50, %s0 : i64
    %o4 = arith.andi %pos, %less : i1
    %acc4 = func.call @t_expect(%acc3, %o4, %c44) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %acc4 : i64
  }

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }

  // 0 when out[0, len) has DRI with interval ri and exactly want RSTn
  // markers numbered in sequence; else 1.
  func.func private @check_rst(%out: !llvm.ptr, %len: i64, %ri: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c208 = arith.constant 208 : i64
    %c215 = arith.constant 215 : i64
    %c221 = arith.constant 221 : i64
    %c255 = arith.constant 255 : i64
    %lm1 = arith.subi %len, %c1 : i64
    %r:3 = scf.for %i = %c0 to %lm1 step %c1 iter_args(%dri = %c0, %k = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %b0 = func.call @ld8(%out, %i) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %b1 = func.call @ld8(%out, %i1) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %b0, %c255 : i64
      %isdri0 = arith.cmpi eq, %b1, %c221 : i64
      %isdri = arith.andi %ff, %isdri0 : i1
      %ndri = scf.if %isdri -> (i64) {
        %i4 = arith.addi %i, %c4 : i64
        %i5 = arith.addi %i, %c5 : i64
        %hi = func.call @ld8(%out, %i4) : (!llvm.ptr, i64) -> i64
        %lo = func.call @ld8(%out, %i5) : (!llvm.ptr, i64) -> i64
        %hs = arith.shli %hi, %c8 : i64
        %v = arith.ori %hs, %lo : i64
        scf.yield %v : i64
      } else {
        scf.yield %dri : i64
      }
      %lo = arith.cmpi uge, %b1, %c208 : i64
      %hi = arith.cmpi ule, %b1, %c215 : i64
      %rr = arith.andi %lo, %hi : i1
      %isrst = arith.andi %ff, %rr : i1
      %seq = arith.andi %k, %c7 : i64
      %num = arith.subi %b1, %c208 : i64
      %inorder = arith.cmpi eq, %num, %seq : i64
      %wrong0 = arith.xori %inorder, %isrst : i1
      %wrong = arith.andi %wrong0, %isrst : i1
      %nb = arith.select %wrong, %c1, %bad : i64
      %k1 = arith.addi %k, %c1 : i64
      %nk = arith.select %isrst, %k1, %k : i64
      scf.yield %ndri, %nk, %nb : i64, i64, i64
    }
    %d = arith.cmpi eq, %r#0, %ri : i64
    %n = arith.cmpi eq, %r#1, %want : i64
    %o = arith.cmpi eq, %r#2, %c0 : i64
    %a = arith.andi %d, %n : i1
    %b = arith.andi %a, %o : i1
    %res = arith.select %b, %c0, %c1 : i64
    return %res : i64
  }

  func.func @test_jpeg_encode_quantization() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %w = arith.constant 22 : i64
    %h = arith.constant 19 : i64
    %cap = arith.constant 8192 : i64
    %bytes = arith.constant 800 : i64
    %want = arith.constant 587018773765812928 : i64
    %n = arith.muli %w, %h : i64
    %px = llvm.alloca %n x i32 : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %digests = llvm.alloca %c100 x i64 : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %acc = scf.for %i = %c0 to %c100 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %q = arith.addi %i, %c1 : i64
      %flags = arith.remui %q, %c4 : i64
      %ri = arith.remui %q, %c5 : i64
      %len = llvm.call @jpeg_encode(%px, %w, %h, %q, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sgt, %len, %c0 : i64
      %a1 = func.call @t_expect(%a, %ok, %q) : (i64, i1, i64) -> i64
      %size = arith.maxsi %len, %c0 : i64
      %hash = llvm.call @fnv1a64(%out, %size) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %digests[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %hash, %p : i64, !llvm.ptr
      scf.yield %a1 : i64
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %digest = llvm.call @fnv1a64(%digests, %bytes) : (!llvm.ptr, i64) -> i64
    %got = arith.shrui %digest, %c1 : i64
    %same = arith.cmpi eq, %got, %want : i64
    %code = arith.constant 101 : i64
    %r = func.call @t_expect(%acc, %same, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_jpeg_encode_restart() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c61 = arith.constant 61 : i64
    %c90 = arith.constant 90 : i64
    %c97 = arith.constant 97 : i64
    %cap = arith.constant 262144 : i64
    %n = arith.muli %c97, %c61 : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %c97, %c61, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    // Per mode (flags 0..3): MCUs are 13 x 8 (4:4:4) or 7 x 4 (4:2:0).
    %acc = scf.for %f = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %l0 = func.call @encdec(%px, %c97, %c61, %c90, %f, %c0, %out, %cap, %ref) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %sub = arith.andi %f, %c1 : i64
      %s = arith.cmpi ne, %sub, %c0 : i64
      %c104 = arith.constant 104 : i64
      %c28 = arith.constant 28 : i64
      %mcus = arith.select %s, %c28, %c104 : i64
      %base = arith.muli %f, %c10 : i64
      %ok0 = arith.cmpi sgt, %l0, %c0 : i64
      %code0 = arith.addi %base, %c1 : i64
      %a0 = func.call @t_expect(%a, %ok0, %code0) : (i64, i1, i64) -> i64
      %ris = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %r = scf.for %t = %c0 to %c3 step %c1 iter_args(%b = %a0) -> (i64) : i64 {
        %is0 = arith.cmpi eq, %t, %c0 : i64
        %is1 = arith.cmpi eq, %t, %c1 : i64
        %r1 = arith.select %is1, %c5, %c7 : i64
        %ri = arith.select %is0, %c1, %r1 : i64
        %len = func.call @encdec(%px, %c97, %c61, %c90, %f, %ri, %out, %cap, %dec) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %ok = arith.cmpi sgt, %len, %c0 : i64
        %same = func.call @t_memeq(%ref, %dec, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %ok2 = arith.andi %ok, %same : i1
        %t2 = arith.addi %t, %t : i64
        %cb = arith.addi %base, %t2 : i64
        %code1 = arith.addi %cb, %c3 : i64
        %b1 = func.call @t_expect(%b, %ok2, %code1) : (i64, i1, i64) -> i64
        %m1 = arith.addi %mcus, %ri : i64
        %m2 = arith.subi %m1, %c1 : i64
        %ints = arith.divui %m2, %ri : i64
        %want = arith.subi %ints, %c1 : i64
        %lenp = arith.maxsi %len, %c1 : i64
        %chk = func.call @check_rst(%out, %lenp, %ri, %want) : (!llvm.ptr, i64, i64, i64) -> i64
        %rok = arith.cmpi eq, %chk, %c0 : i64
        %code2 = arith.addi %cb, %c4 : i64
        %b2 = func.call @t_expect(%b1, %rok, %code2) : (i64, i1, i64) -> i64
        scf.yield %b2 : i64
      }
      scf.yield %r : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %acc : i64
  }

  func.func @test_jpeg_encode_errors() -> i64 attributes {test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c75 = arith.constant 75 : i64
    %c101 = arith.constant 101 : i64
    %c65536 = arith.constant 65536 : i64
    %cap = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %px = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %c13, %c9, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %r1 = llvm.call @jpeg_encode(%px, %c13, %c9, %c0, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r2 = llvm.call @jpeg_encode(%px, %c13, %c9, %c101, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r3 = llvm.call @jpeg_encode(%px, %c0, %c9, %c75, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r4 = llvm.call @jpeg_encode(%px, %c13, %c9, %c75, %c4, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r5 = llvm.call @jpeg_encode(%px, %c13, %c9, %c75, %c0, %c65536, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %e1 = arith.cmpi eq, %r1, %einval : i64
    %e2 = arith.cmpi eq, %r2, %einval : i64
    %e3 = arith.cmpi eq, %r3, %einval : i64
    %e4 = arith.cmpi eq, %r4, %einval : i64
    %e5 = arith.cmpi eq, %r5, %einval : i64
    %a1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %a2 = func.call @t_expect(%a1, %e2, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect(%a2, %e3, %c3) : (i64, i1, i64) -> i64
    %a4 = func.call @t_expect(%a3, %e4, %c4) : (i64, i1, i64) -> i64
    %a5 = func.call @t_expect(%a4, %e5, %c5) : (i64, i1, i64) -> i64
    %full = llvm.call @jpeg_encode(%px, %c13, %c9, %c75, %c3, %c2, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %fok = arith.cmpi sgt, %full, %c0 : i64
    %a6 = func.call @t_expect(%a5, %fok, %c6) : (i64, i1, i64) -> i64
    %a7 = scf.for %k = %c0 to %full step %c1 iter_args(%a = %a6) -> (i64) : i64 {
      %r = llvm.call @jpeg_encode(%px, %c13, %c9, %c75, %c3, %c2, %out, %k) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %enospc : i64
      %an = func.call @t_expect(%a, %ok, %c7) : (i64, i1, i64) -> i64
      scf.yield %an : i64
    }
    %one = func.call @encdec(%px, %c1, %c1, %c75, %c3, %c0, %out, %cap, %dec) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ook = arith.cmpi sgt, %one, %c0 : i64
    %a8 = func.call @t_expect(%a7, %ook, %c8) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %a8 : i64
  }
}
