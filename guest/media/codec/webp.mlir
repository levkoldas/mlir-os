// WebP: RIFF container (RFC 9649 2.5-2.7: simple "VP8 " / "VP8L" files and
// the extended "VP8X" layout, whose chunk list is searched for the image
// chunk), the VP8 key frame header of lossy images (RFC 6386 9.1; their
// pixels are not decoded) and a complete VP8L lossless decoder (RFC 9649
// section 3).
//
// VP8L decoding (section numbers are RFC 9649's):
//   * 3.2 header: signature 0x2F, 14-bit width - 1 and height - 1, alpha
//     hint, version 0.  Bits are read LSB first (3.3) from a 64-bit buffer.
//   * 3.4 transforms, each at most once, applied in reverse order after the
//     main image is decoded: predictor (4.1: 14 modes per block from the
//     predictor sub-image; the first row predicts from L, the first column
//     from T, (0, 0) from black, modes 14 and 15 as mode 0), colour (4.2:
//     ColorTransformDelta = (int8 t * int8 c) >> 5 for green_to_red,
//     green_to_blue and red_to_blue, the last on the updated red), subtract
//     green (4.3) and colour indexing (4.4: a delta-coded palette of up to
//     256 entries, 2, 4 or 8 indices packed per pixel for palettes of at most
//     16, 4 or 2 colours; indices past the palette give transparent black).
//   * 3.6/3.7 entropy-coded images: an optional colour cache of 2^bits
//     entries (hash 0x1E35A7BD * argb >> (32 - bits)); for the main image
//     an optional entropy image selecting a prefix-code group per
//     2^bits x 2^bits block (group = (argb >> 8) & 0xFFFF); five prefix codes
//     per group (green + 24 length prefixes + cache size, red, blue, alpha,
//     40 distance prefixes), each "simple" (1 or 2 symbols) or "normal"
//     (code lengths coded with a 19-symbol code in the order of 3.7.2.1.2,
//     repeat codes 16/17/18, optional max_symbol).
//   * Codes are canonical (lengths 1..15) and complete (as libwebp
//     requires); a code of up to 8 bits decodes through the code's 8-bit
//     lookahead table (libwebp's root table) with one load, a longer one
//     bit by bit from the per-length counts (as zlib's puff.c); a code with
//     a single used symbol consumes no bits.  LZ77 backward references take a
//     length and a distance from the prefix + extra-bits scheme of 3.6.2.2;
//     distance codes 1..120 index the 2-D neighbourhood table of 3.6.2.3.
//   * Every decoded pixel enters the colour cache.
//
// webp_info(buf, len, info) -> 0 | -EINVAL
//   info is 4 x i64: [0] width  [1] height  [2] 1 lossless (VP8L), 0 lossy
//   (VP8)  [3] alpha: the VP8L alpha hint, or the VP8X alpha flag.
// webp_decode(buf, len, out, cap) -> width * height | -EINVAL | -ENOMEM
//   decodes a lossless image into out as 0xAARRGGBB i32 words.  -EINVAL for
//   a lossy image, malformed data or width * height > cap.
//
// O(len * 8 + pixels) time; O(pixels) scratch for the transform
// sub-images, prefix codes and colour cache.
//
// Parallel parts: the inverse transforms.  Colour and subtract-green are
// per pixel (work.parallel_for over rows / pixels), colour indexing
// expands in place in O(log h) rounds of independent rows (@undo_index)
// and the predictor runs as a wavefront of skewed tiles (@undo_predict).
// The entropy decode stays sequential: prefix codes have no
// synchronisation points, the colour cache holds every earlier pixel and
// LZ77 references reach back across the whole image.
module {
  llvm.mlir.global internal constant @wp_riff("RIFF")
  llvm.mlir.global internal constant @wp_webp("WEBP")
  // Code length code order (3.7.2.1.2).
  llvm.mlir.global internal constant @wp_order(dense<[17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : tensor<19xi8>) : !llvm.array<19 x i8>
  // Distance map (3.6.2.3): (xi, yi) for distance codes 1..120.
  llvm.mlir.global internal constant @wp_dist(dense<[0, 1, 1, 0, 1, 1, -1, 1, 0, 2, 2, 0, 1, 2, -1, 2, 2, 1, -2, 1, 2, 2, -2, 2, 0, 3, 3, 0, 1, 3, -1, 3, 3, 1, -3, 1, 2, 3, -2, 3, 3, 2, -3, 2, 0, 4, 4, 0, 1, 4, -1, 4, 4, 1, -4, 1, 3, 3, -3, 3, 2, 4, -2, 4, 4, 2, -4, 2, 0, 5, 3, 4, -3, 4, 4, 3, -4, 3, 5, 0, 1, 5, -1, 5, 5, 1, -5, 1, 2, 5, -2, 5, 5, 2, -5, 2, 4, 4, -4, 4, 3, 5, -3, 5, 5, 3, -5, 3, 0, 6, 6, 0, 1, 6, -1, 6, 6, 1, -6, 1, 2, 6, -2, 6, 6, 2, -6, 2, 4, 5, -4, 5, 5, 4, -5, 4, 3, 6, -3, 6, 6, 3, -6, 3, 0, 7, 7, 0, 1, 7, -1, 7, 5, 5, -5, 5, 7, 1, -7, 1, 4, 6, -4, 6, 6, 4, -6, 4, 2, 7, -2, 7, 7, 2, -7, 2, 3, 7, -3, 7, 7, 3, -7, 3, 5, 6, -5, 6, 6, 5, -6, 5, 8, 0, 4, 7, -4, 7, 7, 4, -7, 4, 8, 1, 8, 2, 6, 6, -6, 6, 8, 3, 5, 7, -5, 7, 7, 5, -7, 5, 8, 4, 6, 7, -6, 7, 7, 6, -7, 6, 8, 5, 7, 7, -7, 7, 8, 6, 8, 7]> : tensor<240xi8>) : !llvm.array<240 x i8>
  // Alphabet sizes of the five codes of a group (3.7.2.2), without the
  // colour cache.
  llvm.mlir.global internal constant @wp_alpha(dense<[280, 256, 256, 256, 40]> : tensor<5xi64>) : !llvm.array<5 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @le32_ld(!llvm.ptr) -> i64
  func.func private @le16_ld(!llvm.ptr) -> i64

  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @le32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @le32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @le16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @le16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @px_ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func private @px_st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }

  func.func private @freep(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %is = llvm.icmp "eq" %p, %null : !llvm.ptr
    scf.if %is {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- container ------------------------------------------------------===//

  // Finds the image chunk: (VP8L or VP8 data offset, its size, 1 lossless /
  // 0 lossy, VP8X alpha flag), offset -1 when there is none.
  func.func private @find_image(%buf: !llvm.ptr, %len: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %t_vp8l = arith.constant 1278758998 : i64
    %t_vp8 = arith.constant 540561494 : i64
    %t_vp8x = arith.constant 1480085590 : i64
    %long = arith.cmpi sge, %len, %c20 : i64
    cf.cond_br %long, ^magic, ^none
  ^magic:
    %riff = llvm.mlir.addressof @wp_riff : !llvm.ptr
    %webp = llvm.mlir.addressof @wp_webp : !llvm.ptr
    %m1 = llvm.call @memcmp(%buf, %riff, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %p8 = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcmp(%p8, %webp, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e1 = arith.cmpi eq, %m1, %z32 : i32
    %e2 = arith.cmpi eq, %m2, %z32 : i32
    %ok = arith.andi %e1, %e2 : i1
    cf.cond_br %ok, ^walk, ^none
  ^walk:
    // state: chunk position, VP8X alpha flag, result offset, size, kind
    %s:5 = scf.while (%pos = %c12, %alpha = %c0, %off = %cm1, %size = %c0, %kind = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %hend = arith.addi %pos, %c8 : i64
      %hin = arith.cmpi ule, %hend, %len : i64
      %none = arith.cmpi slt, %off, %c0 : i64
      %go = arith.andi %hin, %none : i1
      scf.condition(%go) %pos, %alpha, %off, %size, %kind : i64, i64, i64, i64, i64
    } do {
    ^bb0(%pos: i64, %alpha: i64, %off: i64, %size: i64, %kind: i64):
      %tag = func.call @le32(%buf, %pos) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %pos, %c4 : i64
      %csz = func.call @le32(%buf, %p4) : (!llvm.ptr, i64) -> i64
      %data = arith.addi %pos, %c8 : i64
      %avail = arith.subi %len, %data : i64
      %clamped = arith.minui %csz, %avail : i64
      %isl = arith.cmpi eq, %tag, %t_vp8l : i64
      %isy = arith.cmpi eq, %tag, %t_vp8 : i64
      %isx = arith.cmpi eq, %tag, %t_vp8x : i64
      %img = arith.ori %isl, %isy : i1
      // The VP8X flags byte must be present.
      %fin = arith.cmpi ult, %data, %len : i64
      %xf = arith.andi %isx, %fin : i1
      %flags = scf.if %xf -> (i64) {
        %f = func.call @b8(%buf, %data) : (!llvm.ptr, i64) -> i64
        %c16b = arith.constant 16 : i64
        %a = arith.andi %f, %c16b : i64
        %has = arith.cmpi ne, %a, %c0 : i64
        %v = arith.extui %has : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %alpha : i64
      }
      %noff = arith.select %img, %data, %off : i64
      %nsize = arith.select %img, %clamped, %size : i64
      %k = arith.extui %isl : i1 to i64
      %nkind = arith.select %img, %k, %kind : i64
      // Chunks are padded to an even size.
      %odd = arith.andi %csz, %c1 : i64
      %padded = arith.addi %csz, %odd : i64
      %npos = arith.addi %data, %padded : i64
      scf.yield %npos, %flags, %noff, %nsize, %nkind : i64, i64, i64, i64, i64
    }
    return %s#2, %s#3, %s#4, %s#1 : i64, i64, i64, i64
  ^none:
    return %cm1, %c0, %c0, %c0 : i64, i64, i64, i64
  }

  func.func @webp_info(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c47 = arith.constant 47 : i64
    %c157 = arith.constant 157 : i64
    %c42 = arith.constant 42 : i64
    %m14 = arith.constant 16383 : i64
    %einval = arith.constant -22 : i64
    %img:4 = func.call @find_image(%buf, %len) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %found = arith.cmpi sge, %img#0, %c0 : i64
    cf.cond_br %found, ^kind, ^bad
  ^kind:
    %lossless = arith.cmpi eq, %img#2, %c1 : i64
    cf.cond_br %lossless, ^vp8l, ^vp8
  ^vp8l:
    // Signature byte and the 32-bit size/version word.
    %c5 = arith.constant 5 : i64
    %l5 = arith.cmpi uge, %img#1, %c5 : i64
    cf.cond_br %l5, ^vp8l_hdr, ^bad
  ^vp8l_hdr:
    %sig = func.call @b8(%buf, %img#0) : (!llvm.ptr, i64) -> i64
    %o1 = arith.addi %img#0, %c1 : i64
    %bits = func.call @le32(%buf, %o1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.andi %bits, %m14 : i64
    %hs = arith.shrui %bits, %c14 : i64
    %h1 = arith.andi %hs, %m14 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %as = arith.shrui %bits, %c28 : i64
    %ahint = arith.andi %as, %c1 : i64
    %vs = arith.shrui %bits, %c29 : i64
    %sig_ok = arith.cmpi eq, %sig, %c47 : i64
    %v0 = arith.cmpi eq, %vs, %c0 : i64
    %lok = arith.andi %sig_ok, %v0 : i1
    %w = arith.addi %w1, %c1 : i64
    %h = arith.addi %h1, %c1 : i64
    %alpha = arith.ori %ahint, %img#3 : i64
    cf.cond_br %lok, ^store(%w, %h, %c1, %alpha : i64, i64, i64, i64), ^bad
  ^vp8:
    // Key frame: 3-byte tag (bit 0 clear), start code 9D 01 2A, 14-bit
    // width and height with 2-bit scales (RFC 6386 9.1).
    %l10 = arith.cmpi uge, %img#1, %c10 : i64
    cf.cond_br %l10, ^vp8_hdr, ^bad
  ^vp8_hdr:
    %tag = func.call @b8(%buf, %img#0) : (!llvm.ptr, i64) -> i64
    %key = arith.andi %tag, %c1 : i64
    %s0 = arith.addi %img#0, %c3 : i64
    %b0 = func.call @b8(%buf, %s0) : (!llvm.ptr, i64) -> i64
    %s1 = arith.addi %s0, %c1 : i64
    %b1 = func.call @b8(%buf, %s1) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %s0, %c2 : i64
    %b2 = func.call @b8(%buf, %s2) : (!llvm.ptr, i64) -> i64
    %wo = arith.addi %img#0, %c6 : i64
    %ho = arith.addi %img#0, %c8 : i64
    %vw = func.call @le16(%buf, %wo) : (!llvm.ptr, i64) -> i64
    %vh = func.call @le16(%buf, %ho) : (!llvm.ptr, i64) -> i64
    %vw14 = arith.andi %vw, %m14 : i64
    %vh14 = arith.andi %vh, %m14 : i64
    %k0 = arith.cmpi eq, %key, %c0 : i64
    %e0 = arith.cmpi eq, %b0, %c157 : i64
    %e1 = arith.cmpi eq, %b1, %c1 : i64
    %e2 = arith.cmpi eq, %b2, %c42 : i64
    %a1 = arith.andi %k0, %e0 : i1
    %a2 = arith.andi %e1, %e2 : i1
    %vok = arith.andi %a1, %a2 : i1
    cf.cond_br %vok, ^store(%vw14, %vh14, %c0, %img#3 : i64, i64, i64, i64), ^bad
  ^store(%sw: i64, %sh: i64, %sk: i64, %sa: i64):
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sw, %info : i64, !llvm.ptr
    llvm.store %sh, %p1 : i64, !llvm.ptr
    llvm.store %sk, %p2 : i64, !llvm.ptr
    llvm.store %sa, %p3 : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  //===-- bit reader (3.3) -------------------------------------------------===//

  func.func private @getbits(%d: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %nb0 = layout.load %d, @vp8l_dec::@nbits : !llvm.ptr -> i64
    %short = arith.cmpi slt, %nb0, %n : i64
    scf.if %short {
      %buf = layout.load %d, @vp8l_dec::@buf : !llvm.ptr -> !llvm.ptr
      %len = layout.load %d, @vp8l_dec::@len : !llvm.ptr -> i64
      %pos0 = layout.load %d, @vp8l_dec::@pos : !llvm.ptr -> i64
      %bits0 = layout.load %d, @vp8l_dec::@bits : !llvm.ptr -> i64
      %r:3 = scf.while (%pos = %pos0, %bits = %bits0, %nb = %nb0) : (i64, i64, i64) -> (i64, i64, i64) {
        %room = arith.cmpi sle, %nb, %c56 : i64
        %inb = arith.cmpi ult, %pos, %len : i64
        %go = arith.andi %room, %inb : i1
        scf.condition(%go) %pos, %bits, %nb : i64, i64, i64
      } do {
      ^bb0(%pos: i64, %bits: i64, %nb: i64):
        %b = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %bs = arith.shli %b, %nb : i64
        %nbits = arith.ori %bits, %bs : i64
        %p1 = arith.addi %pos, %c1 : i64
        %n8 = arith.addi %nb, %c8 : i64
        scf.yield %p1, %nbits, %n8 : i64, i64, i64
      }
      layout.store %r#0, %d, @vp8l_dec::@pos : i64, !llvm.ptr
      layout.store %r#1, %d, @vp8l_dec::@bits : i64, !llvm.ptr
      layout.store %r#2, %d, @vp8l_dec::@nbits : i64, !llvm.ptr
      %still = arith.cmpi slt, %r#2, %n : i64
      scf.if %still {
        layout.store %c1, %d, @vp8l_dec::@eof : i64, !llvm.ptr
        // Past the end the stream reads as zeros.
        layout.store %n, %d, @vp8l_dec::@nbits : i64, !llvm.ptr
      }
    }
    %bits = layout.load %d, @vp8l_dec::@bits : !llvm.ptr -> i64
    %nb = layout.load %d, @vp8l_dec::@nbits : !llvm.ptr -> i64
    %one = arith.shli %c1, %n : i64
    %mask = arith.subi %one, %c1 : i64
    %v = arith.andi %bits, %mask : i64
    %rest = arith.shrui %bits, %n : i64
    %left = arith.subi %nb, %n : i64
    layout.store %rest, %d, @vp8l_dec::@bits : i64, !llvm.ptr
    layout.store %left, %d, @vp8l_dec::@nbits : i64, !llvm.ptr
    return %v : i64
  }

  // The next 8 bits without consuming them (bits past the end read as
  // zero; a later getbits of them sets eof).
  func.func private @peek8(%d: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %nb0 = layout.load %d, @vp8l_dec::@nbits : !llvm.ptr -> i64
    %short = arith.cmpi slt, %nb0, %c8 : i64
    scf.if %short {
      %buf = layout.load %d, @vp8l_dec::@buf : !llvm.ptr -> !llvm.ptr
      %len = layout.load %d, @vp8l_dec::@len : !llvm.ptr -> i64
      %pos0 = layout.load %d, @vp8l_dec::@pos : !llvm.ptr -> i64
      %bits0 = layout.load %d, @vp8l_dec::@bits : !llvm.ptr -> i64
      %r:3 = scf.while (%pos = %pos0, %bits = %bits0, %nb = %nb0) : (i64, i64, i64) -> (i64, i64, i64) {
        %room = arith.cmpi sle, %nb, %c56 : i64
        %inb = arith.cmpi ult, %pos, %len : i64
        %go = arith.andi %room, %inb : i1
        scf.condition(%go) %pos, %bits, %nb : i64, i64, i64
      } do {
      ^bb0(%pos: i64, %bits: i64, %nb: i64):
        %b = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %bs = arith.shli %b, %nb : i64
        %nbits = arith.ori %bits, %bs : i64
        %p1 = arith.addi %pos, %c1 : i64
        %n8 = arith.addi %nb, %c8 : i64
        scf.yield %p1, %nbits, %n8 : i64, i64, i64
      }
      layout.store %r#0, %d, @vp8l_dec::@pos : i64, !llvm.ptr
      layout.store %r#1, %d, @vp8l_dec::@bits : i64, !llvm.ptr
      layout.store %r#2, %d, @vp8l_dec::@nbits : i64, !llvm.ptr
    }
    %bits = layout.load %d, @vp8l_dec::@bits : !llvm.ptr -> i64
    %v = arith.andi %bits, %c255 : i64
    return %v : i64
  }

  //===-- prefix codes (3.7.2) ---------------------------------------------===//

  // Builds code c from n code lengths (i32 each); 0 or -EINVAL when no
  // symbol is used, a length exceeds 15 or the code of two or more symbols
  // is not complete (Kraft sum 2^15 at length 15; libwebp's
  // BuildHuffmanTable refuses the same).  A code of two or more symbols
  // gets, in its syms allocation, an 8-bit lookahead table before the
  // symbols: entry p is (length << 16) | symbol for the code that the next
  // 8 stream bits p (LSB first) start with, 0 when it is longer than 8
  // bits (libwebp's root table, HUFFMAN_TABLE_BITS = 8).
  func.func private @code_build(%c: !llvm.ptr, %lens: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z32 = arith.constant 0 : i32
    scf.for %l = %c0 to %c16 step %c1 : i64 {
      layout.store %z32, %c, @vp8l_code::@count[%l] : i32, !llvm.ptr
    }
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %c, @vp8l_code::@syms : !llvm.ptr, !llvm.ptr
    layout.store %cm1, %c, @vp8l_code::@single : i64, !llvm.ptr
    // counts, number of used symbols, the last used symbol, length error
    %s:3 = scf.for %i = %c0 to %n step %c1 iter_args(%used = %c0, %last = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l32 = llvm.load %lp : !llvm.ptr -> i32
      %l = arith.extui %l32 : i32 to i64
      %nz = arith.cmpi ne, %l, %c0 : i64
      %big = arith.cmpi ugt, %l, %c15 : i64
      %nb = arith.select %big, %c1, %bad : i64
      %ok = arith.cmpi ule, %l, %c15 : i64
      %cnt = arith.andi %nz, %ok : i1
      scf.if %cnt {
        %k = layout.load %c, @vp8l_code::@count[%l] : !llvm.ptr -> i32
        %one = arith.constant 1 : i32
        %k1 = arith.addi %k, %one : i32
        layout.store %k1, %c, @vp8l_code::@count[%l] : i32, !llvm.ptr
      }
      %u1 = arith.addi %used, %c1 : i64
      %nu = arith.select %nz, %u1, %used : i64
      %nl = arith.select %nz, %i, %last : i64
      scf.yield %nu, %nl, %nb : i64, i64, i64
    }
    %none = arith.cmpi eq, %s#0, %c0 : i64
    %toolong = arith.cmpi ne, %s#2, %c0 : i64
    %bad = arith.ori %none, %toolong : i1
    cf.cond_br %bad, ^bad, ^count
  ^count:
    %one = arith.cmpi eq, %s#0, %c1 : i64
    cf.cond_br %one, ^single, ^sort
  ^single:
    layout.store %s#1, %c, @vp8l_code::@single : i64, !llvm.ptr
    return %c0 : i64
  ^sort:
    // Kraft: sum count[l] 2^(15 - l) = 2^15 for a complete code.
    %kraft = scf.for %l = %c1 to %c16 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k = layout.load %c, @vp8l_code::@count[%l] : !llvm.ptr -> i32
      %kv = arith.extui %k : i32 to i64
      %sh = arith.subi %c15, %l : i64
      %w = arith.shli %kv, %sh : i64
      %a = arith.addi %acc, %w : i64
      scf.yield %a : i64
    }
    %full = arith.constant 32768 : i64
    %complete = arith.cmpi eq, %kraft, %full : i64
    cf.cond_br %complete, ^alloc, ^bad
  ^alloc:
    // The lookahead table (256 x i32), then the symbols ordered by
    // (length, value).
    %lookb = arith.constant 1024 : i64
    %sb = arith.muli %s#0, %c2 : i64
    %bytes = arith.addi %sb, %lookb : i64
    %look = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %look, %null : !llvm.ptr
    cf.cond_br %isnull, ^nomem, ^fill
  ^fill:
    layout.store %look, %c, @vp8l_code::@syms : !llvm.ptr, !llvm.ptr
    %syms = llvm.getelementptr %look[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    %offs = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %tot = scf.for %l = %c1 to %c16 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %op = llvm.getelementptr %offs[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %acc, %op : i64, !llvm.ptr
      %k = layout.load %c, @vp8l_code::@count[%l] : !llvm.ptr -> i32
      %kv = arith.extui %k : i32 to i64
      %a = arith.addi %acc, %kv : i64
      scf.yield %a : i64
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l32 = llvm.load %lp : !llvm.ptr -> i32
      %l = arith.extui %l32 : i32 to i64
      %nz = arith.cmpi ne, %l, %c0 : i64
      scf.if %nz {
        %op = llvm.getelementptr %offs[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o = llvm.load %op : !llvm.ptr -> i64
        %sp = llvm.getelementptr %syms[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %i16 = arith.trunci %i : i64 to i16
        llvm.store %i16, %sp : i16, !llvm.ptr
        %o1 = arith.addi %o, %c1 : i64
        llvm.store %o1, %op : i64, !llvm.ptr
      }
    }
    // Lookahead: code_read's walk over the bits of every p, up to 8 of them.
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c256 = arith.constant 256 : i64
    scf.for %p = %c0 to %c256 step %c1 : i64 {
      %r:5 = scf.while (%l = %c1, %code = %c0, %first = %c0, %index = %c0, %ent = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
        %lnone = arith.cmpi eq, %ent, %c0 : i64
        %linr = arith.cmpi ult, %l, %c9 : i64
        %lgo = arith.andi %lnone, %linr : i1
        scf.condition(%lgo) %l, %code, %first, %index, %ent : i64, i64, i64, i64, i64
      } do {
      ^bb0(%l: i64, %code: i64, %first: i64, %index: i64, %ent: i64):
        %l1 = arith.subi %l, %c1 : i64
        %pb = arith.shrui %p, %l1 : i64
        %bit = arith.andi %pb, %c1 : i64
        %code1 = arith.ori %code, %bit : i64
        %k32 = layout.load %c, @vp8l_code::@count[%l] : !llvm.ptr -> i32
        %k = arith.extui %k32 : i32 to i64
        %lim = arith.addi %first, %k : i64
        %hit = arith.cmpi slt, %code1, %lim : i64
        %e = scf.if %hit -> (i64) {
          %rel = arith.subi %code1, %first : i64
          %idx = arith.addi %index, %rel : i64
          %sp = llvm.getelementptr %syms[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %sv = llvm.load %sp : !llvm.ptr -> i16
          %v = arith.extui %sv : i16 to i64
          %c16s = arith.constant 16 : i64
          %ls = arith.shli %l, %c16s : i64
          %en = arith.ori %ls, %v : i64
          scf.yield %en : i64
        } else {
          scf.yield %c0 : i64
        }
        %ni = arith.addi %index, %k : i64
        %nf0 = arith.addi %first, %k : i64
        %nf = arith.shli %nf0, %c1 : i64
        %nc = arith.shli %code1, %c1 : i64
        %ln = arith.addi %l, %c1 : i64
        scf.yield %ln, %nc, %nf, %ni, %e : i64, i64, i64, i64, i64
      }
      %e32 = arith.trunci %r#4 : i64 to i32
      %lp = llvm.getelementptr %look[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %e32, %lp : i32, !llvm.ptr
    }
    return %c0 : i64
  ^nomem:
    return %enomem : i64
  ^bad:
    return %einval : i64
  }

  // Next symbol of code c, or -1 for a bit pattern no code has.
  func.func private @code_read(%d: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %single = layout.load %c, @vp8l_code::@single : !llvm.ptr -> i64
    %is1 = arith.cmpi sge, %single, %c0 : i64
    cf.cond_br %is1, ^one, ^walk
  ^one:
    return %single : i64
  ^walk:
    %look = layout.load %c, @vp8l_code::@syms : !llvm.ptr -> !llvm.ptr
    %syms = llvm.getelementptr %look[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    // Codes of up to 8 bits: one lookahead load.
    %p8 = func.call @peek8(%d) : (!llvm.ptr) -> i64
    %lp = llvm.getelementptr %look[%p8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %e32 = llvm.load %lp : !llvm.ptr -> i32
    %e = arith.extui %e32 : i32 to i64
    %hit8 = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %hit8, ^short(%e : i64), ^long
  ^short(%ent: i64):
    %c16s = arith.constant 16 : i64
    %elen = arith.shrui %ent, %c16s : i64
    %cffff = arith.constant 65535 : i64
    %esym = arith.andi %ent, %cffff : i64
    %used = func.call @getbits(%d, %elen) : (!llvm.ptr, i64) -> i64
    return %esym : i64
  ^long:
    // puff.c decode: code, first code of this length, symbol index
    %r:5 = scf.while (%l = %c1, %code = %c0, %first = %c0, %index = %c0, %sym = %cm1) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %none = arith.cmpi slt, %sym, %c0 : i64
      %inr = arith.cmpi slt, %l, %c16 : i64
      %go = arith.andi %none, %inr : i1
      scf.condition(%go) %l, %code, %first, %index, %sym : i64, i64, i64, i64, i64
    } do {
    ^bb0(%l: i64, %code: i64, %first: i64, %index: i64, %sym: i64):
      %bit = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
      %code1 = arith.ori %code, %bit : i64
      %k32 = layout.load %c, @vp8l_code::@count[%l] : !llvm.ptr -> i32
      %k = arith.extui %k32 : i32 to i64
      %lim = arith.addi %first, %k : i64
      %hit = arith.cmpi slt, %code1, %lim : i64
      %s = scf.if %hit -> (i64) {
        %rel = arith.subi %code1, %first : i64
        %idx = arith.addi %index, %rel : i64
        %sp = llvm.getelementptr %syms[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %sv = llvm.load %sp : !llvm.ptr -> i16
        %v = arith.extui %sv : i16 to i64
        scf.yield %v : i64
      } else {
        scf.yield %cm1 : i64
      }
      %ni = arith.addi %index, %k : i64
      %nf0 = arith.addi %first, %k : i64
      %nf = arith.shli %nf0, %c1 : i64
      %nc = arith.shli %code1, %c1 : i64
      %l1 = arith.addi %l, %c1 : i64
      scf.yield %l1, %nc, %nf, %ni, %s : i64, i64, i64, i64, i64
    }
    return %r#4 : i64
  }

  func.func private @code_free(%c: !llvm.ptr) {
    %syms = layout.load %c, @vp8l_code::@syms : !llvm.ptr -> !llvm.ptr
    func.call @freep(%syms) : (!llvm.ptr) -> ()
    return
  }

  // Reads one prefix code of `alphabet` symbols into c (3.7.2.1).
  func.func private @read_code(%d: !llvm.ptr, %c: !llvm.ptr, %alphabet: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %alphabet, %c4 : i64
    %lens = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %lens, %null : !llvm.ptr
    cf.cond_br %isnull, ^nomem, ^kind
  ^kind:
    %simple = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
    %iss = arith.cmpi eq, %simple, %c1 : i64
    cf.cond_br %iss, ^simple, ^normal
  ^simple:
    %n1 = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
    %first8 = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
    %w7 = arith.muli %first8, %c7 : i64
    %w = arith.addi %w7, %c1 : i64
    %s0 = func.call @getbits(%d, %w) : (!llvm.ptr, i64) -> i64
    %two = arith.cmpi eq, %n1, %c1 : i64
    %s1 = scf.if %two -> (i64) {
      %v = func.call @getbits(%d, %c8) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %s0 : i64
    }
    %in0 = arith.cmpi ult, %s0, %alphabet : i64
    %in1 = arith.cmpi ult, %s1, %alphabet : i64
    %inr = arith.andi %in0, %in1 : i1
    cf.cond_br %inr, ^simple_set, ^fail(%einval : i64)
  ^simple_set:
    %one32 = arith.constant 1 : i32
    %p0 = llvm.getelementptr %lens[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %p1 = llvm.getelementptr %lens[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %one32, %p0 : i32, !llvm.ptr
    llvm.store %one32, %p1 : i32, !llvm.ptr
    cf.br ^build
  ^normal:
    // Code length code lengths in the fixed order, 3 bits each.
    %cl = llvm.alloca %c19 x i32 : (i64) -> !llvm.ptr
    %z32 = arith.constant 0 : i32
    scf.for %i = %c0 to %c19 step %c1 : i64 {
      %p = llvm.getelementptr %cl[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %z32, %p : i32, !llvm.ptr
    }
    %nraw = func.call @getbits(%d, %c4) : (!llvm.ptr, i64) -> i64
    %ncl = arith.addi %nraw, %c4 : i64
    %order = llvm.mlir.addressof @wp_order : !llvm.ptr
    scf.for %i = %c0 to %ncl step %c1 : i64 {
      %v = func.call @getbits(%d, %c3) : (!llvm.ptr, i64) -> i64
      %o = func.call @b8(%order, %i) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %cl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = arith.trunci %v : i64 to i32
      llvm.store %v32, %p : i32, !llvm.ptr
    }
    %c10l = arith.constant 10 : i64
    %lc = llvm.alloca %c10l x i64 : (i64) -> !llvm.ptr
    %rb = func.call @code_build(%lc, %cl, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rbok = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %rbok, ^maxsym, ^fail(%rb : i64)
  ^maxsym:
    %usemax = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
    %hasmax = arith.cmpi eq, %usemax, %c1 : i64
    %maxs = scf.if %hasmax -> (i64) {
      %lb = func.call @getbits(%d, %c3) : (!llvm.ptr, i64) -> i64
      %lb2 = arith.muli %lb, %c2 : i64
      %nbits = arith.addi %lb2, %c2 : i64
      %m = func.call @getbits(%d, %nbits) : (!llvm.ptr, i64) -> i64
      %m2 = arith.addi %m, %c2 : i64
      scf.yield %m2 : i64
    } else {
      scf.yield %alphabet : i64
    }
    %maxok = arith.cmpi ule, %maxs, %alphabet : i64
    cf.cond_br %maxok, ^lengths, ^fail_lc(%einval : i64)
  ^lengths:
    // state: symbol, codes left, previous nonzero length, error
    %st:4 = scf.while (%sym = %c0, %left = %maxs, %prev = %c8, %err = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi ult, %sym, %alphabet : i64
      %some = arith.cmpi ugt, %left, %c0 : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %g0 = arith.andi %more, %some : i1
      %go = arith.andi %g0, %ok : i1
      scf.condition(%go) %sym, %left, %prev, %err : i64, i64, i64, i64
    } do {
    ^bb0(%sym: i64, %left: i64, %prev: i64, %err: i64):
      %left1 = arith.subi %left, %c1 : i64
      %v = func.call @code_read(%d, %lc) : (!llvm.ptr, !llvm.ptr) -> i64
      %valid = arith.cmpi sge, %v, %c0 : i64
      %lit = arith.cmpi slt, %v, %c16 : i64
      %nx:3 = scf.if %valid -> (i64, i64, i64) {
        %r:3 = scf.if %lit -> (i64, i64, i64) {
          %p = llvm.getelementptr %lens[%sym] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %v32 = arith.trunci %v : i64 to i32
          llvm.store %v32, %p : i32, !llvm.ptr
          %nz = arith.cmpi ne, %v, %c0 : i64
          %np = arith.select %nz, %v, %prev : i64
          %sym1 = arith.addi %sym, %c1 : i64
          scf.yield %sym1, %np, %c0 : i64, i64, i64
        } else {
          // 16: 3..6 copies of prev; 17: 3..10 zeros; 18: 11..138 zeros.
          %is16 = arith.cmpi eq, %v, %c16 : i64
          %is17 = arith.cmpi eq, %v, %c17 : i64
          %eb17 = arith.select %is17, %c3, %c7 : i64
          %eb = arith.select %is16, %c2, %eb17 : i64
          %base17 = arith.select %is17, %c3, %c11 : i64
          %base = arith.select %is16, %c3, %base17 : i64
          %x = func.call @getbits(%d, %eb) : (!llvm.ptr, i64) -> i64
          %rep = arith.addi %x, %base : i64
          %len = arith.select %is16, %prev, %c0 : i64
          %end = arith.addi %sym, %rep : i64
          %fits = arith.cmpi ule, %end, %alphabet : i64
          %q:3 = scf.if %fits -> (i64, i64, i64) {
            %len32 = arith.trunci %len : i64 to i32
            scf.for %k = %sym to %end step %c1 : i64 {
              %p = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %len32, %p : i32, !llvm.ptr
            }
            scf.yield %end, %prev, %c0 : i64, i64, i64
          } else {
            scf.yield %sym, %prev, %einval : i64, i64, i64
          }
          scf.yield %q#0, %q#1, %q#2 : i64, i64, i64
        }
        scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
      } else {
        scf.yield %sym, %prev, %einval : i64, i64, i64
      }
      scf.yield %nx#0, %left1, %nx#1, %nx#2 : i64, i64, i64, i64
    }
    func.call @code_free(%lc) : (!llvm.ptr) -> ()
    %lok = arith.cmpi eq, %st#3, %c0 : i64
    cf.cond_br %lok, ^build, ^fail(%st#3 : i64)
  ^fail_lc(%e2: i64):
    func.call @code_free(%lc) : (!llvm.ptr) -> ()
    cf.br ^fail(%e2 : i64)
  ^build:
    %r = func.call @code_build(%c, %lens, %alphabet) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%lens) : (!llvm.ptr) -> ()
    return %r : i64
  ^fail(%e: i64):
    llvm.call @free(%lens) : (!llvm.ptr) -> ()
    // c must still be freeable.
    layout.store %null, %c, @vp8l_code::@syms : !llvm.ptr, !llvm.ptr
    return %e : i64
  ^nomem:
    layout.store %null, %c, @vp8l_code::@syms : !llvm.ptr, !llvm.ptr
    return %enomem : i64
  }

  //===-- entropy-coded images (3.6, 3.7) ----------------------------------===//

  // Length or distance from a prefix symbol and its extra bits (3.6.2.2).
  func.func private @prefix_value(%d: !llvm.ptr, %p: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %small = arith.cmpi ult, %p, %c4 : i64
    %r = scf.if %small -> (i64) {
      %v = arith.addi %p, %c1 : i64
      scf.yield %v : i64
    } else {
      %p2 = arith.subi %p, %c2 : i64
      %extra = arith.shrui %p2, %c1 : i64
      %odd = arith.andi %p, %c1 : i64
      %b = arith.addi %odd, %c2 : i64
      %off = arith.shli %b, %extra : i64
      %x = func.call @getbits(%d, %extra) : (!llvm.ptr, i64) -> i64
      %s = arith.addi %off, %x : i64
      %v = arith.addi %s, %c1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Distance in pixels of distance code dc for an image of width xs
  // (3.6.2.3).
  func.func private @plane_dist(%dc: i64, %xs: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c120 = arith.constant 120 : i64
    %far = arith.cmpi ugt, %dc, %c120 : i64
    %r = scf.if %far -> (i64) {
      %v = arith.subi %dc, %c120 : i64
      scf.yield %v : i64
    } else {
      %t = llvm.mlir.addressof @wp_dist : !llvm.ptr
      %i0 = arith.subi %dc, %c1 : i64
      %ix = arith.muli %i0, %c2 : i64
      %iy = arith.addi %ix, %c1 : i64
      %px = llvm.getelementptr %t[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %py = llvm.getelementptr %t[%iy] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xb = llvm.load %px : !llvm.ptr -> i8
      %yb = llvm.load %py : !llvm.ptr -> i8
      %xi = arith.extsi %xb : i8 to i64
      %yi = arith.extsi %yb : i8 to i64
      %yx = arith.muli %yi, %xs : i64
      %dist = arith.addi %yx, %xi : i64
      %v = arith.maxsi %dist, %c1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Colour cache slot of argb.
  func.func private @cache_key(%argb: i64, %bits: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %k = arith.constant 506832829 : i64
    %m32 = arith.constant 4294967295 : i64
    %p = arith.muli %argb, %k : i64
    %p32 = arith.andi %p, %m32 : i64
    %sh = arith.subi %c32, %bits : i64
    %r = arith.shrui %p32, %sh : i64
    return %r : i64
  }

  // Decodes an xs x ys entropy-coded image into out (0xAARRGGBB words).
  // `main` allows the meta prefix codes (3.7.2.2).  0, -EINVAL or -ENOMEM.
  func.func private @decode_image(%d: !llvm.ptr, %xs: i64, %ys: i64, %main: i1, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c80 = arith.constant 80 : i64
    %c256 = arith.constant 256 : i64
    %c280 = arith.constant 280 : i64
    %cffff = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Colour cache.
    %hascache = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
    %hc = arith.cmpi eq, %hascache, %c1 : i64
    %cb = scf.if %hc -> (i64) {
      %b = func.call @getbits(%d, %c4) : (!llvm.ptr, i64) -> i64
      scf.yield %b : i64
    } else {
      scf.yield %c0 : i64
    }
    %cbbad0 = arith.cmpi eq, %cb, %c0 : i64
    %cbbad1 = arith.andi %hc, %cbbad0 : i1
    %cbbig = arith.cmpi ugt, %cb, %c11 : i64
    %cbbad = arith.ori %cbbad1, %cbbig : i1
    cf.cond_br %cbbad, ^ret(%einval : i64), ^meta
  ^meta:
    %csize = arith.select %hc, %c1, %c0 : i64
    %csz = arith.shli %csize, %cb : i64
    %cachebytes0 = arith.muli %csz, %c4 : i64
    %cachebytes = arith.maxui %cachebytes0, %c4 : i64
    %cache = llvm.call @alloc_zeroed(%cachebytes) : (i64) -> !llvm.ptr
    %cnull = llvm.icmp "eq" %cache, %null : !llvm.ptr
    cf.cond_br %cnull, ^ret(%enomem : i64), ^meta2
  ^meta2:
    %usemeta0 = scf.if %main -> (i64) {
      %v = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %usemeta = arith.cmpi eq, %usemeta0, %c1 : i64
    %pbits = scf.if %usemeta -> (i64) {
      %v = func.call @getbits(%d, %c3) : (!llvm.ptr, i64) -> i64
      %v2 = arith.addi %v, %c2 : i64
      scf.yield %v2 : i64
    } else {
      scf.yield %c0 : i64
    }
    %one = arith.shli %c1, %pbits : i64
    %m1 = arith.subi %one, %c1 : i64
    %exs0 = arith.addi %xs, %m1 : i64
    %exs = arith.shrui %exs0, %pbits : i64
    %eys0 = arith.addi %ys, %m1 : i64
    %eys = arith.shrui %eys0, %pbits : i64
    %en0 = arith.muli %exs, %eys : i64
    %en = arith.select %usemeta, %en0, %c1 : i64
    %ebytes = arith.muli %en, %c4 : i64
    %ent = llvm.call @alloc_zeroed(%ebytes) : (i64) -> !llvm.ptr
    %enull = llvm.icmp "eq" %ent, %null : !llvm.ptr
    cf.cond_br %enull, ^free_cache(%enomem : i64), ^entropy
  ^entropy:
    %false = arith.constant false
    %re = scf.if %usemeta -> (i64) {
      %r = func.call @decode_image(%d, %exs, %eys, %false, %ent) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %reok = arith.cmpi eq, %re, %c0 : i64
    cf.cond_br %reok, ^groups, ^free_ent(%re : i64)
  ^groups:
    // Group count: the largest meta code + 1.
    %ng = scf.for %i = %c0 to %en step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %v = func.call @px_ld(%ent, %i) : (!llvm.ptr, i64) -> i64
      %g0 = arith.shrui %v, %c8 : i64
      %g = arith.andi %g0, %cffff : i64
      %g1 = arith.addi %g, %c1 : i64
      %mx = arith.maxui %m, %g1 : i64
      scf.yield %mx : i64
    }
    %ngroups = arith.maxui %ng, %c1 : i64
    %ncodes = arith.muli %ngroups, %c5 : i64
    %cbytes = arith.muli %ncodes, %c80 : i64
    %codes = llvm.call @alloc_zeroed(%cbytes) : (i64) -> !llvm.ptr
    %codesnull = llvm.icmp "eq" %codes, %null : !llvm.ptr
    cf.cond_br %codesnull, ^free_ent(%enomem : i64), ^read_codes
  ^read_codes:
    %alpha = llvm.mlir.addressof @wp_alpha : !llvm.ptr
    %rc = scf.for %k = %c0 to %ncodes step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %j = arith.remui %k, %c5 : i64
        %ap = llvm.getelementptr %alpha[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a0 = llvm.load %ap : !llvm.ptr -> i64
        %isg = arith.cmpi eq, %j, %c0 : i64
        %ga = arith.addi %a0, %csz : i64
        %a = arith.select %isg, %ga, %a0 : i64
        %off = arith.muli %k, %c80 : i64
        %c = llvm.getelementptr %codes[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %r = func.call @read_code(%d, %c, %a) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %r : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %x : i64
    }
    %rcok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %rcok, ^pixels, ^free_codes(%rc : i64)
  ^pixels:
    %npix = arith.muli %xs, %ys : i64
    %cmask = arith.subi %csz, %c1 : i64
    // state: pixel index, error
    %st:2 = scf.while (%i = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %npix : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %err : i64, i64
    } do {
    ^bb0(%i: i64, %err: i64):
      %x = arith.remui %i, %xs : i64
      %y = arith.divui %i, %xs : i64
      %gidx = scf.if %usemeta -> (i64) {
        %bx = arith.shrui %x, %pbits : i64
        %by = arith.shrui %y, %pbits : i64
        %row = arith.muli %by, %exs : i64
        %e = arith.addi %row, %bx : i64
        %v = func.call @px_ld(%ent, %e) : (!llvm.ptr, i64) -> i64
        %g0 = arith.shrui %v, %c8 : i64
        %g = arith.andi %g0, %cffff : i64
        scf.yield %g : i64
      } else {
        scf.yield %c0 : i64
      }
      %gbase0 = arith.muli %gidx, %c5 : i64
      %gbase = arith.muli %gbase0, %c80 : i64
      %grp = llvm.getelementptr %codes[%gbase] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cred = llvm.getelementptr %grp[80] : (!llvm.ptr) -> !llvm.ptr, i8
      %cblue = llvm.getelementptr %grp[160] : (!llvm.ptr) -> !llvm.ptr, i8
      %calpha = llvm.getelementptr %grp[240] : (!llvm.ptr) -> !llvm.ptr, i8
      %cdist = llvm.getelementptr %grp[320] : (!llvm.ptr) -> !llvm.ptr, i8
      %s = func.call @code_read(%d, %grp) : (!llvm.ptr, !llvm.ptr) -> i64
      %valid = arith.cmpi sge, %s, %c0 : i64
      %islit = arith.cmpi ult, %s, %c256 : i64
      %iscopy = arith.cmpi ult, %s, %c280 : i64
      %nx:2 = scf.if %valid -> (i64, i64) {
        %r:2 = scf.if %islit -> (i64, i64) {
          %red = func.call @code_read(%d, %cred) : (!llvm.ptr, !llvm.ptr) -> i64
          %blue = func.call @code_read(%d, %cblue) : (!llvm.ptr, !llvm.ptr) -> i64
          %al = func.call @code_read(%d, %calpha) : (!llvm.ptr, !llvm.ptr) -> i64
          %rbad = arith.cmpi slt, %red, %c0 : i64
          %bbad = arith.cmpi slt, %blue, %c0 : i64
          %abad = arith.cmpi slt, %al, %c0 : i64
          %b1 = arith.ori %rbad, %bbad : i1
          %anybad = arith.ori %b1, %abad : i1
          %as = arith.shli %al, %c24 : i64
          %rs = arith.shli %red, %c16 : i64
          %gs = arith.shli %s, %c8 : i64
          %p1 = arith.ori %as, %rs : i64
          %p2 = arith.ori %p1, %gs : i64
          %argb = arith.ori %p2, %blue : i64
          func.call @px_st(%out, %i, %argb) : (!llvm.ptr, i64, i64) -> ()
          func.call @cache_put(%cache, %hc, %cb, %argb) : (!llvm.ptr, i1, i64, i64) -> ()
          %i1 = arith.addi %i, %c1 : i64
          %e = arith.select %anybad, %einval, %c0 : i64
          scf.yield %i1, %e : i64, i64
        } else {
          %q:2 = scf.if %iscopy -> (i64, i64) {
            %lp = arith.subi %s, %c256 : i64
            %length = func.call @prefix_value(%d, %lp) : (!llvm.ptr, i64) -> i64
            %ds = func.call @code_read(%d, %cdist) : (!llvm.ptr, !llvm.ptr) -> i64
            %dsok = arith.cmpi sge, %ds, %c0 : i64
            %dsc = arith.select %dsok, %ds, %c0 : i64
            %dc = func.call @prefix_value(%d, %dsc) : (!llvm.ptr, i64) -> i64
            %dist = func.call @plane_dist(%dc, %xs) : (i64, i64) -> i64
            %back_ok = arith.cmpi ule, %dist, %i : i64
            %end = arith.addi %i, %length : i64
            %len_ok = arith.cmpi ule, %end, %npix : i64
            %k1 = arith.andi %back_ok, %len_ok : i1
            %k2 = arith.andi %k1, %dsok : i1
            %w:2 = scf.if %k2 -> (i64, i64) {
              scf.for %j = %i to %end step %c1 : i64 {
                %src = arith.subi %j, %dist : i64
                %v = func.call @px_ld(%out, %src) : (!llvm.ptr, i64) -> i64
                func.call @px_st(%out, %j, %v) : (!llvm.ptr, i64, i64) -> ()
                func.call @cache_put(%cache, %hc, %cb, %v) : (!llvm.ptr, i1, i64, i64) -> ()
              }
              scf.yield %end, %c0 : i64, i64
            } else {
              scf.yield %i, %einval : i64, i64
            }
            scf.yield %w#0, %w#1 : i64, i64
          } else {
            %ck = arith.subi %s, %c280 : i64
            %inc = arith.cmpi ult, %ck, %csz : i64
            %z:2 = scf.if %inc -> (i64, i64) {
              %v = func.call @px_ld(%cache, %ck) : (!llvm.ptr, i64) -> i64
              func.call @px_st(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
              %i1 = arith.addi %i, %c1 : i64
              scf.yield %i1, %c0 : i64, i64
            } else {
              scf.yield %i, %einval : i64, i64
            }
            scf.yield %z#0, %z#1 : i64, i64
          }
          scf.yield %q#0, %q#1 : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      } else {
        scf.yield %i, %einval : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    %eof = layout.load %d, @vp8l_dec::@eof : !llvm.ptr -> i64
    %ateof = arith.cmpi ne, %eof, %c0 : i64
    %res = arith.select %ateof, %einval, %st#1 : i64
    cf.br ^free_codes(%res : i64)
  ^free_codes(%r1: i64):
    scf.for %k = %c0 to %ncodes step %c1 : i64 {
      %off = arith.muli %k, %c80 : i64
      %c = llvm.getelementptr %codes[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @code_free(%c) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%codes) : (!llvm.ptr) -> ()
    cf.br ^free_ent(%r1 : i64)
  ^free_ent(%r2: i64):
    llvm.call @free(%ent) : (!llvm.ptr) -> ()
    cf.br ^free_cache(%r2 : i64)
  ^free_cache(%r3: i64):
    llvm.call @free(%cache) : (!llvm.ptr) -> ()
    cf.br ^ret(%r3 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func private @cache_put(%cache: !llvm.ptr, %on: i1, %bits: i64, %argb: i64) {
    scf.if %on {
      %k = func.call @cache_key(%argb, %bits) : (i64, i64) -> i64
      func.call @px_st(%cache, %k, %argb) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- transforms (4) ---------------------------------------------------===//

  // Byte k (0 blue, 1 green, 2 red, 3 alpha) of argb.
  func.func private @ch(%v: i64, %k: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %sh = arith.muli %k, %c8 : i64
    %s = arith.shrui %v, %sh : i64
    %r = arith.andi %s, %c255 : i64
    return %r : i64
  }

  // Per-channel (a + b) mod 256.
  func.func private @add_px(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ch(%a, %k) : (i64, i64) -> i64
      %y = func.call @ch(%b, %k) : (i64, i64) -> i64
      %s = arith.addi %x, %y : i64
      %m = arith.andi %s, %c255 : i64
      %sh = arith.muli %k, %c8 : i64
      %ms = arith.shli %m, %sh : i64
      %n = arith.ori %acc, %ms : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Per-channel floor((a + b) / 2).
  func.func private @avg2(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ch(%a, %k) : (i64, i64) -> i64
      %y = func.call @ch(%b, %k) : (i64, i64) -> i64
      %s = arith.addi %x, %y : i64
      %m = arith.shrui %s, %c1 : i64
      %sh = arith.muli %k, %c8 : i64
      %ms = arith.shli %m, %sh : i64
      %n = arith.ori %acc, %ms : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Per-channel clamp(a + (b - c)) (full = 1) or clamp(a + (a - c) / 2)
  // (full = 0, a = avg2(L, T), division truncating toward zero).
  func.func private @clamp_px(%a: i64, %b: i64, %c: i64, %full: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ch(%a, %k) : (i64, i64) -> i64
      %y = func.call @ch(%b, %k) : (i64, i64) -> i64
      %z = func.call @ch(%c, %k) : (i64, i64) -> i64
      %full_v0 = arith.subi %y, %z : i64
      %full_v = arith.addi %x, %full_v0 : i64
      %hd = arith.subi %x, %z : i64
      %hh = arith.divsi %hd, %c2 : i64
      %half_v = arith.addi %x, %hh : i64
      %v = arith.select %full, %full_v, %half_v : i64
      %lo = arith.maxsi %v, %c0 : i64
      %cl = arith.minsi %lo, %c255 : i64
      %sh = arith.muli %k, %c8 : i64
      %ms = arith.shli %cl, %sh : i64
      %n = arith.ori %acc, %ms : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Select (4.1 mode 11): L when sum |T - TL| < sum |L - TL|, else T.
  func.func private @select_px(%l: i64, %t: i64, %tl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %s:2 = scf.for %k = %c0 to %c4 step %c1 iter_args(%pl = %c0, %pt = %c0) -> (i64, i64) : i64 {
      %a = func.call @ch(%l, %k) : (i64, i64) -> i64
      %b = func.call @ch(%t, %k) : (i64, i64) -> i64
      %c = func.call @ch(%tl, %k) : (i64, i64) -> i64
      %d1 = arith.subi %b, %c : i64
      %n1 = arith.subi %c0, %d1 : i64
      %a1 = arith.maxsi %d1, %n1 : i64
      %d2 = arith.subi %a, %c : i64
      %n2 = arith.subi %c0, %d2 : i64
      %a2 = arith.maxsi %d2, %n2 : i64
      %pl1 = arith.addi %pl, %a1 : i64
      %pt1 = arith.addi %pt, %a2 : i64
      scf.yield %pl1, %pt1 : i64, i64
    }
    %useL = arith.cmpi slt, %s#0, %s#1 : i64
    %r = arith.select %useL, %l, %t : i64
    return %r : i64
  }

  // Predictor of mode m from neighbours L, T, TR, TL.
  func.func private @predict(%m: i64, %l: i64, %t: i64, %tr: i64, %tl: i64) -> i64 {
    %black = arith.constant 4278190080 : i64
    %true = arith.constant true
    %false = arith.constant false
    cf.switch %m : i64, [
      default: ^p0,
      1: ^ret(%l : i64),
      2: ^ret(%t : i64),
      3: ^ret(%tr : i64),
      4: ^ret(%tl : i64),
      5: ^p5,
      6: ^p6,
      7: ^p7,
      8: ^p8,
      9: ^p9,
      10: ^p10,
      11: ^p11,
      12: ^p12,
      13: ^p13
    ]
  ^p0:
    cf.br ^ret(%black : i64)
  ^p5:
    %a5 = func.call @avg2(%l, %tr) : (i64, i64) -> i64
    %v5 = func.call @avg2(%a5, %t) : (i64, i64) -> i64
    cf.br ^ret(%v5 : i64)
  ^p6:
    %v6 = func.call @avg2(%l, %tl) : (i64, i64) -> i64
    cf.br ^ret(%v6 : i64)
  ^p7:
    %v7 = func.call @avg2(%l, %t) : (i64, i64) -> i64
    cf.br ^ret(%v7 : i64)
  ^p8:
    %v8 = func.call @avg2(%tl, %t) : (i64, i64) -> i64
    cf.br ^ret(%v8 : i64)
  ^p9:
    %v9 = func.call @avg2(%t, %tr) : (i64, i64) -> i64
    cf.br ^ret(%v9 : i64)
  ^p10:
    %a10 = func.call @avg2(%l, %tl) : (i64, i64) -> i64
    %b10 = func.call @avg2(%t, %tr) : (i64, i64) -> i64
    %v10 = func.call @avg2(%a10, %b10) : (i64, i64) -> i64
    cf.br ^ret(%v10 : i64)
  ^p11:
    %v11 = func.call @select_px(%l, %t, %tl) : (i64, i64, i64) -> i64
    cf.br ^ret(%v11 : i64)
  ^p12:
    %v12 = func.call @clamp_px(%l, %t, %tl, %true) : (i64, i64, i64, i1) -> i64
    cf.br ^ret(%v12 : i64)
  ^p13:
    %a13 = func.call @avg2(%l, %t) : (i64, i64) -> i64
    %v13 = func.call @clamp_px(%a13, %a13, %tl, %false) : (i64, i64, i64, i1) -> i64
    cf.br ^ret(%v13 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Inverse predictor transform (4.1) of pixel (x, y) in place.
  func.func private @pred_px(%img: !llvm.ptr, %w: i64, %bits: i64, %bw: i64, %sub: !llvm.ptr,
                             %y: i64, %x: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %black = arith.constant 4278190080 : i64
    %row = arith.muli %y, %w : i64
    %i = arith.addi %row, %x : i64
    %r = func.call @px_ld(%img, %i) : (!llvm.ptr, i64) -> i64
    %y0 = arith.cmpi eq, %y, %c0 : i64
    %x0 = arith.cmpi eq, %x, %c0 : i64
    %il = arith.subi %i, %c1 : i64
    %pred = scf.if %y0 -> (i64) {
      %p = scf.if %x0 -> (i64) {
        scf.yield %black : i64
      } else {
        %l = func.call @px_ld(%img, %il) : (!llvm.ptr, i64) -> i64
        scf.yield %l : i64
      }
      scf.yield %p : i64
    } else {
      %it = arith.subi %i, %w : i64
      %t = func.call @px_ld(%img, %it) : (!llvm.ptr, i64) -> i64
      %p = scf.if %x0 -> (i64) {
        scf.yield %t : i64
      } else {
        %bx = arith.shrui %x, %bits : i64
        %by = arith.shrui %y, %bits : i64
        %brow = arith.muli %by, %bw : i64
        %bi = arith.addi %brow, %bx : i64
        %bv = func.call @px_ld(%sub, %bi) : (!llvm.ptr, i64) -> i64
        %g = arith.shrui %bv, %c8 : i64
        %mode = arith.andi %g, %c15 : i64
        %l = func.call @px_ld(%img, %il) : (!llvm.ptr, i64) -> i64
        %itl = arith.subi %it, %c1 : i64
        %tl = func.call @px_ld(%img, %itl) : (!llvm.ptr, i64) -> i64
        // TR of the last column is the first pixel of this row, which
        // the flat index i - w + 1 addresses.
        %itr = arith.addi %it, %c1 : i64
        %tr = func.call @px_ld(%img, %itr) : (!llvm.ptr, i64) -> i64
        %v = func.call @predict(%mode, %l, %t, %tr, %tl) : (i64, i64, i64, i64, i64) -> i64
        scf.yield %v : i64
      }
      scf.yield %p : i64
    }
    %nv = func.call @add_px(%r, %pred) : (i64, i64) -> i64
    func.call @px_st(%img, %i, %nv) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Inverse predictor transform (4.1) in place over a w x h image.  Pixel
  // (x, y) needs L, T, TL and TR reconstructed (TR of the last column is
  // the row's first pixel), a wavefront.  The image is cut into skewed
  // tiles of WEBP_PRED_ROWS rows and WEBP_PRED_COLS columns whose column
  // range shifts one left per row (tile (Y, B) holds, in row y = Y R + o,
  // columns [B C - o, (B + 1) C - o)): then every TR, T and TL of a tile's
  // pixel lies in the tile itself, in (Y, B - 1) or in (Y - 1, B) or
  // (Y - 1, B + 1), so the tiles of one anti-diagonal d = B + 2 Y are
  // independent (Lamport's hyperplane method, CACM 17(2), 1974) and run as
  // one work.parallel_for, diagonal after diagonal; inside a tile the
  // pixels go in raster order.  Work O(w h), span O((w / C + 2 h / R) R C).
  // The wrap-around TR of the last column reads row y's first pixel,
  // which lies in a tile (Y, B') with B' <= B: the same tile (earlier in
  // its raster order) or one of a lower diagonal.
  func.func private @undo_predict(%img: !llvm.ptr, %w: i64, %h: i64, %bits: i64, %sub: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %rr = layout.constant @WEBP_PRED_ROWS
    %cc = layout.constant @WEBP_PRED_COLS
    %one = arith.shli %c1, %bits : i64
    %m1 = arith.subi %one, %c1 : i64
    %bw0 = arith.addi %w, %m1 : i64
    %bw = arith.shrui %bw0, %bits : i64
    // Tile rows; tile columns cover [0, w + R) before the skew.
    %h1 = arith.addi %h, %rr : i64
    %h2 = arith.subi %h1, %c1 : i64
    %nby = arith.divui %h2, %rr : i64
    %wr = arith.addi %w, %rr : i64
    %wr1 = arith.addi %wr, %cc : i64
    %wr2 = arith.subi %wr1, %c1 : i64
    %nbx = arith.divui %wr2, %cc : i64
    %nby1 = arith.subi %nby, %c1 : i64
    %ndy = arith.muli %nby1, %c2 : i64
    %nd0 = arith.addi %nbx, %ndy : i64
    scf.for %d = %c0 to %nd0 step %c1 : i64 {
      // Tile rows Y with 0 <= d - 2 Y < nbx.
      %yhi0 = arith.shrui %d, %c1 : i64
      %yhi1 = arith.addi %yhi0, %c1 : i64
      %ymax = arith.minui %yhi1, %nby : i64
      %dn = arith.subi %d, %nbx : i64
      %over = arith.cmpi sge, %dn, %c0 : i64
      %dn2 = arith.addi %dn, %c2 : i64
      %ymin0 = arith.shrui %dn2, %c1 : i64
      %ymin = arith.select %over, %ymin0, %c0 : i64
      %ylo = arith.minui %ymin, %ymax : i64
      work.parallel_for %ylo to %ymax grain %c1 {
      ^bb0(%ty: i64):
        %ty2 = arith.muli %ty, %c2 : i64
        %tb = arith.subi %d, %ty2 : i64
        %ry0 = arith.muli %ty, %rr : i64
        %ry1a = arith.addi %ry0, %rr : i64
        %ry1 = arith.minui %ry1a, %h : i64
        %cx0 = arith.muli %tb, %cc : i64
        scf.for %y = %ry0 to %ry1 step %c1 : i64 {
          %o = arith.subi %y, %ry0 : i64
          %xa = arith.subi %cx0, %o : i64
          %xb0 = arith.addi %xa, %cc : i64
          %xs = arith.maxsi %xa, %c0 : i64
          %xe0 = arith.minsi %xb0, %w : i64
          %xe = arith.maxsi %xe0, %xs : i64
          scf.for %x = %xs to %xe step %c1 : i64 {
            func.call @pred_px(%img, %w, %bits, %bw, %sub, %y, %x) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
          }
        }
        work.parallel_yield
      }
    }
    return
  }

  // (int8 t * int8 c) >> 5.
  func.func private @ct_delta(%t: i64, %c: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %t8 = arith.trunci %t : i64 to i8
    %c8v = arith.trunci %c : i64 to i8
    %ts = arith.extsi %t8 : i8 to i64
    %cs = arith.extsi %c8v : i8 to i64
    %p = arith.muli %ts, %cs : i64
    %r = arith.shrsi %p, %c5 : i64
    return %r : i64
  }

  // Inverse colour transform (4.2) in place.
  func.func private @undo_colour(%img: !llvm.ptr, %w: i64, %h: i64, %bits: i64, %sub: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %keep = arith.constant 4278255360 : i64
    %one = arith.shli %c1, %bits : i64
    %m1 = arith.subi %one, %c1 : i64
    %bw0 = arith.addi %w, %m1 : i64
    %bw = arith.shrui %bw0, %bits : i64
    // Pixels are independent: one work.parallel_for over rows.
    work.parallel_for %c0 to %h {
    ^bb0(%y: i64):
      %row = arith.muli %y, %w : i64
      %by = arith.shrui %y, %bits : i64
      %brow = arith.muli %by, %bw : i64
      scf.for %x = %c0 to %w step %c1 : i64 {
        %i = arith.addi %row, %x : i64
        %bx = arith.shrui %x, %bits : i64
        %bi = arith.addi %brow, %bx : i64
        %e = func.call @px_ld(%sub, %bi) : (!llvm.ptr, i64) -> i64
        // Element bytes: red_to_blue (red), green_to_blue (green),
        // green_to_red (blue).
        %g2r = func.call @ch(%e, %c0) : (i64, i64) -> i64
        %g2b = func.call @ch(%e, %c1) : (i64, i64) -> i64
        %r2b = func.call @ch(%e, %c2) : (i64, i64) -> i64
        %v = func.call @px_ld(%img, %i) : (!llvm.ptr, i64) -> i64
        %green = func.call @ch(%v, %c1) : (i64, i64) -> i64
        %red = func.call @ch(%v, %c2) : (i64, i64) -> i64
        %blue = func.call @ch(%v, %c0) : (i64, i64) -> i64
        %d1 = func.call @ct_delta(%g2r, %green) : (i64, i64) -> i64
        %red1 = arith.addi %red, %d1 : i64
        %redm = arith.andi %red1, %c255 : i64
        %d2 = func.call @ct_delta(%g2b, %green) : (i64, i64) -> i64
        %d3 = func.call @ct_delta(%r2b, %redm) : (i64, i64) -> i64
        %b1 = arith.addi %blue, %d2 : i64
        %b2 = arith.addi %b1, %d3 : i64
        %bm = arith.andi %b2, %c255 : i64
        %ag = arith.andi %v, %keep : i64
        %rs = arith.shli %redm, %c16 : i64
        %x1 = arith.ori %ag, %rs : i64
        %nv = arith.ori %x1, %bm : i64
        func.call @px_st(%img, %i, %nv) : (!llvm.ptr, i64, i64) -> ()
      }
      work.parallel_yield
    }
    return
  }

  // Inverse subtract-green transform (4.3) over n pixels.
  func.func private @undo_green(%img: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %keep = arith.constant 4278255360 : i64
    // Pixels are independent: one work.parallel_for over them.
    work.parallel_for %c0 to %n {
    ^bb0(%i: i64):
      %v = func.call @px_ld(%img, %i) : (!llvm.ptr, i64) -> i64
      %g = func.call @ch(%v, %c1) : (i64, i64) -> i64
      %r = func.call @ch(%v, %c2) : (i64, i64) -> i64
      %b = func.call @ch(%v, %c0) : (i64, i64) -> i64
      %r1 = arith.addi %r, %g : i64
      %rm = arith.andi %r1, %c255 : i64
      %b1 = arith.addi %b, %g : i64
      %bm = arith.andi %b1, %c255 : i64
      %ag = arith.andi %v, %keep : i64
      %rs = arith.shli %rm, %c16 : i64
      %x1 = arith.ori %ag, %rs : i64
      %nv = arith.ori %x1, %bm : i64
      func.call @px_st(%img, %i, %nv) : (!llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    return
  }

  // Expands packed row y (pw words at y pw) into row y (w words at y w)
  // in place, last pixel first (every source index of the row is at or
  // before its destination).
  func.func private @index_row(%img: !llvm.ptr, %w: i64, %pw: i64, %xbits: i64, %pal: !llvm.ptr,
                               %npal: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %bitsper = arith.shrui %c8, %xbits : i64
    %one = arith.shli %c1, %bitsper : i64
    %mask = arith.subi %one, %c1 : i64
    %sub1 = arith.shli %c1, %xbits : i64
    %submask = arith.subi %sub1, %c1 : i64
    %prow = arith.muli %y, %pw : i64
    %row = arith.muli %y, %w : i64
    scf.for %k = %c0 to %w step %c1 : i64 {
      %w1 = arith.subi %w, %c1 : i64
      %x = arith.subi %w1, %k : i64
      %i = arith.addi %row, %x : i64
      %px = arith.shrui %x, %xbits : i64
      %si = arith.addi %prow, %px : i64
      %v = func.call @px_ld(%img, %si) : (!llvm.ptr, i64) -> i64
      %g0 = arith.shrui %v, %c8 : i64
      %g = arith.andi %g0, %c255 : i64
      %sub = arith.andi %x, %submask : i64
      %sh = arith.muli %sub, %bitsper : i64
      %ix0 = arith.shrui %g, %sh : i64
      %ix = arith.andi %ix0, %mask : i64
      %inpal = arith.cmpi ult, %ix, %npal : i64
      %col = scf.if %inpal -> (i64) {
        %c = func.call @px_ld(%pal, %ix) : (!llvm.ptr, i64) -> i64
        scf.yield %c : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @px_st(%img, %i, %col) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Inverse colour indexing (4.4): expands the packed pw-wide image in
  // place to w x h.  Row y reads words [y pw, (y + 1) pw) and writes
  // [y w, (y + 1) w).  With m = ceil(h pw / w), rows [m, h) write at or
  // past m w >= h pw, beyond every packed source, and read sources below
  // h pw <= m w, which no row of the set writes: they expand as one
  // work.parallel_for, then rows [0, m) are the same problem (rounds
  // shrink h by w / pw >= 2, so O(log h) of them; pw = w is a single
  // round).  When a round would make no progress (h pw / w rounds up to
  // h, small h) the remaining rows go last row first.  O(w h) work.
  func.func private @undo_index(%img: !llvm.ptr, %w: i64, %h: i64, %pw: i64, %xbits: i64,
                                %pal: !llvm.ptr, %npal: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %same = arith.cmpi eq, %pw, %w : i64
    %rest = scf.while (%hr = %h) : (i64) -> i64 {
      %hp = arith.muli %hr, %pw : i64
      %hp1 = arith.addi %hp, %w : i64
      %hp2 = arith.subi %hp1, %c1 : i64
      %m0 = arith.divui %hp2, %w : i64
      %m = arith.select %same, %c0, %m0 : i64
      %prog = arith.cmpi ult, %m, %hr : i64
      %some = arith.cmpi ugt, %hr, %c0 : i64
      %go = arith.andi %prog, %some : i1
      scf.condition(%go) %hr : i64
    } do {
    ^bb0(%hr: i64):
      %hp = arith.muli %hr, %pw : i64
      %hp1 = arith.addi %hp, %w : i64
      %hp2 = arith.subi %hp1, %c1 : i64
      %m0 = arith.divui %hp2, %w : i64
      %m = arith.select %same, %c0, %m0 : i64
      work.parallel_for %m to %hr {
      ^bb0(%y: i64):
        func.call @index_row(%img, %w, %pw, %xbits, %pal, %npal, %y) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
        work.parallel_yield
      }
      scf.yield %m : i64
    }
    scf.for %k = %c0 to %rest step %c1 : i64 {
      %r1 = arith.subi %rest, %c1 : i64
      %y = arith.subi %r1, %k : i64
      func.call @index_row(%img, %w, %pw, %xbits, %pal, %npal, %y) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- decoder ------------------------------------------------------------===//

  func.func @webp_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ri = func.call @webp_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %w = llvm.load %info : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %kind = llvm.load %p2 : !llvm.ptr -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    %lossless = arith.cmpi eq, %kind, %c1 : i64
    %n = arith.muli %w, %h : i64
    %room = arith.cmpi ule, %n, %cap : i64
    %a0 = arith.andi %iok, %lossless : i1
    %ok = arith.andi %a0, %room : i1
    cf.cond_br %ok, ^start, ^ret(%einval : i64)
  ^start:
    %img:4 = func.call @find_image(%buf, %len) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %c6d = arith.constant 6 : i64
    %d = llvm.alloca %c6d x i64 : (i64) -> !llvm.ptr
    %data = llvm.getelementptr %buf[%img#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %data, %d, @vp8l_dec::@buf : !llvm.ptr, !llvm.ptr
    layout.store %img#1, %d, @vp8l_dec::@len : i64, !llvm.ptr
    // Past the 5-byte header (8 + 14 + 14 + 1 + 3 bits).
    layout.store %c5, %d, @vp8l_dec::@pos : i64, !llvm.ptr
    layout.store %c0, %d, @vp8l_dec::@bits : i64, !llvm.ptr
    layout.store %c0, %d, @vp8l_dec::@nbits : i64, !llvm.ptr
    layout.store %c0, %d, @vp8l_dec::@eof : i64, !llvm.ptr
    // Transforms (3.4): type order, per type the sub-image and its bits.
    %order = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %subs = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %tbits = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %palsize = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      %sp = llvm.getelementptr %subs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %null, %sp : !llvm.ptr, !llvm.ptr
    }
    // state: transforms read, current width, error, seen-type mask, more
    %tr:5 = scf.while (%nt = %c0, %xs = %w, %err = %c0, %seen = %c0, %more = %c1) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %ok1 = arith.cmpi eq, %err, %c0 : i64
      %m = arith.cmpi eq, %more, %c1 : i64
      %go = arith.andi %ok1, %m : i1
      scf.condition(%go) %nt, %xs, %err, %seen, %more : i64, i64, i64, i64, i64
    } do {
    ^bb0(%nt: i64, %xs: i64, %err: i64, %seen: i64, %more: i64):
      %present = func.call @getbits(%d, %c1) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi eq, %present, %c1 : i64
      %r:5 = scf.if %has -> (i64, i64, i64, i64, i64) {
        %t = func.call @getbits(%d, %c2) : (!llvm.ptr, i64) -> i64
        %bit = arith.shli %c1, %t : i64
        %dup0 = arith.andi %seen, %bit : i64
        %dup = arith.cmpi ne, %dup0, %c0 : i64
        %nseen = arith.ori %seen, %bit : i64
        %op = llvm.getelementptr %order[%nt] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %t, %op : i64, !llvm.ptr
        %nt1 = arith.addi %nt, %c1 : i64
        %q:2 = scf.if %dup -> (i64, i64) {
          scf.yield %xs, %einval : i64, i64
        } else {
          %isg = arith.cmpi eq, %t, %c2 : i64
          %isi = arith.cmpi eq, %t, %c3 : i64
          %z:2 = scf.if %isg -> (i64, i64) {
            scf.yield %xs, %c0 : i64, i64
          } else {
            // Predictor/colour: 3-bit size; indexing: 8-bit palette size.
            %nb = arith.select %isi, %c8, %c3 : i64
            %raw = func.call @getbits(%d, %nb) : (!llvm.ptr, i64) -> i64
            %pbits = arith.addi %raw, %c2 : i64
            %npal = arith.addi %raw, %c1 : i64
            %one = arith.shli %c1, %pbits : i64
            %m1 = arith.subi %one, %c1 : i64
            %sw0 = arith.addi %xs, %m1 : i64
            %sw = arith.shrui %sw0, %pbits : i64
            %sh0 = arith.addi %h, %m1 : i64
            %sh = arith.shrui %sh0, %pbits : i64
            %subw = arith.select %isi, %npal, %sw : i64
            %subh = arith.select %isi, %c1, %sh : i64
            %sn = arith.muli %subw, %subh : i64
            %sb = arith.muli %sn, %c4 : i64
            %sub = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
            %spp = llvm.getelementptr %subs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %sub, %spp : !llvm.ptr, !llvm.ptr
            %snull = llvm.icmp "eq" %sub, %null : !llvm.ptr
            %y:2 = scf.if %snull -> (i64, i64) {
              scf.yield %xs, %enomem : i64, i64
            } else {
              %rd = func.call @decode_image(%d, %subw, %subh, %false, %sub) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
              // Indexing: palette deltas, packing bits, packed width.
              %c17 = arith.constant 17 : i64
              %xb2 = arith.cmpi ule, %npal, %c2 : i64
              %xb4 = arith.cmpi ule, %npal, %c4 : i64
              %xb16 = arith.cmpi ult, %npal, %c17 : i64
              %v16 = arith.select %xb16, %c1, %c0 : i64
              %v4 = arith.select %xb4, %c2, %v16 : i64
              %xbits = arith.select %xb2, %c3, %v4 : i64
              %tb = arith.select %isi, %xbits, %pbits : i64
              %tbp = llvm.getelementptr %tbits[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              llvm.store %tb, %tbp : i64, !llvm.ptr
              %xone = arith.shli %c1, %xbits : i64
              %xm1 = arith.subi %xone, %c1 : i64
              %pw0 = arith.addi %xs, %xm1 : i64
              %pw = arith.shrui %pw0, %xbits : i64
              %nxs = arith.select %isi, %pw, %xs : i64
              scf.if %isi {
                llvm.store %npal, %palsize : i64, !llvm.ptr
                scf.for %j = %c1 to %npal step %c1 : i64 {
                  %jm = arith.subi %j, %c1 : i64
                  %prev = func.call @px_ld(%sub, %jm) : (!llvm.ptr, i64) -> i64
                  %cur = func.call @px_ld(%sub, %j) : (!llvm.ptr, i64) -> i64
                  %sum = func.call @add_px(%cur, %prev) : (i64, i64) -> i64
                  func.call @px_st(%sub, %j, %sum) : (!llvm.ptr, i64, i64) -> ()
                }
              }
              scf.yield %nxs, %rd : i64, i64
            }
            scf.yield %y#0, %y#1 : i64, i64
          }
          scf.yield %z#0, %z#1 : i64, i64
        }
        scf.yield %nt1, %q#0, %q#1, %nseen, %c1 : i64, i64, i64, i64, i64
      } else {
        scf.yield %nt, %xs, %err, %seen, %c0 : i64, i64, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3, %r#4 : i64, i64, i64, i64, i64
    }
    %terr = arith.cmpi ne, %tr#2, %c0 : i64
    cf.cond_br %terr, ^cleanup(%tr#2 : i64), ^main
  ^main:
    // The main image at the transformed width, decoded into out (which
    // holds w * h >= xs * h words).
    %rm = func.call @decode_image(%d, %tr#1, %h, %true, %out) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
    %rmok = arith.cmpi eq, %rm, %c0 : i64
    cf.cond_br %rmok, ^apply, ^cleanup(%rm : i64)
  ^apply:
    // Inverse transforms in reverse order; indexing restores the width.
    %cw = scf.for %k = %c0 to %tr#0 step %c1 iter_args(%curw = %tr#1) -> (i64) : i64 {
      %nt1 = arith.subi %tr#0, %c1 : i64
      %idx = arith.subi %nt1, %k : i64
      %op = llvm.getelementptr %order[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = llvm.load %op : !llvm.ptr -> i64
      %spp = llvm.getelementptr %subs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sub = llvm.load %spp : !llvm.ptr -> !llvm.ptr
      %tbp = llvm.getelementptr %tbits[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tb = llvm.load %tbp : !llvm.ptr -> i64
      %cn = arith.muli %curw, %h : i64
      %isp = arith.cmpi eq, %t, %c0 : i64
      %isc = arith.cmpi eq, %t, %c1 : i64
      %isg = arith.cmpi eq, %t, %c2 : i64
      scf.if %isp {
        func.call @undo_predict(%out, %curw, %h, %tb, %sub) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      }
      scf.if %isc {
        func.call @undo_colour(%out, %curw, %h, %tb, %sub) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      }
      scf.if %isg {
        func.call @undo_green(%out, %cn) : (!llvm.ptr, i64) -> ()
      }
      %isi = arith.cmpi eq, %t, %c3 : i64
      %nw = scf.if %isi -> (i64) {
        %np = llvm.load %palsize : !llvm.ptr -> i64
        func.call @undo_index(%out, %w, %h, %curw, %tb, %sub, %np) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        scf.yield %w : i64
      } else {
        scf.yield %curw : i64
      }
      scf.yield %nw : i64
    }
    cf.br ^cleanup(%n : i64)
  ^cleanup(%res: i64):
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      %sp = llvm.getelementptr %subs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %s = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      func.call @freep(%s) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
