// Baseline JPEG encoder (ITU-T T.81 | ISO/IEC 10918-1, sequential DCT,
// Huffman coding, 8-bit samples) with a JFIF APP0 marker (ITU-T T.871).
//
//   jpeg_encode(px, w, h, quality, flags, restart, out, cap) -> file bytes |
//       -EINVAL | -ENOMEM | -ENOSPC
//     px: w * h i32 words 0xAARRGGBB (alpha ignored); w, h 1..65535;
//     quality 1..100 (IJG scale); flags: JPEG_420 (1) subsamples chroma
//     2x2 (4:2:0, else 4:4:4), JPEG_OPTIMIZE (2) uses optimal Huffman
//     tables; restart: MCUs per restart interval, 0..65535 (0 = no DRI).
//     -ENOSPC when the file does not fit in cap bytes.
//
// Pipeline (section numbers T.81 / T.871):
//   * Colour (T.871 7): Y'CbCr from R'G'B' with libjpeg's 16-bit fixed-point
//     coefficients (jccolor.c, rounding as there), eight pixels per step in
//     vector<8xi32> lanes.
//   * 4:2:0: each chroma sample is the mean of its 2x2 neighbourhood with
//     libjpeg's alternating 1, 2 rounding bias (jcsample.c h2v2_downsample).
//     Component planes are extended to whole blocks by replicating the
//     last column / row (A.2.4: libjpeg's expand_right_edge).
//   * Forward DCT: the integer 8x8 transform of libjpeg's jfdctint.c
//     (Loeffler, Ligtenberg and Moschytz, ICASSP 1989; 13-bit constants,
//     2 extra bits between passes) on level-shifted samples (A.3.1).
//   * Quantisation (A.3.4): Annex K.1 tables scaled by libjpeg's
//     jpeg_quality_scaling (quality < 50: 5000 / q %, else 200 - 2q %),
//     clamped to 1..255, divided with libjpeg's round-half-away rounding.
//   * Entropy coding (F.1.2): DC differences and run/size AC symbols with
//     ZRL and EOB, 0xFF stuffing (F.1.2.3), restart intervals padded with
//     1-bits and closed by RST0..7 with DC predictions reset (F.1.2.3,
//     B.2.4.4: the parallel decoder splits the scan at these markers).
//     Huffman tables: Annex K.3, or with JPEG_OPTIMIZE optimal tables from
//     a first counting pass over the quantised blocks (K.2) built by
//     huff_lengths (package-merge, lib/compress/huffcode.mlir: optimal under
//     the 16-bit limit, where K.2's Figure K.3 adjustment is a heuristic)
//     with K.2's reserved one-count symbol so that no code is all 1-bits.
//   * Interchange format (B.2): SOI, APP0 JFIF 1.01 (no thumbnail, 1:1
//     aspect), DQT (both tables), SOF0, DHT (four tables), DRI when
//     restart > 0, SOS (one interleaved scan, Ss 0, Se 63), EOI.
//
// Parallel design (work.parallel_for, sched/pfor.mlir):
//   * K.2 counting and entropy coding over segments of 1024 MCUs (or whole
//     restart intervals totalling at least that; one segment for the whole
//     scan when the parallel width at the call, sched/width.mlir, is 1),
//     each with its own state
//     copy: per-segment histograms summed; with restart intervals the
//     segments' bytes concatenate (each opens its intervals with their
//     RSTn and pads its end); without, segments write unstuffed bits from
//     DC predictions read off the coefficients, then a prefix sum of the
//     bit lengths places them, they are shifted into one buffer in
//     parallel (boundary bytes OR-ed atomically), padded, and 0xFF-stuffed
//     by 64 KiB chunks at offsets from a prefix sum of 0xFF counts (see
//     "parallel scan" below).  The file is bit-identical to one serial
//     pass for any CPU count (test_encpar_jpeg: digests of the serial
//     encoder's files).
// Complexity: O(w * h) work; span O(w * h / P + 1024 MCUs + segments).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @huff_lengths(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @sched_parallel_width() -> i64

  // Annex K.1 tables K.1 (luminance) and K.2 (chrominance), natural order.
  llvm.mlir.global internal constant @qbase(dense<[16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99, 17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99]> : tensor<128xi8>) : !llvm.array<128 x i8>
  // Annex K.3 BITS (code counts of lengths 1..16): DC luminance, DC chrominance, AC luminance, AC chrominance.
  llvm.mlir.global internal constant @std_bits(dense<[0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119]> : tensor<64xi8>) : !llvm.array<64 x i8>
  // Annex K.3 HUFFVAL of the same tables, concatenated (offsets 0, 12, 24, 186).
  llvm.mlir.global internal constant @std_vals(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81, 7, 97, 113, 19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114, 209, 10, 22, 36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244, 245, 246, 247, 248, 249, 250]> : tensor<348xi16>) : !llvm.array<348 x i16>
  // ---- memory helpers -----------------------------------------------------

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  func.func private @ld16s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a : !llvm.ptr -> i16
    %r = arith.extsi %v : i16 to i64
    return %r : i64
  }
  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @st16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %a : i16, !llvm.ptr
    return
  }
  // ---- output -------------------------------------------------------------

  // A segment's own buffer (seg != 0) doubles when full; when that fails
  // oom is set and the bytes are only counted.
  func.func private @grow(%e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = layout.load %e, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %e, @jpeg_enc::@cap : !llvm.ptr -> i64
    %ncap = arith.shli %cap, %c1 : i64
    %np = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %np, %null : !llvm.ptr
    scf.if %bad {
      layout.store %c1, %e, @jpeg_enc::@oom : i64, !llvm.ptr
    } else {
      %u = llvm.call @memcpy(%np, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      layout.store %np, %e, @jpeg_enc::@out : !llvm.ptr, !llvm.ptr
      layout.store %ncap, %e, @jpeg_enc::@cap : i64, !llvm.ptr
    }
    return
  }
  func.func private @put_byte(%e: !llvm.ptr, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pos = layout.load %e, @jpeg_enc::@pos : !llvm.ptr -> i64
    %cap0 = layout.load %e, @jpeg_enc::@cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %pos, %cap0 : i64
    %seg = layout.load %e, @jpeg_enc::@seg : !llvm.ptr -> i64
    %own = arith.cmpi ne, %seg, %c0 : i64
    %oom = layout.load %e, @jpeg_enc::@oom : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %oom, %c0 : i64
    %g0 = arith.andi %full, %own : i1
    %g = arith.andi %g0, %ok : i1
    scf.if %g {
      func.call @grow(%e) : (!llvm.ptr) -> ()
    }
    %cap = layout.load %e, @jpeg_enc::@cap : !llvm.ptr -> i64
    %room = arith.cmpi ult, %pos, %cap : i64
    scf.if %room {
      %out = layout.load %e, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
      func.call @st8(%out, %pos, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    %p1 = arith.addi %pos, %c1 : i64
    layout.store %p1, %e, @jpeg_enc::@pos : i64, !llvm.ptr
    return
  }
  func.func private @put16(%e: !llvm.ptr, %v: i64) {
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %hi = arith.shrui %v, %c8 : i64
    %lo = arith.andi %v, %c255 : i64
    func.call @put_byte(%e, %hi) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %lo) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @marker(%e: !llvm.ptr, %m: i64) {
    %ff = arith.constant 255 : i64
    func.call @put_byte(%e, %ff) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %m) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @flush_bytes(%e: !llvm.ptr, %v: i64, %n: i64, %stuff: i1) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    scf.for %i = %c0 to %n step %c8 : i64 {
      %left = arith.subi %n, %i : i64
      %s = arith.subi %left, %c8 : i64
      %x = arith.shrui %v, %s : i64
      %byte = arith.andi %x, %c255 : i64
      func.call @put_byte(%e, %byte) : (!llvm.ptr, i64) -> ()
      %ff = arith.cmpi eq, %byte, %c255 : i64
      %escape = arith.andi %ff, %stuff : i1
      scf.if %escape {
        func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func private @put_word(%e: !llvm.ptr, %v: i64) {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %z = arith.constant 0 : i32
    %ones = arith.constant 16843009 : i32
    %msbs = arith.constant -2139062144 : i32
    %pos = layout.load %e, @jpeg_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @jpeg_enc::@cap : !llvm.ptr -> i64
    %seg = layout.load %e, @jpeg_enc::@seg : !llvm.ptr -> i64
    %stuff = arith.cmpi ne, %seg, %c2 : i64
    %word = arith.trunci %v : i64 to i32
    %sum = arith.addi %word, %ones : i32
    %high = arith.andi %word, %msbs : i32
    %hit = arith.andi %sum, %high : i32
    %ff = arith.cmpi ne, %hit, %high : i32
    %escape = arith.andi %stuff, %ff : i1
    %end = arith.addi %pos, %c4 : i64
    %full = arith.cmpi ugt, %end, %cap : i64
    %slow = arith.ori %full, %escape : i1
    scf.if %slow {
      func.call @flush_bytes(%e, %v, %c32, %stuff) : (!llvm.ptr, i64, i64, i1) -> ()
    } else {
      %out = layout.load %e, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
      %p = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %be = llvm.intr.bswap(%word) : (i32) -> i32
      llvm.store %be, %p {alignment = 1 : i64} : i32, !llvm.ptr
      layout.store %end, %e, @jpeg_enc::@pos : i64, !llvm.ptr
    }
    return
  }

  func.func private @finish_bits(%e: !llvm.ptr, %stuff: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %bits = layout.load %e, @jpeg_enc::@bits : !llvm.ptr -> i64
    %nb = layout.load %e, @jpeg_enc::@nbits : !llvm.ptr -> i64
    %part = arith.andi %nb, %c7 : i64
    %neg = arith.subi %c0, %nb : i64
    %pad = arith.andi %neg, %c7 : i64
    %one = arith.shli %c1, %pad : i64
    %ones = arith.subi %one, %c1 : i64
    %fill = arith.select %stuff, %ones, %c0 : i64
    %shifted = arith.shli %bits, %pad : i64
    %v = arith.ori %shifted, %fill : i64
    %n = arith.addi %nb, %pad : i64
    func.call @flush_bytes(%e, %v, %n, %stuff) : (!llvm.ptr, i64, i64, i1) -> ()
    %tail = arith.select %stuff, %c0, %part : i64
    layout.store %tail, %e, @jpeg_enc::@nbits : i64, !llvm.ptr
    return
  }

  // ---- tables -------------------------------------------------------------

  // IJG quality scaling of the Annex K.1 tables.
  func.func private @set_quant(%e: !llvm.ptr, %q: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64
    %c5000 = arith.constant 5000 : i64
    %low = arith.cmpi ult, %q, %c50 : i64
    %s0 = arith.divui %c5000, %q : i64
    %q2 = arith.muli %q, %c2 : i64
    %s1 = arith.subi %c200, %q2 : i64
    %scale = arith.select %low, %s0, %s1 : i64
    %base = llvm.mlir.addressof @qbase : !llvm.ptr
    %c65536 = arith.constant 65536 : i64
    %qm = layout.addr %e, @jpeg_enc::@qmul[%c0] : !llvm.ptr
    %qd = layout.addr %e, @jpeg_enc::@qdiv[%c0] : !llvm.ptr
    scf.for %i = %c0 to %c128 step %c1 : i64 {
      %b = func.call @ld8(%base, %i) : (!llvm.ptr, i64) -> i64
      %m = arith.muli %b, %scale : i64
      %m1 = arith.addi %m, %c50 : i64
      %v0 = arith.divui %m1, %c100 : i64
      %v1 = arith.maxui %v0, %c1 : i64
      %v = arith.minui %v1, %c255 : i64
      %d = arith.shli %v, %c3 : i64
      %mrec = arith.divui %c65536, %d : i64
      func.call @st16(%qd, %i, %d) : (!llvm.ptr, i64, i64) -> ()
      func.call @st16(%qm, %i, %mrec) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Codes of table t from its BITS / HUFFVAL (C.2).
  func.func private @derive(%e: !llvm.ptr, %t: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %t17 = arith.muli %t, %c17 : i64
    %t256 = arith.muli %t, %c256 : i64
    %t257 = arith.muli %t, %c257 : i64
    %bits = layout.addr %e, @jpeg_enc::@hbits[%t17] : !llvm.ptr
    %vals = layout.addr %e, @jpeg_enc::@hvals[%t256] : !llvm.ptr
    %code = layout.addr %e, @jpeg_enc::@hcode[%t256] : !llvm.ptr
    %len = layout.addr %e, @jpeg_enc::@hlen[%t257] : !llvm.ptr
    %r:2 = scf.for %l = %c1 to %c17 step %c1 iter_args(%c = %c0, %k = %c0) -> (i64, i64) : i64 {
      %n = func.call @ld8(%bits, %l) : (!llvm.ptr, i64) -> i64
      %end = arith.addi %k, %n : i64
      %cn = scf.for %j = %k to %end step %c1 iter_args(%cc = %c) -> (i64) : i64 {
        %s = func.call @ld8(%vals, %j) : (!llvm.ptr, i64) -> i64
        func.call @st16(%code, %s, %cc) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%len, %s, %l) : (!llvm.ptr, i64, i64) -> ()
        %c2 = arith.addi %cc, %c1 : i64
        scf.yield %c2 : i64
      }
      %next = arith.shli %cn, %c1 : i64
      scf.yield %next, %end : i64, i64
    }
    return
  }

  // Annex K.3 tables.
  func.func private @std_tables(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c256 = arith.constant 256 : i64
    %gb = llvm.mlir.addressof @std_bits : !llvm.ptr
    %gv = llvm.mlir.addressof @std_vals : !llvm.ptr
    %u = scf.for %t = %c0 to %c4 step %c1 iter_args(%off = %c0) -> (i64) : i64 {
      %t16 = arith.muli %t, %c16 : i64
      %t17 = arith.muli %t, %c17 : i64
      %t256 = arith.muli %t, %c256 : i64
      %bits = layout.addr %e, @jpeg_enc::@hbits[%t17] : !llvm.ptr
      %vals = layout.addr %e, @jpeg_enc::@hvals[%t256] : !llvm.ptr
      %n = scf.for %l = %c0 to %c16 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %i = arith.addi %t16, %l : i64
        %b = func.call @ld8(%gb, %i) : (!llvm.ptr, i64) -> i64
        %l1 = arith.addi %l, %c1 : i64
        func.call @st8(%bits, %l1, %b) : (!llvm.ptr, i64, i64) -> ()
        %a1 = arith.addi %a, %b : i64
        scf.yield %a1 : i64
      }
      scf.for %j = %c0 to %n step %c1 : i64 {
        %i = arith.addi %off, %j : i64
        %v = func.call @ld16(%gv, %i) : (!llvm.ptr, i64) -> i64
        func.call @st8(%vals, %j, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      layout.store %n, %e, @jpeg_enc::@nvals[%t] : i64, !llvm.ptr
      func.call @derive(%e, %t) : (!llvm.ptr, i64) -> ()
      %off1 = arith.addi %off, %n : i64
      scf.yield %off1 : i64
    }
    return
  }

  // Optimal table t from the counted frequencies (K.2 with package-merge
  // lengths); 0 or -ENOMEM.
  func.func private @optimal(%e: !llvm.ptr, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %t17 = arith.muli %t, %c17 : i64
    %t256 = arith.muli %t, %c256 : i64
    %t257 = arith.muli %t, %c257 : i64
    %d = arith.addi %t257, %c256 : i64
    %one32 = arith.constant 1 : i32
    layout.store %one32, %e, @jpeg_enc::@freq[%d] : i32, !llvm.ptr
    %freq = layout.addr %e, @jpeg_enc::@freq[%t257] : !llvm.ptr
    %len = layout.addr %e, @jpeg_enc::@hlen[%t257] : !llvm.ptr
    %bits = layout.addr %e, @jpeg_enc::@hbits[%t17] : !llvm.ptr
    %vals = layout.addr %e, @jpeg_enc::@hvals[%t256] : !llvm.ptr
    %r = llvm.call @huff_lengths(%freq, %c257, %c16, %len) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %n = scf.for %l = %c1 to %c17 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %k2 = scf.for %s = %c0 to %c256 step %c1 iter_args(%kk = %k) -> (i64) : i64 {
          %sl = func.call @ld8(%len, %s) : (!llvm.ptr, i64) -> i64
          %is = arith.cmpi eq, %sl, %l : i64
          %kn = scf.if %is -> (i64) {
            func.call @st8(%vals, %kk, %s) : (!llvm.ptr, i64, i64) -> ()
            %k1 = arith.addi %kk, %c1 : i64
            scf.yield %k1 : i64
          } else {
            scf.yield %kk : i64
          }
          scf.yield %kn : i64
        }
        %cnt = arith.subi %k2, %k : i64
        func.call @st8(%bits, %l, %cnt) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %k2 : i64
      }
      layout.store %n, %e, @jpeg_enc::@nvals[%t] : i64, !llvm.ptr
      func.call @derive(%e, %t) : (!llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  // ---- colour conversion and downsampling ----------------------------------

  func.func private @dot2(%x: vector<8xi16>, %y: vector<8xi16>, %k: vector<8xi16>) -> vector<8xi32> {
    %lo = vector.shuffle %x, %y [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
    %hi = vector.shuffle %x, %y [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
    %a = llvm.call_intrinsic "llvm.x86.sse2.pmadd.wd"(%lo, %k) : (vector<8xi16>, vector<8xi16>) -> vector<4xi32>
    %b = llvm.call_intrinsic "llvm.x86.sse2.pmadd.wd"(%hi, %k) : (vector<8xi16>, vector<8xi16>) -> vector<4xi32>
    %r = vector.shuffle %a, %b [0, 1, 2, 3, 4, 5, 6, 7] : vector<4xi32>, vector<4xi32>
    return %r : vector<8xi32>
  }

  func.func private @descale(%x: vector<8xi32>, %bias: vector<8xi32>, %shift: vector<8xi32>) -> vector<8xi16> {
    %a = arith.addi %x, %bias : vector<8xi32>
    %b = arith.shrsi %a, %shift : vector<8xi32>
    %r = arith.trunci %b : vector<8xi32> to vector<8xi16>
    return %r : vector<8xi16>
  }

  func.func private @pixels(%p: !llvm.ptr, %n: i64) -> vector<8xi32> {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %full = arith.cmpi uge, %n, %c8 : i64
    %v = scf.if %full -> (vector<8xi32>) {
      %r = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> vector<8xi32>
      scf.yield %r : vector<8xi32>
    } else {
      %last = arith.subi %n, %c1 : i64
      %end = llvm.getelementptr %p[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %edge = llvm.load %end : !llvm.ptr -> i32
      %pad = vector.broadcast %edge : i32 to vector<8xi32>
      %r = scf.for %i = %c0 to %last step %c1 iter_args(%row = %pad) -> (vector<8xi32>) : i64 {
        %pi = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %px = llvm.load %pi : !llvm.ptr -> i32
        %j = arith.index_cast %i : i64 to index
        %next = vector.insert %px, %row[%j] : i32 into vector<8xi32>
        scf.yield %next : vector<8xi32>
      }
      scf.yield %r : vector<8xi32>
    }
    return %v : vector<8xi32>
  }

  func.func private @ycc8(%p: !llvm.ptr, %n: i64) -> (vector<8xi16>, vector<8xi16>, vector<8xi16>) {
    %s8 = arith.constant dense<8> : vector<8xi32>
    %s16 = arith.constant dense<16> : vector<8xi32>
    %mask = arith.constant dense<255> : vector<8xi16>
    %center = arith.constant dense<128> : vector<8xi16>
    %yoff = arith.constant dense<32768> : vector<8xi32>
    %coff = arith.constant dense<32767> : vector<8xi32>
    %v = func.call @pixels(%p, %n) : (!llvm.ptr, i64) -> vector<8xi32>
    %r0 = arith.shrui %v, %s16 : vector<8xi32>
    %g0 = arith.shrui %v, %s8 : vector<8xi32>
    %r1 = arith.trunci %r0 : vector<8xi32> to vector<8xi16>
    %g1 = arith.trunci %g0 : vector<8xi32> to vector<8xi16>
    %b1 = arith.trunci %v : vector<8xi32> to vector<8xi16>
    %r = arith.andi %r1, %mask : vector<8xi16>
    %g = arith.andi %g1, %mask : vector<8xi16>
    %b = arith.andi %b1, %mask : vector<8xi16>
    %rg = arith.subi %r, %g : vector<8xi16>
    %bg = arith.subi %b, %g : vector<8xi16>
    %rb = arith.subi %r, %b : vector<8xi16>
    %kluma = arith.constant dense<[19595, 7471, 19595, 7471, 19595, 7471, 19595, 7471]> : vector<8xi16>
    %luma = func.call @dot2(%rg, %bg, %kluma) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kblue = arith.constant dense<[-11059, 21709, -11059, 21709, -11059, 21709, -11059, 21709]> : vector<8xi16>
    %blue = func.call @dot2(%rb, %bg, %kblue) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kred = arith.constant dense<[27439, 5329, 27439, 5329, 27439, 5329, 27439, 5329]> : vector<8xi16>
    %red = func.call @dot2(%rg, %rb, %kred) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %dy = func.call @descale(%luma, %yoff, %s16) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %gc = arith.subi %g, %center : vector<8xi16>
    %y = arith.addi %gc, %dy : vector<8xi16>
    %cb = func.call @descale(%blue, %coff, %s16) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %cr = func.call @descale(%red, %coff, %s16) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    return %y, %cb, %cr : vector<8xi16>, vector<8xi16>, vector<8xi16>
  }

  func.func private @downsample(%a: vector<8xi16>, %b: vector<8xi16>) -> vector<4xi16> {
    %bias = arith.constant dense<[1, 2, 1, 2]> : vector<4xi16>
    %two = arith.constant dense<2> : vector<4xi16>
    %v = arith.addi %a, %b : vector<8xi16>
    %even = vector.shuffle %v, %v [0, 2, 4, 6] : vector<8xi16>, vector<8xi16>
    %odd = vector.shuffle %v, %v [1, 3, 5, 7] : vector<8xi16>, vector<8xi16>
    %sum = arith.addi %even, %odd : vector<4xi16>
    %s = arith.addi %sum, %bias : vector<4xi16>
    %r = arith.shrsi %s, %two : vector<4xi16>
    return %r : vector<4xi16>
  }

  func.func private @extend_chroma(%plane: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %wm = arith.subi %w, %c1 : i64
    %hm = arith.subi %h, %c1 : i64
    scf.for %y = %c0 to %h step %c1 : i64 {
      %r = arith.muli %y, %c8 : i64
      %row = llvm.getelementptr %plane[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %last = llvm.getelementptr %row[%wm] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %edge = llvm.load %last : !llvm.ptr -> i16
      scf.for %x = %w to %c8 step %c1 : i64 {
        %p = llvm.getelementptr %row[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %edge, %p : i16, !llvm.ptr
      }
    }
    %r0 = arith.muli %hm, %c8 : i64
    %bottom = llvm.getelementptr %plane[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %tail = llvm.load %bottom {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    scf.for %y = %h to %c8 step %c1 : i64 {
      %r = arith.muli %y, %c8 : i64
      %row = llvm.getelementptr %plane[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %tail, %row {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
    }
    return
  }

  func.func private @convert(%px: !llvm.ptr, %w: i64, %h: i64, %left: i64, %top: i64,
                             %tile: !llvm.ptr, %ny: i64, %sub: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %wm = arith.subi %w, %c1 : i64
    %hm = arith.subi %h, %c1 : i64
    %co = arith.muli %ny, %c64 : i64
    %cb = llvm.getelementptr %tile[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %cr = llvm.getelementptr %cb[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    scf.for %k = %c0 to %ny step %c1 : i64 {
      %bx = arith.andi %k, %c1 : i64
      %by = arith.shrui %k, %c1 : i64
      %dx = arith.muli %bx, %c8 : i64
      %dy = arith.muli %by, %c8 : i64
      %x0 = arith.addi %left, %dx : i64
      %x = arith.minui %x0, %wm : i64
      %avail = arith.subi %w, %x : i64
      %y0 = arith.addi %top, %dy : i64
      %yto = arith.muli %k, %c64 : i64
      %yp = llvm.getelementptr %tile[%yto] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %cx = arith.muli %bx, %c4 : i64
      %cy = arith.muli %by, %c32 : i64
      %chroma = arith.addi %cy, %cx : i64
      scf.for %pair = %c0 to %c4 step %c1 : i64 {
        %dy0 = arith.muli %pair, %c2 : i64
        %a = arith.addi %y0, %dy0 : i64
        %b = arith.addi %a, %c1 : i64
        %ya = arith.minui %a, %hm : i64
        %yb = arith.minui %b, %hm : i64
        %oa = arith.muli %ya, %w : i64
        %ob = arith.muli %yb, %w : i64
        %ia = arith.addi %oa, %x : i64
        %ib = arith.addi %ob, %x : i64
        %pa = llvm.getelementptr %px[%ia] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %px[%ib] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %u:3 = func.call @ycc8(%pa, %avail) : (!llvm.ptr, i64) -> (vector<8xi16>, vector<8xi16>, vector<8xi16>)
        %v:3 = func.call @ycc8(%pb, %avail) : (!llvm.ptr, i64) -> (vector<8xi16>, vector<8xi16>, vector<8xi16>)
        %r0 = arith.muli %pair, %c16 : i64
        %r1 = arith.addi %r0, %c8 : i64
        %pu = llvm.getelementptr %yp[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %pv = llvm.getelementptr %yp[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %u#0, %pu {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
        llvm.store %v#0, %pv {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
        scf.if %sub {
          %cb4 = func.call @downsample(%u#1, %v#1) : (vector<8xi16>, vector<8xi16>) -> vector<4xi16>
          %cr4 = func.call @downsample(%u#2, %v#2) : (vector<8xi16>, vector<8xi16>) -> vector<4xi16>
          %row = arith.muli %pair, %c8 : i64
          %i = arith.addi %chroma, %row : i64
          %bp = llvm.getelementptr %cb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %rp = llvm.getelementptr %cr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %cb4, %bp {alignment = 8 : i64} : vector<4xi16>, !llvm.ptr
          llvm.store %cr4, %rp {alignment = 8 : i64} : vector<4xi16>, !llvm.ptr
        } else {
          %bu = llvm.getelementptr %cb[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %bv = llvm.getelementptr %cb[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %ru = llvm.getelementptr %cr[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %rv = llvm.getelementptr %cr[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %u#1, %bu {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
          llvm.store %v#1, %bv {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
          llvm.store %u#2, %ru {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
          llvm.store %v#2, %rv {alignment = 16 : i64} : vector<8xi16>, !llvm.ptr
        }
      }
    }
    %nx = arith.subi %w, %left : i64
    %nr = arith.subi %h, %top : i64
    %width = arith.minui %nx, %c16 : i64
    %height = arith.minui %nr, %c16 : i64
    %w1 = arith.addi %width, %c1 : i64
    %h1 = arith.addi %height, %c1 : i64
    %cw = arith.shrui %w1, %c1 : i64
    %ch = arith.shrui %h1, %c1 : i64
    %right = arith.cmpi ult, %cw, %c8 : i64
    %bottom = arith.cmpi ult, %ch, %c8 : i64
    %partial = arith.ori %right, %bottom : i1
    %pad = arith.andi %sub, %partial : i1
    scf.if %pad {
      func.call @extend_chroma(%cb, %cw, %ch) : (!llvm.ptr, i64, i64) -> ()
      func.call @extend_chroma(%cr, %cw, %ch) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // ---- forward DCT and quantisation -----------------------------------------

  func.func private @tr8(%a0: vector<8xi16>, %a1: vector<8xi16>, %a2: vector<8xi16>, %a3: vector<8xi16>,
                        %a4: vector<8xi16>, %a5: vector<8xi16>, %a6: vector<8xi16>, %a7: vector<8xi16>)
      -> (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
          vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>) attributes {llvm.passthrough = ["alwaysinline"]} {
    %b0 = vector.shuffle %a0, %a1 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
    %b1 = vector.shuffle %a0, %a1 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
    %b2 = vector.shuffle %a2, %a3 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
    %b3 = vector.shuffle %a2, %a3 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
    %b4 = vector.shuffle %a4, %a5 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
    %b5 = vector.shuffle %a4, %a5 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
    %b6 = vector.shuffle %a6, %a7 [0, 8, 1, 9, 2, 10, 3, 11] : vector<8xi16>, vector<8xi16>
    %b7 = vector.shuffle %a6, %a7 [4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
    %c0 = vector.shuffle %b0, %b2 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi16>, vector<8xi16>
    %c2 = vector.shuffle %b0, %b2 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi16>, vector<8xi16>
    %c1 = vector.shuffle %b1, %b3 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi16>, vector<8xi16>
    %c3 = vector.shuffle %b1, %b3 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi16>, vector<8xi16>
    %c4 = vector.shuffle %b4, %b6 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi16>, vector<8xi16>
    %c6 = vector.shuffle %b4, %b6 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi16>, vector<8xi16>
    %c5 = vector.shuffle %b5, %b7 [0, 1, 8, 9, 2, 3, 10, 11] : vector<8xi16>, vector<8xi16>
    %c7 = vector.shuffle %b5, %b7 [4, 5, 12, 13, 6, 7, 14, 15] : vector<8xi16>, vector<8xi16>
    %d0 = vector.shuffle %c0, %c4 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi16>, vector<8xi16>
    %d4 = vector.shuffle %c0, %c4 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi16>, vector<8xi16>
    %d1 = vector.shuffle %c1, %c5 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi16>, vector<8xi16>
    %d5 = vector.shuffle %c1, %c5 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi16>, vector<8xi16>
    %d2 = vector.shuffle %c2, %c6 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi16>, vector<8xi16>
    %d6 = vector.shuffle %c2, %c6 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi16>, vector<8xi16>
    %d3 = vector.shuffle %c3, %c7 [0, 1, 2, 3, 8, 9, 10, 11] : vector<8xi16>, vector<8xi16>
    %d7 = vector.shuffle %c3, %c7 [4, 5, 6, 7, 12, 13, 14, 15] : vector<8xi16>, vector<8xi16>
    return %d0, %d4, %d2, %d6, %d1, %d5, %d3, %d7
        : vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
          vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>
  }

  func.func private @fdct8(%d0: vector<8xi16>, %d1: vector<8xi16>, %d2: vector<8xi16>, %d3: vector<8xi16>,
                        %d4: vector<8xi16>, %d5: vector<8xi16>, %d6: vector<8xi16>, %d7: vector<8xi16>, %rows: i1)
      -> (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
          vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>) attributes {llvm.passthrough = ["alwaysinline"]} {
    %two = arith.constant dense<2> : vector<8xi16>
    %round11 = arith.constant dense<1024> : vector<8xi32>
    %round15 = arith.constant dense<16384> : vector<8xi32>
    %s11 = arith.constant dense<11> : vector<8xi32>
    %s15 = arith.constant dense<15> : vector<8xi32>
    %round = arith.select %rows, %round11, %round15 : vector<8xi32>
    %shift = arith.select %rows, %s11, %s15 : vector<8xi32>
    %tmp0 = arith.addi %d0, %d7 : vector<8xi16>
    %tmp7 = arith.subi %d0, %d7 : vector<8xi16>
    %tmp1 = arith.addi %d1, %d6 : vector<8xi16>
    %tmp6 = arith.subi %d1, %d6 : vector<8xi16>
    %tmp2 = arith.addi %d2, %d5 : vector<8xi16>
    %tmp5 = arith.subi %d2, %d5 : vector<8xi16>
    %tmp3 = arith.addi %d3, %d4 : vector<8xi16>
    %tmp4 = arith.subi %d3, %d4 : vector<8xi16>
    %tmp10 = arith.addi %tmp0, %tmp3 : vector<8xi16>
    %tmp13 = arith.subi %tmp0, %tmp3 : vector<8xi16>
    %tmp11 = arith.addi %tmp1, %tmp2 : vector<8xi16>
    %tmp12 = arith.subi %tmp1, %tmp2 : vector<8xi16>
    %e0 = arith.addi %tmp10, %tmp11 : vector<8xi16>
    %r0 = arith.shli %e0, %two : vector<8xi16>
    %b0 = arith.addi %e0, %two : vector<8xi16>
    %c0 = arith.shrsi %b0, %two : vector<8xi16>
    %o0 = arith.select %rows, %r0, %c0 : vector<8xi16>
    %e4 = arith.subi %tmp10, %tmp11 : vector<8xi16>
    %r4 = arith.shli %e4, %two : vector<8xi16>
    %b4 = arith.addi %e4, %two : vector<8xi16>
    %c4 = arith.shrsi %b4, %two : vector<8xi16>
    %o4 = arith.select %rows, %r4, %c4 : vector<8xi16>
    %ka2 = arith.constant dense<[10703, 4433, 10703, 4433, 10703, 4433, 10703, 4433]> : vector<8xi16>
    %a2 = func.call @dot2(%tmp13, %tmp12, %ka2) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %ka6 = arith.constant dense<[4433, -10704, 4433, -10704, 4433, -10704, 4433, -10704]> : vector<8xi16>
    %a6 = func.call @dot2(%tmp13, %tmp12, %ka6) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kp7 = arith.constant dense<[-11363, 9633, -11363, 9633, -11363, 9633, -11363, 9633]> : vector<8xi16>
    %p7 = func.call @dot2(%tmp4, %tmp5, %kp7) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kq7 = arith.constant dense<[-6436, 2260, -6436, 2260, -6436, 2260, -6436, 2260]> : vector<8xi16>
    %q7 = func.call @dot2(%tmp6, %tmp7, %kq7) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %a7 = arith.addi %p7, %q7 : vector<8xi32>
    %kp5 = arith.constant dense<[9633, 2261, 9633, 2261, 9633, 2261, 9633, 2261]> : vector<8xi16>
    %p5 = func.call @dot2(%tmp4, %tmp5, %kp5) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kq5 = arith.constant dense<[-11362, 6437, -11362, 6437, -11362, 6437, -11362, 6437]> : vector<8xi16>
    %q5 = func.call @dot2(%tmp6, %tmp7, %kq5) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %a5 = arith.addi %p5, %q5 : vector<8xi32>
    %kp3 = arith.constant dense<[-6436, -11362, -6436, -11362, -6436, -11362, -6436, -11362]> : vector<8xi16>
    %p3 = func.call @dot2(%tmp4, %tmp5, %kp3) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kq3 = arith.constant dense<[-2259, 9633, -2259, 9633, -2259, 9633, -2259, 9633]> : vector<8xi16>
    %q3 = func.call @dot2(%tmp6, %tmp7, %kq3) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %a3 = arith.addi %p3, %q3 : vector<8xi32>
    %kp1 = arith.constant dense<[2260, 6437, 2260, 6437, 2260, 6437, 2260, 6437]> : vector<8xi16>
    %p1 = func.call @dot2(%tmp4, %tmp5, %kp1) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %kq1 = arith.constant dense<[9633, 11363, 9633, 11363, 9633, 11363, 9633, 11363]> : vector<8xi16>
    %q1 = func.call @dot2(%tmp6, %tmp7, %kq1) : (vector<8xi16>, vector<8xi16>, vector<8xi16>) -> vector<8xi32>
    %a1 = arith.addi %p1, %q1 : vector<8xi32>
    %o2 = func.call @descale(%a2, %round, %shift) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %o6 = func.call @descale(%a6, %round, %shift) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %o7 = func.call @descale(%a7, %round, %shift) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %o5 = func.call @descale(%a5, %round, %shift) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %o3 = func.call @descale(%a3, %round, %shift) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    %o1 = func.call @descale(%a1, %round, %shift) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi16>
    return %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7
        : vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
          vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>
  }

  func.func private @zigzag(%q: vector<64xi16>) -> vector<64xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %z = vector.shuffle %q, %q [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63] : vector<64xi16>, vector<64xi16>
    return %z : vector<64xi16>
  }

  func.func private @quant_row(%div: !llvm.ptr, %mul: !llvm.ptr, %i: i64, %x: vector<8xi16>) -> vector<8xi16> {
    %zero = arith.constant dense<0> : vector<8xi16>
    %one = arith.constant dense<1> : vector<8xi16>
    %dp = llvm.getelementptr %div[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %mp = llvm.getelementptr %mul[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %d = llvm.load %dp {alignment = 2 : i64} : !llvm.ptr -> vector<8xi16>
    %m = llvm.load %mp {alignment = 2 : i64} : !llvm.ptr -> vector<8xi16>
    %neg = arith.cmpi slt, %x, %zero : vector<8xi16>
    %nx = arith.subi %zero, %x : vector<8xi16>
    %ax = arith.maxsi %x, %nx : vector<8xi16>
    %half = arith.shrui %d, %one : vector<8xi16>
    %t = arith.addi %ax, %half : vector<8xi16>
    %estimate = llvm.call_intrinsic "llvm.x86.sse2.pmulhu.w"(%t, %m) : (vector<8xi16>, vector<8xi16>) -> vector<8xi16>
    %prod = arith.muli %estimate, %d : vector<8xi16>
    %rem = arith.subi %t, %prod : vector<8xi16>
    %low = arith.cmpi sge, %rem, %d : vector<8xi16>
    %correction = arith.extsi %low : vector<8xi1> to vector<8xi16>
    %q = arith.subi %estimate, %correction : vector<8xi16>
    %nq = arith.subi %zero, %q : vector<8xi16>
    %r = arith.select %neg, %nq, %q : vector<8xi1>, vector<8xi16>
    return %r : vector<8xi16>
  }

  func.func private @block(%src: !llvm.ptr, %dst: !llvm.ptr, %div: !llvm.ptr, %mul: !llvm.ptr) {
    %yes = arith.constant true
    %no = arith.constant false
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %p0 = llvm.getelementptr %src[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r0 = llvm.load %p0 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p1 = llvm.getelementptr %src[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r1 = llvm.load %p1 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p2 = llvm.getelementptr %src[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r2 = llvm.load %p2 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p3 = llvm.getelementptr %src[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r3 = llvm.load %p3 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p4 = llvm.getelementptr %src[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r4 = llvm.load %p4 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p5 = llvm.getelementptr %src[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r5 = llvm.load %p5 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p6 = llvm.getelementptr %src[%c48] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r6 = llvm.load %p6 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %p7 = llvm.getelementptr %src[%c56] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %r7 = llvm.load %p7 {alignment = 16 : i64} : !llvm.ptr -> vector<8xi16>
    %x:8 = func.call @tr8(%r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7)
        : (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>)
       -> (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>)
    %rows:8 = func.call @fdct8(%x#0, %x#1, %x#2, %x#3, %x#4, %x#5, %x#6, %x#7, %yes)
        : (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>, i1)
       -> (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>)
    %y:8 = func.call @tr8(%rows#0, %rows#1, %rows#2, %rows#3, %rows#4, %rows#5, %rows#6, %rows#7)
        : (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>)
       -> (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>)
    %cols:8 = func.call @fdct8(%y#0, %y#1, %y#2, %y#3, %y#4, %y#5, %y#6, %y#7, %no)
        : (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>, i1)
       -> (vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>,
           vector<8xi16>, vector<8xi16>, vector<8xi16>, vector<8xi16>)
    %empty = arith.constant dense<0> : vector<64xi16>
    %q0 = func.call @quant_row(%div, %mul, %c0, %cols#0) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed0 = vector.insert_strided_slice %q0, %empty {offsets = [0], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q1 = func.call @quant_row(%div, %mul, %c8, %cols#1) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed1 = vector.insert_strided_slice %q1, %packed0 {offsets = [8], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q2 = func.call @quant_row(%div, %mul, %c16, %cols#2) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed2 = vector.insert_strided_slice %q2, %packed1 {offsets = [16], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q3 = func.call @quant_row(%div, %mul, %c24, %cols#3) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed3 = vector.insert_strided_slice %q3, %packed2 {offsets = [24], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q4 = func.call @quant_row(%div, %mul, %c32, %cols#4) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed4 = vector.insert_strided_slice %q4, %packed3 {offsets = [32], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q5 = func.call @quant_row(%div, %mul, %c40, %cols#5) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed5 = vector.insert_strided_slice %q5, %packed4 {offsets = [40], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q6 = func.call @quant_row(%div, %mul, %c48, %cols#6) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed6 = vector.insert_strided_slice %q6, %packed5 {offsets = [48], strides = [1]} : vector<8xi16> into vector<64xi16>
    %q7 = func.call @quant_row(%div, %mul, %c56, %cols#7) : (!llvm.ptr, !llvm.ptr, i64, vector<8xi16>) -> vector<8xi16>
    %packed7 = vector.insert_strided_slice %q7, %packed6 {offsets = [56], strides = [1]} : vector<8xi16> into vector<64xi16>
    %z = func.call @zigzag(%packed7) : (vector<64xi16>) -> vector<64xi16>
    llvm.store %z, %dst {alignment = 2 : i64} : vector<64xi16>, !llvm.ptr
    return
  }

  // Blocks per MCU (6 for 4:2:0, 3 for 4:4:4) and the luma ones (4 or 1).
  func.func private @mcu_shape(%e: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %sub = layout.load %e, @jpeg_enc::@sub : !llvm.ptr -> i64
    %s = arith.cmpi ne, %sub, %c0 : i64
    %bpm = arith.select %s, %c6, %c3 : i64
    %ny = arith.select %s, %c4, %c1 : i64
    return %bpm, %ny : i64, i64
  }
  func.func private @transform_row(%e: !llvm.ptr, %px: !llvm.ptr, %j: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c384 = arith.constant 384 : i64
    %tile = llvm.alloca %c384 x i16 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %coef = layout.load %e, @jpeg_enc::@coef : !llvm.ptr -> !llvm.ptr
    %mx = layout.load %e, @jpeg_enc::@mcux : !llvm.ptr -> i64
    %w = layout.load %e, @jpeg_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @jpeg_enc::@h : !llvm.ptr -> i64
    %sh:2 = func.call @mcu_shape(%e) : (!llvm.ptr) -> (i64, i64)
    %sub = layout.load %e, @jpeg_enc::@sub : !llvm.ptr -> i64
    %s = arith.cmpi ne, %sub, %c0 : i64
    %side = arith.select %s, %c16, %c8 : i64
    %top = arith.muli %j, %side : i64
    %row = arith.muli %j, %mx : i64
    scf.for %i = %c0 to %mx step %c1 : i64 {
      %left = arith.muli %i, %side : i64
      func.call @convert(%px, %w, %h, %left, %top, %tile, %sh#1, %s) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i1) -> ()
      %m = arith.addi %row, %i : i64
      %b0 = arith.muli %m, %sh#0 : i64
      scf.for %k = %c0 to %sh#0 step %c1 : i64 {
        %bi = arith.addi %b0, %k : i64
        %off = arith.muli %bi, %c64 : i64
        %dst = llvm.getelementptr %coef[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %o = arith.muli %k, %c64 : i64
        %src = llvm.getelementptr %tile[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %isy = arith.cmpi ult, %k, %sh#1 : i64
        %t = arith.select %isy, %c0, %c64 : i64
        %div = layout.addr %e, @jpeg_enc::@qdiv[%t] : !llvm.ptr
        %mul = layout.addr %e, @jpeg_enc::@qmul[%t] : !llvm.ptr
        func.call @block(%src, %dst, %div, %mul) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  func.func private @transform(%e: !llvm.ptr, %px: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %my = layout.load %e, @jpeg_enc::@mcuy : !llvm.ptr -> i64
    work.parallel_for %c0 to %my {
    ^bb0(%j: i64):
      func.call @transform_row(%e, %px, %j) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    return
  }

  // ---- entropy coding -----------------------------------------------------

  // Huffman symbol s of table t: counted or written.
  func.func private @sym(%e: !llvm.ptr, %t: i64, %s: i64, %v: i64, %size: i64) attributes {llvm.passthrough = ["alwaysinline"]} {
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %counting = layout.load %e, @jpeg_enc::@count : !llvm.ptr -> i64
    %emit = arith.cmpi ne, %counting, %c1 : i64
    %t257 = arith.muli %t, %c257 : i64
    %fi = arith.addi %t257, %s : i64
    scf.if %emit {
      %t256 = arith.muli %t, %c256 : i64
      %ci = arith.addi %t256, %s : i64
      %code = layout.load %e, @jpeg_enc::@hcode[%ci] : !llvm.ptr -> i16
      %len = layout.load %e, @jpeg_enc::@hlen[%fi] : !llvm.ptr -> i8
      %cz = arith.extui %code : i16 to i64
      %lz = arith.extui %len : i8 to i64
      %c32 = arith.constant 32 : i64
      %c63 = arith.constant 63 : i64
      %sign = arith.shrsi %v, %c63 : i64
      %extra = arith.addi %v, %sign : i64
      %onebit = arith.shli %c1, %size : i64
      %mask = arith.subi %onebit, %c1 : i64
      %low = arith.andi %extra, %mask : i64
      %high = arith.shli %cz, %size : i64
      %symbol = arith.ori %high, %low : i64
      %n = arith.addi %lz, %size : i64
      %bits = layout.load %e, @jpeg_enc::@bits : !llvm.ptr -> i64
      %nb = layout.load %e, @jpeg_enc::@nbits : !llvm.ptr -> i64
      %shifted = arith.shli %bits, %n : i64
      %b1 = arith.ori %shifted, %symbol : i64
      %n1 = arith.addi %nb, %n : i64
      %flush = arith.cmpi uge, %n1, %c32 : i64
      %left = scf.if %flush -> (i64) {
        %rest = arith.subi %n1, %c32 : i64
        %word = arith.shrui %b1, %rest : i64
        func.call @put_word(%e, %word) : (!llvm.ptr, i64) -> ()
        scf.yield %rest : i64
      } else {
        scf.yield %n1 : i64
      }
      layout.store %b1, %e, @jpeg_enc::@bits : i64, !llvm.ptr
      layout.store %left, %e, @jpeg_enc::@nbits : i64, !llvm.ptr
    } else {
      %f = layout.load %e, @jpeg_enc::@freq[%fi] : !llvm.ptr -> i32
      %one = arith.constant 1 : i32
      %f1 = arith.addi %f, %one : i32
      layout.store %f1, %e, @jpeg_enc::@freq[%fi] : i32, !llvm.ptr
    }
    return
  }
  // Magnitude category (bit length of |v|).
  func.func private @nbits(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %neg = arith.cmpi slt, %v, %c0 : i64
    %nv = arith.subi %c0, %v : i64
    %a = arith.select %neg, %nv, %v : i64
    %z = math.ctlz %a : i64
    %s = arith.subi %c64, %z : i64
    return %s : i64
  }
  func.func private @encode_block(%e: !llvm.ptr, %blk: !llvm.ptr, %c: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c240 = arith.constant 240 : i64
    %luma = arith.cmpi eq, %c, %c0 : i64
    %tdc = arith.select %luma, %c0, %c1 : i64
    %tac = arith.addi %tdc, %c2 : i64
    %dc = func.call @ld16s(%blk, %c0) : (!llvm.ptr, i64) -> i64
    %pred = layout.load %e, @jpeg_enc::@pred[%c] : !llvm.ptr -> i64
    layout.store %dc, %e, @jpeg_enc::@pred[%c] : i64, !llvm.ptr
    %diff = arith.subi %dc, %pred : i64
    %s = func.call @nbits(%diff) : (i64) -> i64
    func.call @sym(%e, %tdc, %s, %diff, %s) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %zero = arith.constant dense<0> : vector<64xi16>
    %acmask = arith.constant -2 : i64
    %all = llvm.load %blk {alignment = 2 : i64} : !llvm.ptr -> vector<64xi16>
    %nz = arith.cmpi ne, %all, %zero : vector<64xi16>
    %mask = llvm.bitcast %nz : vector<64xi1> to i64
    %ac = arith.andi %mask, %acmask : i64
    %scan:2 = scf.while (%pending = %ac, %next = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %pending, %c0 : i64
      scf.condition(%more) %pending, %next : i64, i64
    } do {
    ^bb0(%pending: i64, %next: i64):
      %k = math.cttz %pending : i64
      %run = arith.subi %k, %next : i64
      %rl = scf.while (%rr = %run) : (i64) -> i64 {
        %long = arith.cmpi ugt, %rr, %c15 : i64
        scf.condition(%long) %rr : i64
      } do {
      ^bb0(%rr: i64):
        func.call @sym(%e, %tac, %c240, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %r2 = arith.subi %rr, %c16 : i64
        scf.yield %r2 : i64
      }
      %v = func.call @ld16s(%blk, %k) : (!llvm.ptr, i64) -> i64
      %sz = func.call @nbits(%v) : (i64) -> i64
      %rs = arith.shli %rl, %c4 : i64
      %rsym = arith.ori %rs, %sz : i64
      func.call @sym(%e, %tac, %rsym, %v, %sz) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %pm = arith.subi %pending, %c1 : i64
      %rem = arith.andi %pm, %pending : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %rem, %k1 : i64, i64
    }
    %eob = arith.cmpi ne, %scan#1, %c64 : i64
    scf.if %eob {
      func.call @sym(%e, %tac, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }
  // ---- parallel scan ------------------------------------------------------
  //
  // The scan is cut into segments of SEG_MCUS (1024) MCUs, or of whole
  // restart intervals totalling at least that many, each coded (or counted)
  // by its own copy of the encoder state into its own growable buffer:
  //   * count pass (K.2): per-segment symbol histograms, summed.
  //   * restart intervals: a segment starts at an interval boundary, where
  //     the DC predictions are 0 (F.1.2.3, B.2.4.4); it writes the RSTn
  //     marker that opens each of its intervals but the image's first, and
  //     pads its last byte, so the segments' bytes concatenate to the
  //     serial stream.
  //   * no restart intervals: a segment's DC predictions are the DC values
  //     of the last block of each component before it (the quantised
  //     coefficients are all known), and it writes its bits unstuffed (seg
  //     2) with the trailing partial byte left-aligned.  Bit offsets come
  //     from a prefix sum of the segments' bit lengths; the segments are
  //     shifted into one buffer in parallel (the bytes shared with a
  //     neighbour are OR-ed atomically), the last byte is padded with
  //     1-bits, and 0x00 is stuffed after every 0xFF by 64 KiB chunks in
  //     parallel at offsets from a prefix sum of the chunks' 0xFF counts.
  // Either way the output is bit-identical to one serial pass.

  // Encoder state for MCUs [m0, m1): a copy of e writing to its own buffer;
  // null when out of memory.
  func.func private @seg_new(%e: !llvm.ptr, %m0: i64, %m1: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @jpeg_enc
    %st = llvm.call @alloc(%esz) : (i64) -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%null : !llvm.ptr), ^buf
  ^buf:
    %u = llvm.call @memcpy(%st, %e, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %counting = layout.load %e, @jpeg_enc::@count : !llvm.ptr -> i64
    %count = arith.cmpi eq, %counting, %c1 : i64
    %sh:2 = func.call @mcu_shape(%e) : (!llvm.ptr) -> (i64, i64)
    cf.cond_br %count, ^init(%null, %c0 : !llvm.ptr, i64), ^allocate
  ^allocate:
    %mcus = arith.subi %m1, %m0 : i64
    %blocks = arith.muli %mcus, %sh#0 : i64
    %est0 = arith.muli %blocks, %c24 : i64
    %est = arith.maxui %est0, %c4096 : i64
    %buf = llvm.call @alloc(%est) : (i64) -> !llvm.ptr
    %noout = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %noout, ^nobuf, ^init(%buf, %est : !llvm.ptr, i64)
  ^nobuf:
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^init(%out: !llvm.ptr, %cap: i64):
    %ri = layout.load %e, @jpeg_enc::@restart : !llvm.ptr -> i64
    %hasri = arith.cmpi ne, %ri, %c0 : i64
    %kind = arith.select %hasri, %c1, %c2 : i64
    layout.store %out, %st, @jpeg_enc::@out : !llvm.ptr, !llvm.ptr
    layout.store %cap, %st, @jpeg_enc::@cap : i64, !llvm.ptr
    layout.store %c0, %st, @jpeg_enc::@pos : i64, !llvm.ptr
    layout.store %c0, %st, @jpeg_enc::@bits : i64, !llvm.ptr
    layout.store %c0, %st, @jpeg_enc::@nbits : i64, !llvm.ptr
    layout.store %kind, %st, @jpeg_enc::@seg : i64, !llvm.ptr
    layout.store %c0, %st, @jpeg_enc::@oom : i64, !llvm.ptr
    // DC predictions at m0: 0 at the image start or a restart boundary,
    // else the last DC of each component in MCU m0 - 1.
    %inner = arith.cmpi ne, %m0, %c0 : i64
    %norst = arith.cmpi eq, %ri, %c0 : i64
    %carry = arith.andi %inner, %norst : i1
    %coef = layout.load %e, @jpeg_enc::@coef : !llvm.ptr -> !llvm.ptr
    %mp = arith.subi %m0, %c1 : i64
    %bp = arith.muli %mp, %sh#0 : i64
    %ylast = arith.subi %sh#1, %c1 : i64
    scf.if %carry {
      %c3 = arith.constant 3 : i64
      scf.for %c = %c0 to %c3 step %c1 : i64 {
        // Component 0's last block is ny - 1, then Cb at ny, Cr at ny + 1.
        %k = arith.addi %ylast, %c : i64
        %bi = arith.addi %bp, %k : i64
        %off = arith.muli %bi, %c64 : i64
        %dc = func.call @ld16s(%coef, %off) : (!llvm.ptr, i64) -> i64
        layout.store %dc, %st, @jpeg_enc::@pred[%c] : i64, !llvm.ptr
      }
    }
    cf.br ^ret(%st : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // MCUs [m0, m1) of segment state st (m0 at a restart boundary when there
  // are restart intervals).
  func.func private @seg_run(%st: !llvm.ptr, %m0: i64, %m1: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c208 = arith.constant 208 : i64
    %coef = layout.load %st, @jpeg_enc::@coef : !llvm.ptr -> !llvm.ptr
    %ri = layout.load %st, @jpeg_enc::@restart : !llvm.ptr -> i64
    %counting = layout.load %st, @jpeg_enc::@count : !llvm.ptr -> i64
    %emit = arith.cmpi ne, %counting, %c1 : i64
    %sh:2 = func.call @mcu_shape(%st) : (!llvm.ptr) -> (i64, i64)
    %hasri = arith.cmpi ne, %ri, %c0 : i64
    %step = arith.select %hasri, %ri, %m1 : i64
    %first = arith.divui %m0, %step : i64
    %last = scf.for %start = %m0 to %m1 step %step iter_args(%interval = %first) -> (i64) : i64 {
      %boundary = arith.cmpi ne, %interval, %c0 : i64
      scf.if %boundary {
        scf.if %emit {
          // The previous interval's padding belongs to the segment that
          // coded it.
          %inside = arith.cmpi ne, %start, %m0 : i64
          scf.if %inside {
            func.call @finish_bits(%st, %hasri) : (!llvm.ptr, i1) -> ()
          }
          %km1 = arith.subi %interval, %c1 : i64
          %n = arith.andi %km1, %c7 : i64
          %mk = arith.addi %c208, %n : i64
          func.call @marker(%st, %mk) : (!llvm.ptr, i64) -> ()
        }
        layout.store %c0, %st, @jpeg_enc::@pred[%c0] : i64, !llvm.ptr
        layout.store %c0, %st, @jpeg_enc::@pred[%c1] : i64, !llvm.ptr
        layout.store %c0, %st, @jpeg_enc::@pred[%c2] : i64, !llvm.ptr
      }
      %limit = arith.addi %start, %step : i64
      %end = arith.minui %limit, %m1 : i64
      scf.for %m = %start to %end step %c1 : i64 {
        %b0 = arith.muli %m, %sh#0 : i64
        scf.for %k = %c0 to %sh#0 step %c1 : i64 {
          %bi = arith.addi %b0, %k : i64
          %off = arith.muli %bi, %c64 : i64
          %blk = llvm.getelementptr %coef[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %isy = arith.cmpi ult, %k, %sh#1 : i64
          %ck = arith.subi %k, %sh#1 : i64
          %cc = arith.addi %ck, %c1 : i64
          %comp = arith.select %isy, %c0, %cc : i64
          func.call @encode_block(%st, %blk, %comp) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
      %next = arith.addi %interval, %c1 : i64
      scf.yield %next : i64
    }
    scf.if %emit {
      %kind = layout.load %st, @jpeg_enc::@seg : !llvm.ptr -> i64
      %stuff = arith.cmpi ne, %kind, %c2 : i64
      func.call @finish_bits(%st, %stuff) : (!llvm.ptr, i1) -> ()
    }
    return
  }

  // Bit length of raw segment st.
  func.func private @seg_bits(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %pos = layout.load %st, @jpeg_enc::@pos : !llvm.ptr -> i64
    %nb = layout.load %st, @jpeg_enc::@nbits : !llvm.ptr -> i64
    %some = arith.cmpi ne, %nb, %c0 : i64
    %part = arith.extui %some : i1 to i64
    %whole = arith.subi %pos, %part : i64
    %wb = arith.shli %whole, %c3 : i64
    %b = arith.addi %wb, %nb : i64
    return %b : i64
  }

  func.func private @seg_ptr(%segs: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %a = llvm.getelementptr %segs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %a : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Raw segment s's bits into g at bit offset off: whole bytes stored,
  // bytes shared with a neighbouring segment OR-ed atomically.
  func.func private @seg_shift(%st: !llvm.ptr, %g: !llvm.ptr, %off: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %src = layout.load %st, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
    %nbits = func.call @seg_bits(%st) : (!llvm.ptr) -> i64
    %nb7 = arith.addi %nbits, %c7 : i64
    %nb = arith.shrui %nb7, %c3 : i64
    %sh = arith.andi %off, %c7 : i64
    %inv = arith.subi %c8, %sh : i64
    %byte0 = arith.shrui %off, %c3 : i64
    %end = arith.addi %off, %nbits : i64
    %end1 = arith.subi %end, %c1 : i64
    %last = arith.shrui %end1, %c3 : i64
    %nb1 = arith.addi %nb, %c1 : i64
    scf.for %j = %c0 to %nb1 step %c1 : i64 {
      %k = arith.addi %byte0, %j : i64
      %inr = arith.cmpi ule, %k, %last : i64
      scf.if %inr {
        %cur = arith.cmpi ult, %j, %nb : i64
        %cj = arith.select %cur, %j, %c0 : i64
        %sv0 = func.call @ld8(%src, %cj) : (!llvm.ptr, i64) -> i64
        %sv = arith.select %cur, %sv0, %c0 : i64
        %hasprev = arith.cmpi ugt, %j, %c0 : i64
        %jm1 = arith.subi %j, %c1 : i64
        %pj = arith.select %hasprev, %jm1, %c0 : i64
        %pv0 = func.call @ld8(%src, %pj) : (!llvm.ptr, i64) -> i64
        %pv = arith.select %hasprev, %pv0, %c0 : i64
        %hi = arith.shrui %sv, %sh : i64
        %lo0 = arith.shli %pv, %inv : i64
        %lo = arith.andi %lo0, %c255 : i64
        %v = arith.ori %hi, %lo : i64
        // Byte k is this segment's alone when its 8 bits lie in [off, end).
        %k8 = arith.shli %k, %c3 : i64
        %k8e = arith.addi %k8, %c8 : i64
        %own0 = arith.cmpi uge, %k8, %off : i64
        %own1 = arith.cmpi ule, %k8e, %end : i64
        %own = arith.andi %own0, %own1 : i1
        %gp = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = arith.trunci %v : i64 to i8
        scf.if %own {
          llvm.store %v8, %gp : i8, !llvm.ptr
        } else {
          %old = llvm.atomicrmw _or %gp, %v8 monotonic : !llvm.ptr, i8
        }
      }
    }
    return
  }

  // Stuffed copy of g[lo, hi) to out at d (bytes at or past cap dropped).
  func.func private @stuff_chunk(%g: !llvm.ptr, %lo: i64, %hi: i64, %out: !llvm.ptr, %d0: i64, %cap: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %lo to %hi step %c1 iter_args(%d = %d0) -> (i64) : i64 {
      %v = func.call @ld8(%g, %i) : (!llvm.ptr, i64) -> i64
      %in = arith.cmpi ult, %d, %cap : i64
      scf.if %in {
        func.call @st8(%out, %d, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      %d1 = arith.addi %d, %c1 : i64
      %ff = arith.cmpi eq, %v, %c255 : i64
      %d2 = scf.if %ff -> (i64) {
        %in2 = arith.cmpi ult, %d1, %cap : i64
        scf.if %in2 {
          func.call @st8(%out, %d1, %c0) : (!llvm.ptr, i64, i64) -> ()
        }
        %d3 = arith.addi %d1, %c1 : i64
        scf.yield %d3 : i64
      } else {
        scf.yield %d1 : i64
      }
      scf.yield %d2 : i64
    }
    return
  }

  // 0xFF bytes in g[lo, hi).
  func.func private @count_ff(%g: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %v = func.call @ld8(%g, %i) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %v, %c255 : i64
      %z = arith.extui %ff : i1 to i64
      %a1 = arith.addi %a, %z : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  // Joins raw segments: shift, pad, stuff into e's output.  0 or -ENOMEM.
  func.func private @join_raw(%e: !llvm.ptr, %segs: !llvm.ptr, %nseg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %ob = arith.shli %nseg, %c3 : i64
    %offs = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %nooffs = llvm.icmp "eq" %offs, %null : !llvm.ptr
    cf.cond_br %nooffs, ^ret(%enomem : i64), ^prefix
  ^prefix:
    %lt = scf.for %s = %c0 to %nseg step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %st = func.call @seg_ptr(%segs, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %op = llvm.getelementptr %offs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %acc, %op : i64, !llvm.ptr
      %b = func.call @seg_bits(%st) : (!llvm.ptr) -> i64
      %a1 = arith.addi %acc, %b : i64
      scf.yield %a1 : i64
    }
    %lt7 = arith.addi %lt, %c7 : i64
    %nbytes = arith.shrui %lt7, %c3 : i64
    %gn = arith.maxui %nbytes, %c1 : i64
    %g = llvm.call @alloc(%gn) : (i64) -> !llvm.ptr
    %nog = llvm.icmp "eq" %g, %null : !llvm.ptr
    cf.cond_br %nog, ^freeoffs(%enomem : i64), ^shift
  ^shift:
    %u = llvm.call @memset(%g, %z8, %gn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    work.parallel_for %c0 to %nseg {
    ^bb0(%s: i64):
      %st = func.call @seg_ptr(%segs, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %op = llvm.getelementptr %offs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %off = llvm.load %op : !llvm.ptr -> i64
      func.call @seg_shift(%st, %g, %off) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    // 1-bits to the byte boundary (F.1.2.3).
    %tb = arith.shli %nbytes, %c3 : i64
    %pad = arith.subi %tb, %lt : i64
    %haspad = arith.cmpi ne, %pad, %c0 : i64
    scf.if %haspad {
      %one = arith.shli %c1, %pad : i64
      %ones = arith.subi %one, %c1 : i64
      %lb = arith.subi %nbytes, %c1 : i64
      %v = func.call @ld8(%g, %lb) : (!llvm.ptr, i64) -> i64
      %v1 = arith.ori %v, %ones : i64
      func.call @st8(%g, %lb, %v1) : (!llvm.ptr, i64, i64) -> ()
    }
    // Stuffing by chunks: 0xFF counts, their prefix sums, stuffed copies.
    %n1 = arith.addi %nbytes, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    %cb = arith.shli %nch, %c3 : i64
    %cbm = arith.maxui %cb, %c8 : i64
    %cnt = llvm.call @alloc(%cbm) : (i64) -> !llvm.ptr
    %nocnt = llvm.icmp "eq" %cnt, %null : !llvm.ptr
    cf.cond_br %nocnt, ^freeg(%enomem : i64), ^count
  ^count:
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %nbytes : i64
      %f = func.call @count_ff(%g, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
      %cp = llvm.getelementptr %cnt[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %f, %cp : i64, !llvm.ptr
      work.parallel_yield
    }
    %pos0 = layout.load %e, @jpeg_enc::@pos : !llvm.ptr -> i64
    %ffs = scf.for %k = %c0 to %nch step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %cp = llvm.getelementptr %cnt[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %cp : !llvm.ptr -> i64
      %lo = arith.muli %k, %chunk : i64
      %d0 = arith.addi %pos0, %lo : i64
      %d = arith.addi %d0, %acc : i64
      llvm.store %d, %cp : i64, !llvm.ptr
      %a1 = arith.addi %acc, %f : i64
      scf.yield %a1 : i64
    }
    %out = layout.load %e, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %e, @jpeg_enc::@cap : !llvm.ptr -> i64
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %nbytes : i64
      %cp = llvm.getelementptr %cnt[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %cp : !llvm.ptr -> i64
      func.call @stuff_chunk(%g, %lo, %hi, %out, %d, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    %p1 = arith.addi %pos0, %nbytes : i64
    %p2 = arith.addi %p1, %ffs : i64
    layout.store %p2, %e, @jpeg_enc::@pos : i64, !llvm.ptr
    llvm.call @free(%cnt) : (!llvm.ptr) -> ()
    cf.br ^freeg(%c0 : i64)
  ^freeg(%rg: i64):
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    cf.br ^freeoffs(%rg : i64)
  ^freeoffs(%ro: i64):
    llvm.call @free(%offs) : (!llvm.ptr) -> ()
    cf.br ^ret(%ro : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Joins byte-aligned (restart) segments into e's output.  0 or -ENOMEM.
  func.func private @join_bytes(%e: !llvm.ptr, %segs: !llvm.ptr, %nseg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ob = arith.shli %nseg, %c3 : i64
    %offs = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %nooffs = llvm.icmp "eq" %offs, %null : !llvm.ptr
    cf.cond_br %nooffs, ^ret(%enomem : i64), ^prefix
  ^prefix:
    %pos0 = layout.load %e, @jpeg_enc::@pos : !llvm.ptr -> i64
    %end = scf.for %s = %c0 to %nseg step %c1 iter_args(%acc = %pos0) -> (i64) : i64 {
      %st = func.call @seg_ptr(%segs, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %op = llvm.getelementptr %offs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %acc, %op : i64, !llvm.ptr
      %n = layout.load %st, @jpeg_enc::@pos : !llvm.ptr -> i64
      %a1 = arith.addi %acc, %n : i64
      scf.yield %a1 : i64
    }
    %out = layout.load %e, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %e, @jpeg_enc::@cap : !llvm.ptr -> i64
    work.parallel_for %c0 to %nseg {
    ^bb0(%s: i64):
      %st = func.call @seg_ptr(%segs, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %op = llvm.getelementptr %offs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %op : !llvm.ptr -> i64
      %n = layout.load %st, @jpeg_enc::@pos : !llvm.ptr -> i64
      %src = layout.load %st, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
      %room0 = arith.subi %cap, %d : i64
      %fits = arith.cmpi ult, %d, %cap : i64
      %room = arith.select %fits, %room0, %c0 : i64
      %k = arith.minui %n, %room : i64
      %dp = llvm.getelementptr %out[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u = llvm.call @memcpy(%dp, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      work.parallel_yield
    }
    layout.store %end, %e, @jpeg_enc::@pos : i64, !llvm.ptr
    llvm.call @free(%offs) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The scan (count = 1: only the K.2 symbol counts into e's freq): coded
  // by segments in parallel, then joined.  0 or -ENOMEM.
  func.func private @scan(%e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c1028 = arith.constant 1028 : i64
    %segmcus = arith.constant 1024 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %mx = layout.load %e, @jpeg_enc::@mcux : !llvm.ptr -> i64
    %my = layout.load %e, @jpeg_enc::@mcuy : !llvm.ptr -> i64
    %ri = layout.load %e, @jpeg_enc::@restart : !llvm.ptr -> i64
    %counting = layout.load %e, @jpeg_enc::@count : !llvm.ptr -> i64
    %count = arith.cmpi eq, %counting, %c1 : i64
    %total = arith.muli %mx, %my : i64
    %hasri = arith.cmpi ne, %ri, %c0 : i64
    %ri1 = arith.maxui %ri, %c1 : i64
    %g0 = arith.divui %segmcus, %ri1 : i64
    %g = arith.maxui %g0, %c1 : i64
    %gri = arith.muli %g, %ri1 : i64
    %segm = arith.select %hasri, %gri, %segmcus : i64
    // Parallel width 1 (no CPU free to take a segment, or host steal):
    // the whole scan is one segment (whole restart intervals), so no
    // segment state is copied and nothing is joined.
    %pw = func.call @sched_parallel_width() : () -> i64
    %solo = arith.cmpi ule, %pw, %c1 : i64
    %small = arith.cmpi ule, %total, %segm : i64
    %direct = arith.ori %solo, %small : i1
    %c2 = arith.constant 2 : i64
    layout.store %c0, %e, @jpeg_enc::@pred[%c0] : i64, !llvm.ptr
    layout.store %c0, %e, @jpeg_enc::@pred[%c1] : i64, !llvm.ptr
    layout.store %c0, %e, @jpeg_enc::@pred[%c2] : i64, !llvm.ptr
    cf.cond_br %direct, ^single, ^split
  ^single:
    func.call @seg_run(%e, %c0, %total) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^split:
    %t1 = arith.addi %total, %segm : i64
    %t2 = arith.subi %t1, %c1 : i64
    %nseg = arith.divui %t2, %segm : i64
    %sb = arith.shli %nseg, %c3 : i64
    %segs = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %nosegs = llvm.icmp "eq" %segs, %null : !llvm.ptr
    cf.cond_br %nosegs, ^ret(%enomem : i64), ^code
  ^code:
    %u = llvm.call @memset(%segs, %z8, %sb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %err = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %err : i64, !llvm.ptr
    work.parallel_for %c0 to %nseg {
    ^bb0(%s: i64):
      %m0 = arith.muli %s, %segm : i64
      %m1a = arith.addi %m0, %segm : i64
      %m1 = arith.minui %m1a, %total : i64
      %st = func.call @seg_new(%e, %m0, %m1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
      scf.if %nost {
        llvm.store %enomem, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        %sp = llvm.getelementptr %segs[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %st, %sp : !llvm.ptr, !llvm.ptr
        func.call @seg_run(%st, %m0, %m1) : (!llvm.ptr, i64, i64) -> ()
        %oom = layout.load %st, @jpeg_enc::@oom : !llvm.ptr -> i64
        %bad = arith.cmpi ne, %oom, %c0 : i64
        scf.if %bad {
          llvm.store %enomem, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        }
      }
      work.parallel_yield
    }
    %e0 = llvm.load %err atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %e0, %c0 : i64
    cf.cond_br %ok, ^join, ^free(%e0 : i64)
  ^join:
    cf.cond_br %count, ^merge, ^emit
  ^merge:
    // Per-segment histograms summed into e (K.2 counts).
    %fe = layout.addr %e, @jpeg_enc::@freq[%c0] : !llvm.ptr
    scf.for %s = %c0 to %nseg step %c1 : i64 {
      %st = func.call @seg_ptr(%segs, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %fs = layout.addr %st, @jpeg_enc::@freq[%c0] : !llvm.ptr
      scf.for %i = %c0 to %c1028 step %c1 : i64 {
        %pa = llvm.getelementptr %fe[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %fs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %a = llvm.load %pa : !llvm.ptr -> i32
        %b = llvm.load %pb : !llvm.ptr -> i32
        %sum = arith.addi %a, %b : i32
        llvm.store %sum, %pa : i32, !llvm.ptr
      }
    }
    cf.br ^free(%c0 : i64)
  ^emit:
    %rj = scf.if %hasri -> (i64) {
      %r = func.call @join_bytes(%e, %segs, %nseg) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    } else {
      %r = func.call @join_raw(%e, %segs, %nseg) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    cf.br ^free(%rj : i64)
  ^free(%rf: i64):
    scf.for %s = %c0 to %nseg step %c1 : i64 {
      %st = func.call @seg_ptr(%segs, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %live = llvm.icmp "ne" %st, %null : !llvm.ptr
      scf.if %live {
        %o = layout.load %st, @jpeg_enc::@out : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%o) : (!llvm.ptr) -> ()
        llvm.call @free(%st) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%segs) : (!llvm.ptr) -> ()
    cf.br ^ret(%rf : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  // ---- marker segments ----------------------------------------------------

  func.func private @headers(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c70 = arith.constant 70 : i64
    %c73 = arith.constant 73 : i64
    %c74 = arith.constant 74 : i64
    %c132 = arith.constant 132 : i64
    %c256 = arith.constant 256 : i64
    %x11 = arith.constant 17 : i64
    %x22 = arith.constant 34 : i64
    %soi = arith.constant 216 : i64
    %app0 = arith.constant 224 : i64
    %dqt = arith.constant 219 : i64
    %sof0 = arith.constant 192 : i64
    %dht = arith.constant 196 : i64
    %dri = arith.constant 221 : i64
    %sos = arith.constant 218 : i64
    func.call @marker(%e, %soi) : (!llvm.ptr, i64) -> ()
    // APP0 JFIF 1.01, no units, 1:1, no thumbnail.
    func.call @marker(%e, %app0) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c16) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c74) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c70) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c73) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c70) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    // DQT: both tables, 8-bit, zigzag order.
    func.call @marker(%e, %dqt) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c132) : (!llvm.ptr, i64) -> ()
    scf.for %t = %c0 to %c2 step %c1 : i64 {
      func.call @put_byte(%e, %t) : (!llvm.ptr, i64) -> ()
      %base = arith.muli %t, %c64 : i64
      %qd = layout.addr %e, @jpeg_enc::@qdiv[%base] : !llvm.ptr
      %q = llvm.load %qd {alignment = 2 : i64} : !llvm.ptr -> vector<64xi16>
      %z = func.call @zigzag(%q) : (vector<64xi16>) -> vector<64xi16>
      scf.for %k = %c0 to %c64 step %c1 : i64 {
        %i = arith.index_cast %k : i64 to index
        %d16 = vector.extract %z[%i] : i16 from vector<64xi16>
        %d = arith.extui %d16 : i16 to i64
        %v = arith.shrui %d, %c3 : i64
        func.call @put_byte(%e, %v) : (!llvm.ptr, i64) -> ()
      }
    }
    // SOF0.
    %w = layout.load %e, @jpeg_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @jpeg_enc::@h : !llvm.ptr -> i64
    %sub = layout.load %e, @jpeg_enc::@sub : !llvm.ptr -> i64
    %s = arith.cmpi ne, %sub, %c0 : i64
    %ysamp = arith.select %s, %x22, %x11 : i64
    func.call @marker(%e, %sof0) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c17) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c8) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %h) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %w) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c3) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %ysamp) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c2) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %x11) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c3) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %x11) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
    // DHT: DC 0, DC 1, AC 0, AC 1.
    %nv = scf.for %t = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %n = layout.load %e, @jpeg_enc::@nvals[%t] : !llvm.ptr -> i64
      %a1 = arith.addi %a, %n : i64
      scf.yield %a1 : i64
    }
    // Length: 2 + 4 x (Tc/Th + 16 BITS) + the HUFFVAL bytes.
    %seglen = arith.addi %c70, %nv : i64
    func.call @marker(%e, %dht) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %seglen) : (!llvm.ptr, i64) -> ()
    scf.for %t = %c0 to %c4 step %c1 : i64 {
      %ac = arith.cmpi uge, %t, %c2 : i64
      %th = arith.andi %t, %c1 : i64
      %tc = arith.select %ac, %c16, %c0 : i64
      %id = arith.ori %tc, %th : i64
      func.call @put_byte(%e, %id) : (!llvm.ptr, i64) -> ()
      %t17 = arith.muli %t, %c17 : i64
      %bits = layout.addr %e, @jpeg_enc::@hbits[%t17] : !llvm.ptr
      scf.for %l = %c1 to %c17 step %c1 : i64 {
        %b = func.call @ld8(%bits, %l) : (!llvm.ptr, i64) -> i64
        func.call @put_byte(%e, %b) : (!llvm.ptr, i64) -> ()
      }
      %t256 = arith.muli %t, %c256 : i64
      %vals = layout.addr %e, @jpeg_enc::@hvals[%t256] : !llvm.ptr
      %n = layout.load %e, @jpeg_enc::@nvals[%t] : !llvm.ptr -> i64
      scf.for %j = %c0 to %n step %c1 : i64 {
        %v = func.call @ld8(%vals, %j) : (!llvm.ptr, i64) -> i64
        func.call @put_byte(%e, %v) : (!llvm.ptr, i64) -> ()
      }
    }
    // DRI.
    %ri = layout.load %e, @jpeg_enc::@restart : !llvm.ptr -> i64
    %hasri = arith.cmpi ne, %ri, %c0 : i64
    scf.if %hasri {
      func.call @marker(%e, %dri) : (!llvm.ptr, i64) -> ()
      func.call @put16(%e, %c4) : (!llvm.ptr, i64) -> ()
      func.call @put16(%e, %ri) : (!llvm.ptr, i64) -> ()
    }
    // SOS: Y (tables 0/0), Cb and Cr (1/1); Ss 0, Se 63, Ah Al 0.
    func.call @marker(%e, %sos) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c12) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c3) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c2) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %x11) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c3) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %x11) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c63) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    return
  }

  // ---- entry point --------------------------------------------------------

  func.func @jpeg_encode(%px: !llvm.ptr, %w: i64, %h: i64, %quality: i64, %flags: i64, %restart: i64,
                         %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %c65535 = arith.constant 65535 : i64
    %c217 = arith.constant 217 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %w0 = arith.cmpi eq, %w, %c0 : i64
    %h0 = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %c65535 : i64
    %hb = arith.cmpi ugt, %h, %c65535 : i64
    %q0 = arith.cmpi eq, %quality, %c0 : i64
    %qb = arith.cmpi ugt, %quality, %c100 : i64
    %fb = arith.cmpi ugt, %flags, %c3 : i64
    %rb = arith.cmpi ugt, %restart, %c65535 : i64
    %b0 = arith.ori %w0, %h0 : i1
    %b1 = arith.ori %wb, %hb : i1
    %b2 = arith.ori %q0, %qb : i1
    %b3 = arith.ori %fb, %rb : i1
    %b4 = arith.ori %b0, %b1 : i1
    %b5 = arith.ori %b2, %b3 : i1
    %bad = arith.ori %b4, %b5 : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^setup
  ^setup:
    %sub = arith.andi %flags, %c1 : i64
    %opt = arith.andi %flags, %c2 : i64
    %s = arith.cmpi ne, %sub, %c0 : i64
    %msz = arith.select %s, %c16, %c8 : i64
    %mszm1 = arith.subi %msz, %c1 : i64
    %mx0 = arith.addi %w, %mszm1 : i64
    %mcux = arith.divui %mx0, %msz : i64
    %my0 = arith.addi %h, %mszm1 : i64
    %mcuy = arith.divui %my0, %msz : i64
    %mcus = arith.muli %mcux, %mcuy : i64
    %six = arith.constant 6 : i64
    %perm = arith.select %s, %six, %c3 : i64
    %nblocks = arith.muli %mcus, %perm : i64
    %cbytes0 = arith.muli %nblocks, %c128 : i64
    %esz = layout.size @jpeg_enc
    %e = llvm.call @alloc(%esz) : (i64) -> !llvm.ptr
    %coef = llvm.call @alloc(%cbytes0) : (i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %null : !llvm.ptr
    %nc = llvm.icmp "eq" %coef, %null : !llvm.ptr
    %oom = arith.ori %ne, %nc : i1
    cf.cond_br %oom, ^free(%enomem : i64), ^init
  ^init:
    %u0 = llvm.call @memset(%e, %z8, %esz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %out, %e, @jpeg_enc::@out : !llvm.ptr, !llvm.ptr
    layout.store %cap, %e, @jpeg_enc::@cap : i64, !llvm.ptr
    layout.store %w, %e, @jpeg_enc::@w : i64, !llvm.ptr
    layout.store %h, %e, @jpeg_enc::@h : i64, !llvm.ptr
    layout.store %sub, %e, @jpeg_enc::@sub : i64, !llvm.ptr
    layout.store %mcux, %e, @jpeg_enc::@mcux : i64, !llvm.ptr
    layout.store %mcuy, %e, @jpeg_enc::@mcuy : i64, !llvm.ptr
    layout.store %restart, %e, @jpeg_enc::@restart : i64, !llvm.ptr
    layout.store %coef, %e, @jpeg_enc::@coef : !llvm.ptr, !llvm.ptr
    func.call @set_quant(%e, %quality) : (!llvm.ptr, i64) -> ()
    func.call @transform(%e, %px) : (!llvm.ptr, !llvm.ptr) -> ()
    %isopt = arith.cmpi ne, %opt, %c0 : i64
    cf.cond_br %isopt, ^count, ^std
  ^count:
    layout.store %c1, %e, @jpeg_enc::@count : i64, !llvm.ptr
    %rc = func.call @scan(%e) : (!llvm.ptr) -> i64
    layout.store %c0, %e, @jpeg_enc::@count : i64, !llvm.ptr
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^tables, ^free(%rc : i64)
  ^tables:
    %r0 = func.call @optimal(%e, %c0) : (!llvm.ptr, i64) -> i64
    %r1 = func.call @optimal(%e, %c1) : (!llvm.ptr, i64) -> i64
    %r2 = func.call @optimal(%e, %c2) : (!llvm.ptr, i64) -> i64
    %r3 = func.call @optimal(%e, %c3) : (!llvm.ptr, i64) -> i64
    %e01 = arith.ori %r0, %r1 : i64
    %e23 = arith.ori %r2, %r3 : i64
    %eall = arith.ori %e01, %e23 : i64
    %ok = arith.cmpi eq, %eall, %c0 : i64
    cf.cond_br %ok, ^write, ^free(%enomem : i64)
  ^std:
    func.call @std_tables(%e) : (!llvm.ptr) -> ()
    cf.br ^write
  ^write:
    func.call @headers(%e) : (!llvm.ptr) -> ()
    %rs = func.call @scan(%e) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^eoi, ^free(%rs : i64)
  ^eoi:
    func.call @marker(%e, %c217) : (!llvm.ptr, i64) -> ()
    %pos = layout.load %e, @jpeg_enc::@pos : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %pos, %cap : i64
    %res = arith.select %over, %enospc, %pos : i64
    cf.br ^free(%res : i64)
  ^free(%r: i64):
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    llvm.call @free(%coef) : (!llvm.ptr) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }
}
