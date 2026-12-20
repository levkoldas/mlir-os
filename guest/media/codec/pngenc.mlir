// PNG encoder (W3C PNG Specification, 3rd ed.).
//
//   png_encode(px, w, h, level, out, cap) -> file bytes | -EINVAL | -ENOMEM
//       | -ENOSPC
//   The one segmented PNG writer: png_encode and the tile-streaming
//   resize (media/resize.mlir) write the same file through these pieces:
//   png_colour_type(px, n) -> colour type of the rule below; png_bpp(ct);
//   png_seg_count(rawn, h) -> the mARK segment count of an h-row image of
//     rawn filtered bytes (segment k's rows: png_mark_row, png.mlir);
//   png_filter_rows(px, w, y0, y1, ct, out, indep) -> bytes | -ENOMEM:
//     rows [y0, y1) filtered (type byte, then the residuals) into out;
//     indep = 1 lets the first row choose only None or Sub, so the band
//     does not depend on the row above it;
//   png_head(out, w, h, ct, nseg) -> bytes: signature, IHDR and, for
//     nseg > 1, mARK at out[0, 33 or 51);
//   png_idat_crc(data, n) -> the CRC of an IDAT holding data[0, n) (more
//     data continues it: algo.crc crc32 with it as the seed);
//   png_idat_put(out, at, data, n, crc) -> at + 12 + n: that IDAT at
//     out[at] (data copied);  png_end(out, at) -> at + 12: IEND.
//     px: w * h i32 words 0xAARRGGBB, row-major.  level: zlib level 0..9.
//     -EINVAL for w or h of 0 or above 2^31 - 1 or a level outside 0..9,
//     -ENOSPC when the file does not fit in cap bytes.
//
// Format choice (11.2.2): 8-bit samples; the smallest colour type that
// holds every pixel exactly: greyscale (0) when every pixel has r = g = b
// and alpha 255, greyscale with alpha (4) when r = g = b throughout,
// truecolour (2) when every alpha is 255, else truecolour with alpha (6).
// Non-interlaced, filter method 0, compression method 0.
//
// Filtering (section 9, 12.8): every scanline gets the filter type 0..4
// whose residual has the minimum sum of absolute values taken as signed
// bytes (pngfilter.mlir; libpng's heuristic), ties to
// the lower type, costed read-only and written once (png_filter); the first scanline of a segment after the first takes None or Sub
// only (below).  Chunks: IHDR, mARK when segmented, one IDAT per segment,
// IEND, each with its CRC-32 (5.3, algo.crc crc32).
//
// Segments: the PNG Restart Marker extension (libspng's mARK, version 0.1,
// https://libspng.org/restart-marker/, proposed to the W3C PNG WG as
// w3c/png issue 60), so decoders can inflate and unfilter the segments in
// parallel while any PNG decoder still reads the file as one image.  An
// image of rawn filtered bytes is cut into nseg = min(rawn /
// PNG_SEG_BYTES, h - 1), at least 1, horizontal segments by the default
// segmentation method 0 (equal heights, the first taller by h mod nseg,
// png_mark_row in png.mlir); segmentation type 1: segment k is exactly
// IDAT k, so mARK holds no offsets.  Every segment is an independent
// piece of the one zlib stream (independent segments: no match reaches
// into an earlier segment, which ends with an empty stored block on a
// byte boundary), and its first scanline uses None or Sub, which do not
// read the row above.  One segment (small images) writes no mARK.
// Cost: about 32 KiB of lost match history and a row of restricted
// filters per 256 KiB segment.
//
module {
  llvm.mlir.global internal constant @sig("\89PNG\0D\0A\1A\0A")
  llvm.mlir.global internal constant @t_ihdr("IHDR")
  llvm.mlir.global internal constant @t_idat("IDAT")
  llvm.mlir.global internal constant @t_iend("IEND")
  llvm.mlir.global internal constant @t_mark("mARK")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @png_filter(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @png_filter_cost(i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @png_filter_pick(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @png_mark_row(i64, i64, i64) -> i64
  llvm.func @zlib_header(i64) -> i64
  llvm.func @deflate_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @adler32(i32, !llvm.ptr, i64) -> i32
  llvm.func @adler32_combine(i32, i32, i64) -> i32

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  func.func private @be32_at(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%a, %v) : (!llvm.ptr, i64) -> ()
    return
  }
  // The CRC of out[at + 4, at + 8 + n) (type and data of the chunk whose
  // length field is at out[at]) stored after the data.
  func.func private @chunk_crc(%out: !llvm.ptr, %at: i64, %n: i64) {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %z = arith.constant 0 : i32
    %t = arith.addi %at, %c4 : i64
    %tp = llvm.getelementptr %out[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len = arith.addi %n, %c4 : i64
    %crc = algo.crc crc32 %z, %tp, %len
    %cz = arith.extui %crc : i32 to i64
    %e0 = arith.addi %at, %c8 : i64
    %e = arith.addi %e0, %n : i64
    func.call @be32_at(%out, %e, %cz) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // Length and type fields of a chunk at out[at].
  func.func private @chunk_head(%out: !llvm.ptr, %at: i64, %n: i64, %type: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    func.call @be32_at(%out, %at, %n) : (!llvm.ptr, i64, i64) -> ()
    %t = arith.addi %at, %c4 : i64
    %tp = llvm.getelementptr %out[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%tp, %type, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func private @pack_row(%px: !llvm.ptr, %w: i64, %y: i64, %bpp: i64, %row: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %mask = arith.constant -4 : i64
    %end = arith.andi %w, %mask : i64
    %base = arith.muli %y, %w : i64
    %bi = arith.index_cast %bpp : i64 to index
    scf.index_switch %bi
    case 1 {
      scf.for %x = %c0 to %end step %c4 : i64 {
        %i = arith.addi %base, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> vector<16xi8>
        %bytes = vector.shuffle %v, %v [2, 6, 10, 14] : vector<16xi8>, vector<16xi8>
        %q = llvm.getelementptr %row[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %bytes, %q {alignment = 1 : i64} : vector<4xi8>, !llvm.ptr
      }
      scf.yield
    }
    case 2 {
      scf.for %x = %c0 to %end step %c4 : i64 {
        %i = arith.addi %base, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> vector<16xi8>
        %bytes = vector.shuffle %v, %v [2, 3, 6, 7, 10, 11, 14, 15] : vector<16xi8>, vector<16xi8>
        %q = llvm.getelementptr %row[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %bytes, %q {alignment = 1 : i64} : vector<8xi8>, !llvm.ptr
      }
      scf.yield
    }
    case 3 {
      scf.for %x = %c0 to %end step %c4 : i64 {
        %i = arith.addi %base, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> vector<16xi8>
        %bytes = vector.shuffle %v, %v [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12] : vector<16xi8>, vector<16xi8>
        %off = arith.muli %x, %c3 : i64
        %q = llvm.getelementptr %row[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %bytes, %q {alignment = 1 : i64} : vector<12xi8>, !llvm.ptr
      }
      scf.yield
    }
    default {
      scf.for %x = %c0 to %end step %c4 : i64 {
        %i = arith.addi %base, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> vector<16xi8>
        %bytes = vector.shuffle %v, %v [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15] : vector<16xi8>, vector<16xi8>
        %q = llvm.getelementptr %row[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %bytes, %q {alignment = 1 : i64} : vector<16xi8>, !llvm.ptr
      }
      scf.yield
    }
    %color = arith.cmpi uge, %bpp, %c3 : i64
    %alpha = arith.cmpi eq, %bpp, %c2 : i64
    %alpha4 = arith.cmpi eq, %bpp, %c4 : i64
    scf.for %x = %end to %w step %c1 : i64 {
      %i = arith.addi %base, %x : i64
      %p = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
      %a = arith.shrui %p, %c24 : i64
      %r0 = arith.shrui %p, %c16 : i64
      %r = arith.andi %r0, %c255 : i64
      %g0 = arith.shrui %p, %c8 : i64
      %g = arith.andi %g0, %c255 : i64
      %b = arith.andi %p, %c255 : i64
      %o = arith.muli %x, %bpp : i64
      func.call @st8(%row, %o, %r) : (!llvm.ptr, i64, i64) -> ()
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      scf.if %alpha {
        func.call @st8(%row, %o1, %a) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %color {
        func.call @st8(%row, %o1, %g) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%row, %o2, %b) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %alpha4 {
        func.call @st8(%row, %o3, %a) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func private @scan_bits(%px: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %s8 = arith.constant 8 : i32
    %rgb = arith.constant 65535 : i32
    %alpha = arith.constant -16777216 : i32
    %mask = arith.constant -8 : i64
    %end = arith.andi %hi, %mask : i64
    %zero = arith.constant dense<0> : vector<8xi32>
    %shift = arith.constant dense<8> : vector<8xi32>
    %opaque = arith.constant dense<-16777216> : vector<8xi32>
    %v = scf.for %i = %lo to %end step %c8 iter_args(%acc = %zero) -> (vector<8xi32>) : i64 {
      %a = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %p = llvm.load %a {alignment = 4 : i64} : !llvm.ptr -> vector<8xi32>
      %q = arith.shrui %p, %shift : vector<8xi32>
      %r = arith.xori %q, %opaque : vector<8xi32>
      %diff = arith.xori %p, %r : vector<8xi32>
      %next = arith.ori %acc, %diff : vector<8xi32>
      scf.yield %next : vector<8xi32>
    }
    %f = vector.reduction <or>, %v : vector<8xi32> into i32
    %bits = scf.for %i = %end to %hi step %c1 iter_args(%acc = %f) -> (i32) : i64 {
      %a = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %p = llvm.load %a : !llvm.ptr -> i32
      %q = arith.shrui %p, %s8 : i32
      %r = arith.xori %q, %alpha : i32
      %diff = arith.xori %p, %r : i32
      %next = arith.ori %acc, %diff : i32
      scf.yield %next : i32
    }
    %ab = arith.andi %bits, %alpha : i32
    %cb = arith.andi %bits, %rgb : i32
    %trans = arith.cmpi ne, %ab, %c0 : i32
    %colour = arith.cmpi ne, %cb, %c0 : i32
    %t = arith.extui %trans : i1 to i64
    %cz = arith.extui %colour : i1 to i64
    %cs = arith.shli %cz, %c1 : i64
    %flags = arith.ori %t, %cs : i64
    return %flags : i64
  }

  // Colour type of the rule above: the OR of scan_bits over chunks of
  // 16 Ki pixels as a parallel reduction.
  func.func @png_colour_type(%px: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %chunk = arith.constant 16384 : i64
    %chunk1 = arith.constant 16383 : i64
    %c3 = arith.constant 3 : i64
    %end = arith.minui %chunk, %n : i64
    %first = func.call @scan_bits(%px, %c0, %end) : (!llvm.ptr, i64, i64) -> i64
    %rgba = arith.cmpi eq, %first, %c3 : i64
    %small = arith.cmpi eq, %end, %n : i64
    %done = arith.ori %rgba, %small : i1
    cf.cond_br %done, ^type(%first : i64), ^more
  ^more:
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    %rest = work.parallel_reduce ori %c1 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      %v = func.call @scan_bits(%px, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
      work.reduce_yield %v
    }
    %all = arith.ori %first, %rest : i64
    cf.br ^type(%all : i64)
  ^type(%f: i64):
    %opq_grey = arith.cmpi eq, %f, %c0 : i64
    %grey_a = arith.cmpi eq, %f, %c1 : i64
    %opq_col = arith.cmpi eq, %f, %c2 : i64
    %t0 = arith.select %opq_col, %c2, %c6 : i64
    %t1 = arith.select %grey_a, %c4, %t0 : i64
    %t2 = arith.select %opq_grey, %c0, %t1 : i64
    return %t2 : i64
  }

  // The mARK segment count for an image of h rows and rawn filtered
  // bytes (header): one segment per PNG_SEG_BYTES, fewer than h.
  func.func @png_seg_count(%rawn: i64, %h: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %segb = layout.constant @PNG_SEG_BYTES
    %q = arith.divui %rawn, %segb : i64
    %hm1 = arith.subi %h, %c1 : i64
    %m = arith.minui %q, %hm1 : i64
    %s = arith.maxsi %m, %c1 : i64
    return %s : i64
  }


  func.func @png_encode(%px: !llvm.ptr, %w: i64, %h: i64, %level: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c18 = arith.constant 18 : i64
    %c33 = arith.constant 33 : i64
    %c57 = arith.constant 57 : i64
    %c64 = arith.constant 64 : i64
    %c11 = arith.constant 11 : i64
    %maxdim = arith.constant 2147483647 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w0 = arith.cmpi eq, %w, %c0 : i64
    %h0 = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %maxdim : i64
    %hb = arith.cmpi ugt, %h, %maxdim : i64
    %lb = arith.cmpi ugt, %level, %c9 : i64
    %b0 = arith.ori %w0, %h0 : i1
    %b1 = arith.ori %wb, %hb : i1
    %b2 = arith.ori %b0, %b1 : i1
    %bad = arith.ori %b2, %lb : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^small
  ^small:
    %short = arith.cmpi ult, %cap, %c57 : i64
    cf.cond_br %short, ^ret(%enospc : i64), ^scan
  ^scan:
    %n = arith.muli %w, %h : i64
    %ct = func.call @png_colour_type(%px, %n) : (!llvm.ptr, i64) -> i64
    %bpp = func.call @png_bpp(%ct) : (i64) -> i64
    %rowb = arith.muli %w, %bpp : i64
    %stride = arith.addi %rowb, %c1 : i64
    %rawn = arith.muli %stride, %h : i64
    %nseg = func.call @png_seg_count(%rawn, %h) : (i64, i64) -> i64
    %ssz = layout.size @png_idat
    %sb = arith.muli %nseg, %ssz : i64
    %zc = func.call @compressed_offset(%rawn, %nseg) : (i64, i64) -> i64
    %zcap = arith.addi %zc, %c6 : i64
    %size = arith.addi %sb, %zcap : i64
    %segs = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %segs, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^compress
  ^compress:
    %z = llvm.getelementptr %segs[%sb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nlast = arith.subi %nseg, %c1 : i64
    %space = func.call @row_space(%rowb) : (i64) -> i64
    %err = work.parallel_reduce ori %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      %y0 = llvm.call @png_mark_row(%h, %nseg, %k) : (i64, i64, i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      %y1 = llvm.call @png_mark_row(%h, %nseg, %k1) : (i64, i64, i64) -> i64
      %rows = arith.subi %y1, %y0 : i64
      %m = arith.muli %rows, %stride : i64
      %bytes = arith.addi %m, %space : i64
      %raw = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %missing = llvm.icmp "eq" %raw, %null : !llvm.ptr
      %rc = scf.if %missing -> (i64) {
        scf.yield %enomem : i64
      } else {
        %scratch = llvm.getelementptr %raw[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %len = func.call @filter_into(%px, %w, %y0, %y1, %bpp, %raw, %k, %scratch) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %start = arith.muli %y0, %stride : i64
        %base = func.call @compressed_offset(%start, %k) : (i64, i64) -> i64
        %after = arith.cmpi ne, %k, %c0 : i64
        %c2 = arith.constant 2 : i64
        %skip = arith.select %after, %c2, %c0 : i64
        %off = arith.addi %base, %skip : i64
        %dst = llvm.getelementptr %z[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %over = arith.shrui %m, %c11 : i64
        %bound = arith.addi %m, %over : i64
        %cap1 = arith.addi %bound, %c64 : i64
        %sp = func.call @seg_at(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %r = func.call @png_deflate(%sp, %raw, %len, %dst, %cap1, %level, %k, %nlast) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        llvm.call @free(%raw) : (!llvm.ptr) -> ()
        scf.yield %r : i64
      }
      work.reduce_yield %rc
    }
    %ok = arith.cmpi eq, %err, %c0 : i64
    cf.cond_br %ok, ^size, ^free(%enomem : i64)
  ^size:
    %marked = arith.cmpi ugt, %nseg, %c1 : i64
    %mark = arith.select %marked, %c18, %c0 : i64
    %head = arith.addi %c33, %mark : i64
    %scan:2 = scf.for %k = %c0 to %nseg step %c1 iter_args(%pos = %head, %ad = %c1) -> (i64, i64) : i64 {
      %sp = func.call @seg_at(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %next = func.call @png_join(%sp, %ad, %k, %nlast) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %pos, %sp, @png_idat::@at : i64, !llvm.ptr
      %len = layout.load %sp, @png_idat::@len : !llvm.ptr -> i64
      %data = arith.addi %pos, %c12 : i64
      %end = arith.addi %data, %len : i64
      scf.yield %end, %next : i64, i64
    }
    %total = arith.addi %scan#0, %c12 : i64
    %fits = arith.cmpi ule, %total, %cap : i64
    cf.cond_br %fits, ^write, ^free(%enospc : i64)
  ^write:
    %hlen = func.call @png_head(%out, %w, %h, %ct, %nseg) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      %sp = func.call @seg_at(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %at = layout.load %sp, @png_idat::@at : !llvm.ptr -> i64
      %nx = func.call @png_place(%out, %at, %sp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      work.parallel_yield
    }
    %fin = func.call @png_end(%out, %scan#0) : (!llvm.ptr, i64) -> i64
    cf.br ^free(%fin : i64)
  ^free(%res: i64):
    llvm.call @free(%segs) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @compressed_offset(%m: i64, %k: i64) -> i64 {
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %q = arith.shrui %m, %c11 : i64
    %pad = arith.muli %k, %c64 : i64
    %s = arith.addi %m, %q : i64
    %off = arith.addi %s, %pad : i64
    return %off : i64
  }

  func.func private @seg_at(%segs: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %sz = layout.size @png_idat
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @png_deflate(%sp: !llvm.ptr, %raw: !llvm.ptr, %n: i64, %dst: !llvm.ptr, %cap: i64, %level: i64, %k: i64, %nlast: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %one = arith.constant 1 : i32
    %first = arith.cmpi eq, %k, %c0 : i64
    %last = arith.cmpi eq, %k, %nlast : i64
    %final = arith.extui %last : i1 to i64
    %skip = arith.select %first, %c2, %c0 : i64
    %body = llvm.getelementptr %dst[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ad = llvm.call @adler32(%one, %raw, %n) : (i32, !llvm.ptr, i64) -> i32
    %clen = llvm.call @deflate_encode(%body, %cap, %raw, %n, %level, %final) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %bad = arith.cmpi slt, %clen, %c0 : i64
    cf.cond_br %bad, ^fail, ^finish
  ^fail:
    %enomem = arith.constant -12 : i64
    return %enomem : i64
  ^finish:
    scf.if %first {
      %zh = llvm.call @zlib_header(%level) : (i64) -> i64
      %hi = arith.shrui %zh, %c8 : i64
      %c1 = arith.constant 1 : i64
      func.call @st8(%dst, %c0, %hi) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%dst, %c1, %zh) : (!llvm.ptr, i64, i64) -> ()
    }
    %len = arith.addi %clen, %skip : i64
    %crc = func.call @png_idat_crc(%dst, %len) : (!llvm.ptr, i64) -> i32
    layout.store %dst, %sp, @png_idat::@data : !llvm.ptr, !llvm.ptr
    layout.store %len, %sp, @png_idat::@len : i64, !llvm.ptr
    layout.store %n, %sp, @png_idat::@raw : i64, !llvm.ptr
    layout.store %ad, %sp, @png_idat::@adler : i32, !llvm.ptr
    layout.store %crc, %sp, @png_idat::@crc : i32, !llvm.ptr
    return %c0 : i64
  }

  func.func @png_join(%sp: !llvm.ptr, %ad: i64, %k: i64, %nlast: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %part = layout.load %sp, @png_idat::@adler : !llvm.ptr -> i32
    %first = arith.cmpi eq, %k, %c0 : i64
    %next = scf.if %first -> (i32) {
      scf.yield %part : i32
    } else {
      %prev = arith.trunci %ad : i64 to i32
      %n = layout.load %sp, @png_idat::@raw : !llvm.ptr -> i64
      %comb = llvm.call @adler32_combine(%prev, %part, %n) : (i32, i32, i64) -> i32
      scf.yield %comb : i32
    }
    %sum = arith.extui %next : i32 to i64
    %last = arith.cmpi eq, %k, %nlast : i64
    scf.if %last {
      %data = layout.load %sp, @png_idat::@data : !llvm.ptr -> !llvm.ptr
      %len = layout.load %sp, @png_idat::@len : !llvm.ptr -> i64
      %crc = layout.load %sp, @png_idat::@crc : !llvm.ptr -> i32
      %tail = llvm.getelementptr %data[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%tail, %sum) : (!llvm.ptr, i64) -> ()
      %full = algo.crc crc32 %crc, %tail, %c4
      %n4 = arith.addi %len, %c4 : i64
      layout.store %n4, %sp, @png_idat::@len : i64, !llvm.ptr
      layout.store %full, %sp, @png_idat::@crc : i32, !llvm.ptr
    }
    return %sum : i64
  }

  func.func @png_place(%out: !llvm.ptr, %at: i64, %sp: !llvm.ptr) -> i64 {
    %data = layout.load %sp, @png_idat::@data : !llvm.ptr -> !llvm.ptr
    %len = layout.load %sp, @png_idat::@len : !llvm.ptr -> i64
    %crc = layout.load %sp, @png_idat::@crc : !llvm.ptr -> i32
    %next = func.call @png_idat_put(%out, %at, %data, %len, %crc) : (!llvm.ptr, i64, !llvm.ptr, i64, i32) -> i64
    return %next : i64
  }

  // Signature and IHDR (8-bit samples of colour type ct, compression and
  // filter method 0, not interlaced) at out[0, 33).
  func.func private @put_head(%out: !llvm.ptr, %w: i64, %h: i64, %ct: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %sig = llvm.mlir.addressof @sig : !llvm.ptr
    %u1 = llvm.call @memcpy(%out, %sig, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tihdr = llvm.mlir.addressof @t_ihdr : !llvm.ptr
    func.call @chunk_head(%out, %c8, %c13, %tihdr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    func.call @be32_at(%out, %c16, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @be32_at(%out, %c20, %h) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%out, %c24, %c8) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%out, %c25, %ct) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%out, %c26, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%out, %c27, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%out, %c28, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @chunk_crc(%out, %c8, %c13) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // mARK at out[at, at + 18): segmentation method 0 (equal heights),
  // type 1 (segment k is IDAT k, no offsets), nseg segments.
  func.func private @put_mark(%out: !llvm.ptr, %at: i64, %nseg: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %tmark = llvm.mlir.addressof @t_mark : !llvm.ptr
    func.call @chunk_head(%out, %at, %c6, %tmark) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %d0 = arith.addi %at, %c8 : i64
    %d1 = arith.addi %at, %c9 : i64
    %d2 = arith.addi %at, %c10 : i64
    func.call @st8(%out, %d0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%out, %d1, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @be32_at(%out, %d2, %nseg) : (!llvm.ptr, i64, i64) -> ()
    func.call @chunk_crc(%out, %at, %c6) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Bytes per pixel of colour type ct (0 grey, 2 RGB, 4 grey + alpha,
  // 6 RGBA).
  func.func @png_bpp(%ct: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %isg = arith.cmpi eq, %ct, %c0 : i64
    %isga = arith.cmpi eq, %ct, %c4 : i64
    %isrgb = arith.cmpi eq, %ct, %c2 : i64
    %bp0 = arith.select %isrgb, %c3, %c4 : i64
    %bp1 = arith.select %isga, %c2, %bp0 : i64
    %bpp = arith.select %isg, %c1, %bp1 : i64
    return %bpp : i64
  }

  func.func private @row_space(%rowb: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %pad = arith.constant 32 : i64
    %pitch = arith.addi %rowb, %pad : i64
    %size = arith.muli %pitch, %c2 : i64
    return %size : i64
  }

  func.func private @filter_into(%px: !llvm.ptr, %w: i64, %y0: i64, %y1: i64, %bpp: i64, %raw: !llvm.ptr, %indep: i64, %scratch: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pad = arith.constant 32 : i64
    %z8 = arith.constant 0 : i8
    %rowb = arith.muli %w, %bpp : i64
    %stride = arith.addi %rowb, %c1 : i64
    %pitch = arith.addi %rowb, %pad : i64
    %other = llvm.getelementptr %scratch[%pitch] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memset"(%scratch, %z8, %pad) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%other, %z8, %pad) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %buf0 = llvm.getelementptr %scratch[%pad] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %buf1 = llvm.getelementptr %other[%pad] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %above = arith.cmpi ugt, %y0, %c0 : i64
    %dep = arith.cmpi eq, %indep, %c0 : i64
    %pack = arith.andi %above, %dep : i1
    scf.if %pack {
      %ya = arith.subi %y0, %c1 : i64
      func.call @pack_row(%px, %w, %ya, %bpp, %buf1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    } else {
      %u = llvm.call @memset(%buf1, %z8, %rowb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    %indb = arith.cmpi ne, %indep, %c0 : i64
    %pair:2 = scf.for %y = %y0 to %y1 step %c1 iter_args(%cur = %buf0, %prev = %buf1) -> (!llvm.ptr, !llvm.ptr) : i64 {
      func.call @pack_row(%px, %w, %y, %bpp, %cur) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      %ry = arith.subi %y, %y0 : i64
      %rs = arith.muli %ry, %stride : i64
      %rd0 = arith.addi %rs, %c1 : i64
      %dst = llvm.getelementptr %raw[%rd0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %first = arith.cmpi eq, %y, %y0 : i64
      %only01 = arith.andi %first, %indb : i1
      %best = scf.if %only01 -> (i64) {
        %none = llvm.call @png_filter_cost(%c0, %cur, %prev, %rowb, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %sub = llvm.call @png_filter_cost(%c1, %cur, %prev, %rowb, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %wins = arith.cmpi ult, %sub, %none : i64
        %type = arith.extui %wins : i1 to i64
        scf.yield %type : i64
      } else {
        %type = llvm.call @png_filter_pick(%cur, %prev, %rowb, %bpp) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %type : i64
      }
      llvm.call @png_filter(%best, %cur, %prev, %dst, %rowb, %bpp) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      func.call @st8(%raw, %rs, %best) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %prev, %cur : !llvm.ptr, !llvm.ptr
    }
    %rows = arith.subi %y1, %y0 : i64
    %bytes = arith.muli %rows, %stride : i64
    return %bytes : i64
  }

  func.func @png_filter_rows(%px: !llvm.ptr, %w: i64, %y0: i64, %y1: i64, %ct: i64, %raw: !llvm.ptr, %indep: i64) -> i64 {
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bpp = func.call @png_bpp(%ct) : (i64) -> i64
    %rowb = arith.muli %w, %bpp : i64
    %size = func.call @row_space(%rowb) : (i64) -> i64
    %scratch = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %scratch, %null : !llvm.ptr
    cf.cond_br %oom, ^fail, ^filter
  ^fail:
    return %enomem : i64
  ^filter:
    %bytes = func.call @filter_into(%px, %w, %y0, %y1, %bpp, %raw, %indep, %scratch) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    return %bytes : i64
  }

  func.func @png_head(%out: !llvm.ptr, %w: i64, %h: i64, %ct: i64, %nseg: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c33 = arith.constant 33 : i64
    %c51 = arith.constant 51 : i64
    func.call @put_head(%out, %w, %h, %ct) : (!llvm.ptr, i64, i64, i64) -> ()
    %marked = arith.cmpi ugt, %nseg, %c1 : i64
    scf.if %marked {
      func.call @put_mark(%out, %c33, %nseg) : (!llvm.ptr, i64, i64) -> ()
    }
    %n = arith.select %marked, %c51, %c33 : i64
    return %n : i64
  }

  func.func @png_idat_crc(%data: !llvm.ptr, %n: i64) -> i32 {
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i32
    %tidat = llvm.mlir.addressof @t_idat : !llvm.ptr
    %ct = algo.crc crc32 %z, %tidat, %c4
    %crc = algo.crc crc32 %ct, %data, %n
    return %crc : i32
  }

  func.func @png_idat_put(%out: !llvm.ptr, %at: i64, %data: !llvm.ptr, %n: i64, %crc: i32) -> i64 {
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %tidat = llvm.mlir.addressof @t_idat : !llvm.ptr
    func.call @chunk_head(%out, %at, %n, %tidat) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %d = arith.addi %at, %c8 : i64
    %dp = llvm.getelementptr %out[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%dp, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = arith.addi %d, %n : i64
    %cz = arith.extui %crc : i32 to i64
    func.call @be32_at(%out, %e, %cz) : (!llvm.ptr, i64, i64) -> ()
    %a0 = arith.addi %at, %c12 : i64
    %next = arith.addi %a0, %n : i64
    return %next : i64
  }

  func.func @png_end(%out: !llvm.ptr, %at: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %tiend = llvm.mlir.addressof @t_iend : !llvm.ptr
    func.call @chunk_head(%out, %at, %c0, %tiend) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    func.call @chunk_crc(%out, %at, %c0) : (!llvm.ptr, i64, i64) -> ()
    %next = arith.addi %at, %c12 : i64
    return %next : i64
  }

}
