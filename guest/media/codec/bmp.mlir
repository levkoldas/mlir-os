// Windows BMP images (BITMAPFILEHEADER + BITMAPINFOHEADER and its V4/V5
// extensions; Microsoft "Bitmap Storage" and BI_RLE8 "Bitmap Compression").
//
// bmp_parse(buf, len, info) validates the headers and writes info, 8 x i64:
//   [0] width  [1] height (absolute)  [2] bits per pixel  [3] pixel data offset
//   [4] biSizeImage  [5] compression  [6] 1 if rows are stored top-down
//   [7] palette entries (8-bit images; 0 otherwise)
// Accepted: 1 plane; 24 or 32 bpp BI_RGB; 16 bpp BI_RGB (X1R5G5B5) or
// BI_BITFIELDS with the R5G6B5 or X1R5G5B5 masks (at file offset 54: after a
// 40-byte BITMAPINFOHEADER, or inside a V2..V5 header), expanded by
// rgb565_to_rgba / rgb555_to_rgba (media/codec/rgb565.mlir); 32 bpp
// BI_BITFIELDS with BGRA masks (R 0x00FF0000, G 0x0000FF00, B 0x000000FF and
// alpha 0xFF000000 in a V3..V5 header, as bmp_encode writes), the only
// layout whose alpha is kept; 8 bpp BI_RGB or
// BI_RLE8 (bottom-up) with a palette of biClrUsed (or 256) BGRx entries
// before the pixel data; width and height at most 32768.  All pixel data
// must lie in the buffer.  Returns 0 or -1.
//
// bmp_decode(buf, len, out, cap) decodes to top-down RGBA8 (alpha 255) in
// out (cap bytes) and returns the pixel count, or -1 when the file is
// malformed, a palette index is out of range, or out is too small.
//
// bmp_rle8_decode(src, n, width, height, out, cap) expands a BI_RLE8 stream
// into width*height palette indices in stored (bottom-up) row order: encoded
// runs, absolute runs (padded to 16 bits), end-of-line (00 00), delta
// (00 02 dx dy) and end-of-bitmap (00 01); the stream may also simply end.
// Pixels the stream skips are index 0.  Runs crossing the row end or writes
// below the last row are errors.  Returns width*height or -1.
//
// Every function is O(pixels + input bytes) time and O(1) extra space.
// Uncompressed images decode as one work.parallel_reduce over rows (each
// row reads its own stored row and writes its own output row; the reduce
// sums bad palette indices): O(pixels) work, O(pixels / P + w) span.  RLE8
// stays sequential: the stream has no row index (runs, deltas and
// end-of-line codes position each run after the previous one), and its
// indices are expanded in place: they go to the last quarter of out and are
// widened front to back (pixel i reads index i before overwriting it,
// which a concurrent chunk could not guarantee); the row flip that follows
// is a work.parallel_for over row pairs.
// Measured: see view.mlir @finish_px (test_view_over_black decodes a
// 2048x2048 BMP through image_decode).
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @rgb565_to_rgba(i16) -> i64
  llvm.func @rgb555_to_rgba(i16) -> i64

  // Unsigned little-endian load of n <= 8 bytes at p + off.
  func.func private @ld_le(%p: !llvm.ptr, %off: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %v = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.addi %off, %i : i64
      %bp = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %bz = arith.extui %b : i8 to i64
      %sh = arith.muli %i, %c8 : i64
      %bs = arith.shli %bz, %sh : i64
      %r = arith.ori %acc, %bs : i64
      scf.yield %r : i64
    }
    return %v : i64
  }

  func.func private @ld8(%p: !llvm.ptr, %off: i64) -> i64 {
    %bp = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %bp : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  func.func private @st8(%p: !llvm.ptr, %off: i64, %v: i64) {
    %b = arith.trunci %v : i64 to i8
    %bp = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %bp : i8, !llvm.ptr
    return
  }

  func.func private @info_set(%info: !llvm.ptr, %k: i64, %v: i64) {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  func.func private @info_get(%info: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // BI_BITFIELDS masks at offset 54: 1 for R5G6B5, 0 for X1R5G5B5, -1 for
  // any other layout.
  func.func private @bitfield_kind(%buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c4 = arith.constant 4 : i64
    %c54 = arith.constant 54 : i64
    %c58 = arith.constant 58 : i64
    %c62 = arith.constant 62 : i64
    %r5 = arith.constant 63488 : i64
    %g6 = arith.constant 2016 : i64
    %r5x = arith.constant 31744 : i64
    %g5 = arith.constant 992 : i64
    %b5 = arith.constant 31 : i64
    %rm = func.call @ld_le(%buf, %c54, %c4) : (!llvm.ptr, i64, i64) -> i64
    %gm = func.call @ld_le(%buf, %c58, %c4) : (!llvm.ptr, i64, i64) -> i64
    %bm = func.call @ld_le(%buf, %c62, %c4) : (!llvm.ptr, i64, i64) -> i64
    %b_ok = arith.cmpi eq, %bm, %b5 : i64
    %r565 = arith.cmpi eq, %rm, %r5 : i64
    %g565 = arith.cmpi eq, %gm, %g6 : i64
    %r555 = arith.cmpi eq, %rm, %r5x : i64
    %g555 = arith.cmpi eq, %gm, %g5 : i64
    %k565a = arith.andi %r565, %g565 : i1
    %k565 = arith.andi %k565a, %b_ok : i1
    %k555a = arith.andi %r555, %g555 : i1
    %k555 = arith.andi %k555a, %b_ok : i1
    %v555 = arith.select %k555, %c0, %cm1 : i64
    %v = arith.select %k565, %c1, %v555 : i64
    return %v : i64
  }

  // BI_BITFIELDS masks at offset 54 are 32-bit BGRA with the alpha mask at
  // 66 (a header of at least 56 bytes).
  func.func private @bitfield_bgra(%buf: !llvm.ptr, %len: i64, %hsz: i64) -> i1 {
    %c4 = arith.constant 4 : i64
    %c54 = arith.constant 54 : i64
    %c56 = arith.constant 56 : i64
    %c58 = arith.constant 58 : i64
    %c62 = arith.constant 62 : i64
    %c66 = arith.constant 66 : i64
    %c70 = arith.constant 70 : i64
    %rm = arith.constant 16711680 : i64
    %gm = arith.constant 65280 : i64
    %bm = arith.constant 255 : i64
    %am = arith.constant 4278190080 : i64
    %big = arith.cmpi uge, %hsz, %c56 : i64
    %fits = arith.cmpi uge, %len, %c70 : i64
    %ok = arith.andi %big, %fits : i1
    %r = scf.if %ok -> (i1) {
      %r0 = func.call @ld_le(%buf, %c54, %c4) : (!llvm.ptr, i64, i64) -> i64
      %g0 = func.call @ld_le(%buf, %c58, %c4) : (!llvm.ptr, i64, i64) -> i64
      %b0 = func.call @ld_le(%buf, %c62, %c4) : (!llvm.ptr, i64, i64) -> i64
      %a0 = func.call @ld_le(%buf, %c66, %c4) : (!llvm.ptr, i64, i64) -> i64
      %e0 = arith.cmpi eq, %r0, %rm : i64
      %e1 = arith.cmpi eq, %g0, %gm : i64
      %e2 = arith.cmpi eq, %b0, %bm : i64
      %e3 = arith.cmpi eq, %a0, %am : i64
      %x0 = arith.andi %e0, %e1 : i1
      %x1 = arith.andi %e2, %e3 : i1
      %x = arith.andi %x0, %x1 : i1
      scf.yield %x : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Bytes per stored row of `bpp`-bit pixels, padded to 4 bytes.
  func.func private @stride(%w: i64, %bpp: i64) -> i64 {
    %c31 = arith.constant 31 : i64
    %c5 = arith.constant 5 : i64
    %c2 = arith.constant 2 : i64
    %bitsrow = arith.muli %w, %bpp : i64
    %r = arith.addi %bitsrow, %c31 : i64
    %words = arith.shrui %r, %c5 : i64
    %bytes = arith.shli %words, %c2 : i64
    return %bytes : i64
  }

  func.func @bmp_parse(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c54 = arith.constant 54 : i64
    %cm1 = arith.constant -1 : i64
    %enough = arith.cmpi uge, %len, %c54 : i64
    %r = scf.if %enough -> (i64) {
      %c3 = arith.constant 3 : i64
      %c5 = arith.constant 5 : i64
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c10 = arith.constant 10 : i64
      %c14 = arith.constant 14 : i64
      %c16 = arith.constant 16 : i64
      %c18 = arith.constant 18 : i64
      %c22 = arith.constant 22 : i64
      %c24 = arith.constant 24 : i64
      %c26 = arith.constant 26 : i64
      %c28 = arith.constant 28 : i64
      %c30 = arith.constant 30 : i64
      %c32 = arith.constant 32 : i64
      %c34 = arith.constant 34 : i64
      %c40 = arith.constant 40 : i64
      %c46 = arith.constant 46 : i64
      %c256 = arith.constant 256 : i64
      %c32768 = arith.constant 32768 : i64
      %magic = func.call @ld_le(%buf, %c0, %c2) : (!llvm.ptr, i64, i64) -> i64
      %bm = arith.constant 19778 : i64
      %off = func.call @ld_le(%buf, %c10, %c4) : (!llvm.ptr, i64, i64) -> i64
      %hsz = func.call @ld_le(%buf, %c14, %c4) : (!llvm.ptr, i64, i64) -> i64
      %wraw = func.call @ld_le(%buf, %c18, %c4) : (!llvm.ptr, i64, i64) -> i64
      %hraw = func.call @ld_le(%buf, %c22, %c4) : (!llvm.ptr, i64, i64) -> i64
      %planes = func.call @ld_le(%buf, %c26, %c2) : (!llvm.ptr, i64, i64) -> i64
      %bpp = func.call @ld_le(%buf, %c28, %c2) : (!llvm.ptr, i64, i64) -> i64
      %comp = func.call @ld_le(%buf, %c30, %c4) : (!llvm.ptr, i64, i64) -> i64
      %isz = func.call @ld_le(%buf, %c34, %c4) : (!llvm.ptr, i64, i64) -> i64
      %used = func.call @ld_le(%buf, %c46, %c4) : (!llvm.ptr, i64, i64) -> i64
      %w32 = arith.trunci %wraw : i64 to i32
      %w = arith.extsi %w32 : i32 to i64
      %h32 = arith.trunci %hraw : i64 to i32
      %hs = arith.extsi %h32 : i32 to i64
      %down = arith.cmpi slt, %hs, %c0 : i64
      %hneg = arith.subi %c0, %hs : i64
      %h = arith.select %down, %hneg, %hs : i64
      %is8 = arith.cmpi eq, %bpp, %c8 : i64
      %is16 = arith.cmpi eq, %bpp, %c16 : i64
      %is24 = arith.cmpi eq, %bpp, %c24 : i64
      %is32 = arith.cmpi eq, %bpp, %c32 : i64
      %wide = arith.ori %is24, %is32 : i1
      %rgb = arith.cmpi eq, %comp, %c0 : i64
      %rle = arith.cmpi eq, %comp, %c1 : i64
      %rle8 = arith.andi %rle, %is8 : i1
      %up = arith.xori %down, %true : i1
      %rle8up = arith.andi %rle8, %up : i1
      %anybpp0 = arith.ori %is8, %wide : i1
      %anybpp = arith.ori %anybpp0, %is16 : i1
      %rgbok = arith.andi %rgb, %anybpp : i1
      // BI_BITFIELDS: 16-bit R5G6B5 or X1R5G5B5 masks at offset 54.
      %c3b = arith.constant 3 : i64
      %bf = arith.cmpi eq, %comp, %c3b : i64
      %c66 = arith.constant 66 : i64
      %maskin = arith.cmpi uge, %len, %c66 : i64
      %bfm = scf.if %maskin -> (i1) {
        %m = func.call @bitfield_kind(%buf) : (!llvm.ptr) -> i64
        %known = arith.cmpi sge, %m, %c0 : i64
        scf.yield %known : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %bf16a = arith.andi %bf, %is16 : i1
      %bf16 = arith.andi %bf16a, %bfm : i1
      %bgra = func.call @bitfield_bgra(%buf, %len, %hsz) : (!llvm.ptr, i64, i64) -> i1
      %bf32a = arith.andi %bf, %is32 : i1
      %bf32 = arith.andi %bf32a, %bgra : i1
      %coding0 = arith.ori %rgbok, %rle8up : i1
      %coding1 = arith.ori %coding0, %bf16 : i1
      %coding = arith.ori %coding1, %bf32 : i1
      %nopal = arith.cmpi eq, %used, %c0 : i64
      %pal8 = arith.select %nopal, %c256, %used : i64
      %pal = arith.select %is8, %pal8, %c0 : i64
      // A 40-byte header is followed by the three BI_BITFIELDS masks.
      %h40 = arith.cmpi eq, %hsz, %c40 : i64
      %maskafter = arith.andi %bf, %h40 : i1
      %c12m = arith.constant 12 : i64
      %maskbytes = arith.select %maskafter, %c12m, %c0 : i64
      %palend00 = arith.addi %c14, %hsz : i64
      %palend0 = arith.addi %palend00, %maskbytes : i64
      %palbytes = arith.muli %pal, %c4 : i64
      %palend = arith.addi %palend0, %palbytes : i64
      %k0 = arith.cmpi eq, %magic, %bm : i64
      %k1 = arith.cmpi uge, %hsz, %c40 : i64
      %k2 = arith.cmpi ule, %palend0, %len : i64
      %k3 = arith.cmpi eq, %planes, %c1 : i64
      %k4 = arith.cmpi sgt, %w, %c0 : i64
      %k5 = arith.cmpi sle, %w, %c32768 : i64
      %k6 = arith.cmpi ne, %h, %c0 : i64
      %k7 = arith.cmpi sle, %h, %c32768 : i64
      %k8 = arith.cmpi ule, %pal, %c256 : i64
      %k9 = arith.cmpi uge, %off, %palend : i64
      %k10 = arith.cmpi ule, %off, %len : i64
      %a0 = arith.andi %k0, %k1 : i1
      %a1 = arith.andi %a0, %k2 : i1
      %a2 = arith.andi %a1, %k3 : i1
      %a3 = arith.andi %a2, %k4 : i1
      %a4 = arith.andi %a3, %k5 : i1
      %a5 = arith.andi %a4, %k6 : i1
      %a6 = arith.andi %a5, %k7 : i1
      %a7 = arith.andi %a6, %k8 : i1
      %a8 = arith.andi %a7, %k9 : i1
      %a9 = arith.andi %a8, %k10 : i1
      %hdrok = arith.andi %a9, %coding : i1
      %rowb = func.call @stride(%w, %bpp) : (i64, i64) -> i64
      %rawsz = arith.muli %rowb, %h : i64
      %need = arith.select %rle8, %isz, %rawsz : i64
      %avail = arith.subi %len, %off : i64
      %fits = arith.cmpi ule, %need, %avail : i64
      %all = arith.andi %hdrok, %fits : i1
      %res = scf.if %all -> (i64) {
        %td = arith.extui %down : i1 to i64
        func.call @info_set(%info, %c0, %w) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c2, %bpp) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c3, %off) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c4, %isz) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c5, %comp) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c6, %td) : (!llvm.ptr, i64, i64) -> ()
        func.call @info_set(%info, %c7, %pal) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @bmp_rle8_decode(%src: !llvm.ptr, %n: i64, %w: i64, %h: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %pixels = arith.muli %w, %h : i64
    %fits = arith.cmpi ule, %pixels, %cap : i64
    %r = scf.if %fits -> (i64) {
      %clr = llvm.call @memset(%out, %z8, %pixels) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      // state: 0 decoding, 1 end of bitmap, 2 error.
      %s:4 = scf.while (%p = %c0, %x = %c0, %y = %c0, %st = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
        %live = arith.cmpi eq, %st, %c0 : i64
        %p2 = arith.addi %p, %c2 : i64
        %more = arith.cmpi ule, %p2, %n : i64
        %go = arith.andi %live, %more : i1
        scf.condition(%go) %p, %x, %y, %st : i64, i64, i64, i64
      } do {
      ^bb0(%p: i64, %x: i64, %y: i64, %st: i64):
        %a = func.call @ld8(%src, %p) : (!llvm.ptr, i64) -> i64
        %p1 = arith.addi %p, %c1 : i64
        %b = func.call @ld8(%src, %p1) : (!llvm.ptr, i64) -> i64
        %pb = arith.addi %p, %c2 : i64
        %rowok = arith.cmpi ult, %y, %h : i64
        %encoded = arith.cmpi ne, %a, %c0 : i64
        %nx:4 = scf.if %encoded -> (i64, i64, i64, i64) {
          %xe = arith.addi %x, %a : i64
          %inrow = arith.cmpi ule, %xe, %w : i64
          %ok = arith.andi %inrow, %rowok : i1
          %st1 = scf.if %ok -> (i64) {
            %row = arith.muli %y, %w : i64
            %at = arith.addi %row, %x : i64
            %dp = llvm.getelementptr %out[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %v8 = arith.trunci %b : i64 to i8
            %f = llvm.call @memset(%dp, %v8, %a) : (!llvm.ptr, i8, i64) -> !llvm.ptr
            scf.yield %c0 : i64
          } else {
            scf.yield %c2 : i64
          }
          scf.yield %pb, %xe, %y, %st1 : i64, i64, i64, i64
        } else {
          %eol = arith.cmpi eq, %b, %c0 : i64
          %e:4 = scf.if %eol -> (i64, i64, i64, i64) {
            %y1 = arith.addi %y, %c1 : i64
            scf.yield %pb, %c0, %y1, %c0 : i64, i64, i64, i64
          } else {
            %eob = arith.cmpi eq, %b, %c1 : i64
            %f:4 = scf.if %eob -> (i64, i64, i64, i64) {
              scf.yield %pb, %x, %y, %c1 : i64, i64, i64, i64
            } else {
              %delta = arith.cmpi eq, %b, %c2 : i64
              %g:4 = scf.if %delta -> (i64, i64, i64, i64) {
                %p4 = arith.addi %p, %c4 : i64
                %have = arith.cmpi ule, %p4, %n : i64
                %d:4 = scf.if %have -> (i64, i64, i64, i64) {
                  %dx = func.call @ld8(%src, %pb) : (!llvm.ptr, i64) -> i64
                  %p3 = arith.addi %p, %c3 : i64
                  %dy = func.call @ld8(%src, %p3) : (!llvm.ptr, i64) -> i64
                  %x2 = arith.addi %x, %dx : i64
                  %y2 = arith.addi %y, %dy : i64
                  %xin = arith.cmpi ule, %x2, %w : i64
                  %st2 = arith.select %xin, %c0, %c2 : i64
                  scf.yield %p4, %x2, %y2, %st2 : i64, i64, i64, i64
                } else {
                  scf.yield %p, %x, %y, %c2 : i64, i64, i64, i64
                }
                scf.yield %d#0, %d#1, %d#2, %d#3 : i64, i64, i64, i64
              } else {
                // Absolute run of b >= 3 literal indices, padded to 16 bits.
                %lit = arith.addi %pb, %b : i64
                %odd = arith.andi %b, %c1 : i64
                %pn = arith.addi %lit, %odd : i64
                %have = arith.cmpi ule, %lit, %n : i64
                %xe = arith.addi %x, %b : i64
                %inrow = arith.cmpi ule, %xe, %w : i64
                %o0 = arith.andi %have, %inrow : i1
                %ok = arith.andi %o0, %rowok : i1
                %st3 = scf.if %ok -> (i64) {
                  %row = arith.muli %y, %w : i64
                  %at = arith.addi %row, %x : i64
                  scf.for %i = %c0 to %b step %c1 : i64 {
                    %si = arith.addi %pb, %i : i64
                    %v = func.call @ld8(%src, %si) : (!llvm.ptr, i64) -> i64
                    %di = arith.addi %at, %i : i64
                    func.call @st8(%out, %di, %v) : (!llvm.ptr, i64, i64) -> ()
                  }
                  scf.yield %c0 : i64
                } else {
                  scf.yield %c2 : i64
                }
                scf.yield %pn, %xe, %y, %st3 : i64, i64, i64, i64
              }
              scf.yield %g#0, %g#1, %g#2, %g#3 : i64, i64, i64, i64
            }
            scf.yield %f#0, %f#1, %f#2, %f#3 : i64, i64, i64, i64
          }
          scf.yield %e#0, %e#1, %e#2, %e#3 : i64, i64, i64, i64
        }
        scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
      }
      %bad = arith.cmpi eq, %s#3, %c2 : i64
      %res = arith.select %bad, %cm1, %pixels : i64
      scf.yield %res : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // The RGBA8 word (bytes R G B 255) of the B G R bytes at p + off.
  func.func private @bgr_word(%p: !llvm.ptr, %off: i64) -> i32 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s8 = arith.constant 8 : i32
    %s16 = arith.constant 16 : i32
    %opaque = arith.constant -16777216 : i32
    %bl = func.call @ld8(%p, %off) : (!llvm.ptr, i64) -> i64
    %o1 = arith.addi %off, %c1 : i64
    %gr = func.call @ld8(%p, %o1) : (!llvm.ptr, i64) -> i64
    %o2 = arith.addi %off, %c2 : i64
    %rd = func.call @ld8(%p, %o2) : (!llvm.ptr, i64) -> i64
    %b32 = arith.trunci %bl : i64 to i32
    %g32 = arith.trunci %gr : i64 to i32
    %r32 = arith.trunci %rd : i64 to i32
    %gs = arith.shli %g32, %s8 : i32
    %bs = arith.shli %b32, %s16 : i32
    %rg = arith.ori %r32, %gs : i32
    %rgb = arith.ori %rg, %bs : i32
    %v = arith.ori %rgb, %opaque : i32
    return %v : i32
  }

  // Swaps RGBA rows so that stored bottom-up order becomes top-down.
  func.func private @flip_rows(%out: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %half = arith.shrui %h, %c1 : i64
    %rowb = arith.muli %w, %c4 : i64
    %hm1 = arith.subi %h, %c1 : i64
    // Row pairs are disjoint: one work.parallel_for over them.
    work.parallel_for %c0 to %half {
    ^bb0(%r: i64):
      %rb = arith.subi %hm1, %r : i64
      %ta = arith.muli %r, %w : i64
      %tb = arith.muli %rb, %w : i64
      scf.for %k = %c0 to %w step %c1 : i64 {
        %ia = arith.addi %ta, %k : i64
        %ib = arith.addi %tb, %k : i64
        %pa = llvm.getelementptr %out[%ia] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %out[%ib] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %va = llvm.load %pa : !llvm.ptr -> i32
        %vb = llvm.load %pb : !llvm.ptr -> i32
        llvm.store %vb, %pa : i32, !llvm.ptr
        llvm.store %va, %pb : i32, !llvm.ptr
      }
      work.parallel_yield
    }
    return
  }

  func.func @bmp_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %cm1 = arith.constant -1 : i64
    %info = llvm.alloca %one x !llvm.array<8 x i64> : (i32) -> !llvm.ptr
    %p = func.call @bmp_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %p, %c0 : i64
    %r = scf.if %pok -> (i64) {
      %w = func.call @info_get(%info, %c0) : (!llvm.ptr, i64) -> i64
      %h = func.call @info_get(%info, %c1) : (!llvm.ptr, i64) -> i64
      %bpp = func.call @info_get(%info, %c2) : (!llvm.ptr, i64) -> i64
      %off = func.call @info_get(%info, %c3) : (!llvm.ptr, i64) -> i64
      %isz = func.call @info_get(%info, %c4) : (!llvm.ptr, i64) -> i64
      %comp = func.call @info_get(%info, %c5) : (!llvm.ptr, i64) -> i64
      %down = func.call @info_get(%info, %c6) : (!llvm.ptr, i64) -> i64
      %pal = func.call @info_get(%info, %c7) : (!llvm.ptr, i64) -> i64
      %npix = arith.muli %w, %h : i64
      %obytes = arith.muli %npix, %c4 : i64
      %room = arith.cmpi ule, %obytes, %cap : i64
      %res = scf.if %room -> (i64) {
        %hsz = func.call @ld_le(%buf, %c14, %c4) : (!llvm.ptr, i64, i64) -> i64
        %palat = arith.addi %c14, %hsz : i64
        %isrle = arith.cmpi eq, %comp, %c1 : i64
        %dec = scf.if %isrle -> (i64) {
          // Indices into the last quarter of out, widened in place.
          %tailoff = arith.muli %npix, %c3 : i64
          %tail = llvm.getelementptr %out[%tailoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %src = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %n = func.call @bmp_rle8_decode(%src, %isz, %w, %h, %tail, %npix) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          %rok = arith.cmpi eq, %n, %npix : i64
          %bad = scf.if %rok -> (i64) {
            %errs = scf.for %i = %c0 to %npix step %c1 iter_args(%e = %c0) -> (i64) : i64 {
              %ti = arith.addi %tailoff, %i : i64
              %ix = func.call @ld8(%out, %ti) : (!llvm.ptr, i64) -> i64
              %inpal = arith.cmpi ult, %ix, %pal : i64
              scf.if %inpal {
                %ent = arith.muli %ix, %c4 : i64
                %eoff = arith.addi %palat, %ent : i64
                %pw = func.call @bgr_word(%buf, %eoff) : (!llvm.ptr, i64) -> i32
                %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %pw, %op : i32, !llvm.ptr
              }
              %e1 = arith.addi %e, %c1 : i64
              %en = arith.select %inpal, %e, %e1 : i64
              scf.yield %en : i64
            }
            scf.yield %errs : i64
          } else {
            scf.yield %c1 : i64
          }
          scf.yield %bad : i64
        } else {
          %rowb = func.call @stride(%w, %bpp) : (i64, i64) -> i64
          %is8 = arith.cmpi eq, %bpp, %c8 : i64
          %c3bf = arith.constant 3 : i64
          %isbf = arith.cmpi eq, %comp, %c3bf : i64
          %kind = scf.if %isbf -> (i64) {
            %k = func.call @bitfield_kind(%buf) : (!llvm.ptr) -> i64
            scf.yield %k : i64
          } else {
            scf.yield %c0 : i64
          }
          %is565 = arith.cmpi eq, %kind, %c1 : i64
          %c32 = arith.constant 32 : i64
          %is32 = arith.cmpi eq, %bpp, %c32 : i64
          %alpha = arith.andi %isbf, %is32 : i1
          %hm1 = arith.subi %h, %c1 : i64
          %isdown = arith.cmpi ne, %down, %c0 : i64
          // The palette as RGBA words once (8 bpp).
          %c256 = arith.constant 256 : i64
          %palw = llvm.alloca %c256 x i32 : (i64) -> !llvm.ptr
          scf.if %is8 {
            scf.for %k = %c0 to %pal step %c1 : i64 {
              %ent = arith.muli %k, %c4 : i64
              %eoff = arith.addi %palat, %ent : i64
              %pw = func.call @bgr_word(%buf, %eoff) : (!llvm.ptr, i64) -> i32
              %pp = llvm.getelementptr %palw[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              llvm.store %pw, %pp : i32, !llvm.ptr
            }
          }
          // Rows are independent: one work.parallel_reduce over them sums
          // the out-of-palette indices; one loop per pixel format.
          %errs = work.parallel_reduce addi %c0 to %h {
          ^bb0(%y: i64):
            %flip = arith.subi %hm1, %y : i64
            %srow = arith.select %isdown, %y, %flip : i64
            %rs = arith.muli %srow, %rowb : i64
            %rowat = arith.addi %off, %rs : i64
            %src = llvm.getelementptr %buf[%rowat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %yw = arith.muli %y, %w : i64
            %dst = llvm.getelementptr %out[%yw] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %bi = arith.index_cast %bpp : i64 to index
            %ey = scf.index_switch %bi -> i64
            case 8 {
              %e8 = scf.for %x = %c0 to %w step %c1 iter_args(%ex = %c0) -> (i64) : i64 {
                %ix = func.call @ld8(%src, %x) : (!llvm.ptr, i64) -> i64
                %inpal = arith.cmpi ult, %ix, %pal : i64
                %ixc = arith.select %inpal, %ix, %c0 : i64
                %pp = llvm.getelementptr %palw[%ixc] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pv = llvm.load %pp : !llvm.ptr -> i32
                scf.if %inpal {
                  %dp = llvm.getelementptr %dst[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  llvm.store %pv, %dp : i32, !llvm.ptr
                }
                %e1 = arith.addi %ex, %c1 : i64
                %ec = arith.select %inpal, %ex, %e1 : i64
                scf.yield %ec : i64
              }
              scf.yield %e8 : i64
            }
            case 16 {
              scf.for %x = %c0 to %w step %c1 : i64 {
                %xb = arith.muli %x, %c2 : i64
                %sp = llvm.getelementptr %src[%xb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %px16 = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i16
                %rgba = scf.if %is565 -> (i64) {
                  %v = llvm.call @rgb565_to_rgba(%px16) : (i16) -> i64
                  scf.yield %v : i64
                } else {
                  %v = llvm.call @rgb555_to_rgba(%px16) : (i16) -> i64
                  scf.yield %v : i64
                }
                // 0xRRGGBBAA to the bytes R G B A.
                %r32 = arith.trunci %rgba : i64 to i32
                %bs = llvm.intr.bswap(%r32) : (i32) -> i32
                %dp = llvm.getelementptr %dst[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %bs, %dp : i32, !llvm.ptr
              }
              scf.yield %c0 : i64
            }
            case 24 {
              scf.for %x = %c0 to %w step %c1 : i64 {
                %xb = arith.muli %x, %c3 : i64
                %v = func.call @bgr_word(%src, %xb) : (!llvm.ptr, i64) -> i32
                %dp = llvm.getelementptr %dst[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %v, %dp : i32, !llvm.ptr
              }
              scf.yield %c0 : i64
            }
            default {
              // 32 bpp B G R X|A: the word X R G B to A B G R bytes order.
              %s8 = arith.constant 8 : i32
              %s24 = arith.constant 24 : i32
              %opaque = arith.constant -16777216 : i32
              %rgbm = arith.constant 16777215 : i32
              scf.for %x = %c0 to %w step %c1 : i64 {
                %xb = arith.muli %x, %c4 : i64
                %sp = llvm.getelementptr %src[%xb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %wv = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i32
                %bs = llvm.intr.bswap(%wv) : (i32) -> i32
                %lo = arith.shrui %bs, %s8 : i32
                %hi = arith.shli %bs, %s24 : i32
                %rot = arith.ori %lo, %hi : i32
                %rgbx = arith.andi %rot, %rgbm : i32
                %ao = arith.ori %rgbx, %opaque : i32
                %v = arith.select %alpha, %rot, %ao : i32
                %dp = llvm.getelementptr %dst[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %v, %dp : i32, !llvm.ptr
              }
              scf.yield %c0 : i64
            }
            work.reduce_yield %ey
          }
          scf.yield %errs : i64
        }
        scf.if %isrle {
          func.call @flip_rows(%out, %w, %h) : (!llvm.ptr, i64, i64) -> ()
        }
        %clean = arith.cmpi eq, %dec, %c0 : i64
        %rv = arith.select %clean, %npix, %cm1 : i64
        scf.yield %rv : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
