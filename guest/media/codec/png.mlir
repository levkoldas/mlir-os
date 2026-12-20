// PNG decoder (W3C PNG Specification, 3rd ed.): every colour type and bit
// depth of table 11.1 (grayscale 1/2/4/8/16, truecolour 8/16, indexed
// 1/2/4/8, grayscale+alpha 8/16, truecolour+alpha 8/16), PLTE, tRNS
// (palette alpha, grayscale and truecolour colour keys), Adam7 interlacing
// (8.2), the image data split over any number of IDAT chunks (11.2.4),
// CRC-32 checking of every chunk (5.3) and the PNG Restart Marker
// extension (mARK, https://libspng.org/restart-marker/, version 0.1:
// segmentation method 0, type 1) for parallel decoding.  Ancillary chunks
// other than tRNS and mARK are skipped.
//
// Algorithm: one sequential pass over the chunk headers validates them
// (IHDR first, its fields per 11.2.2, PLTE before IDAT, consecutive IDATs,
// IEND last), records the palette and tRNS and lists the chunks with the
// offset of each IDAT's data in the concatenation; then one
// work.parallel_reduce over the listed chunks checks every CRC and copies
// the IDAT data into place (chunks are independent once located).
// zlib_decode (RFC 1950 / 1951, lib/compress/zlib.mlir) inflates the
// concatenation into exactly the size the passes need: sum over the (1 or
// 7) reduced images of rows * (1 + ceil(width * bits per pixel / 8)).
// Every scanline is unfiltered in place by png_unfilter (pngfilter.mlir,
// section 9), then its samples are converted to 8 bits (16-bit samples
// keep the high byte; 1/2/4-bit gray is scaled by 255 / (2^depth - 1)) and
// stored at the pixel's Adam7 position.
// Sequential parts and why: inflate (back-references reach 32 KiB back
// over the whole stream) and unfiltering (Up, Average and Paeth read the
// reconstructed row above, a recurrence down each reduced image).  The
// conversion runs as a parallel_reduce over rows, pipelined with the
// unfilter in blocks of PNG_PIPE_ROWS rows (see @emit): work O(len +
// width * height), span O(inflate + unfilter + one block's conversion).
// Measured (test_png_decode_bench: 1024 x 768 RGB through this path,
// stored deflate blocks so the unfilter and conversion dominate; medians
// of 6 boots, 4 vCPUs pinned under SCHED_RR): 22.1 ms, against 26.7 ms
// with the pipeline's two halves run one after the other (an image whose
// fork was inlined, booted alongside): 1.21x, faster in every pair.
//
// mARK lifts both: a non-interlaced image whose mARK (before the IDATs)
// names nseg segments, 2 <= nseg < height, in as many IDATs promises that
// IDAT k holds rows [png_mark_row(k), png_mark_row(k + 1)) as an
// independent piece of the zlib stream (no back-reference into earlier
// segments, ending on a byte boundary) whose first row uses None or Sub.
// zlib_decode then inflates the segments in parallel (one Adler-32 per
// segment, combined), and @emit_segs unfilters and converts one segment
// per work.parallel_for iteration: span O(one segment's inflate, unfilter
// and conversion).  The extension's errors are recoverable: a segment
// that does not inflate to exactly its rows, or a first row with another
// filter (checked before any unfiltering), falls back to the path above.
// media/codec/pngenc.mlir writes such files.  Measured (test_png_par,
// 2048 x 2048 RGBA, 64 segments, one pinned 4-CPU boot): 95 ms, against
// 871 ms through the single stream.
//
// png_info(buf, len, info) -> 0 | -EINVAL
//   checks the signature and IHDR; info is 5 x i64: [0] width [1] height
//   [2] bit depth [3] colour type [4] interlace method.
// png_decode(buf, len, out, cap) -> width * height | -EINVAL | -ENOMEM
//   writes 0xAARRGGBB i32 words row-major (cap words).  -EINVAL for a bad
//   signature, CRC, chunk order or field, a missing PLTE for an indexed
//   image, a palette index past the palette, an inflate error, a stream of
//   another size, or width * height > cap.
// png_mark_row(h, nseg, k) -> the first row of mARK segment k (method 0:
//   equal heights, the first taller by h mod nseg; k = nseg: h).
//
// O(len + width * height) time; O(raw image size + len) scratch.
module {
  llvm.mlir.global internal constant @pn_sig("\89PNG\0D\0A\1A\0A")
  // Adam7 (8.2): first row, first column, row step, column step per pass.
  llvm.mlir.global internal constant @pn_adam7(dense<[0, 0, 8, 8, 0, 4, 8, 8, 4, 0, 8, 4, 0, 2, 4, 4, 2, 0, 4, 2, 0, 1, 2, 2, 1, 0, 2, 1]> : tensor<28xi64>) : !llvm.array<28 x i64>
  // Pass 0 of a non-interlaced image: the whole grid.
  llvm.mlir.global internal constant @pn_whole(dense<[0, 0, 1, 1]> : tensor<4xi64>) : !llvm.array<4 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @zlib_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @crc32(i32, !llvm.ptr, i64) -> i32
  llvm.func @png_unfilter(i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @be16_ld(!llvm.ptr) -> i64

  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @be32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @be16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @i64_ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @i64_st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  // Samples per pixel of colour type t (0 for an invalid type).
  func.func private @channels(%t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %g = arith.cmpi eq, %t, %c0 : i64
    %rgb = arith.cmpi eq, %t, %c2 : i64
    %ix = arith.cmpi eq, %t, %c3 : i64
    %ga = arith.cmpi eq, %t, %c4 : i64
    %rgba = arith.cmpi eq, %t, %c6 : i64
    %v4 = arith.select %rgba, %c4, %c0 : i64
    %v3 = arith.select %ga, %c2, %v4 : i64
    %v2 = arith.select %ix, %c1, %v3 : i64
    %v1 = arith.select %rgb, %c3, %v2 : i64
    %v0 = arith.select %g, %c1, %v1 : i64
    return %v0 : i64
  }

  // Allowed (colour type, bit depth) pairs of table 11.1.
  func.func private @depth_ok(%t: i64, %d: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %d1 = arith.cmpi eq, %d, %c1 : i64
    %d2 = arith.cmpi eq, %d, %c2 : i64
    %d4 = arith.cmpi eq, %d, %c4 : i64
    %d8 = arith.cmpi eq, %d, %c8 : i64
    %d16 = arith.cmpi eq, %d, %c16 : i64
    %low0 = arith.ori %d1, %d2 : i1
    %low = arith.ori %low0, %d4 : i1
    %wide = arith.ori %d8, %d16 : i1
    %any = arith.ori %low, %wide : i1
    %ix_ok = arith.ori %low, %d8 : i1
    %g = arith.cmpi eq, %t, %c0 : i64
    %ix = arith.cmpi eq, %t, %c3 : i64
    %n = func.call @channels(%t) : (i64) -> i64
    %valid = arith.cmpi ne, %n, %c0 : i64
    %other_ok = arith.andi %valid, %wide : i1
    %r1 = arith.select %ix, %ix_ok, %other_ok : i1
    %r = arith.select %g, %any, %r1 : i1
    return %r : i1
  }

  func.func @png_info(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c33 = arith.constant 33 : i64
    %ihdr = arith.constant 1229472850 : i64
    %maxdim = arith.constant 2147483647 : i64
    %einval = arith.constant -22 : i64
    %z32 = arith.constant 0 : i32
    %long = arith.cmpi sge, %len, %c33 : i64
    cf.cond_br %long, ^sig, ^bad
  ^sig:
    %sig = llvm.mlir.addressof @pn_sig : !llvm.ptr
    %cmp = llvm.call @memcmp(%buf, %sig, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %sig_ok = arith.cmpi eq, %cmp, %z32 : i32
    %clen = func.call @be32(%buf, %c8) : (!llvm.ptr, i64) -> i64
    %ctype = func.call @be32(%buf, %c12) : (!llvm.ptr, i64) -> i64
    %len_ok = arith.cmpi eq, %clen, %c13 : i64
    %type_ok = arith.cmpi eq, %ctype, %ihdr : i64
    %a0 = arith.andi %sig_ok, %len_ok : i1
    %a1 = arith.andi %a0, %type_ok : i1
    cf.cond_br %a1, ^fields, ^bad
  ^fields:
    %w = func.call @be32(%buf, %c16) : (!llvm.ptr, i64) -> i64
    %h = func.call @be32(%buf, %c20) : (!llvm.ptr, i64) -> i64
    %depth = func.call @b8(%buf, %c24) : (!llvm.ptr, i64) -> i64
    %ct = func.call @b8(%buf, %c25) : (!llvm.ptr, i64) -> i64
    %comp = func.call @b8(%buf, %c26) : (!llvm.ptr, i64) -> i64
    %filt = func.call @b8(%buf, %c27) : (!llvm.ptr, i64) -> i64
    %il = func.call @b8(%buf, %c28) : (!llvm.ptr, i64) -> i64
    %w0 = arith.cmpi ugt, %w, %c0 : i64
    %w1 = arith.cmpi ule, %w, %maxdim : i64
    %h0 = arith.cmpi ugt, %h, %c0 : i64
    %h1 = arith.cmpi ule, %h, %maxdim : i64
    %dok = func.call @depth_ok(%ct, %depth) : (i64, i64) -> i1
    %cz = arith.cmpi eq, %comp, %c0 : i64
    %fz = arith.cmpi eq, %filt, %c0 : i64
    %ilok = arith.cmpi ule, %il, %c1 : i64
    // IHDR's CRC covers its type and data (17 bytes from offset 12).
    %tp = llvm.getelementptr %buf[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c17 = arith.constant 17 : i64
    %crc = llvm.call @crc32(%z32, %tp, %c17) : (i32, !llvm.ptr, i64) -> i32
    %crcv = arith.extui %crc : i32 to i64
    %stored = func.call @be32(%buf, %c29) : (!llvm.ptr, i64) -> i64
    %crc_ok = arith.cmpi eq, %crcv, %stored : i64
    %b0 = arith.andi %w0, %w1 : i1
    %b1 = arith.andi %b0, %h0 : i1
    %b2 = arith.andi %b1, %h1 : i1
    %b3 = arith.andi %b2, %dok : i1
    %b4 = arith.andi %b3, %cz : i1
    %b5 = arith.andi %b4, %fz : i1
    %b6 = arith.andi %b5, %ilok : i1
    %b7 = arith.andi %b6, %crc_ok : i1
    cf.cond_br %b7, ^store, ^bad
  ^store:
    func.call @i64_st(%info, %c0, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @i64_st(%info, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
    func.call @i64_st(%info, %c2, %depth) : (!llvm.ptr, i64, i64) -> ()
    func.call @i64_st(%info, %c3, %ct) : (!llvm.ptr, i64, i64) -> ()
    func.call @i64_st(%info, %c4, %il) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  // Dimension of a reduced image along one axis: ceil((n - start) / step).
  func.func private @reduced(%n: i64, %start: i64, %step: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %some = arith.cmpi ugt, %n, %start : i64
    %r = scf.if %some -> (i64) {
      %left = arith.subi %n, %start : i64
      %s1 = arith.subi %step, %c1 : i64
      %up = arith.addi %left, %s1 : i64
      %q = arith.divui %up, %step : i64
      scf.yield %q : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Bytes of a scanline of w pixels at `bits` bits per pixel.
  func.func private @rowbytes(%w: i64, %bits: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c3 = arith.constant 3 : i64
    %b = arith.muli %w, %bits : i64
    %b7 = arith.addi %b, %c7 : i64
    %r = arith.shrui %b7, %c3 : i64
    return %r : i64
  }

  // Walks the chunks after IHDR.  Records the palette (pal: 256 i32
  // 0xFFRRGGBB, alpha from tRNS), its size in *npal, the tRNS colour key in
  // key[0..2] (-1 when none) and returns the total IDAT data length, or
  // -EINVAL.  Every chunk it accepts is recorded in chunks as {position,
  // offset of its data in the IDAT concatenation or -1}, their number in
  // *nchunks; CRCs are not checked here (png_decode checks them in
  // parallel afterwards).
  func.func private @walk(%buf: !llvm.ptr, %len: i64, %ct: i64, %pal: !llvm.ptr, %npal: !llvm.ptr,
                          %key: !llvm.ptr, %chunks: !llvm.ptr, %nchunks: !llvm.ptr, %mark: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c33 = arith.constant 33 : i64
    %c256 = arith.constant 256 : i64
    %c768 = arith.constant 768 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %z32 = arith.constant 0 : i32
    %t_plte = arith.constant 1347179589 : i64
    %t_trns = arith.constant 1951551059 : i64
    %t_idat = arith.constant 1229209940 : i64
    %t_iend = arith.constant 1229278788 : i64
    %t_ihdr = arith.constant 1229472850 : i64
    %t_mark = arith.constant 1832997451 : i64
    llvm.store %c0, %npal : i64, !llvm.ptr
    llvm.store %c0, %mark : i64, !llvm.ptr
    llvm.store %c0, %nchunks : i64, !llvm.ptr
    func.call @i64_st(%key, %c0, %cm1) : (!llvm.ptr, i64, i64) -> ()
    // state: position, IDAT bytes, IDAT phase (0 none yet, 1 in, 2 after),
    // done (1 IEND seen, -1 error)
    %s:4 = scf.while (%pos = %c33, %total = %c0, %phase = %c0, %done = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %go = arith.cmpi eq, %done, %c0 : i64
      scf.condition(%go) %pos, %total, %phase, %done : i64, i64, i64, i64
    } do {
    ^bb0(%pos: i64, %total: i64, %phase: i64, %done: i64):
      %hend = arith.addi %pos, %c8 : i64
      %hin = arith.cmpi ule, %hend, %len : i64
      %nx:4 = scf.if %hin -> (i64, i64, i64, i64) {
        %clen = func.call @be32(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %p4 = arith.addi %pos, %c4 : i64
        %ctype = func.call @be32(%buf, %p4) : (!llvm.ptr, i64) -> i64
        %data = arith.addi %pos, %c8 : i64
        %dend = arith.addi %data, %clen : i64
        %cend = arith.addi %dend, %c4 : i64
        %fits = arith.cmpi ule, %cend, %len : i64
        %r:4 = scf.if %fits -> (i64, i64, i64, i64) {
          %is_idat = arith.cmpi eq, %ctype, %t_idat : i64
          %is_iend = arith.cmpi eq, %ctype, %t_iend : i64
          %is_plte = arith.cmpi eq, %ctype, %t_plte : i64
          %is_trns = arith.cmpi eq, %ctype, %t_trns : i64
          %is_ihdr = arith.cmpi eq, %ctype, %t_ihdr : i64
          // IDATs must be consecutive; PLTE and tRNS come before them.
          %after = arith.cmpi eq, %phase, %c2 : i64
          %inidat = arith.cmpi eq, %phase, %c1 : i64
          %late_idat = arith.andi %is_idat, %after : i1
          %pt = arith.ori %is_plte, %is_trns : i1
          %seen = arith.cmpi ne, %phase, %c0 : i64
          %late_pt = arith.andi %pt, %seen : i1
          %order_bad0 = arith.ori %late_idat, %late_pt : i1
          %order_bad = arith.ori %order_bad0, %is_ihdr : i1
          // PLTE: 1..256 entries of 3 bytes.
          %prem = arith.remui %clen, %c3 : i64
          %pdiv = arith.cmpi eq, %prem, %c0 : i64
          %pnz = arith.cmpi ugt, %clen, %c0 : i64
          %pmax = arith.cmpi ule, %clen, %c768 : i64
          %pa = arith.andi %pdiv, %pnz : i1
          %plte_ok = arith.andi %pa, %pmax : i1
          %plte_bad0 = arith.xori %plte_ok, %is_plte : i1
          %plte_bad = arith.andi %plte_bad0, %is_plte : i1
          %bad = arith.ori %order_bad, %plte_bad : i1
          %res:4 = scf.if %bad -> (i64, i64, i64, i64) {
            scf.yield %pos, %total, %phase, %cm1 : i64, i64, i64, i64
          } else {
            %dp = llvm.getelementptr %buf[%data] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            scf.if %is_plte {
              %n = arith.divui %clen, %c3 : i64
              llvm.store %n, %npal : i64, !llvm.ptr
              scf.for %i = %c0 to %n step %c1 : i64 {
                %o = arith.muli %i, %c3 : i64
                %r = func.call @b8(%dp, %o) : (!llvm.ptr, i64) -> i64
                %o1 = arith.addi %o, %c1 : i64
                %g = func.call @b8(%dp, %o1) : (!llvm.ptr, i64) -> i64
                %o2 = arith.addi %o, %c2 : i64
                %b = func.call @b8(%dp, %o2) : (!llvm.ptr, i64) -> i64
                %opaque = arith.constant 4278190080 : i64
                %rs = arith.shli %r, %c16 : i64
                %gs = arith.shli %g, %c8 : i64
                %x1 = arith.ori %opaque, %rs : i64
                %x2 = arith.ori %x1, %gs : i64
                %x3 = arith.ori %x2, %b : i64
                %x32 = arith.trunci %x3 : i64 to i32
                %pp = llvm.getelementptr %pal[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %x32, %pp : i32, !llvm.ptr
              }
            }
            // mARK (header): segmentation method 0, type 1, its count,
            // when it comes before the IDATs (the first one counts).
            %is_mark = arith.cmpi eq, %ctype, %t_mark : i64
            %mbefore = arith.cmpi eq, %phase, %c0 : i64
            %mlen = arith.cmpi eq, %clen, %c6 : i64
            %m0 = arith.andi %is_mark, %mbefore : i1
            %m1 = arith.andi %m0, %mlen : i1
            scf.if %m1 {
              %prevm = llvm.load %mark : !llvm.ptr -> i64
              %meth = func.call @b8(%dp, %c0) : (!llvm.ptr, i64) -> i64
              %mtype = func.call @b8(%dp, %c1) : (!llvm.ptr, i64) -> i64
              %mcnt = func.call @be32(%dp, %c2) : (!llvm.ptr, i64) -> i64
              %fresh = arith.cmpi eq, %prevm, %c0 : i64
              %meth0 = arith.cmpi eq, %meth, %c0 : i64
              %type1 = arith.cmpi eq, %mtype, %c1 : i64
              %q0 = arith.andi %fresh, %meth0 : i1
              %q1 = arith.andi %q0, %type1 : i1
              scf.if %q1 {
                llvm.store %mcnt, %mark : i64, !llvm.ptr
              }
            }
            scf.if %is_trns {
              %ix = arith.cmpi eq, %ct, %c3 : i64
              scf.if %ix {
                // Alpha of the first entries (up to the palette size).
                %np = llvm.load %npal : !llvm.ptr -> i64
                %n = arith.minui %clen, %np : i64
                scf.for %i = %c0 to %n step %c1 : i64 {
                  %a = func.call @b8(%dp, %i) : (!llvm.ptr, i64) -> i64
                  %pp = llvm.getelementptr %pal[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %old = llvm.load %pp : !llvm.ptr -> i32
                  %oldv = arith.extui %old : i32 to i64
                  %rgbm = arith.constant 16777215 : i64
                  %rgb = arith.andi %oldv, %rgbm : i64
                  %as = arith.shli %a, %c24 : i64
                  %nv = arith.ori %rgb, %as : i64
                  %n32 = arith.trunci %nv : i64 to i32
                  llvm.store %n32, %pp : i32, !llvm.ptr
                }
              }
              %g = arith.cmpi eq, %ct, %c0 : i64
              %g2 = arith.cmpi uge, %clen, %c2 : i64
              %gk = arith.andi %g, %g2 : i1
              scf.if %gk {
                %v = func.call @be16(%dp, %c0) : (!llvm.ptr, i64) -> i64
                func.call @i64_st(%key, %c0, %v) : (!llvm.ptr, i64, i64) -> ()
              }
              %rgb = arith.cmpi eq, %ct, %c2 : i64
              %r6 = arith.cmpi uge, %clen, %c6 : i64
              %rk = arith.andi %rgb, %r6 : i1
              scf.if %rk {
                %v0 = func.call @be16(%dp, %c0) : (!llvm.ptr, i64) -> i64
                %v1 = func.call @be16(%dp, %c2) : (!llvm.ptr, i64) -> i64
                %c4b = arith.constant 4 : i64
                %v2 = func.call @be16(%dp, %c4b) : (!llvm.ptr, i64) -> i64
                func.call @i64_st(%key, %c0, %v0) : (!llvm.ptr, i64, i64) -> ()
                func.call @i64_st(%key, %c1, %v1) : (!llvm.ptr, i64, i64) -> ()
                func.call @i64_st(%key, %c2, %v2) : (!llvm.ptr, i64, i64) -> ()
              }
            }
            // Chunk record: position, IDAT data offset (-1 for others).
            %nc = llvm.load %nchunks : !llvm.ptr -> i64
            %ci = arith.muli %nc, %c2 : i64
            %ci1 = arith.addi %ci, %c1 : i64
            %ioff = arith.select %is_idat, %total, %cm1 : i64
            func.call @i64_st(%chunks, %ci, %pos) : (!llvm.ptr, i64, i64) -> ()
            func.call @i64_st(%chunks, %ci1, %ioff) : (!llvm.ptr, i64, i64) -> ()
            %nc1 = arith.addi %nc, %c1 : i64
            llvm.store %nc1, %nchunks : i64, !llvm.ptr
            %t_add = arith.select %is_idat, %clen, %c0 : i64
            %ntotal = arith.addi %total, %t_add : i64
            // Phase: IDAT -> 1; another chunk after IDATs -> 2.
            %leave = arith.select %inidat, %c2, %phase : i64
            %nphase = arith.select %is_idat, %c1, %leave : i64
            %ndone = arith.select %is_iend, %c1, %c0 : i64
            scf.yield %cend, %ntotal, %nphase, %ndone : i64, i64, i64, i64
          }
          scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, i64, i64
        } else {
          scf.yield %pos, %total, %phase, %cm1 : i64, i64, i64, i64
        }
        scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
      } else {
        scf.yield %pos, %total, %phase, %cm1 : i64, i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
    }
    %ended = arith.cmpi eq, %s#3, %c1 : i64
    %hasdata = arith.cmpi ne, %s#2, %c0 : i64
    %ok = arith.andi %ended, %hasdata : i1
    %r = arith.select %ok, %s#1, %einval : i64
    return %r : i64
  }

  // Sample k (bits each) of an unfiltered scanline, unscaled.
  func.func private @sample(%row: !llvm.ptr, %k: i64, %bits: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %wide = arith.cmpi eq, %bits, %c16 : i64
    %byte = arith.cmpi eq, %bits, %c8 : i64
    %r = scf.if %wide -> (i64) {
      %o = arith.shli %k, %c1 : i64
      %v = func.call @be16(%row, %o) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      %s = scf.if %byte -> (i64) {
        %v = func.call @b8(%row, %k) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        // Packed samples, leftmost in the high-order bits (7.2).
        %bit = arith.muli %k, %bits : i64
        %bo = arith.shrui %bit, %c3 : i64
        %bin = arith.andi %bit, %c7 : i64
        %b = func.call @b8(%row, %bo) : (!llvm.ptr, i64) -> i64
        %top = arith.subi %c8, %bits : i64
        %sh = arith.subi %top, %bin : i64
        %v0 = arith.shrui %b, %sh : i64
        %one = arith.shli %c1, %bits : i64
        %mask = arith.subi %one, %c1 : i64
        %v = arith.andi %v0, %mask : i64
        scf.yield %v : i64
      }
      scf.yield %s : i64
    }
    return %r : i64
  }

  // A sample scaled to 8 bits.
  func.func private @to8(%v: i64, %bits: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %wide = arith.cmpi eq, %bits, %c16 : i64
    %hi = arith.shrui %v, %c8 : i64
    %one = arith.shli %c1, %bits : i64
    %max = arith.subi %one, %c1 : i64
    %num = arith.muli %v, %c255 : i64
    %sc = arith.divui %num, %max : i64
    %r = arith.select %wide, %hi, %sc : i64
    return %r : i64
  }

  // 0xAARRGGBB of pixel x of an unfiltered scanline; ok false for a
  // palette index past the palette.
  func.func private @pixel(%row: !llvm.ptr, %x: i64, %ct: i64, %depth: i64, %pal: !llvm.ptr, %npal: i64,
                           %key: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %true = arith.constant true
    %false = arith.constant false
    %n = func.call @channels(%ct) : (i64) -> i64
    %k = arith.muli %x, %n : i64
    %s0 = func.call @sample(%row, %k, %depth) : (!llvm.ptr, i64, i64) -> i64
    %key0 = func.call @i64_ld(%key, %c0) : (!llvm.ptr, i64) -> i64
    cf.switch %ct : i64, [
      default: ^gray,
      2: ^rgb,
      3: ^index,
      4: ^ga,
      6: ^rgba
    ]
  ^gray:
    %g = func.call @to8(%s0, %depth) : (i64, i64) -> i64
    %gk = arith.cmpi eq, %s0, %key0 : i64
    %ga0 = arith.select %gk, %c0, %c255 : i64
    cf.br ^pack(%g, %g, %g, %ga0 : i64, i64, i64, i64)
  ^ga:
    %k1 = arith.addi %k, %c1 : i64
    %a1 = func.call @sample(%row, %k1, %depth) : (!llvm.ptr, i64, i64) -> i64
    %g1 = func.call @to8(%s0, %depth) : (i64, i64) -> i64
    %a18 = func.call @to8(%a1, %depth) : (i64, i64) -> i64
    cf.br ^pack(%g1, %g1, %g1, %a18 : i64, i64, i64, i64)
  ^rgb:
    %kg = arith.addi %k, %c1 : i64
    %kb = arith.addi %k, %c2 : i64
    %sg = func.call @sample(%row, %kg, %depth) : (!llvm.ptr, i64, i64) -> i64
    %sb = func.call @sample(%row, %kb, %depth) : (!llvm.ptr, i64, i64) -> i64
    %key1 = func.call @i64_ld(%key, %c1) : (!llvm.ptr, i64) -> i64
    %key2 = func.call @i64_ld(%key, %c2) : (!llvm.ptr, i64) -> i64
    %m0 = arith.cmpi eq, %s0, %key0 : i64
    %m1 = arith.cmpi eq, %sg, %key1 : i64
    %m2 = arith.cmpi eq, %sb, %key2 : i64
    %m01 = arith.andi %m0, %m1 : i1
    %m = arith.andi %m01, %m2 : i1
    %ra = arith.select %m, %c0, %c255 : i64
    %r8 = func.call @to8(%s0, %depth) : (i64, i64) -> i64
    %g8 = func.call @to8(%sg, %depth) : (i64, i64) -> i64
    %b8v = func.call @to8(%sb, %depth) : (i64, i64) -> i64
    cf.br ^pack(%r8, %g8, %b8v, %ra : i64, i64, i64, i64)
  ^rgba:
    %qg = arith.addi %k, %c1 : i64
    %qb = arith.addi %k, %c2 : i64
    %qa = arith.addi %k, %c3 : i64
    %tg = func.call @sample(%row, %qg, %depth) : (!llvm.ptr, i64, i64) -> i64
    %tb = func.call @sample(%row, %qb, %depth) : (!llvm.ptr, i64, i64) -> i64
    %ta = func.call @sample(%row, %qa, %depth) : (!llvm.ptr, i64, i64) -> i64
    %ur = func.call @to8(%s0, %depth) : (i64, i64) -> i64
    %ug = func.call @to8(%tg, %depth) : (i64, i64) -> i64
    %ub = func.call @to8(%tb, %depth) : (i64, i64) -> i64
    %ua = func.call @to8(%ta, %depth) : (i64, i64) -> i64
    cf.br ^pack(%ur, %ug, %ub, %ua : i64, i64, i64, i64)
  ^index:
    %in = arith.cmpi ult, %s0, %npal : i64
    cf.cond_br %in, ^entry, ^badidx
  ^entry:
    %pp = llvm.getelementptr %pal[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %e = llvm.load %pp : !llvm.ptr -> i32
    %ev = arith.extui %e : i32 to i64
    return %ev, %true : i64, i1
  ^badidx:
    return %c0, %false : i64, i1
  ^pack(%r: i64, %gg: i64, %b: i64, %a: i64):
    %as = arith.shli %a, %c24 : i64
    %rs = arith.shli %r, %c16 : i64
    %gs = arith.shli %gg, %c8 : i64
    %p1 = arith.ori %as, %rs : i64
    %p2 = arith.ori %p1, %gs : i64
    %p3 = arith.ori %p2, %b : i64
    return %p3, %true : i64, i1
  }

  // One unfiltered scanline of pw 8-bit-sample pixels of colour type ct
  // to words at dst, dst + dx, ...: a loop per colour type with the
  // samples loaded directly (the common depth; @pixel's per-sample
  // extraction and dispatch are for the others).  Returns 1 when a
  // palette index is past the palette, else 0.
  func.func private @row8(%row: !llvm.ptr, %pw: i64, %ct: i64, %dst: !llvm.ptr, %dx: i64, %pal: !llvm.ptr,
                          %npal: i64, %key: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %s8 = arith.constant 8 : i32
    %s16 = arith.constant 16 : i32
    %s24 = arith.constant 24 : i32
    %opaque = arith.constant -16777216 : i32
    %rgbm = arith.constant 16777215 : i32
    %allm = arith.constant -1 : i32
    %z32 = arith.constant 0 : i32
    %k0 = func.call @i64_ld(%key, %c0) : (!llvm.ptr, i64) -> i64
    %k1 = func.call @i64_ld(%key, %c1) : (!llvm.ptr, i64) -> i64
    %k2 = func.call @i64_ld(%key, %c2) : (!llvm.ptr, i64) -> i64
    %cti = arith.index_cast %ct : i64 to index
    %bad = scf.index_switch %cti -> i64
    case 2 {
      scf.for %x = %c0 to %pw step %c1 : i64 {
        %o = arith.muli %x, %c3 : i64
        %r = func.call @b8(%row, %o) : (!llvm.ptr, i64) -> i64
        %o1 = arith.addi %o, %c1 : i64
        %g = func.call @b8(%row, %o1) : (!llvm.ptr, i64) -> i64
        %o2 = arith.addi %o, %c2 : i64
        %b = func.call @b8(%row, %o2) : (!llvm.ptr, i64) -> i64
        %m0 = arith.cmpi eq, %r, %k0 : i64
        %m1 = arith.cmpi eq, %g, %k1 : i64
        %m2 = arith.cmpi eq, %b, %k2 : i64
        %m01 = arith.andi %m0, %m1 : i1
        %m = arith.andi %m01, %m2 : i1
        %r32 = arith.trunci %r : i64 to i32
        %g32 = arith.trunci %g : i64 to i32
        %b32 = arith.trunci %b : i64 to i32
        %rs = arith.shli %r32, %s16 : i32
        %gs = arith.shli %g32, %s8 : i32
        %rg = arith.ori %rs, %gs : i32
        %rgb = arith.ori %rg, %b32 : i32
        %a = arith.select %m, %rgbm, %allm : i32
        %v = arith.ori %rgb, %opaque : i32
        %vk = arith.andi %v, %a : i32
        %dxx = arith.muli %x, %dx : i64
        %op = llvm.getelementptr %dst[%dxx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %vk, %op : i32, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    case 6 {
      scf.for %x = %c0 to %pw step %c1 : i64 {
        %o = arith.muli %x, %c4 : i64
        %sp = llvm.getelementptr %row[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i32
        // Bytes R G B A (little-endian word A B G R) to 0xAARRGGBB.
        %bs = llvm.intr.bswap(%w) : (i32) -> i32
        %rgb = arith.shrui %bs, %s8 : i32
        %a = arith.shli %w, %z32 : i32
        %ab = arith.andi %a, %opaque : i32
        %v = arith.ori %rgb, %ab : i32
        %dxx = arith.muli %x, %dx : i64
        %op = llvm.getelementptr %dst[%dxx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %op : i32, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    case 0 {
      scf.for %x = %c0 to %pw step %c1 : i64 {
        %g = func.call @b8(%row, %x) : (!llvm.ptr, i64) -> i64
        %m = arith.cmpi eq, %g, %k0 : i64
        %g32 = arith.trunci %g : i64 to i32
        %gs8 = arith.shli %g32, %s8 : i32
        %gs16 = arith.shli %g32, %s16 : i32
        %g2 = arith.ori %g32, %gs8 : i32
        %rgb = arith.ori %g2, %gs16 : i32
        %v = arith.ori %rgb, %opaque : i32
        %a = arith.select %m, %rgbm, %allm : i32
        %vk = arith.andi %v, %a : i32
        %dxx = arith.muli %x, %dx : i64
        %op = llvm.getelementptr %dst[%dxx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %vk, %op : i32, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    case 4 {
      scf.for %x = %c0 to %pw step %c1 : i64 {
        %o = arith.muli %x, %c2 : i64
        %g = func.call @b8(%row, %o) : (!llvm.ptr, i64) -> i64
        %o1 = arith.addi %o, %c1 : i64
        %al = func.call @b8(%row, %o1) : (!llvm.ptr, i64) -> i64
        %g32 = arith.trunci %g : i64 to i32
        %a32 = arith.trunci %al : i64 to i32
        %gs8 = arith.shli %g32, %s8 : i32
        %gs16 = arith.shli %g32, %s16 : i32
        %as = arith.shli %a32, %s24 : i32
        %g2 = arith.ori %g32, %gs8 : i32
        %rgb = arith.ori %g2, %gs16 : i32
        %v = arith.ori %rgb, %as : i32
        %dxx = arith.muli %x, %dx : i64
        %op = llvm.getelementptr %dst[%dxx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %op : i32, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    default {
      // Indexed.
      %e = scf.for %x = %c0 to %pw step %c1 iter_args(%e1 = %c0) -> (i64) : i64 {
        %ix = func.call @b8(%row, %x) : (!llvm.ptr, i64) -> i64
        %in = arith.cmpi ult, %ix, %npal : i64
        %ixc = arith.select %in, %ix, %c0 : i64
        %pp = llvm.getelementptr %pal[%ixc] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pv = llvm.load %pp : !llvm.ptr -> i32
        %zero = arith.constant 0 : i32
        %v = arith.select %in, %pv, %zero : i32
        %dxx = arith.muli %x, %dx : i64
        %op = llvm.getelementptr %dst[%dxx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %op : i32, !llvm.ptr
        %e2 = arith.select %in, %e1, %c1 : i64
        scf.yield %e2 : i64
      }
      scf.yield %e : i64
    }
    return %bad : i64
  }

  // Converts unfiltered rows [ylo, yhi) of a reduced image (rows of
  // `stride` bytes from raw + off, filter byte first) into out at their
  // Adam7 positions: one work.parallel_reduce over the rows; 1 when a
  // palette index is past the palette.
  func.func private @convert(%raw: !llvm.ptr, %off: i64, %stride: i64, %ylo: i64, %yhi: i64,
                             %out: !llvm.ptr, %w: i64, %y0: i64, %x0: i64, %dy: i64, %dx: i64,
                             %pw: i64, %ct: i64, %depth: i64, %pal: !llvm.ptr, %npal: i64,
                             %key: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bad = work.parallel_reduce ori %ylo to %yhi {
    ^bb0(%y: i64):
      %ro = arith.muli %y, %stride : i64
      %rowat0 = arith.addi %off, %ro : i64
      %dat = arith.addi %rowat0, %c1 : i64
      %row = llvm.getelementptr %raw[%dat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dyy = arith.muli %y, %dy : i64
      %oy = arith.addi %y0, %dyy : i64
      %orow = arith.muli %oy, %w : i64
      %orx = arith.addi %orow, %x0 : i64
      %dst = llvm.getelementptr %out[%orx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %c8 = arith.constant 8 : i64
      %d8 = arith.cmpi eq, %depth, %c8 : i64
      %ex = scf.if %d8 -> (i64) {
        %e = func.call @row8(%row, %pw, %ct, %dst, %dx, %pal, %npal, %key)
            : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %e : i64
      } else {
        %eg = scf.for %x = %c0 to %pw step %c1 iter_args(%e1 = %c0) -> (i64) : i64 {
          %px:2 = func.call @pixel(%row, %x, %ct, %depth, %pal, %npal, %key)
              : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> (i64, i1)
          %dxx = arith.muli %x, %dx : i64
          %op = llvm.getelementptr %dst[%dxx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %v32 = arith.trunci %px#0 : i64 to i32
          llvm.store %v32, %op : i32, !llvm.ptr
          %e2 = arith.select %px#1, %e1, %c1 : i64
          scf.yield %e2 : i64
        }
        scf.yield %eg : i64
      }
      work.reduce_yield %ex
    }
    return %bad : i64
  }

  // Unfilters and stores every reduced image; 0 or -EINVAL.  Unfiltering
  // is a row recurrence (Up, Average and Paeth read the reconstructed row
  // above), so it stays sequential, but it is pipelined with the
  // conversion: the rows go in blocks of PNG_PIPE_ROWS, and while the
  // caller unfilters block k the conversion of block k - 1 (itself a
  // parallel_reduce over its rows) runs as the other iteration of a
  // two-iteration work.parallel_for.  Span about unfilter(all rows) +
  // convert(one block), work unchanged.
  func.func private @emit(%raw: !llvm.ptr, %zero: !llvm.ptr, %out: !llvm.ptr, %w: i64, %h: i64, %ct: i64,
                          %depth: i64, %passes: !llvm.ptr, %npass: i64, %pal: !llvm.ptr, %npal: i64,
                          %key: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %blk = layout.constant @PNG_PIPE_ROWS
    %nch = func.call @channels(%ct) : (i64) -> i64
    %bits = arith.muli %nch, %depth : i64
    %bpp0 = arith.shrui %bits, %c3 : i64
    %bpp = arith.maxui %bpp0, %c1 : i64
    // Failure flags of the two halves (atomic: they run concurrently).
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %errp : i64, !llvm.ptr
    %r = scf.for %p = %c0 to %npass step %c1 iter_args(%off = %c0) -> (i64) : i64 {
      %base = arith.muli %p, %c4 : i64
      %i1 = arith.addi %base, %c1 : i64
      %i2 = arith.addi %base, %c2 : i64
      %i3 = arith.addi %base, %c3 : i64
      %y0 = func.call @i64_ld(%passes, %base) : (!llvm.ptr, i64) -> i64
      %x0 = func.call @i64_ld(%passes, %i1) : (!llvm.ptr, i64) -> i64
      %dy = func.call @i64_ld(%passes, %i2) : (!llvm.ptr, i64) -> i64
      %dx = func.call @i64_ld(%passes, %i3) : (!llvm.ptr, i64) -> i64
      %pw = func.call @reduced(%w, %x0, %dx) : (i64, i64, i64) -> i64
      %ph = func.call @reduced(%h, %y0, %dy) : (i64, i64, i64) -> i64
      %rb = func.call @rowbytes(%pw, %bits) : (i64, i64) -> i64
      %stride = arith.addi %rb, %c1 : i64
      %empty0 = arith.cmpi eq, %pw, %c0 : i64
      %empty1 = arith.cmpi eq, %ph, %c0 : i64
      %empty = arith.ori %empty0, %empty1 : i1
      %noff = scf.if %empty -> (i64) {
        scf.yield %off : i64
      } else {
        %phb = arith.addi %ph, %blk : i64
        %phb1 = arith.subi %phb, %c1 : i64
        %nblk = arith.divui %phb1, %blk : i64
        %steps = arith.addi %nblk, %c1 : i64
        scf.for %k = %c0 to %steps step %c1 : i64 {
          work.parallel_for %c0 to %c2 grain %c1 {
          ^bb0(%half: i64):
            %unf = arith.cmpi eq, %half, %c0 : i64
            scf.if %unf {
              // Unfilter block k.
              %live = arith.cmpi ult, %k, %nblk : i64
              scf.if %live {
                %ylo = arith.muli %k, %blk : i64
                %yhi0 = arith.addi %ylo, %blk : i64
                %yhi = arith.minui %yhi0, %ph : i64
                scf.for %y = %ylo to %yhi step %c1 : i64 {
                  %ro = arith.muli %y, %stride : i64
                  %rowat = arith.addi %off, %ro : i64
                  %ftype = func.call @b8(%raw, %rowat) : (!llvm.ptr, i64) -> i64
                  %dat = arith.addi %rowat, %c1 : i64
                  %row = llvm.getelementptr %raw[%dat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %first = arith.cmpi eq, %y, %c0 : i64
                  %prevat = arith.subi %dat, %stride : i64
                  %prevp = llvm.getelementptr %raw[%prevat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %prev = arith.select %first, %zero, %prevp : !llvm.ptr
                  %u = llvm.call @png_unfilter(%ftype, %row, %prev, %rb, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
                  %fbad = arith.cmpi ne, %u, %c0 : i64
                  scf.if %fbad {
                    llvm.store %c1, %errp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
                  }
                }
              }
            } else {
              // Convert block k - 1.
              %live = arith.cmpi ugt, %k, %c0 : i64
              scf.if %live {
                %kp = arith.subi %k, %c1 : i64
                %ylo = arith.muli %kp, %blk : i64
                %yhi0 = arith.addi %ylo, %blk : i64
                %yhi = arith.minui %yhi0, %ph : i64
                %e = func.call @convert(%raw, %off, %stride, %ylo, %yhi, %out, %w, %y0, %x0, %dy, %dx, %pw, %ct, %depth, %pal, %npal, %key)
                    : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
                %cbad = arith.cmpi ne, %e, %c0 : i64
                scf.if %cbad {
                  llvm.store %c1, %errp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
                }
              }
            }
            work.parallel_yield
          }
        }
        %size = arith.muli %ph, %stride : i64
        %no = arith.addi %off, %size : i64
        scf.yield %no : i64
      }
      scf.yield %noff : i64
    }
    %e = llvm.load %errp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %res = arith.select %bad, %einval, %c0 : i64
    return %res : i64
  }

  // First row of segment k of the nseg mARK segments of an h-row image
  // (segmentation method 0: equal heights, the first taller by h mod
  // nseg); k = nseg gives h.
  func.func @png_mark_row(%h: i64, %nseg: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %base = arith.divui %h, %nseg : i64
    %rem = arith.remui %h, %nseg : i64
    %kb = arith.muli %k, %base : i64
    %y = arith.addi %rem, %kb : i64
    %first = arith.cmpi eq, %k, %c0 : i64
    %r = arith.select %first, %c0, %y : i64
    return %r : i64
  }

  // The inflated rows of a non-interlaced image of nseg mARK segments,
  // unfiltered and stored one segment per work.parallel_for iteration
  // (each segment's first row reads a zero row above: its filter is None
  // or Sub), each segment's conversion a parallel_reduce of its own.  0,
  // -EINVAL, or 1 when a segment's first row uses Up, Average or Paeth
  // (checked before anything is unfiltered in place: the caller then runs
  // @emit over the same rows).
  func.func private @emit_segs(%raw: !llvm.ptr, %zero: !llvm.ptr, %out: !llvm.ptr, %w: i64, %h: i64, %ct: i64,
                               %depth: i64, %nseg: i64, %pal: !llvm.ptr, %npal: i64, %key: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %nch = func.call @channels(%ct) : (i64) -> i64
    %bits = arith.muli %nch, %depth : i64
    %bpp0 = arith.shrui %bits, %c3 : i64
    %bpp = arith.maxui %bpp0, %c1 : i64
    %rb = func.call @rowbytes(%w, %bits) : (i64, i64) -> i64
    %stride = arith.addi %rb, %c1 : i64
    %dep = scf.for %k = %c1 to %nseg step %c1 iter_args(%d = %c0) -> (i64) : i64 {
      %y = func.call @png_mark_row(%h, %nseg, %k) : (i64, i64, i64) -> i64
      %at = arith.muli %y, %stride : i64
      %ft = func.call @b8(%raw, %at) : (!llvm.ptr, i64) -> i64
      %up = arith.cmpi ugt, %ft, %c1 : i64
      %ui = arith.extui %up : i1 to i64
      %nd = arith.ori %d, %ui : i64
      scf.yield %nd : i64
    }
    %serial = arith.cmpi ne, %dep, %c0 : i64
    cf.cond_br %serial, ^ret(%c1 : i64), ^run
  ^run:
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %errp : i64, !llvm.ptr
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      %y0 = func.call @png_mark_row(%h, %nseg, %k) : (i64, i64, i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      %last = arith.cmpi eq, %k1, %nseg : i64
      %y1n = func.call @png_mark_row(%h, %nseg, %k1) : (i64, i64, i64) -> i64
      %y1 = arith.select %last, %h, %y1n : i64
      scf.for %y = %y0 to %y1 step %c1 : i64 {
        %rowat = arith.muli %y, %stride : i64
        %ftype = func.call @b8(%raw, %rowat) : (!llvm.ptr, i64) -> i64
        %dat = arith.addi %rowat, %c1 : i64
        %row = llvm.getelementptr %raw[%dat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %first = arith.cmpi eq, %y, %y0 : i64
        %prevat = arith.subi %dat, %stride : i64
        %prevp = llvm.getelementptr %raw[%prevat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %prev = arith.select %first, %zero, %prevp : !llvm.ptr
        %u = llvm.call @png_unfilter(%ftype, %row, %prev, %rb, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %fbad = arith.cmpi ne, %u, %c0 : i64
        scf.if %fbad {
          llvm.store %c1, %errp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        }
      }
      %e = func.call @convert(%raw, %c0, %stride, %y0, %y1, %out, %w, %c0, %c0, %c1, %c1, %w, %ct, %depth, %pal, %npal, %key)
          : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %cbad = arith.cmpi ne, %e, %c0 : i64
      scf.if %cbad {
        llvm.store %c1, %errp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    %e = llvm.load %errp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %res = arith.select %bad, %einval, %c0 : i64
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @png_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %pal = llvm.alloca %c1 x !llvm.array<256 x i32> : (i64) -> !llvm.ptr
    %npalp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %key = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %ri = func.call @png_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %iok, ^hdr, ^ret(%ri : i64)
  ^hdr:
    %w = func.call @i64_ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @i64_ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %depth = func.call @i64_ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %ct = func.call @i64_ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %il = func.call @i64_ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %n = arith.muli %w, %h : i64
    %room = arith.cmpi ule, %n, %cap : i64
    cf.cond_br %room, ^walk, ^ret(%einval : i64)
  ^walk:
    // At most one chunk per 12 bytes; two words recorded per chunk.
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %maxc0 = arith.divui %len, %c12 : i64
    %maxc = arith.addi %maxc0, %c1 : i64
    %cbytes = arith.muli %maxc, %c16 : i64
    %chunks = llvm.call @alloc(%cbytes) : (i64) -> !llvm.ptr
    %nochunks = llvm.icmp "eq" %chunks, %null : !llvm.ptr
    cf.cond_br %nochunks, ^ret(%enomem : i64), ^walk2
  ^walk2:
    %ncp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %markp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %total = func.call @walk(%buf, %len, %ct, %pal, %npalp, %key, %chunks, %ncp, %markp)
        : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %npal = llvm.load %npalp : !llvm.ptr -> i64
    %indexed = arith.cmpi eq, %ct, %c3 : i64
    %nopal = arith.cmpi eq, %npal, %c0 : i64
    %palbad = arith.andi %indexed, %nopal : i1
    %wbad = arith.cmpi slt, %total, %c0 : i64
    %bad = arith.ori %palbad, %wbad : i1
    cf.cond_br %bad, ^cfree(%einval : i64), ^size
  ^cfree(%ce: i64):
    llvm.call @free(%chunks) : (!llvm.ptr) -> ()
    cf.br ^ret(%ce : i64)
  ^size:
    // Expected inflated size over the passes.
    %interlaced = arith.cmpi eq, %il, %c1 : i64
    %adam = llvm.mlir.addressof @pn_adam7 : !llvm.ptr
    %whole = llvm.mlir.addressof @pn_whole : !llvm.ptr
    %passes = arith.select %interlaced, %adam, %whole : !llvm.ptr
    %npass = arith.select %interlaced, %c7, %c1 : i64
    %nch = func.call @channels(%ct) : (i64) -> i64
    %bits = arith.muli %nch, %depth : i64
    %rawsz = scf.for %p = %c0 to %npass step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %base = arith.muli %p, %c4 : i64
      %i1 = arith.addi %base, %c1 : i64
      %i2 = arith.addi %base, %c2 : i64
      %i3 = arith.addi %base, %c3 : i64
      %y0 = func.call @i64_ld(%passes, %base) : (!llvm.ptr, i64) -> i64
      %x0 = func.call @i64_ld(%passes, %i1) : (!llvm.ptr, i64) -> i64
      %dy = func.call @i64_ld(%passes, %i2) : (!llvm.ptr, i64) -> i64
      %dx = func.call @i64_ld(%passes, %i3) : (!llvm.ptr, i64) -> i64
      %pw = func.call @reduced(%w, %x0, %dx) : (i64, i64, i64) -> i64
      %ph = func.call @reduced(%h, %y0, %dy) : (i64, i64, i64) -> i64
      %rb = func.call @rowbytes(%pw, %bits) : (i64, i64) -> i64
      %rb1 = arith.addi %rb, %c1 : i64
      %empty = arith.cmpi eq, %pw, %c0 : i64
      %rows = arith.select %empty, %c0, %ph : i64
      %sz = arith.muli %rows, %rb1 : i64
      %a = arith.addi %acc, %sz : i64
      scf.yield %a : i64
    }
    %idat = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %raw = llvm.call @alloc(%rawsz) : (i64) -> !llvm.ptr
    %rowmax = func.call @rowbytes(%w, %bits) : (i64, i64) -> i64
    %zero = llvm.call @alloc_zeroed(%rowmax) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %idat, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %raw, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %zero, %null : !llvm.ptr
    %n12 = arith.ori %n1, %n2 : i1
    %anynull = arith.ori %n12, %n3 : i1
    cf.cond_br %anynull, ^done(%enomem : i64), ^verify
  ^verify:
    // After the sequential header walk the chunks are independent: one
    // work.parallel_reduce checks every chunk's CRC (5.3) and copies the
    // IDAT data to its offset in the concatenation.
    %nck = llvm.load %ncp : !llvm.ptr -> i64
    %crcbad = work.parallel_reduce ori %c0 to %nck {
    ^bb0(%i: i64):
      %z32 = arith.constant 0 : i32
      %c8x = arith.constant 8 : i64
      %ci = arith.muli %i, %c2 : i64
      %ci1 = arith.addi %ci, %c1 : i64
      %pos = func.call @i64_ld(%chunks, %ci) : (!llvm.ptr, i64) -> i64
      %ioff = func.call @i64_ld(%chunks, %ci1) : (!llvm.ptr, i64) -> i64
      %clen = func.call @be32(%buf, %pos) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %pos, %c4 : i64
      %data = arith.addi %pos, %c8x : i64
      %dend = arith.addi %data, %clen : i64
      %tp = llvm.getelementptr %buf[%p4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tl = arith.addi %clen, %c4 : i64
      %crc = llvm.call @crc32(%z32, %tp, %tl) : (i32, !llvm.ptr, i64) -> i32
      %crcv = arith.extui %crc : i32 to i64
      %stored = func.call @be32(%buf, %dend) : (!llvm.ptr, i64) -> i64
      %crc_bad = arith.cmpi ne, %crcv, %stored : i64
      %isidat = arith.cmpi sge, %ioff, %c0 : i64
      scf.if %isidat {
        %dst = llvm.getelementptr %idat[%ioff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dp = llvm.getelementptr %buf[%data] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%dst, %dp, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %bv = arith.extui %crc_bad : i1 to i64
      work.reduce_yield %bv
    }
    %crcok = arith.cmpi eq, %crcbad, %c0 : i64
    cf.cond_br %crcok, ^inflate, ^done(%einval : i64)
  ^inflate:
    // mARK (header): segment k is IDAT k, inflated, unfiltered and
    // converted in parallel; any segment that does not hold up falls back
    // to the whole stream (the extension's recoverable errors).
    %mk = llvm.load %markp : !llvm.ptr -> i64
    %nidat = scf.for %i = %c0 to %nck step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %ci = arith.muli %i, %c2 : i64
      %ci1 = arith.addi %ci, %c1 : i64
      %ioff = func.call @i64_ld(%chunks, %ci1) : (!llvm.ptr, i64) -> i64
      %isidat = arith.cmpi sge, %ioff, %c0 : i64
      %one = arith.extui %isidat : i1 to i64
      %a1 = arith.addi %a, %one : i64
      scf.yield %a1 : i64
    }
    %m2 = arith.cmpi uge, %mk, %c2 : i64
    %mh = arith.cmpi ult, %mk, %h : i64
    %mi = arith.cmpi eq, %mk, %nidat : i64
    %flat = arith.cmpi eq, %il, %c0 : i64
    %ma = arith.andi %m2, %mh : i1
    %mb = arith.andi %mi, %flat : i1
    %marked = arith.andi %ma, %mb : i1
    cf.cond_br %marked, ^segs, ^whole
  ^segs:
    %ssz = layout.size @zlib_seg
    %sbytes = arith.muli %mk, %ssz : i64
    %segs = llvm.call @alloc(%sbytes) : (i64) -> !llvm.ptr
    %nosegs = llvm.icmp "eq" %segs, %null : !llvm.ptr
    cf.cond_br %nosegs, ^whole, ^segfill
  ^segfill:
    %rbs = func.call @rowbytes(%w, %bits) : (i64, i64) -> i64
    %sstride = arith.addi %rbs, %c1 : i64
    %filled = scf.for %i = %c0 to %nck step %c1 iter_args(%j = %c0) -> (i64) : i64 {
      %ci = arith.muli %i, %c2 : i64
      %ci1 = arith.addi %ci, %c1 : i64
      %pos = func.call @i64_ld(%chunks, %ci) : (!llvm.ptr, i64) -> i64
      %ioff = func.call @i64_ld(%chunks, %ci1) : (!llvm.ptr, i64) -> i64
      %isidat = arith.cmpi sge, %ioff, %c0 : i64
      %nj = scf.if %isidat -> (i64) {
        %clen = func.call @be32(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %zend = arith.addi %ioff, %clen : i64
        %j1 = arith.addi %j, %c1 : i64
        %y1 = func.call @png_mark_row(%h, %mk, %j1) : (i64, i64, i64) -> i64
        %lastj = arith.cmpi eq, %j1, %mk : i64
        %yend = arith.select %lastj, %h, %y1 : i64
        %dend = arith.muli %yend, %sstride : i64
        %so = arith.muli %j, %ssz : i64
        %sp = llvm.getelementptr %segs[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %zend, %sp, @zlib_seg::@zend : i64, !llvm.ptr
        layout.store %dend, %sp, @zlib_seg::@dend : i64, !llvm.ptr
        scf.yield %j1 : i64
      } else {
        scf.yield %j : i64
      }
      scf.yield %nj : i64
    }
    %sgot = llvm.call @zlib_decode(%raw, %rawsz, %idat, %total, %segs, %mk) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%segs) : (!llvm.ptr) -> ()
    %sexact = arith.cmpi eq, %sgot, %rawsz : i64
    cf.cond_br %sexact, ^semit, ^whole
  ^semit:
    %se = func.call @emit_segs(%raw, %zero, %out, %w, %h, %ct, %depth, %mk, %pal, %npal, %key)
        : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %sdep = arith.cmpi eq, %se, %c1 : i64
    %sok = arith.cmpi eq, %se, %c0 : i64
    %sres = arith.select %sok, %n, %se : i64
    cf.cond_br %sdep, ^emit, ^done(%sres : i64)
  ^whole:
    %znull = llvm.mlir.zero : !llvm.ptr
    %got = llvm.call @zlib_decode(%raw, %rawsz, %idat, %total, %znull, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %exact = arith.cmpi eq, %got, %rawsz : i64
    cf.cond_br %exact, ^emit, ^done(%einval : i64)
  ^emit:
    %e = func.call @emit(%raw, %zero, %out, %w, %h, %ct, %depth, %passes, %npass, %pal, %npal, %key)
        : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %res = arith.select %eok, %n, %e : i64
    cf.br ^done(%res : i64)
  ^done(%r: i64):
    func.call @freep(%idat) : (!llvm.ptr) -> ()
    func.call @freep(%raw) : (!llvm.ptr) -> ()
    func.call @freep(%zero) : (!llvm.ptr) -> ()
    llvm.call @free(%chunks) : (!llvm.ptr) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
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
}
