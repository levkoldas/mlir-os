// JPEG decoder: ITU-T T.81 | ISO/IEC 10918-1 baseline and extended
// sequential (SOF0, SOF1) and progressive (SOF2) DCT with Huffman coding,
// 8-bit samples, 1 (grayscale), 3 (Y'CbCr or RGB) or 4 (CMYK / YCCK)
// components, any sampling factors 1..4 that divide the maximum, restart
// intervals, JFIF APP0 (ITU-T T.871 10.1) and the Adobe APP14 colour
// transform.  Lossless, hierarchical and arithmetic-coded frames and
// 12-bit precision are rejected.  The pixels equal IJG libjpeg's (and
// libjpeg-turbo's) default decode exactly.
//
// Structure (section numbers are T.81's):
//   * Marker segments (B.1.1, B.2): DQT (B.2.4.1) into natural-order
//     quantisation tables, DHT (B.2.4.2) into the decoding tables MAXCODE,
//     VALPTR, MINCODE of F.2.2.3 (built per C.2), DRI (B.2.4.4), SOF (B.2.2),
//     SOS (B.2.3), APP0/APP14.
//   * Entropy decoding (@jpeg_rd, guest/layout/jpegpar.mlir): a 64-bit
//     MSB-first bit buffer fed byte by byte with 0xFF00 stuffing removed; a
//     marker stops the feed and zeros follow (F.2.2.5).  A symbol of at
//     most 8 bits is one load from the table's 8-bit lookahead (libjpeg's
//     HUFF_LOOKAHEAD, built by running DECODE on every 8-bit prefix, so it
//     agrees with DECODE on every input); a longer one compares its l-bit
//     prefix with MAXCODE[l] for l = 9..16 (DECODE, F.2.2.3).  RECEIVE/EXTEND
//     per F.2.2.1, Figure F.12.  A sequential block (F.2.2.1, F.2.2.2) is
//     one `algo.huffman_decode jpeg_block` (jpeg_huff_block below).
//   * Progressive scans (G.1.2): DC first and refinement scans (G.1.2.1),
//     AC first scans with end-of-band runs (G.1.2.2) and AC refinement with
//     correction bits and zero-history (G.1.2.3), all with the point
//     transform Al, into the frame's kept coefficients (i16, 64 per block).
//   * Interleaved scans walk MCUs (A.2.3), non-interleaved scans the
//     component's own ceil(cw/8) x ceil(ch/8) block grid (A.2.2); every
//     restart interval re-synchronises at the RSTn marker and resets the DC
//     predictions and the end-of-band run (F.2.1.3, G.1.2.2).
//   * Reconstruction: `algo.block_transform idct8x8_islow` per block
//     (media/pixkern.mlir: dequantisation and jidctint.c's integer inverse
//     DCT on vector lanes, level shift and clamping, A.3.1), skipped for
//     blocks whose AC coefficients are all zero (a constant fill); libjpeg's
//     "fancy" chroma upsampling rows (h2v1, h2v2, h1v2 triangle filters,
//     edges replicated; other factor pairs replicate samples) from
//     media/pixkern.mlir; colour through `algo.color_convert ycc_to_rgb`
//     (media/yuv.mlir, T.871 7) 8 pixels per step; RGB when an Adobe marker
//     says transform 0 or, without JFIF/Adobe markers, the component ids
//     are 'R', 'G', 'B'; Adobe CMYK (stored inverted) and YCCK as
//     R = C K / 255 per channel.
//
// Pipeline.  The frame is cut into bands of whole unit rows (MCU rows; block
// rows of a one-component frame) that tasks process independently with
// work.spawn/work.join (help-first spawning, idle CPUs steal the bands:
// sched/task.mlir); the calling task runs band 0.  A band reconstructs its
// rows (inverse DCT into the component planes) and at once upsamples and
// colour-converts the output rows that only its own planes determine, so
// the samples are converted while they are in cache.  A vertical triangle
// filter (h2v2, h1v2) reads the chroma row beyond a band's edge for the
// band's first and last output row: those rows (at most 2 per boundary)
// are converted by the calling task after the join.
//   * A sequential scan of every component (it completes the frame, B.2.3)
//     with restart intervals: the entropy-coded data splits at RSTn markers,
//     since each interval is decodable on its own (DC predictions and the
//     end-of-band run restart there, F.2.1.3).  One O(len) pass finds where
//     every interval starts; bands start at unit rows that are multiples of
//     ri / gcd(ri, units per row), where an interval starts, so each band
//     decodes entropy + dequantisation + IDCT + upsampling + colour for its
//     rows with no coefficient storage.
//   * Without restart intervals a sequential scan is entropy-decoded in
//     parallel by speculation (@spec_store: segments of at least
//     JPEG_SPEC_MIN_BYTES decoded from guessed block boundaries, which
//     self-synchronise, then re-synchronised in order, decoded into the
//     kept coefficients and DC-corrected by a prefix sum), and the bands
//     run the reconstruction in parallel.
//   * Progressive scans (G.1.2) are entropy-decoded into the kept
//     coefficients through a scan DAG, then reconstructed in parallel by
//     the bands.  The frame's first SOS fixes a width: the caller's task
//     limit, or (automatic) sched_parallel_width() (sched/width.mlir);
//     1 when less than 2 * JPEG_SCAN_MIN_BYTES of data follow.  At width 1 every scan decodes at its SOS, in stream
//     order.  Wider, each SOS snapshots the decoder (the Huffman tables
//     defined before it, the restart interval, the scan header; the
//     coefficients are shared) into the pending scans (@jpeg_sdag,
//     layout/jpegpar.mlir) and the parser skips the scan's data.  A scan
//     depends on every earlier scan that shares a component and overlaps
//     its spectral band: a refinement scan (Ah > 0) on its first scan and
//     the refinements before it.  Scans of different components or
//     disjoint bands are independent (each has its own reader, DC
//     predictions and end-of-band run, and writes other coefficients).
//     When the scans end (EOI), or JPEG_SCAN_BATCH scans are pending, the
//     pending scans decode in waves (@sdag_run): every scan whose
//     dependencies are decoded, claimed through an atomic counter by
//     min(width, wave scans, wave bytes / JPEG_SCAN_MIN_BYTES) tasks, at
//     least one, joined before the next wave.  Every coefficient sees its
//     scans in stream order, so the coefficients equal the sequential
//     decode's; a failure reports the first failed scan's status in
//     stream order.  libjpeg's default script for Y'CbCr (DC first; Y AC
//     1-5 and 6-63, Cb and Cr AC 1-63 first scans; then refinements) has
//     waves of 5, 4 and 1 scans, and the luma refinement chain (about half
//     of the data) bounds the speedup at about 2.  Measured (RT-pinned
//     vCPUs; test_jpegpar_prog's 640x480 4:2:0 frame, 24 KB, 10 scans):
//     parsing plus entropy decoding 3.75 ms on 1 CPU, 2.3-2.5 ms at width
//     4 (the whole decode, bands included, 9.9 -> 4.5 ms).
//   * Bands: min(the caller's task limit (default: the parallel width at
//     the call, sched/width.mlir: 1 + idle CPUs, 1 under host steal), 64, output
//     pixels / 65536) tasks, at least one; with one, the whole pipeline runs
//     serially on the calling task (a small sequential frame also without
//     coefficient storage).  At least 65536 output pixels per task keep the
//     spawn (a 64 KiB stack and a deque push, microseconds) near 1% of a
//     band's work.  Bands write disjoint plane rows and disjoint destination
//     rows; the join orders them before the boundary rows and the return.
//     The output is identical for every task count.
//   * Fused scaling: jpeg_decode_scaled area-scales the colour-converted
//     rows straight into the destination through the streaming scaler of
//     media/scale.mlir (one per band, for the destination rows that band's
//     own rows determine; the calling task does the rest), so no
//     full-resolution RGB image exists.  The weights are scale_area's exact
//     integers, so the result equals scale_area of jpeg_decode's output.
//   * Planar output (jpeg_decode_ycbcr, for the GPU compositor, spec
//     18.3): the same bands and reconstruction, but the emit step copies
//     each output row's visible luma samples and, on the first luma row
//     of a chroma row, that chroma row of Cb and Cr into the caller's
//     @ycbcr planes (layout/ycbcr.mlir) instead of upsampling and
//     colour-converting, so the samples are copied while in cache.
//
// API:
//   jpeg_info(buf, len, info) -> 0 | -EINVAL     reads the markers up to the
//       frame header; info is 8 x i64:
//         [0] width  [1] height  [2] components  [3] 1 progressive, 0 not
//         [4] JFIF version major << 8 | minor, or -1 without APP0 JFIF
//         [5] JFIF density units (0 none, 1 dpi, 2 dpcm)  [6] X density
//         [7] Y density
//   jpeg_decode(buf, len, out, cap) -> width * height | -EINVAL | -ENOMEM
//       decodes into out as 0xFFRRGGBB i32 words, row-major (cap words).
//       -EINVAL for malformed or unsupported streams or cap too small.
//   jpeg_decode_tasks(buf, len, out, cap, tasks): jpeg_decode with at most
//       `tasks` tasks (0: the parallel width at the call, for the bands
//       and the progressive scans; 1: serial, scans in stream order).
//   jpeg_decode_scaled(buf, len, dst, dw, dh) -> dw * dh | -EINVAL | -ENOMEM
//       decodes and area-scales to dw x dh words at dst: the words
//       scale_area(jpeg_decode(...), w, h, dst, dw, dh) produces.
//   jpeg_decode_hook(buf, len, dst, dw, dh, tasks, hook, ctx) -> the same
//       | -ECANCELED: jpeg_decode_scaled with at most `tasks` bands (0: the
//       parallel width) reporting partial results (spec 17.5): each band calls
//       hook(ctx, y0, y1) -> i64 (from its task) once its own destination
//       rows [y0, y1) are final; a nonzero return cancels the bands that
//       have not written their rows yet (they skip their work, or their
//       output if they were already decoding), and the decode then returns
//       -ECANCELED (the rows next to band boundaries are written only at
//       the end).  hook null: none.
//   jpeg_huff_block(reader, dc, ac, blk) -> 0 | -EINVAL: the guest
//       implementation of `algo.huffman_decode jpeg_block` (AlgoOps.td).
//   jpeg_ycbcr_info(buf, len, out) -> 0 | -ENOTSUP | -EINVAL | -ENOMEM:
//       out = 4 x i64 {width, height, sx, sy} when the frame is 3-component
//       Y'CbCr with luma at the maximum sampling factors and both chroma
//       components subsampled alike by sx, sy in {1, 2} (4:4:4, 4:2:2,
//       4:4:0, 4:2:0); -ENOTSUP for grayscale, RGB, CMYK, YCCK and other
//       factors (those decode through jpeg_decode only).
//   jpeg_decode_ycbcr(buf, len, frame, tasks) -> 0 | -ENOTSUP | -EINVAL |
//       -ENOMEM: decodes (any task count as jpeg_decode_tasks) into the
//       @ycbcr frame's planes: w x h luma and ceil(w / sx) x ceil(h / sy)
//       samples per chroma plane, unconverted and not upsampled.  The
//       frame's w, h, sx, sy must be jpeg_ycbcr_info's and its range
//       YCBCR_FULL (JFIF, T.871 7), else -EINVAL.
//
// Complexity: O(len) entropy decoding (O(1) per Huffman symbol of at most
// 8 bits, O(8) beyond; 256 DECODE runs per DHT table) plus an
// O(len) marker pass when restart intervals split it, O(1) vector work per
// 8x8 block for the IDCT, O(1) per output pixel for upsampling and colour
// (plus the scaler's O(w + dw) per source row and O(dw) per destination
// row) or, planar, O(1) per copied sample (w * h * (1 + 2 / (sx * sy))
// bytes), divided over the bands; progressive scans beyond width 1 add
// O(1) per scan pair for the dependencies (ns <= 4 components each) and
// O(B) per wave of B <= JPEG_SCAN_BATCH pending scans.  Memory: 1 byte per
// component sample for the planes, 2 bytes per coefficient only when
// coefficients are kept, O(width) per band, and one decoder snapshot
// (layout.size @jpeg_dec, about 10 KiB) per pending progressive scan.
module {
  // Natural (row-major) index of zig-zag position k (Figure A.6).
  llvm.mlir.global internal constant @jz_zigzag(dense<[0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]> : tensor<64xi8>) : !llvm.array<64 x i8>
  llvm.mlir.global internal constant @jz_jfif("JFIF\00")
  llvm.mlir.global internal constant @jz_adobe("Adobe")
  func.func private @sched_parallel_width() -> i64

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @up_h2v1_row(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @up_h2v2_row(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  llvm.func @up_h1v2_row(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @scale_area_rows(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scale_area_need(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_area_push(!llvm.ptr, !llvm.ptr)
  llvm.func @scale_area_free(!llvm.ptr)
  func.func private @be16_ld(!llvm.ptr) -> i64

  //===-- small helpers --------------------------------------------------===//

  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @be16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func private @zz(%k: i64) -> i64 {
    %t = llvm.mlir.addressof @jz_zigzag : !llvm.ptr
    %v = func.call @b8(%t, %k) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func private @comp(%d: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %d, @jpeg_dec::@comps[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @huff(%d: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %d, @jpeg_dec::@huff[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @coef_ld(%blk: !llvm.ptr, %z: i64) -> i64 {
    %p = llvm.getelementptr %blk[%z] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %p : !llvm.ptr -> i16
    %r = arith.extsi %v : i16 to i64
    return %r : i64
  }

  func.func private @coef_st(%blk: !llvm.ptr, %z: i64, %v: i64) {
    %p = llvm.getelementptr %blk[%z] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %p : i16, !llvm.ptr
    return
  }

  //===-- entropy-coded segment reader (F.2.2.5) ------------------------===//

  // Tops the bit buffer up to more than 56 bits.  A 0xFF byte followed by
  // 0x00 is a stuffed 0xFF; followed by anything else (or by the end of the
  // data) it is a marker: the feed stops there and zero bytes follow.
  func.func private @fill(%rd: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %buf = layout.load %rd, @jpeg_rd::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %rd, @jpeg_rd::@len : !llvm.ptr -> i64
    %pos0 = layout.load %rd, @jpeg_rd::@pos : !llvm.ptr -> i64
    %bits0 = layout.load %rd, @jpeg_rd::@bits : !llvm.ptr -> i64
    %n0 = layout.load %rd, @jpeg_rd::@nbits : !llvm.ptr -> i64
    %m0 = layout.load %rd, @jpeg_rd::@marker : !llvm.ptr -> i64
    %r:4 = scf.while (%pos = %pos0, %bits = %bits0, %n = %n0, %m = %m0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi sle, %n, %c56 : i64
      scf.condition(%more) %pos, %bits, %n, %m : i64, i64, i64, i64
    } do {
    ^bb0(%pos: i64, %bits: i64, %n: i64, %m: i64):
      %live = arith.cmpi eq, %m, %c0 : i64
      %inb = arith.cmpi ult, %pos, %len : i64
      %can = arith.andi %live, %inb : i1
      // (byte, next position, marker flag)
      %f:3 = scf.if %can -> (i64, i64, i64) {
        %b = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %isff = arith.cmpi eq, %b, %c255 : i64
        %o:3 = scf.if %isff -> (i64, i64, i64) {
          %p1 = arith.addi %pos, %c1 : i64
          %in1 = arith.cmpi ult, %p1, %len : i64
          %nb = scf.if %in1 -> (i64) {
            %x = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %c255 : i64
          }
          %stuffed = arith.cmpi eq, %nb, %c0 : i64
          %p2 = arith.addi %pos, %c2 : i64
          %ob = arith.select %stuffed, %c255, %c0 : i64
          %op = arith.select %stuffed, %p2, %pos : i64
          %om = arith.select %stuffed, %c0, %c1 : i64
          scf.yield %ob, %op, %om : i64, i64, i64
        } else {
          %p1 = arith.addi %pos, %c1 : i64
          scf.yield %b, %p1, %c0 : i64, i64, i64
        }
        scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
      } else {
        scf.yield %c0, %pos, %m : i64, i64, i64
      }
      %sh = arith.subi %c56, %n : i64
      %bv = arith.shli %f#0, %sh : i64
      %nbits = arith.ori %bits, %bv : i64
      %n8 = arith.addi %n, %c8 : i64
      scf.yield %f#1, %nbits, %n8, %f#2 : i64, i64, i64, i64
    }
    layout.store %r#0, %rd, @jpeg_rd::@pos : i64, !llvm.ptr
    layout.store %r#1, %rd, @jpeg_rd::@bits : i64, !llvm.ptr
    layout.store %r#2, %rd, @jpeg_rd::@nbits : i64, !llvm.ptr
    layout.store %r#3, %rd, @jpeg_rd::@marker : i64, !llvm.ptr
    %fed0 = layout.load %rd, @jpeg_rd::@fed : !llvm.ptr -> i64
    %added = arith.subi %r#2, %n0 : i64
    %fed1 = arith.addi %fed0, %added : i64
    layout.store %fed1, %rd, @jpeg_rd::@fed : i64, !llvm.ptr
    return
  }

  // The next n bits (0 <= n <= 16) as an unsigned value.
  func.func private @getbits(%rd: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %zero = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %c0 : i64
    } else {
      %nb = layout.load %rd, @jpeg_rd::@nbits : !llvm.ptr -> i64
      %short = arith.cmpi slt, %nb, %n : i64
      scf.if %short {
        func.call @fill(%rd) : (!llvm.ptr) -> ()
      }
      %bits = layout.load %rd, @jpeg_rd::@bits : !llvm.ptr -> i64
      %nb2 = layout.load %rd, @jpeg_rd::@nbits : !llvm.ptr -> i64
      %sh = arith.subi %c64, %n : i64
      %v = arith.shrui %bits, %sh : i64
      %rest = arith.shli %bits, %n : i64
      %left = arith.subi %nb2, %n : i64
      layout.store %rest, %rd, @jpeg_rd::@bits : i64, !llvm.ptr
      layout.store %left, %rd, @jpeg_rd::@nbits : i64, !llvm.ptr
      scf.yield %v : i64
    }
    return %r : i64
  }

  // RECEIVE(s) then EXTEND (F.2.2.1): s bits as a signed difference.
  func.func private @receive_extend(%rd: !llvm.ptr, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.cmpi eq, %s, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %c0 : i64
    } else {
      %v = func.call @getbits(%rd, %s) : (!llvm.ptr, i64) -> i64
      %s1 = arith.subi %s, %c1 : i64
      %vt = arith.shli %c1, %s1 : i64
      %neg = arith.cmpi ult, %v, %vt : i64
      %full = arith.shli %c1, %s : i64
      %adj0 = arith.subi %v, %full : i64
      %adj = arith.addi %adj0, %c1 : i64
      %x = arith.select %neg, %adj, %v : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // DECODE (F.2.2.3) with table h: the symbol, or -1 for a code no table
  // entry has.  The 8-bit lookahead table resolves codes of up to 8 bits
  // with one load (most symbols: libjpeg's jdhuff.c fast path); longer
  // codes continue the MAXCODE comparison from length 9.
  func.func private @decode_sym(%rd: !llvm.ptr, %h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %nb = layout.load %rd, @jpeg_rd::@nbits : !llvm.ptr -> i64
    %short = arith.cmpi slt, %nb, %c16 : i64
    scf.if %short {
      func.call @fill(%rd) : (!llvm.ptr) -> ()
    }
    %bits = layout.load %rd, @jpeg_rd::@bits : !llvm.ptr -> i64
    %nb2 = layout.load %rd, @jpeg_rd::@nbits : !llvm.ptr -> i64
    %code16 = arith.shrui %bits, %c48 : i64
    %top8 = arith.shrui %bits, %c56 : i64
    %e16 = layout.load %h, @jpeg_huff::@look[%top8] : !llvm.ptr -> i16
    %e = arith.extui %e16 : i16 to i64
    %fast = arith.cmpi ne, %e, %c0 : i64
    %res:2 = scf.if %fast -> (i64, i64) {
      %len = arith.shrui %e, %c8 : i64
      %sym = arith.andi %e, %c255 : i64
      scf.yield %len, %sym : i64, i64
    } else {
      %r:2 = scf.while (%l = %c9, %sym = %cm1) : (i64, i64) -> (i64, i64) {
        %none = arith.cmpi slt, %sym, %c0 : i64
        %inr = arith.cmpi sle, %l, %c16 : i64
        %go = arith.andi %none, %inr : i1
        scf.condition(%go) %l, %sym : i64, i64
      } do {
      ^bb0(%l: i64, %sym: i64):
        %sh = arith.subi %c16, %l : i64
        %code = arith.shrui %code16, %sh : i64
        %mx32 = layout.load %h, @jpeg_huff::@maxcode[%l] : !llvm.ptr -> i32
        %mx = arith.extsi %mx32 : i32 to i64
        %hit = arith.cmpi sle, %code, %mx : i64
        %s = scf.if %hit -> (i64) {
          %vp32 = layout.load %h, @jpeg_huff::@valptr[%l] : !llvm.ptr -> i32
          %mc32 = layout.load %h, @jpeg_huff::@mincode[%l] : !llvm.ptr -> i32
          %vp = arith.extsi %vp32 : i32 to i64
          %mc = arith.extsi %mc32 : i32 to i64
          %off = arith.subi %code, %mc : i64
          %idx = arith.addi %vp, %off : i64
          %v8 = layout.load %h, @jpeg_huff::@vals[%idx] : !llvm.ptr -> i8
          %v = arith.extui %v8 : i8 to i64
          scf.yield %v : i64
        } else {
          scf.yield %cm1 : i64
        }
        %l1 = arith.addi %l, %c1 : i64
        scf.yield %l1, %s : i64, i64
      }
      %used = arith.subi %r#0, %c1 : i64
      scf.yield %used, %r#1 : i64, i64
    }
    %found = arith.cmpi sge, %res#1, %c0 : i64
    scf.if %found {
      %rest = arith.shli %bits, %res#0 : i64
      %left = arith.subi %nb2, %res#0 : i64
      layout.store %rest, %rd, @jpeg_rd::@bits : i64, !llvm.ptr
      layout.store %left, %rd, @jpeg_rd::@nbits : i64, !llvm.ptr
    }
    return %res#1 : i64
  }

  //===-- marker segments -----------------------------------------------===//

  // DQT (B.2.4.1): one or more tables, 8- or 16-bit, stored in natural order.
  func.func private @read_dqt(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %r:2 = scf.while (%i = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %err : i64, i64
    } do {
    ^bb0(%i: i64, %err: i64):
      %pt = func.call @b8(%s, %i) : (!llvm.ptr, i64) -> i64
      %pq = arith.shrui %pt, %c4 : i64
      %tq = arith.andi %pt, %c15 : i64
      %pq1 = arith.addi %pq, %c1 : i64
      %size = arith.muli %pq1, %c64 : i64
      %body = arith.addi %i, %c1 : i64
      %end = arith.addi %body, %size : i64
      %fits = arith.cmpi sle, %end, %n : i64
      %pq_ok = arith.cmpi ule, %pq, %c1 : i64
      %tq_ok = arith.cmpi ule, %tq, %c3 : i64
      %a = arith.andi %fits, %pq_ok : i1
      %good = arith.andi %a, %tq_ok : i1
      %nx:2 = scf.if %good -> (i64, i64) {
        %wide = arith.cmpi eq, %pq, %c1 : i64
        %base = arith.muli %tq, %c64 : i64
        scf.for %k = %c0 to %c64 step %c1 : i64 {
          %v = scf.if %wide -> (i64) {
            %k2 = arith.muli %k, %c2 : i64
            %o = arith.addi %body, %k2 : i64
            %x = func.call @be16(%s, %o) : (!llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            %o = arith.addi %body, %k : i64
            %x = func.call @b8(%s, %o) : (!llvm.ptr, i64) -> i64
            scf.yield %x : i64
          }
          %z = func.call @zz(%k) : (i64) -> i64
          %qi = arith.addi %base, %z : i64
          %v32 = arith.trunci %v : i64 to i32
          layout.store %v32, %d, @jpeg_dec::@qt[%qi] : i32, !llvm.ptr
        }
        scf.yield %end, %c0 : i64, i64
      } else {
        scf.yield %i, %einval : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    return %r#1 : i64
  }

  // Generates the F.2.2.3 decoding tables from the BITS counts (C.2):
  // codes of each length are consecutive, and the first code of length
  // l + 1 is (last code of length l + 1) << 1.  Then the 8-bit lookahead
  // table (libjpeg's HUFF_LOOKAHEAD): entry p is (l << 8) | symbol for the
  // first length l <= 8 at which DECODE matches the bits p (read MSB
  // first), 0 when it needs more than 8 bits; filled by running DECODE on
  // every p, so it agrees with the slow path on every input, malformed
  // tables included.
  func.func private @build_huff(%h: !llvm.ptr, %counts: !llvm.ptr, %vals: !llvm.ptr, %total: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %r:2 = scf.for %l = %c1 to %c17 step %c1 iter_args(%code = %c0, %k = %c0) -> (i64, i64) : i64 {
      %l0 = arith.subi %l, %c1 : i64
      %nl = func.call @b8(%counts, %l0) : (!llvm.ptr, i64) -> i64
      %k32 = arith.trunci %k : i64 to i32
      %code32 = arith.trunci %code : i64 to i32
      layout.store %k32, %h, @jpeg_huff::@valptr[%l] : i32, !llvm.ptr
      layout.store %code32, %h, @jpeg_huff::@mincode[%l] : i32, !llvm.ptr
      %end = arith.addi %code, %nl : i64
      %last = arith.subi %end, %c1 : i64
      %empty = arith.cmpi eq, %nl, %c0 : i64
      %mx = arith.select %empty, %cm1, %last : i64
      %mx32 = arith.trunci %mx : i64 to i32
      layout.store %mx32, %h, @jpeg_huff::@maxcode[%l] : i32, !llvm.ptr
      %k2 = arith.addi %k, %nl : i64
      %next = arith.shli %end, %c1 : i64
      scf.yield %next, %k2 : i64, i64
    }
    %dst = layout.addr %h, @jpeg_huff::@vals : !llvm.ptr
    %cp = llvm.call @memcpy(%dst, %vals, %total) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.for %p = %c0 to %c256 step %c1 : i64 {
      %f:2 = scf.while (%l = %c1, %e = %c0) : (i64, i64) -> (i64, i64) {
        %none = arith.cmpi eq, %e, %c0 : i64
        %inr = arith.cmpi ult, %l, %c9 : i64
        %go = arith.andi %none, %inr : i1
        scf.condition(%go) %l, %e : i64, i64
      } do {
      ^bb0(%l: i64, %e: i64):
        %sh = arith.subi %c8, %l : i64
        %code = arith.shrui %p, %sh : i64
        %mx32 = layout.load %h, @jpeg_huff::@maxcode[%l] : !llvm.ptr -> i32
        %mx = arith.extsi %mx32 : i32 to i64
        %hit = arith.cmpi sle, %code, %mx : i64
        %ne = scf.if %hit -> (i64) {
          %vp32 = layout.load %h, @jpeg_huff::@valptr[%l] : !llvm.ptr -> i32
          %mc32 = layout.load %h, @jpeg_huff::@mincode[%l] : !llvm.ptr -> i32
          %vp = arith.extsi %vp32 : i32 to i64
          %mc = arith.extsi %mc32 : i32 to i64
          %off = arith.subi %code, %mc : i64
          %idx = arith.addi %vp, %off : i64
          %v8 = layout.load %h, @jpeg_huff::@vals[%idx] : !llvm.ptr -> i8
          %v = arith.extui %v8 : i8 to i64
          %ls = arith.shli %l, %c8 : i64
          %ent = arith.ori %ls, %v : i64
          scf.yield %ent : i64
        } else {
          scf.yield %c0 : i64
        }
        %l1 = arith.addi %l, %c1 : i64
        scf.yield %l1, %ne : i64, i64
      }
      %e16 = arith.trunci %f#1 : i64 to i16
      layout.store %e16, %h, @jpeg_huff::@look[%p] : i16, !llvm.ptr
    }
    layout.store %c1, %h, @jpeg_huff::@present : i64, !llvm.ptr
    return
  }

  // DHT (B.2.4.2): one or more tables; class 0 (DC) goes to huff[th],
  // class 1 (AC) to huff[4 + th].
  func.func private @read_dht(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c256 = arith.constant 256 : i64
    %einval = arith.constant -22 : i64
    %r:2 = scf.while (%i = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %err : i64, i64
    } do {
    ^bb0(%i: i64, %err: i64):
      %hdr_end = arith.addi %i, %c17 : i64
      %hdr_fits = arith.cmpi sle, %hdr_end, %n : i64
      %nx:2 = scf.if %hdr_fits -> (i64, i64) {
        %tcth = func.call @b8(%s, %i) : (!llvm.ptr, i64) -> i64
        %tc = arith.shrui %tcth, %c4 : i64
        %th = arith.andi %tcth, %c15 : i64
        %i1 = arith.addi %i, %c1 : i64
        %counts = llvm.getelementptr %s[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %total = scf.for %l = %c0 to %c16 step %c1 iter_args(%t = %c0) -> (i64) : i64 {
          %v = func.call @b8(%counts, %l) : (!llvm.ptr, i64) -> i64
          %t1 = arith.addi %t, %v : i64
          scf.yield %t1 : i64
        }
        %end = arith.addi %hdr_end, %total : i64
        %fits = arith.cmpi sle, %end, %n : i64
        %tot_ok = arith.cmpi ule, %total, %c256 : i64
        %tc_ok = arith.cmpi ule, %tc, %c1 : i64
        %th_ok = arith.cmpi ule, %th, %c3 : i64
        %a = arith.andi %fits, %tot_ok : i1
        %b = arith.andi %tc_ok, %th_ok : i1
        %good = arith.andi %a, %b : i1
        %res:2 = scf.if %good -> (i64, i64) {
          %tc4 = arith.muli %tc, %c4 : i64
          %slot = arith.addi %tc4, %th : i64
          %h = func.call @huff(%d, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          %vals = llvm.getelementptr %s[%hdr_end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @build_huff(%h, %counts, %vals, %total) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          scf.yield %end, %c0 : i64, i64
        } else {
          scf.yield %i, %einval : i64, i64
        }
        scf.yield %res#0, %res#1 : i64, i64
      } else {
        scf.yield %i, %einval : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    return %r#1 : i64
  }

  // APP0 (T.871 10.1): "JFIF\0", version, units, densities.
  func.func private @read_app0(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %z32 = arith.constant 0 : i32
    %long = arith.cmpi sge, %n, %c14 : i64
    scf.if %long {
      %id = llvm.mlir.addressof @jz_jfif : !llvm.ptr
      %cmp = llvm.call @memcmp(%s, %id, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is = arith.cmpi eq, %cmp, %z32 : i32
      scf.if %is {
        %maj = func.call @b8(%s, %c5) : (!llvm.ptr, i64) -> i64
        %min = func.call @b8(%s, %c6) : (!llvm.ptr, i64) -> i64
        %majs = arith.shli %maj, %c8 : i64
        %ver = arith.ori %majs, %min : i64
        %units = func.call @b8(%s, %c7) : (!llvm.ptr, i64) -> i64
        %xd = func.call @be16(%s, %c8) : (!llvm.ptr, i64) -> i64
        %yd = func.call @be16(%s, %c10) : (!llvm.ptr, i64) -> i64
        layout.store %ver, %d, @jpeg_dec::@jfif : i64, !llvm.ptr
        layout.store %units, %d, @jpeg_dec::@units : i64, !llvm.ptr
        layout.store %xd, %d, @jpeg_dec::@xdensity : i64, !llvm.ptr
        layout.store %yd, %d, @jpeg_dec::@ydensity : i64, !llvm.ptr
      }
    }
    return
  }

  // APP14 "Adobe": version, flags0, flags1, then the colour transform byte.
  func.func private @read_app14(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %z32 = arith.constant 0 : i32
    %long = arith.cmpi sge, %n, %c12 : i64
    scf.if %long {
      %id = llvm.mlir.addressof @jz_adobe : !llvm.ptr
      %cmp = llvm.call @memcmp(%s, %id, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is = arith.cmpi eq, %cmp, %z32 : i32
      scf.if %is {
        %t = func.call @b8(%s, %c11) : (!llvm.ptr, i64) -> i64
        layout.store %t, %d, @jpeg_dec::@adobe : i64, !llvm.ptr
      }
    }
    return
  }

  // SOF0/1/2 (B.2.2).
  func.func private @read_sof(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %sof2 = arith.constant 194 : i64
    %einval = arith.constant -22 : i64
    %seen = layout.load %d, @jpeg_dec::@frame : !llvm.ptr -> i64
    %first = arith.cmpi eq, %seen, %c0 : i64
    %long = arith.cmpi sge, %n, %c6 : i64
    %ok0 = arith.andi %first, %long : i1
    cf.cond_br %ok0, ^hdr, ^bad
  ^hdr:
    %p = func.call @b8(%s, %c0) : (!llvm.ptr, i64) -> i64
    %y = func.call @be16(%s, %c1) : (!llvm.ptr, i64) -> i64
    %x = func.call @be16(%s, %c3) : (!llvm.ptr, i64) -> i64
    %nf = func.call @b8(%s, %c5) : (!llvm.ptr, i64) -> i64
    %p8 = arith.cmpi eq, %p, %c8 : i64
    %ypos = arith.cmpi ugt, %y, %c0 : i64
    %xpos = arith.cmpi ugt, %x, %c0 : i64
    %nf1 = arith.cmpi eq, %nf, %c1 : i64
    %nf3 = arith.cmpi eq, %nf, %c3 : i64
    %nf4 = arith.cmpi eq, %nf, %c4 : i64
    %nf13 = arith.ori %nf1, %nf3 : i1
    %nfok = arith.ori %nf13, %nf4 : i1
    %nf3x = arith.muli %nf, %c3 : i64
    %need = arith.addi %nf3x, %c6 : i64
    %fits = arith.cmpi sle, %need, %n : i64
    %a1 = arith.andi %p8, %ypos : i1
    %a2 = arith.andi %a1, %xpos : i1
    %a3 = arith.andi %a2, %nfok : i1
    %a4 = arith.andi %a3, %fits : i1
    cf.cond_br %a4, ^comps, ^bad
  ^comps:
    // Component specifications; hmax/vmax; every factor 1..4, tq <= 3.
    %cs:3 = scf.for %i = %c0 to %nf step %c1 iter_args(%hm = %c0, %vm = %c0, %okc = %c1) -> (i64, i64, i64) : i64 {
      %i3 = arith.muli %i, %c3 : i64
      %o = arith.addi %i3, %c6 : i64
      %id = func.call @b8(%s, %o) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %o, %c1 : i64
      %hv = func.call @b8(%s, %o1) : (!llvm.ptr, i64) -> i64
      %o2 = arith.addi %o, %c2 : i64
      %tq = func.call @b8(%s, %o2) : (!llvm.ptr, i64) -> i64
      %h = arith.shrui %hv, %c4 : i64
      %v = arith.andi %hv, %c15 : i64
      %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %id, %c, @jpeg_comp::@id : i64, !llvm.ptr
      layout.store %h, %c, @jpeg_comp::@h : i64, !llvm.ptr
      layout.store %v, %c, @jpeg_comp::@v : i64, !llvm.ptr
      layout.store %tq, %c, @jpeg_comp::@tq : i64, !llvm.ptr
      %h1 = arith.cmpi uge, %h, %c1 : i64
      %h4 = arith.cmpi ule, %h, %c4 : i64
      %v1 = arith.cmpi uge, %v, %c1 : i64
      %v4 = arith.cmpi ule, %v, %c4 : i64
      %t3 = arith.cmpi ule, %tq, %c3 : i64
      %b1 = arith.andi %h1, %h4 : i1
      %b2 = arith.andi %v1, %v4 : i1
      %b3 = arith.andi %b1, %b2 : i1
      %b4 = arith.andi %b3, %t3 : i1
      %okn = arith.select %b4, %okc, %c0 : i64
      %hm1 = arith.maxui %hm, %h : i64
      %vm1 = arith.maxui %vm, %v : i64
      scf.yield %hm1, %vm1, %okn : i64, i64, i64
    }
    %okc = arith.cmpi eq, %cs#2, %c1 : i64
    cf.cond_br %okc, ^grid, ^bad
  ^grid:
    %hmax = arith.addi %cs#0, %c0 : i64
    %vmax = arith.addi %cs#1, %c0 : i64
    %h8 = arith.muli %hmax, %c8 : i64
    %v8 = arith.muli %vmax, %c8 : i64
    %xr = arith.addi %x, %h8 : i64
    %xr1 = arith.subi %xr, %c1 : i64
    %mcux = arith.divui %xr1, %h8 : i64
    %yr = arith.addi %y, %v8 : i64
    %yr1 = arith.subi %yr, %c1 : i64
    %mcuy = arith.divui %yr1, %v8 : i64
    // Each factor must divide the maximum (integral upsampling).
    %div = scf.for %i = %c0 to %nf step %c1 iter_args(%okd = %c1) -> (i64) : i64 {
      %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = layout.load %c, @jpeg_comp::@h : !llvm.ptr -> i64
      %v = layout.load %c, @jpeg_comp::@v : !llvm.ptr -> i64
      %hr = arith.remui %hmax, %h : i64
      %vr = arith.remui %vmax, %v : i64
      %hz = arith.cmpi eq, %hr, %c0 : i64
      %vz = arith.cmpi eq, %vr, %c0 : i64
      %both = arith.andi %hz, %vz : i1
      %bw = arith.muli %mcux, %h : i64
      %bh = arith.muli %mcuy, %v : i64
      %xh = arith.muli %x, %h : i64
      %xh1 = arith.addi %xh, %hmax : i64
      %xh2 = arith.subi %xh1, %c1 : i64
      %cw = arith.divui %xh2, %hmax : i64
      %yv = arith.muli %y, %v : i64
      %yv1 = arith.addi %yv, %vmax : i64
      %yv2 = arith.subi %yv1, %c1 : i64
      %ch = arith.divui %yv2, %vmax : i64
      layout.store %bw, %c, @jpeg_comp::@bw : i64, !llvm.ptr
      layout.store %bh, %c, @jpeg_comp::@bh : i64, !llvm.ptr
      layout.store %cw, %c, @jpeg_comp::@cw : i64, !llvm.ptr
      layout.store %ch, %c, @jpeg_comp::@ch : i64, !llvm.ptr
      %okn = arith.select %both, %okd, %c0 : i64
      scf.yield %okn : i64
    }
    %okdiv = arith.cmpi eq, %div, %c1 : i64
    cf.cond_br %okdiv, ^store, ^bad
  ^store:
    %prog = arith.cmpi eq, %m, %sof2 : i64
    %progv = arith.extui %prog : i1 to i64
    layout.store %c1, %d, @jpeg_dec::@frame : i64, !llvm.ptr
    layout.store %progv, %d, @jpeg_dec::@progressive : i64, !llvm.ptr
    layout.store %x, %d, @jpeg_dec::@width : i64, !llvm.ptr
    layout.store %y, %d, @jpeg_dec::@height : i64, !llvm.ptr
    layout.store %nf, %d, @jpeg_dec::@ncomp : i64, !llvm.ptr
    layout.store %hmax, %d, @jpeg_dec::@hmax : i64, !llvm.ptr
    layout.store %vmax, %d, @jpeg_dec::@vmax : i64, !llvm.ptr
    layout.store %mcux, %d, @jpeg_dec::@mcux : i64, !llvm.ptr
    layout.store %mcuy, %d, @jpeg_dec::@mcuy : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  //===-- block decoding --------------------------------------------------===//

  // algo.huffman_decode jpeg_block: one sequential block (F.2.2.1, F.2.2.2)
  // into blk, natural order: the DC difference at 0, then run/size AC codes
  // until EOB or position 63; every other coefficient zero.
  func.func @jpeg_huff_block(%r: !llvm.ptr, %hdc: !llvm.ptr, %hac: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %z8 = arith.constant 0 : i8
    %einval = arith.constant -22 : i64
    %clr = llvm.call @memset(%blk, %z8, %c128) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t = func.call @decode_sym(%r, %hdc) : (!llvm.ptr, !llvm.ptr) -> i64
    %tok0 = arith.cmpi sge, %t, %c0 : i64
    %tok1 = arith.cmpi sle, %t, %c11 : i64
    %tok = arith.andi %tok0, %tok1 : i1
    cf.cond_br %tok, ^dc, ^bad
  ^dc:
    %diff = func.call @receive_extend(%r, %t) : (!llvm.ptr, i64) -> i64
    func.call @coef_st(%blk, %c0, %diff) : (!llvm.ptr, i64, i64) -> ()
    %res:2 = scf.while (%k = %c1, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %k, %c64 : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %k, %err : i64, i64
    } do {
    ^bb0(%k: i64, %err: i64):
      %rs = func.call @decode_sym(%r, %hac) : (!llvm.ptr, !llvm.ptr) -> i64
      %valid = arith.cmpi sge, %rs, %c0 : i64
      %nx:2 = scf.if %valid -> (i64, i64) {
        %run = arith.shrui %rs, %c4 : i64
        %s = arith.andi %rs, %c15 : i64
        %eob = arith.cmpi eq, %s, %c0 : i64
        %step:2 = scf.if %eob -> (i64, i64) {
          %zrl = arith.cmpi eq, %run, %c15 : i64
          %k16 = arith.addi %k, %c16 : i64
          %kn = arith.select %zrl, %k16, %c64 : i64
          scf.yield %kn, %c0 : i64, i64
        } else {
          %kr = arith.addi %k, %run : i64
          %inr = arith.cmpi sle, %kr, %c63 : i64
          %w:2 = scf.if %inr -> (i64, i64) {
            %v = func.call @receive_extend(%r, %s) : (!llvm.ptr, i64) -> i64
            %z = func.call @zz(%kr) : (i64) -> i64
            func.call @coef_st(%blk, %z, %v) : (!llvm.ptr, i64, i64) -> ()
            %kn = arith.addi %kr, %c1 : i64
            scf.yield %kn, %c0 : i64, i64
          } else {
            scf.yield %k, %einval : i64, i64
          }
          scf.yield %w#0, %w#1 : i64, i64
        }
        scf.yield %step#0, %step#1 : i64, i64
      } else {
        scf.yield %k, %einval : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    return %res#1 : i64
  ^bad:
    return %einval : i64
  }

  // Progressive DC scans (G.1.2.1): the first scan codes the DC difference
  // scaled by 2^Al, a refinement scan one more bit of every DC.
  func.func private @blk_dc(%d: !llvm.ptr, %r: !llvm.ptr, %ci: i64, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %einval = arith.constant -22 : i64
    %ah = layout.load %d, @jpeg_dec::@ah : !llvm.ptr -> i64
    %al = layout.load %d, @jpeg_dec::@al : !llvm.ptr -> i64
    %first = arith.cmpi eq, %ah, %c0 : i64
    cf.cond_br %first, ^first, ^refine
  ^first:
    %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %td = layout.load %c, @jpeg_comp::@td : !llvm.ptr -> i64
    %hdc = func.call @huff(%d, %td) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @decode_sym(%r, %hdc) : (!llvm.ptr, !llvm.ptr) -> i64
    %tok0 = arith.cmpi sge, %t, %c0 : i64
    %tok1 = arith.cmpi sle, %t, %c11 : i64
    %tok = arith.andi %tok0, %tok1 : i1
    cf.cond_br %tok, ^dc, ^bad
  ^dc:
    %diff = func.call @receive_extend(%r, %t) : (!llvm.ptr, i64) -> i64
    %pred = layout.load %r, @jpeg_rd::@pred[%ci] : !llvm.ptr -> i64
    %dc = arith.addi %pred, %diff : i64
    layout.store %dc, %r, @jpeg_rd::@pred[%ci] : i64, !llvm.ptr
    %scaled = arith.shli %dc, %al : i64
    func.call @coef_st(%blk, %c0, %scaled) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^refine:
    %bit = func.call @getbits(%r, %c1) : (!llvm.ptr, i64) -> i64
    %set = arith.cmpi ne, %bit, %c0 : i64
    scf.if %set {
      %old = func.call @coef_ld(%blk, %c0) : (!llvm.ptr, i64) -> i64
      %p1 = arith.shli %c1, %al : i64
      %new = arith.ori %old, %p1 : i64
      func.call @coef_st(%blk, %c0, %new) : (!llvm.ptr, i64, i64) -> ()
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  // Progressive AC first scan (G.1.2.2): coefficients Ss..Se scaled by
  // 2^Al; EOBn codes an end-of-band run over the following blocks.
  func.func private @blk_ac_first(%d: !llvm.ptr, %r: !llvm.ptr, %c: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %einval = arith.constant -22 : i64
    %eob0 = layout.load %r, @jpeg_rd::@eobrun : !llvm.ptr -> i64
    %inrun = arith.cmpi sgt, %eob0, %c0 : i64
    cf.cond_br %inrun, ^skip, ^decode
  ^skip:
    %eob1 = arith.subi %eob0, %c1 : i64
    layout.store %eob1, %r, @jpeg_rd::@eobrun : i64, !llvm.ptr
    return %c0 : i64
  ^decode:
    %ss = layout.load %d, @jpeg_dec::@ss : !llvm.ptr -> i64
    %se = layout.load %d, @jpeg_dec::@se : !llvm.ptr -> i64
    %al = layout.load %d, @jpeg_dec::@al : !llvm.ptr -> i64
    %ta = layout.load %c, @jpeg_comp::@ta : !llvm.ptr -> i64
    %ta4 = arith.addi %ta, %c4 : i64
    %hac = func.call @huff(%d, %ta4) : (!llvm.ptr, i64) -> !llvm.ptr
    // state: k, err, done
    %res:3 = scf.while (%k = %ss, %err = %c0, %done = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi sle, %k, %se : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %live = arith.cmpi eq, %done, %c0 : i64
      %g1 = arith.andi %more, %ok : i1
      %go = arith.andi %g1, %live : i1
      scf.condition(%go) %k, %err, %done : i64, i64, i64
    } do {
    ^bb0(%k: i64, %err: i64, %done: i64):
      %rs = func.call @decode_sym(%r, %hac) : (!llvm.ptr, !llvm.ptr) -> i64
      %valid = arith.cmpi sge, %rs, %c0 : i64
      %nx:3 = scf.if %valid -> (i64, i64, i64) {
        %run = arith.shrui %rs, %c4 : i64
        %s = arith.andi %rs, %c15 : i64
        %zs = arith.cmpi eq, %s, %c0 : i64
        %st:3 = scf.if %zs -> (i64, i64, i64) {
          %eobn = arith.cmpi slt, %run, %c15 : i64
          %e:3 = scf.if %eobn -> (i64, i64, i64) {
            %one = arith.shli %c1, %run : i64
            %extra = func.call @getbits(%r, %run) : (!llvm.ptr, i64) -> i64
            %tot = arith.addi %one, %extra : i64
            %left = arith.subi %tot, %c1 : i64
            layout.store %left, %r, @jpeg_rd::@eobrun : i64, !llvm.ptr
            scf.yield %k, %c0, %c1 : i64, i64, i64
          } else {
            %k16 = arith.addi %k, %c16 : i64
            scf.yield %k16, %c0, %c0 : i64, i64, i64
          }
          scf.yield %e#0, %e#1, %e#2 : i64, i64, i64
        } else {
          %kr = arith.addi %k, %run : i64
          %inr = arith.cmpi sle, %kr, %c63 : i64
          %w:3 = scf.if %inr -> (i64, i64, i64) {
            %v = func.call @receive_extend(%r, %s) : (!llvm.ptr, i64) -> i64
            %vs = arith.shli %v, %al : i64
            %z = func.call @zz(%kr) : (i64) -> i64
            func.call @coef_st(%blk, %z, %vs) : (!llvm.ptr, i64, i64) -> ()
            %kn = arith.addi %kr, %c1 : i64
            scf.yield %kn, %c0, %c0 : i64, i64, i64
          } else {
            scf.yield %k, %einval, %c0 : i64, i64, i64
          }
          scf.yield %w#0, %w#1, %w#2 : i64, i64, i64
        }
        scf.yield %st#0, %st#1, %st#2 : i64, i64, i64
      } else {
        scf.yield %k, %einval, %c0 : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
    }
    return %res#1 : i64
  }

  // Correction bit for a coefficient already nonzero (G.1.2.3): when the
  // bit is 1 and bit Al of |coef| is clear, |coef| grows by 2^Al.
  func.func private @refine_one(%r: !llvm.ptr, %blk: !llvm.ptr, %z: i64, %p1: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %coef = func.call @coef_ld(%blk, %z) : (!llvm.ptr, i64) -> i64
    %bit = func.call @getbits(%r, %c1) : (!llvm.ptr, i64) -> i64
    %set = arith.cmpi ne, %bit, %c0 : i64
    %has = arith.andi %coef, %p1 : i64
    %clear = arith.cmpi eq, %has, %c0 : i64
    %upd = arith.andi %set, %clear : i1
    scf.if %upd {
      %pos = arith.cmpi sge, %coef, %c0 : i64
      %m1 = arith.subi %c0, %p1 : i64
      %delta = arith.select %pos, %p1, %m1 : i64
      %nv = arith.addi %coef, %delta : i64
      func.call @coef_st(%blk, %z, %nv) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Progressive AC refinement scan (G.1.2.3): each code places one new
  // coefficient of magnitude 2^Al after skipping `run` zero-history
  // positions, sending correction bits for the nonzero coefficients it
  // passes; EOBn refines the rest of the band in this and the next blocks.
  func.func private @blk_ac_refine(%d: !llvm.ptr, %r: !llvm.ptr, %c: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %einval = arith.constant -22 : i64
    %ss = layout.load %d, @jpeg_dec::@ss : !llvm.ptr -> i64
    %se = layout.load %d, @jpeg_dec::@se : !llvm.ptr -> i64
    %al = layout.load %d, @jpeg_dec::@al : !llvm.ptr -> i64
    %ta = layout.load %c, @jpeg_comp::@ta : !llvm.ptr -> i64
    %ta4 = arith.addi %ta, %c4 : i64
    %hac = func.call @huff(%d, %ta4) : (!llvm.ptr, i64) -> !llvm.ptr
    %p1 = arith.shli %c1, %al : i64
    %m1 = arith.subi %c0, %p1 : i64
    %eob0 = layout.load %r, @jpeg_rd::@eobrun : !llvm.ptr -> i64
    %coded = arith.cmpi sle, %eob0, %c0 : i64
    // Codes until EOB or the band end: state k, err, eobrun, done.
    %a:4 = scf.if %coded -> (i64, i64, i64, i64) {
      %w:4 = scf.while (%k = %ss, %err = %c0, %eob = %eob0, %done = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
        %more = arith.cmpi sle, %k, %se : i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %live = arith.cmpi eq, %done, %c0 : i64
        %g1 = arith.andi %more, %ok : i1
        %go = arith.andi %g1, %live : i1
        scf.condition(%go) %k, %err, %eob, %done : i64, i64, i64, i64
      } do {
      ^bb0(%k: i64, %err: i64, %eob: i64, %done: i64):
        %rs = func.call @decode_sym(%r, %hac) : (!llvm.ptr, !llvm.ptr) -> i64
        %valid = arith.cmpi sge, %rs, %c0 : i64
        %run = arith.shrui %rs, %c4 : i64
        %s = arith.andi %rs, %c15 : i64
        %zs = arith.cmpi eq, %s, %c0 : i64
        %s1 = arith.cmpi eq, %s, %c1 : i64
        %eobn = arith.cmpi slt, %run, %c15 : i64
        %isend = arith.andi %zs, %eobn : i1
        %ssz = arith.ori %zs, %s1 : i1
        %good = arith.andi %valid, %ssz : i1
        %nx:4 = scf.if %good -> (i64, i64, i64, i64) {
          %step:4 = scf.if %isend -> (i64, i64, i64, i64) {
            %one = arith.shli %c1, %run : i64
            %extra = func.call @getbits(%r, %run) : (!llvm.ptr, i64) -> i64
            %tot = arith.addi %one, %extra : i64
            scf.yield %k, %c0, %tot, %c1 : i64, i64, i64, i64
          } else {
            // s == 1: the new coefficient's sign; s == 0 (ZRL): none.
            %v = scf.if %s1 -> (i64) {
              %sign = func.call @getbits(%r, %c1) : (!llvm.ptr, i64) -> i64
              %neg = arith.cmpi eq, %sign, %c0 : i64
              %sv = arith.select %neg, %m1, %p1 : i64
              scf.yield %sv : i64
            } else {
              scf.yield %c0 : i64
            }
            // Advance over the zero history: state k, run left, placed.
            %h:3 = scf.while (%kk = %k, %rl = %run, %placed = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
              %more = arith.cmpi sle, %kk, %se : i64
              %open = arith.cmpi eq, %placed, %c0 : i64
              %go = arith.andi %more, %open : i1
              scf.condition(%go) %kk, %rl, %placed : i64, i64, i64
            } do {
            ^bb0(%kk: i64, %rl: i64, %placed: i64):
              %z = func.call @zz(%kk) : (i64) -> i64
              %coef = func.call @coef_ld(%blk, %z) : (!llvm.ptr, i64) -> i64
              %nz = arith.cmpi ne, %coef, %c0 : i64
              %kk1 = arith.addi %kk, %c1 : i64
              %o:3 = scf.if %nz -> (i64, i64, i64) {
                func.call @refine_one(%r, %blk, %z, %p1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
                scf.yield %kk1, %rl, %c0 : i64, i64, i64
              } else {
                %last = arith.cmpi eq, %rl, %c0 : i64
                %q:3 = scf.if %last -> (i64, i64, i64) {
                  %hasv = arith.cmpi ne, %v, %c0 : i64
                  scf.if %hasv {
                    func.call @coef_st(%blk, %z, %v) : (!llvm.ptr, i64, i64) -> ()
                  }
                  scf.yield %kk1, %rl, %c1 : i64, i64, i64
                } else {
                  %rl1 = arith.subi %rl, %c1 : i64
                  scf.yield %kk1, %rl1, %c0 : i64, i64, i64
                }
                scf.yield %q#0, %q#1, %q#2 : i64, i64, i64
              }
              scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
            }
            scf.yield %h#0, %c0, %eob, %c0 : i64, i64, i64, i64
          }
          scf.yield %step#0, %step#1, %step#2, %step#3 : i64, i64, i64, i64
        } else {
          scf.yield %k, %einval, %eob, %c0 : i64, i64, i64, i64
        }
        scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
      }
      scf.yield %w#0, %w#1, %w#2, %w#3 : i64, i64, i64, i64
    } else {
      scf.yield %ss, %c0, %eob0, %c0 : i64, i64, i64, i64
    }
    %ok = arith.cmpi eq, %a#1, %c0 : i64
    cf.cond_br %ok, ^tail, ^bad
  ^tail:
    // Inside an end-of-band run: correction bits for the rest of the band.
    %inrun = arith.cmpi sgt, %a#2, %c0 : i64
    %eobf = scf.if %inrun -> (i64) {
      %k1 = arith.addi %se, %c1 : i64
      scf.for %kk = %a#0 to %k1 step %c1 : i64 {
        %z = func.call @zz(%kk) : (i64) -> i64
        %coef = func.call @coef_ld(%blk, %z) : (!llvm.ptr, i64) -> i64
        %nz = arith.cmpi ne, %coef, %c0 : i64
        scf.if %nz {
          func.call @refine_one(%r, %blk, %z, %p1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
      }
      %e1 = arith.subi %a#2, %c1 : i64
      scf.yield %e1 : i64
    } else {
      scf.yield %a#2 : i64
    }
    layout.store %eobf, %r, @jpeg_rd::@eobrun : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  // A progressive scan's block (G.1.2): DC first/refinement or AC
  // first/refinement by the scan's Ss and Ah.
  func.func private @blk_prog(%d: !llvm.ptr, %r: !llvm.ptr, %ci: i64, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %ss = layout.load %d, @jpeg_dec::@ss : !llvm.ptr -> i64
    %ah = layout.load %d, @jpeg_dec::@ah : !llvm.ptr -> i64
    %isdc = arith.cmpi eq, %ss, %c0 : i64
    %first = arith.cmpi eq, %ah, %c0 : i64
    cf.cond_br %isdc, ^dc, ^ac
  ^dc:
    %x = func.call @blk_dc(%d, %r, %ci, %blk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %x : i64
  ^ac:
    cf.cond_br %first, ^acf, ^acr
  ^acf:
    %y = func.call @blk_ac_first(%d, %r, %c, %blk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %y : i64
  ^acr:
    %z = func.call @blk_ac_refine(%d, %r, %c, %blk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %z : i64
  }

  // Quantisation table (natural order, i32) of component c.
  func.func private @qtab(%d: !llvm.ptr, %c: !llvm.ptr) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %tq = layout.load %c, @jpeg_comp::@tq : !llvm.ptr -> i64
    %qi = arith.muli %tq, %c64 : i64
    %q = layout.addr %d, @jpeg_dec::@qt[%qi] : !llvm.ptr
    return %q : !llvm.ptr
  }

  // algo.block_transform of block (bx, by) of component c into its plane.
  // A block whose 63 AC coefficients are zero (common at ordinary
  // qualities) is the constant clamp(((DC q0 + 4) >> 3) + 128): the value
  // jidctint's all-zero column and row shortcuts produce (pass 1: DC q0
  // << 2; pass 2: DESCALE by 5 bits), so it is written as 8 row fills
  // without the transform (libjpeg-turbo skips the same work).
  func.func private @idct_at(%d: !llvm.ptr, %c: !llvm.ptr, %blk: !llvm.ptr, %bx: i64, %by: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
    %pl = layout.load %c, @jpeg_comp::@plane : !llvm.ptr -> !llvm.ptr
    %q = func.call @qtab(%d, %c) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %pw = arith.muli %bw, %c8 : i64
    %py = arith.muli %by, %c8 : i64
    %rowoff = arith.muli %py, %pw : i64
    %px = arith.muli %bx, %c8 : i64
    %o = arith.addi %rowoff, %px : i64
    %out = llvm.getelementptr %pl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %all = llvm.load %blk {alignment = 2 : i64} : !llvm.ptr -> vector<64xi16>
    %acmask = arith.constant dense<[0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]> : vector<64xi16>
    %ac = arith.andi %all, %acmask : vector<64xi16>
    %any = vector.reduction <or>, %ac : vector<64xi16> into i16
    %z16 = arith.constant 0 : i16
    %dconly = arith.cmpi eq, %any, %z16 : i16
    scf.if %dconly {
      %dc = func.call @coef_ld(%blk, %c0) : (!llvm.ptr, i64) -> i64
      %q0 = llvm.load %q : !llvm.ptr -> i32
      %q064 = arith.extsi %q0 : i32 to i64
      %dq = arith.muli %dc, %q064 : i64
      %r4 = arith.addi %dq, %c4 : i64
      %v0 = arith.shrsi %r4, %c3 : i64
      %v1 = arith.addi %v0, %c128 : i64
      %v2 = arith.maxsi %v1, %c0 : i64
      %v = arith.minsi %v2, %c255 : i64
      %v8 = arith.trunci %v : i64 to i8
      scf.for %y = %c0 to %c8 step %c1 : i64 {
        %ro = arith.muli %y, %pw : i64
        %rp = llvm.getelementptr %out[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        "llvm.intr.memset"(%rp, %v8, %c8) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      }
    } else {
      algo.block_transform idct8x8_islow %blk, %q, %out, %pw
    }
    return
  }

  //===-- scans -----------------------------------------------------------===//

  func.func private @reset_preds(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      layout.store %c0, %r, @jpeg_rd::@pred[%i] : i64, !llvm.ptr
    }
    layout.store %c0, %r, @jpeg_rd::@eobrun : i64, !llvm.ptr
    return
  }

  // A reader positioned at byte pos of buf with empty bit buffer and reset
  // predictions.
  func.func private @rd_init(%r: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %pos: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %buf, %r, @jpeg_rd::@buf : !llvm.ptr, !llvm.ptr
    layout.store %len, %r, @jpeg_rd::@len : i64, !llvm.ptr
    layout.store %pos, %r, @jpeg_rd::@pos : i64, !llvm.ptr
    layout.store %c0, %r, @jpeg_rd::@bits : i64, !llvm.ptr
    layout.store %c0, %r, @jpeg_rd::@nbits : i64, !llvm.ptr
    layout.store %c0, %r, @jpeg_rd::@marker : i64, !llvm.ptr
    layout.store %c0, %r, @jpeg_rd::@fed : i64, !llvm.ptr
    func.call @reset_preds(%r) : (!llvm.ptr) -> ()
    return
  }

  // Before the k-th unit since the reader's start (which is an interval
  // start): at every restart interval boundary (ri units), drop the
  // buffered bits, skip past the RSTn marker and reset the predictions.
  func.func private @restart_check(%r: !llvm.ptr, %ri: i64, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %rst0 = arith.constant 208 : i64
    %rst7 = arith.constant 215 : i64
    %on = arith.cmpi sgt, %ri, %c0 : i64
    %notfirst = arith.cmpi sgt, %k, %c0 : i64
    %a = arith.andi %on, %notfirst : i1
    scf.if %a {
      %rem = arith.remui %k, %ri : i64
      %at = arith.cmpi eq, %rem, %c0 : i64
      scf.if %at {
        %buf = layout.load %r, @jpeg_rd::@buf : !llvm.ptr -> !llvm.ptr
        %len = layout.load %r, @jpeg_rd::@len : !llvm.ptr -> i64
        %pos0 = layout.load %r, @jpeg_rd::@pos : !llvm.ptr -> i64
        %p = scf.while (%p = %pos0) : (i64) -> (i64) {
          %p1 = arith.addi %p, %c1 : i64
          %inb = arith.cmpi ult, %p1, %len : i64
          %notrst = scf.if %inb -> (i1) {
            %b0 = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
            %b1 = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
            %ff = arith.cmpi eq, %b0, %c255 : i64
            %lo = arith.cmpi uge, %b1, %rst0 : i64
            %hi = arith.cmpi ule, %b1, %rst7 : i64
            %rr = arith.andi %lo, %hi : i1
            %is = arith.andi %ff, %rr : i1
            %t = arith.constant true
            %not = arith.xori %is, %t : i1
            scf.yield %not : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%notrst) %p : i64
        } do {
        ^bb0(%p: i64):
          %p1 = arith.addi %p, %c1 : i64
          scf.yield %p1 : i64
        }
        %after = arith.addi %p, %c2 : i64
        %np = arith.minui %after, %len : i64
        func.call @rd_init(%r, %buf, %len, %np) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Block (bx, by) of scan component ci.  Progressive scans refine the
  // kept coefficients.  Sequential blocks are decoded with
  // algo.huffman_decode and their DC predicted (F.2.1.3.1); with `fused`
  // the block goes to tmp and straight through algo.block_transform into
  // the plane, otherwise into the kept coefficients.
  func.func private @block(%d: !llvm.ptr, %r: !llvm.ptr, %ci: i64, %bx: i64, %by: i64, %fused: i1, %tmp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
    %coef = layout.load %c, @jpeg_comp::@coef : !llvm.ptr -> !llvm.ptr
    %row = arith.muli %by, %bw : i64
    %bi = arith.addi %row, %bx : i64
    %off = arith.muli %bi, %c64 : i64
    %kept = llvm.getelementptr %coef[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %prog = layout.load %d, @jpeg_dec::@progressive : !llvm.ptr -> i64
    %isprog = arith.cmpi ne, %prog, %c0 : i64
    cf.cond_br %isprog, ^prog, ^seq
  ^prog:
    %p = func.call @blk_prog(%d, %r, %ci, %kept) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %p : i64
  ^seq:
    %blk = arith.select %fused, %tmp, %kept : !llvm.ptr
    %td = layout.load %c, @jpeg_comp::@td : !llvm.ptr -> i64
    %ta = layout.load %c, @jpeg_comp::@ta : !llvm.ptr -> i64
    %ta4 = arith.addi %ta, %c4 : i64
    %hdc = func.call @huff(%d, %td) : (!llvm.ptr, i64) -> !llvm.ptr
    %hac = func.call @huff(%d, %ta4) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = algo.huffman_decode jpeg_block %r, %hdc, %hac, %blk
    %ok = arith.cmpi eq, %st, %c0 : i64
    cf.cond_br %ok, ^pred, ^ret(%st : i64)
  ^pred:
    %diff = func.call @coef_ld(%blk, %c0) : (!llvm.ptr, i64) -> i64
    %pred = layout.load %r, @jpeg_rd::@pred[%ci] : !llvm.ptr -> i64
    %dc = arith.addi %pred, %diff : i64
    layout.store %dc, %r, @jpeg_rd::@pred[%ci] : i64, !llvm.ptr
    func.call @coef_st(%blk, %c0, %dc) : (!llvm.ptr, i64, i64) -> ()
    scf.if %fused {
      func.call @idct_at(%d, %c, %blk, %bx, %by) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Units of the current scan: (units per row, unit rows).  Interleaved
  // scans code MCUs (A.2.3); a one-component scan codes the component's
  // own ceil(cw / 8) x ceil(ch / 8) blocks (A.2.2).
  func.func private @scan_grid(%d: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %ns = layout.load %d, @jpeg_dec::@ns : !llvm.ptr -> i64
    %single = arith.cmpi eq, %ns, %c1 : i64
    %ci = layout.load %d, @jpeg_dec::@scomp[%c0] : !llvm.ptr -> i64
    %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %cw = layout.load %c, @jpeg_comp::@cw : !llvm.ptr -> i64
    %ch = layout.load %c, @jpeg_comp::@ch : !llvm.ptr -> i64
    %cw7 = arith.addi %cw, %c7 : i64
    %bwc = arith.divui %cw7, %c8 : i64
    %ch7 = arith.addi %ch, %c7 : i64
    %bhc = arith.divui %ch7, %c8 : i64
    %mcux = layout.load %d, @jpeg_dec::@mcux : !llvm.ptr -> i64
    %mcuy = layout.load %d, @jpeg_dec::@mcuy : !llvm.ptr -> i64
    %upr = arith.select %single, %bwc, %mcux : i64
    %rows = arith.select %single, %bhc, %mcuy : i64
    return %upr, %rows : i64, i64
  }

  // Unit n of the current scan: one block (non-interleaved) or the h x v
  // blocks of every scan component in turn (an MCU).
  func.func private @unit(%d: !llvm.ptr, %r: !llvm.ptr, %n: i64, %fused: i1, %tmp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.load %d, @jpeg_dec::@ns : !llvm.ptr -> i64
    %g:2 = func.call @scan_grid(%d) : (!llvm.ptr) -> (i64, i64)
    %uy = arith.divui %n, %g#0 : i64
    %ux = arith.remui %n, %g#0 : i64
    %single = arith.cmpi eq, %ns, %c1 : i64
    cf.cond_br %single, ^one, ^mcu
  ^one:
    %ci0 = layout.load %d, @jpeg_dec::@scomp[%c0] : !llvm.ptr -> i64
    %x = func.call @block(%d, %r, %ci0, %ux, %uy, %fused, %tmp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i1, !llvm.ptr) -> i64
    return %x : i64
  ^mcu:
    %y = scf.for %i = %c0 to %ns step %c1 iter_args(%e1 = %c0) -> (i64) : i64 {
      %ci = layout.load %d, @jpeg_dec::@scomp[%i] : !llvm.ptr -> i64
      %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = layout.load %c, @jpeg_comp::@h : !llvm.ptr -> i64
      %v = layout.load %c, @jpeg_comp::@v : !llvm.ptr -> i64
      %y2 = scf.for %vy = %c0 to %v step %c1 iter_args(%e2 = %e1) -> (i64) : i64 {
        %y3 = scf.for %hx = %c0 to %h step %c1 iter_args(%e3 = %e2) -> (i64) : i64 {
          %ok3 = arith.cmpi eq, %e3, %c0 : i64
          %y4 = scf.if %ok3 -> (i64) {
            %myv = arith.muli %uy, %v : i64
            %by = arith.addi %myv, %vy : i64
            %mxh = arith.muli %ux, %h : i64
            %bx = arith.addi %mxh, %hx : i64
            %z = func.call @block(%d, %r, %ci, %bx, %by, %fused, %tmp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i1, !llvm.ptr) -> i64
            scf.yield %z : i64
          } else {
            scf.yield %e3 : i64
          }
          scf.yield %y4 : i64
        }
        scf.yield %y3 : i64
      }
      scf.yield %y2 : i64
    }
    return %y : i64
  }

  // Units [n0, n1) of the current scan with reader r, which starts at an
  // interval start; the first error stops the run.
  func.func private @units(%d: !llvm.ptr, %r: !llvm.ptr, %n0: i64, %n1: i64, %fused: i1, %tmp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ri = layout.load %d, @jpeg_dec::@restart : !llvm.ptr -> i64
    %e = scf.for %n = %n0 to %n1 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %k = arith.subi %n, %n0 : i64
        func.call @restart_check(%r, %ri, %k) : (!llvm.ptr, i64, i64) -> ()
        %y = func.call @unit(%d, %r, %n, %fused, %tmp) : (!llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %x : i64
    }
    return %e : i64
  }

  // Allocates the zeroed coefficients of every component that has none;
  // 0 or -ENOMEM.
  func.func private @coefs(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %nf step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cf = layout.load %c, @jpeg_comp::@coef : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %cf, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
        %bh = layout.load %c, @jpeg_comp::@bh : !llvm.ptr -> i64
        %nb = arith.muli %bw, %bh : i64
        %bytes = arith.muli %nb, %c128 : i64
        %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
        layout.store %buf, %c, @jpeg_comp::@coef : !llvm.ptr, !llvm.ptr
        %isnull = llvm.icmp "eq" %buf, %null : !llvm.ptr
        %y = arith.select %isnull, %enomem, %e : i64
        scf.yield %y : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Allocates every component's sample plane (bw * 8 x bh * 8); 0 or
  // -ENOMEM.
  func.func private @planes(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %nf step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
      %bh = layout.load %c, @jpeg_comp::@bh : !llvm.ptr -> i64
      %nb = arith.muli %bw, %bh : i64
      %bytes = arith.muli %nb, %c64 : i64
      %pl = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      layout.store %pl, %c, @jpeg_comp::@plane : !llvm.ptr, !llvm.ptr
      %isnull = llvm.icmp "eq" %pl, %null : !llvm.ptr
      %y = arith.select %isnull, %enomem, %e : i64
      scf.yield %y : i64
    }
    return %r : i64
  }

  //===-- speculative entropy decoding ------------------------------------===//

  // Block g (coding order) of the current scan: (component, bx, by).  The
  // MCU's blocks are listed in pc / phx / pvy (component, column and row
  // inside the MCU) by @spec_store; bpm blocks per unit.
  func.func private @blk_of(%d: !llvm.ptr, %g: i64, %bpm: i64, %upr: i64, %pc: !llvm.ptr, %phx: !llvm.ptr,
                            %pvy: !llvm.ptr) -> (i64, i64, i64) {
    %u = arith.divui %g, %bpm : i64
    %p = arith.remui %g, %bpm : i64
    %ux = arith.remui %u, %upr : i64
    %uy = arith.divui %u, %upr : i64
    %cq = llvm.getelementptr %pc[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %hq = llvm.getelementptr %phx[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %vq = llvm.getelementptr %pvy[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ci = llvm.load %cq : !llvm.ptr -> i64
    %hx = llvm.load %hq : !llvm.ptr -> i64
    %vy = llvm.load %vq : !llvm.ptr -> i64
    %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %ns = layout.load %d, @jpeg_dec::@ns : !llvm.ptr -> i64
    %c1 = arith.constant 1 : i64
    %single = arith.cmpi eq, %ns, %c1 : i64
    %h = layout.load %c, @jpeg_comp::@h : !llvm.ptr -> i64
    %v = layout.load %c, @jpeg_comp::@v : !llvm.ptr -> i64
    %hs = arith.select %single, %c1, %h : i64
    %vs = arith.select %single, %c1, %v : i64
    %bx0 = arith.muli %ux, %hs : i64
    %bx = arith.addi %bx0, %hx : i64
    %by0 = arith.muli %uy, %vs : i64
    %by = arith.addi %by0, %vy : i64
    return %ci, %bx, %by : i64, i64, i64
  }

  // Parses one block of component ci into scratch (no prediction, no
  // store): 0 or -EINVAL.
  func.func private @skip_blk(%d: !llvm.ptr, %r: !llvm.ptr, %ci: i64, %tmp: !llvm.ptr) -> i64 {
    %c4 = arith.constant 4 : i64
    %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %td = layout.load %c, @jpeg_comp::@td : !llvm.ptr -> i64
    %ta = layout.load %c, @jpeg_comp::@ta : !llvm.ptr -> i64
    %ta4 = arith.addi %ta, %c4 : i64
    %hdc = func.call @huff(%d, %td) : (!llvm.ptr, i64) -> !llvm.ptr
    %hac = func.call @huff(%d, %ta4) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = algo.huffman_decode jpeg_block %r, %hdc, %hac, %tmp
    return %st : i64
  }

  func.func private @spec_rec(%recs: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %sz = layout.size @jpeg_spec
    %o = arith.muli %j, %sz : i64
    %p = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Position of reader r in unstuffed bits of the scan data, its segment
  // starting at bit l0.
  func.func private @spec_pos(%r: !llvm.ptr, %l0: i64) -> i64 {
    %fed = layout.load %r, @jpeg_rd::@fed : !llvm.ptr -> i64
    %nb = layout.load %r, @jpeg_rd::@nbits : !llvm.ptr -> i64
    %rel = arith.subi %fed, %nb : i64
    %a = arith.addi %l0, %rel : i64
    return %a : i64
  }

  // Index of the table entry equal to key (entries pos * 16 + phase,
  // increasing), or -1 (binary search).
  func.func private @spec_find(%tab: !llvm.ptr, %n: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %r:2 = scf.while (%lo = %c0, %hi = %n) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%go) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %s = arith.addi %lo, %hi : i64
      %mid = arith.shrui %s, %c1 : i64
      %q = llvm.getelementptr %tab[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %q : !llvm.ptr -> i64
      %less = arith.cmpi slt, %v, %key : i64
      %m1x = arith.addi %mid, %c1 : i64
      %nlo = arith.select %less, %m1x, %lo : i64
      %nhi = arith.select %less, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %inr = arith.cmpi ult, %r#0, %n : i64
    %res = scf.if %inr -> (i64) {
      %q = llvm.getelementptr %tab[%r#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %q : !llvm.ptr -> i64
      %e = arith.cmpi eq, %v, %key : i64
      %x = arith.select %e, %r#0, %m1 : i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    return %res : i64
  }

  // One speculative step from MCU phase ph: parses a block of the phase's
  // component; on an invalid code (the decode is not synchronised yet)
  // drops one bit and restarts at phase 0.  (next phase, 1 when a block
  // was parsed)
  func.func private @spec_step(%d: !llvm.ptr, %r: !llvm.ptr, %ph: i64, %bpm: i64, %pc: !llvm.ptr,
                               %tmp: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cq = llvm.getelementptr %pc[%ph] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ci = llvm.load %cq : !llvm.ptr -> i64
    %x = func.call @skip_blk(%d, %r, %ci, %tmp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %x, %c0 : i64
    %ph1 = arith.addi %ph, %c1 : i64
    %wrap = arith.cmpi eq, %ph1, %bpm : i64
    %nph0 = arith.select %wrap, %c0, %ph1 : i64
    %nph = arith.select %ok, %nph0, %c0 : i64
    scf.if %ok {
    } else {
      %b = func.call @getbits(%r, %c1) : (!llvm.ptr, i64) -> i64
    }
    %okv = arith.extui %ok : i1 to i64
    return %nph, %okv : i64, i64
  }

  // A sequential scan without restart intervals, entropy-decoded in
  // parallel by speculation (Klein & Wiseman, "Parallel Huffman decoding
  // with applications to JPEG files", The Computer Journal 46(5), 2003;
  // Weissenberger & Schmidt, "Massively parallel Huffman decoding on GPUs",
  // ICPP 2018).  The scan data is cut into k segments of at least
  // JPEG_SPEC_MIN_BYTES; k = min(task_count, bytes / that), at least 2.
  //   1. In parallel, segment j is decoded from its first byte as if a
  //      block of MCU phase 0 started there, recording {bit position,
  //      phase} at every block boundary until it passes its end.
  //      Huffman codes self-synchronise: a decode started at a wrong bit
  //      soon reaches a boundary the true decode also reaches, and from a
  //      common (position, phase) on both parse identically (parsing does
  //      not depend on the DC predictions).
  //   2. In order, the true decode leaving segment j - 1 (segment 0's run
  //      is true from its start) continues block by block until it meets
  //      an entry of segment j's table: there segment j's own run is true,
  //      and the number of blocks before that point is known.
  //   3. In parallel, every segment re-decodes from its entry point the
  //      blocks it owns into the kept coefficients, DC differences summed
  //      from 0 per component.
  //   4. An exclusive prefix sum of the segments' DC sums per component
  //      (k steps) gives each segment's DC offset, added in parallel.
  // The coefficients equal the serial decoder's exactly.  Returns the
  // status, or 1 when not applicable (one task or a short scan) or when a
  // segment did not synchronise or met an invalid code (the caller then
  // decodes serially, which reports damaged data as before).  Work
  // O(len + k sync), span O(len / k + k sync).
  func.func private @spec_store(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %pos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    %tasks = func.call @task_count(%d) : (!llvm.ptr) -> i64
    // The scan data ends at the first marker (no RSTn: no restart
    // intervals), or at the end of the buffer.
    %w:2 = scf.while (%p = %pos, %run = %true) : (i64, i1) -> (i64, i1) {
      %p1 = arith.addi %p, %c1 : i64
      %inb = arith.cmpi ult, %p1, %len : i64
      %go = arith.andi %run, %inb : i1
      scf.condition(%go) %p, %run : i64, i1
    } do {
    ^bb0(%p: i64, %run: i1):
      %p1 = arith.addi %p, %c1 : i64
      %p2 = arith.addi %p, %c2 : i64
      %b0 = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %b0, %c255 : i64
      %nx:2 = scf.if %ff -> (i64, i1) {
        %b1 = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
        %stuff = arith.cmpi eq, %b1, %c0 : i64
        %np = arith.select %stuff, %p2, %p : i64
        scf.yield %np, %stuff : i64, i1
      } else {
        scf.yield %p1, %true : i64, i1
      }
      scf.yield %nx#0, %nx#1 : i64, i1
    }
    %endp = arith.select %w#1, %len, %w#0 : i64
    %bytes = arith.subi %endp, %pos : i64
    %minb = layout.constant @JPEG_SPEC_MIN_BYTES
    %kb = arith.divui %bytes, %minb : i64
    %k = arith.minui %tasks, %kb : i64
    %enough = arith.cmpi uge, %k, %c2 : i64
    cf.cond_br %enough, ^grid, ^ret(%c1 : i64)
  ^grid:
    // Blocks of one unit in coding order: component, column, row.
    %pc = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %phx = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %pvy = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %ns = layout.load %d, @jpeg_dec::@ns : !llvm.ptr -> i64
    %single = arith.cmpi eq, %ns, %c1 : i64
    %bpm = scf.for %i = %c0 to %ns step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %ci = layout.load %d, @jpeg_dec::@scomp[%i] : !llvm.ptr -> i64
      %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
      %h0 = layout.load %c, @jpeg_comp::@h : !llvm.ptr -> i64
      %v0 = layout.load %c, @jpeg_comp::@v : !llvm.ptr -> i64
      %h = arith.select %single, %c1, %h0 : i64
      %v = arith.select %single, %c1, %v0 : i64
      %hv = arith.muli %h, %v : i64
      scf.for %q = %c0 to %hv step %c1 : i64 {
        %at = arith.addi %n, %q : i64
        %hx = arith.remui %q, %h : i64
        %vy = arith.divui %q, %h : i64
        %a = llvm.getelementptr %pc[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = llvm.getelementptr %phx[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cq = llvm.getelementptr %pvy[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ci, %a : i64, !llvm.ptr
        llvm.store %hx, %b : i64, !llvm.ptr
        llvm.store %vy, %cq : i64, !llvm.ptr
      }
      %n1 = arith.addi %n, %hv : i64
      scf.yield %n1 : i64
    }
    %g:2 = func.call @scan_grid(%d) : (!llvm.ptr) -> (i64, i64)
    %units = arith.muli %g#0, %g#1 : i64
    %total = arith.muli %units, %bpm : i64
    %rsz = layout.size @jpeg_spec
    %k1 = arith.addi %k, %c1 : i64
    %rall = arith.muli %rsz, %k1 : i64
    %recs = llvm.call @alloc_zeroed(%rall) : (i64) -> !llvm.ptr
    %norec = llvm.icmp "eq" %recs, %null : !llvm.ptr
    cf.cond_br %norec, ^ret(%enomem : i64), ^starts
  ^starts:
    // Segment starts (never on the 0x00 of a stuffed 0xFF), each one's
    // stuffing bytes counted in parallel, then their bit positions.
    scf.for %j = %c0 to %k1 step %c1 : i64 {
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = arith.muli %bytes, %j : i64
      %xo = arith.divui %x, %k : i64
      %s0 = arith.addi %pos, %xo : i64
      %last = arith.cmpi eq, %j, %k : i64
      %first = arith.cmpi eq, %j, %c0 : i64
      %mid = arith.ori %last, %first : i1
      %s = scf.if %mid -> (i64) {
        scf.yield %s0 : i64
      } else {
        %pb = arith.subi %s0, %c1 : i64
        %b = func.call @b8(%buf, %pb) : (!llvm.ptr, i64) -> i64
        %isff = arith.cmpi eq, %b, %c255 : i64
        %s1 = arith.addi %s0, %c1 : i64
        %sx = arith.select %isff, %s1, %s0 : i64
        scf.yield %sx : i64
      }
      layout.store %s, %rec, @jpeg_spec::@s : i64, !llvm.ptr
    }
    // l0 temporarily holds each segment's stuffing count.
    work.parallel_for %c0 to %k {
    ^bb0(%j: i64):
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %j1 = arith.addi %j, %c1 : i64
      %nx = func.call @spec_rec(%recs, %j1) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = layout.load %rec, @jpeg_spec::@s : !llvm.ptr -> i64
      %b = layout.load %nx, @jpeg_spec::@s : !llvm.ptr -> i64
      %cnt = scf.for %p = %a to %b step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %v = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
        %ff = arith.cmpi eq, %v, %c255 : i64
        %p1 = arith.addi %p, %c1 : i64
        %in = arith.cmpi ult, %p1, %b : i64
        %both = arith.andi %ff, %in : i1
        %st = scf.if %both -> (i64) {
          %v1 = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
          %z = arith.cmpi eq, %v1, %c0 : i64
          %zz = arith.extui %z : i1 to i64
          scf.yield %zz : i64
        } else {
          scf.yield %c0 : i64
        }
        %n1 = arith.addi %n, %st : i64
        scf.yield %n1 : i64
      }
      layout.store %cnt, %rec, @jpeg_spec::@l0 : i64, !llvm.ptr
      work.parallel_yield
    }
    %bitsum = scf.for %j = %c0 to %k1 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %rec, @jpeg_spec::@s : !llvm.ptr -> i64
      %stf = layout.load %rec, @jpeg_spec::@l0 : !llvm.ptr -> i64
      %db = arith.subi %s, %pos : i64
      %bb = arith.muli %db, %c8 : i64
      %sb = arith.muli %acc, %c8 : i64
      %l0 = arith.subi %bb, %sb : i64
      layout.store %l0, %rec, @jpeg_spec::@l0 : i64, !llvm.ptr
      %acc1 = arith.addi %acc, %stf : i64
      scf.yield %acc1 : i64
    }
    // Phase 1: speculative decodes.  Each parsed block records the
    // boundary after it as pos * 16 + phase; a block takes at least 2
    // bits, so (lend - l0) / 2 + 2 entries suffice.
    %fail = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %fail : i64, !llvm.ptr
    work.parallel_for %c0 to %k grain %c1 {
    ^bb0(%j: i64):
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %j1 = arith.addi %j, %c1 : i64
      %nx = func.call @spec_rec(%recs, %j1) : (!llvm.ptr, i64) -> !llvm.ptr
      %l0 = layout.load %rec, @jpeg_spec::@l0 : !llvm.ptr -> i64
      %lend = layout.load %nx, @jpeg_spec::@l0 : !llvm.ptr -> i64
      layout.store %lend, %rec, @jpeg_spec::@lend : i64, !llvm.ptr
      %span = arith.subi %lend, %l0 : i64
      %h2 = arith.shrui %span, %c1 : i64
      %cap = arith.addi %h2, %c2 : i64
      %tb = arith.muli %cap, %c8 : i64
      %tab = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
      %tmp = llvm.alloca %c64 x i16 : (i64) -> !llvm.ptr
      layout.store %tab, %rec, @jpeg_spec::@tab : !llvm.ptr, !llvm.ptr
      layout.store %cap, %rec, @jpeg_spec::@cap : i64, !llvm.ptr
      %notab = llvm.icmp "eq" %tab, %null : !llvm.ptr
      scf.if %notab {
        llvm.store %c1, %fail atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        %r = layout.addr %rec, @jpeg_spec::@rd : !llvm.ptr
        %s = layout.load %rec, @jpeg_spec::@s : !llvm.ptr -> i64
        func.call @rd_init(%r, %buf, %len, %s) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        // (entries, phase)
        %st:2 = scf.while (%n = %c0, %ph = %c0) : (i64, i64) -> (i64, i64) {
          %at = func.call @spec_pos(%r, %l0) : (!llvm.ptr, i64) -> i64
          %before = arith.cmpi slt, %at, %lend : i64
          %room = arith.cmpi ult, %n, %cap : i64
          %go = arith.andi %before, %room : i1
          scf.condition(%go) %n, %ph : i64, i64
        } do {
        ^bb0(%n: i64, %ph: i64):
          %x:2 = func.call @spec_step(%d, %r, %ph, %bpm, %pc, %tmp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
          %parsed = arith.cmpi ne, %x#1, %c0 : i64
          scf.if %parsed {
            %at = func.call @spec_pos(%r, %l0) : (!llvm.ptr, i64) -> i64
            %a16 = arith.muli %at, %c16 : i64
            %key = arith.addi %a16, %x#0 : i64
            %q = llvm.getelementptr %tab[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %key, %q : i64, !llvm.ptr
          }
          %n1 = arith.addi %n, %x#1 : i64
          scf.yield %n1, %x#0 : i64, i64
        }
        layout.store %st#0, %rec, @jpeg_spec::@ntab : i64, !llvm.ptr
        layout.store %st#1, %rec, @jpeg_spec::@phase : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    %f1 = llvm.load %fail atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %f1bad = arith.cmpi ne, %f1, %c0 : i64
    cf.cond_br %f1bad, ^done(%enomem : i64), ^sync
  ^sync:
    // Phase 2: segment 0 is true from its start (sidx -1: before entry
    // 0); each following segment from the entry where the true decode
    // leaving its predecessor meets its table.  The predecessor's reader
    // stopped at its last entry, which its true decode passed.
    %tmp2 = llvm.alloca %c64 x i16 : (i64) -> !llvm.ptr
    %rec0 = func.call @spec_rec(%recs, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %m1, %rec0, @jpeg_spec::@sidx : i64, !llvm.ptr
    layout.store %c0, %rec0, @jpeg_spec::@g : i64, !llvm.ptr
    %sy = scf.for %j = %c1 to %k step %c1 iter_args(%good = %c1) -> (i64) : i64 {
      %on = arith.cmpi ne, %good, %c0 : i64
      %res = scf.if %on -> (i64) {
        %jm = arith.subi %j, %c1 : i64
        %pr = func.call @spec_rec(%recs, %jm) : (!llvm.ptr, i64) -> !llvm.ptr
        %cu = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %pn = layout.load %pr, @jpeg_spec::@ntab : !llvm.ptr -> i64
        %ps = layout.load %pr, @jpeg_spec::@sidx : !llvm.ptr -> i64
        %pg = layout.load %pr, @jpeg_spec::@g : !llvm.ptr -> i64
        %pph = layout.load %pr, @jpeg_spec::@phase : !llvm.ptr -> i64
        %pl0 = layout.load %pr, @jpeg_spec::@l0 : !llvm.ptr -> i64
        %prd = layout.addr %pr, @jpeg_spec::@rd : !llvm.ptr
        %ctab = layout.load %cu, @jpeg_spec::@tab : !llvm.ptr -> !llvm.ptr
        %cn = layout.load %cu, @jpeg_spec::@ntab : !llvm.ptr -> i64
        %cend = layout.load %cu, @jpeg_spec::@lend : !llvm.ptr -> i64
        %pn1 = arith.subi %pn, %c1 : i64
        %blocks = arith.subi %pn1, %ps : i64
        %g0 = arith.addi %pg, %blocks : i64
        // The true decode never meets an invalid code after its
        // synchronisation point, so the predecessor's last step parsed a
        // block (its phase is the table's).
        // (block count, phase, found entry or -1, running)
        %c:4 = scf.while (%gg = %g0, %ph = %pph, %fi = %m1, %go = %c1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
          %run = arith.cmpi ne, %go, %c0 : i64
          scf.condition(%run) %gg, %ph, %fi, %go : i64, i64, i64, i64
        } do {
        ^bb0(%gg: i64, %ph: i64, %fi: i64, %go: i64):
          %at = func.call @spec_pos(%prd, %pl0) : (!llvm.ptr, i64) -> i64
          %a16 = arith.muli %at, %c16 : i64
          %key = arith.addi %a16, %ph : i64
          %hit = func.call @spec_find(%ctab, %cn, %key) : (!llvm.ptr, i64, i64) -> i64
          %found = arith.cmpi sge, %hit, %c0 : i64
          %past = arith.cmpi sge, %at, %cend : i64
          %over = arith.cmpi uge, %gg, %total : i64
          %stop0 = arith.ori %found, %past : i1
          %stop = arith.ori %stop0, %over : i1
          %r:4 = scf.if %stop -> (i64, i64, i64, i64) {
            scf.yield %gg, %ph, %hit, %c0 : i64, i64, i64, i64
          } else {
            %cq = llvm.getelementptr %pc[%ph] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %ci = llvm.load %cq : !llvm.ptr -> i64
            %x = func.call @skip_blk(%d, %prd, %ci, %tmp2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
            %bad = arith.cmpi ne, %x, %c0 : i64
            %ph1 = arith.addi %ph, %c1 : i64
            %wrap = arith.cmpi eq, %ph1, %bpm : i64
            %nph = arith.select %wrap, %c0, %ph1 : i64
            %g1 = arith.addi %gg, %c1 : i64
            %ngo = arith.select %bad, %c0, %c1 : i64
            scf.yield %g1, %nph, %m1, %ngo : i64, i64, i64, i64
          }
          scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
        }
        %synced = arith.cmpi sge, %c#2, %c0 : i64
        layout.store %c#2, %cu, @jpeg_spec::@sidx : i64, !llvm.ptr
        layout.store %c#0, %cu, @jpeg_spec::@g : i64, !llvm.ptr
        layout.store %c#0, %pr, @jpeg_spec::@gend : i64, !llvm.ptr
        %sv = arith.extui %synced : i1 to i64
        scf.yield %sv : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %res : i64
    }
    %km = arith.subi %k, %c1 : i64
    %lastr = func.call @spec_rec(%recs, %km) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %total, %lastr, @jpeg_spec::@gend : i64, !llvm.ptr
    // The last segment's table must cover the blocks it owns (else the
    // data is short: the serial decoder reports it).
    %lg = layout.load %lastr, @jpeg_spec::@g : !llvm.ptr -> i64
    %ls = layout.load %lastr, @jpeg_spec::@sidx : !llvm.ptr -> i64
    %ln = layout.load %lastr, @jpeg_spec::@ntab : !llvm.ptr -> i64
    %lown = arith.subi %total, %lg : i64
    %lneed = arith.addi %ls, %lown : i64
    %lcov = arith.cmpi slt, %lneed, %ln : i64
    %lok = arith.cmpi ule, %lg, %total : i64
    %allsy = arith.cmpi ne, %sy, %c0 : i64
    %s0 = arith.andi %allsy, %lcov : i1
    %syncok = arith.andi %s0, %lok : i1
    cf.cond_br %syncok, ^decode, ^done(%c1 : i64)
  ^decode:
    // Phase 3: every segment decodes its own blocks into the kept
    // coefficients (DC differences summed from 0 per component).
    %upr = arith.addi %g#0, %c0 : i64
    work.parallel_for %c0 to %k grain %c1 {
    ^bb0(%j: i64):
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %r = layout.addr %rec, @jpeg_spec::@rd : !llvm.ptr
      %s = layout.load %rec, @jpeg_spec::@s : !llvm.ptr -> i64
      %sidx = layout.load %rec, @jpeg_spec::@sidx : !llvm.ptr -> i64
      %g0 = layout.load %rec, @jpeg_spec::@g : !llvm.ptr -> i64
      %g1 = layout.load %rec, @jpeg_spec::@gend : !llvm.ptr -> i64
      %tmp = llvm.alloca %c64 x i16 : (i64) -> !llvm.ptr
      func.call @rd_init(%r, %buf, %len, %s) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      // Replay the speculative steps up to entry sidx (sidx + 1 parsed
      // blocks; none for segment 0).
      %want = arith.addi %sidx, %c1 : i64
      %rp:2 = scf.while (%n = %c0, %ph = %c0) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi slt, %n, %want : i64
        scf.condition(%go) %n, %ph : i64, i64
      } do {
      ^bb0(%n: i64, %ph: i64):
        %x:2 = func.call @spec_step(%d, %r, %ph, %bpm, %pc, %tmp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %n1 = arith.addi %n, %x#1 : i64
        scf.yield %n1, %x#0 : i64, i64
      }
      // DC sums restart from 0 here.
      func.call @reset_preds(%r) : (!llvm.ptr) -> ()
      %e1 = scf.for %gg = %g0 to %g1 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %ok = arith.cmpi eq, %e, %c0 : i64
        %y = scf.if %ok -> (i64) {
          %b:3 = func.call @blk_of(%d, %gg, %bpm, %upr, %pc, %phx, %pvy) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64, i64)
          %x = func.call @block(%d, %r, %b#0, %b#1, %b#2, %false, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i1, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %e : i64
        }
        scf.yield %y : i64
      }
      layout.store %e1, %rec, @jpeg_spec::@err : i64, !llvm.ptr
      scf.for %q = %c0 to %c4 step %c1 : i64 {
        %v = layout.load %r, @jpeg_rd::@pred[%q] : !llvm.ptr -> i64
        layout.store %v, %rec, @jpeg_spec::@dc[%q] : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    // Phase 4: DC offsets (exclusive prefix over segments), added in
    // parallel; the first error in segment order is the result.
    %err = scf.for %j = %c0 to %k step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = layout.load %rec, @jpeg_spec::@err : !llvm.ptr -> i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %ne = arith.select %clean, %x, %e : i64
      scf.yield %ne : i64
    }
    scf.for %q = %c0 to %c4 step %c1 : i64 {
      %sum = scf.for %j = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = layout.load %rec, @jpeg_spec::@dc[%q] : !llvm.ptr -> i64
        layout.store %acc, %rec, @jpeg_spec::@dc[%q] : i64, !llvm.ptr
        %a = arith.addi %acc, %v : i64
        scf.yield %a : i64
      }
    }
    work.parallel_for %c1 to %k grain %c1 {
    ^bb0(%j: i64):
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %g0 = layout.load %rec, @jpeg_spec::@g : !llvm.ptr -> i64
      %g1 = layout.load %rec, @jpeg_spec::@gend : !llvm.ptr -> i64
      scf.for %gg = %g0 to %g1 step %c1 : i64 {
        %b:3 = func.call @blk_of(%d, %gg, %bpm, %upr, %pc, %phx, %pvy) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64, i64)
        %off = layout.load %rec, @jpeg_spec::@dc[%b#0] : !llvm.ptr -> i64
        %c = func.call @comp(%d, %b#0) : (!llvm.ptr, i64) -> !llvm.ptr
        %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
        %coef = layout.load %c, @jpeg_comp::@coef : !llvm.ptr -> !llvm.ptr
        %row = arith.muli %b#2, %bw : i64
        %bi = arith.addi %row, %b#1 : i64
        %o = arith.muli %bi, %c64 : i64
        %kept = llvm.getelementptr %coef[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %dc = func.call @coef_ld(%kept, %c0) : (!llvm.ptr, i64) -> i64
        %ndc = arith.addi %dc, %off : i64
        func.call @coef_st(%kept, %c0, %ndc) : (!llvm.ptr, i64, i64) -> ()
      }
      work.parallel_yield
    }
    layout.store %endp, %d, @jpeg_dec::@pos : i64, !llvm.ptr
    cf.br ^done(%err : i64)
  ^done(%res: i64):
    scf.for %j = %c0 to %k step %c1 : i64 {
      %rec = func.call @spec_rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = layout.load %rec, @jpeg_spec::@tab : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %t, %null : !llvm.ptr
      scf.if %has {
        llvm.call @free(%t) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Decodes a scan that stores coefficients (progressive scans, and
  // sequential ones reconstructed after the last scan) on the calling task.
  func.func private @scan_store(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ra = func.call @coefs(%d) : (!llvm.ptr) -> i64
    %aok = arith.cmpi eq, %ra, %c0 : i64
    cf.cond_br %aok, ^spec, ^ret(%ra : i64)
  ^spec:
    // Sequential scans without restart intervals: speculative parallel
    // entropy decoding (1: not applicable or not synchronised, decode
    // serially).
    %prog = layout.load %d, @jpeg_dec::@progressive : !llvm.ptr -> i64
    %ri = layout.load %d, @jpeg_dec::@restart : !llvm.ptr -> i64
    %seq = arith.cmpi eq, %prog, %c0 : i64
    %nori = arith.cmpi eq, %ri, %c0 : i64
    %try = arith.andi %seq, %nori : i1
    cf.cond_br %try, ^trysp, ^run
  ^trysp:
    %sp = func.call @spec_store(%d) : (!llvm.ptr) -> i64
    %fb = arith.cmpi eq, %sp, %c1 : i64
    cf.cond_br %fb, ^run, ^ret(%sp : i64)
  ^run:
    %r = layout.addr %d, @jpeg_dec::@rd : !llvm.ptr
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %pos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    func.call @rd_init(%r, %buf, %len, %pos) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %g:2 = func.call @scan_grid(%d) : (!llvm.ptr) -> (i64, i64)
    %total = arith.muli %g#0, %g#1 : i64
    %e = func.call @units(%d, %r, %c0, %total, %false, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
    %end = layout.load %r, @jpeg_rd::@pos : !llvm.ptr -> i64
    layout.store %end, %d, @jpeg_dec::@pos : i64, !llvm.ptr
    cf.br ^ret(%e : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // A sequential scan of every component completes the frame (B.2.3):
  // it is decoded and reconstructed at once.  With restart intervals whose
  // boundaries fall on unit-row boundaries, the entropy-coded data splits
  // at RSTn markers into bands decoded in parallel (par_entropy); a frame
  // large enough for several tasks but without usable restart intervals
  // keeps its coefficients and is reconstructed in parallel after the scan
  // (finish); a small frame runs as one fused band on the calling task.
  func.func private @scan_whole(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %tasks = func.call @task_count(%d) : (!llvm.ptr) -> i64
    %g:2 = func.call @scan_grid(%d) : (!llvm.ptr) -> (i64, i64)
    %ri = layout.load %d, @jpeg_dec::@restart : !llvm.ptr -> i64
    %many = arith.cmpi sgt, %tasks, %c1 : i64
    %hasri = arith.cmpi sgt, %ri, %c0 : i64
    %try = arith.andi %many, %hasri : i1
    cf.cond_br %try, ^split, ^nosplit
  ^split:
    // Bands start at unit rows that are multiples of q = ri / gcd(ri, upr):
    // there a restart interval starts.
    %gc = func.call @gcd(%ri, %g#0) : (i64, i64) -> i64
    %q = arith.divui %ri, %gc : i64
    %q1 = arith.subi %q, %c1 : i64
    %rq = arith.addi %g#1, %q1 : i64
    %chunks = arith.divui %rq, %q : i64
    %k = arith.minui %tasks, %chunks : i64
    %kmany = arith.cmpi sgt, %k, %c1 : i64
    cf.cond_br %kmany, ^par(%k, %q : i64, i64), ^nosplit
  ^par(%kk: i64, %qq: i64):
    %pe = func.call @par_entropy(%d, %kk, %qq) : (!llvm.ptr, i64, i64) -> i64
    %fallback = arith.cmpi eq, %pe, %c1 : i64
    cf.cond_br %fallback, ^nosplit, ^ret(%pe : i64)
  ^nosplit:
    cf.cond_br %many, ^store, ^one
  ^store:
    %s = func.call @scan_store(%d) : (!llvm.ptr) -> i64
    cf.br ^ret(%s : i64)
  ^one:
    %pos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    %bands = func.call @bands_new(%d, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nob = llvm.icmp "eq" %bands, %null : !llvm.ptr
    %enomem = arith.constant -12 : i64
    cf.cond_br %nob, ^ret(%enomem : i64), ^setup
  ^setup:
    func.call @band_set(%bands, %c0, %c0, %g#1, %true, %pos) : (!llvm.ptr, i64, i64, i64, i1, i64) -> ()
    %rr = func.call @run_bands(%d, %bands, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b0 = func.call @band(%bands, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %brd = layout.addr %b0, @jpeg_band::@rd : !llvm.ptr
    %end = layout.load %brd, @jpeg_rd::@pos : !llvm.ptr -> i64
    layout.store %end, %d, @jpeg_dec::@pos : i64, !llvm.ptr
    func.call @bands_free(%bands, %c1) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%rr : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func private @gcd(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r:2 = scf.while (%x = %a, %y = %b) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %y, %c0 : i64
      scf.condition(%more) %x, %y : i64, i64
    } do {
    ^bb0(%x: i64, %y: i64):
      %m = arith.remui %x, %y : i64
      scf.yield %y, %m : i64, i64
    }
    return %r#0 : i64
  }

  // Parallel entropy decoding of a whole sequential scan in k bands of
  // whole multiples of q unit rows.  One O(len) pass records where every
  // restart interval starts (just after its RSTn marker) and where the
  // scan ends.  Returns the bands' status, or 1 when the data has fewer
  // RSTn markers than the frame has intervals (damaged: the caller decodes
  // serially, resynchronising as the serial reader does).
  func.func private @par_entropy(%d: !llvm.ptr, %k: i64, %q: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %rst0 = arith.constant 208 : i64
    %rst7 = arith.constant 215 : i64
    %true = arith.constant true
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %pos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    %ri = layout.load %d, @jpeg_dec::@restart : !llvm.ptr -> i64
    %g:2 = func.call @scan_grid(%d) : (!llvm.ptr) -> (i64, i64)
    %total = arith.muli %g#0, %g#1 : i64
    %ri1 = arith.subi %ri, %c1 : i64
    %tr = arith.addi %total, %ri1 : i64
    %nint = arith.divui %tr, %ri : i64
    %bytes = arith.muli %nint, %c8 : i64
    %starts = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nos = llvm.icmp "eq" %starts, %null : !llvm.ptr
    cf.cond_br %nos, ^ret(%enomem : i64), ^scan
  ^scan:
    %s0 = llvm.getelementptr %starts[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pos, %s0 : i64, !llvm.ptr
    // state: position, intervals found, running
    %w:3 = scf.while (%p = %pos, %cnt = %c1, %run = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %p1 = arith.addi %p, %c1 : i64
      %inb = arith.cmpi ult, %p1, %len : i64
      %go = arith.andi %run, %inb : i1
      scf.condition(%go) %p, %cnt, %run : i64, i64, i1
    } do {
    ^bb0(%p: i64, %cnt: i64, %run: i1):
      %p1 = arith.addi %p, %c1 : i64
      %p2 = arith.addi %p, %c2 : i64
      %b0 = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %b0, %c255 : i64
      %nx:3 = scf.if %ff -> (i64, i64, i1) {
        %b1 = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
        %stuff = arith.cmpi eq, %b1, %c0 : i64
        %fill = arith.cmpi eq, %b1, %c255 : i64
        %lo = arith.cmpi uge, %b1, %rst0 : i64
        %hi = arith.cmpi ule, %b1, %rst7 : i64
        %isrst = arith.andi %lo, %hi : i1
        %room = arith.cmpi ult, %cnt, %nint : i64
        %rec = arith.andi %isrst, %room : i1
        scf.if %rec {
          %sp = llvm.getelementptr %starts[%cnt] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %p2, %sp : i64, !llvm.ptr
        }
        %cnt1 = arith.addi %cnt, %c1 : i64
        %ncnt = arith.select %isrst, %cnt1, %cnt : i64
        %skip2 = arith.ori %stuff, %isrst : i1
        %np = arith.select %skip2, %p2, %p1 : i64
        %cont0 = arith.ori %skip2, %fill : i1
        // Any other marker ends the scan's data; p stays on it.
        %fp = arith.select %cont0, %np, %p : i64
        scf.yield %fp, %ncnt, %cont0 : i64, i64, i1
      } else {
        scf.yield %p1, %cnt, %true : i64, i64, i1
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i1
    }
    %enough = arith.cmpi uge, %w#1, %nint : i64
    cf.cond_br %enough, ^bands, ^short
  ^short:
    llvm.call @free(%starts) : (!llvm.ptr) -> ()
    cf.br ^ret(%c1 : i64)
  ^bands:
    // The end of the data counts as the scan's end when no marker follows.
    %endp = arith.select %w#2, %len, %w#0 : i64
    %bands = func.call @bands_new(%d, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %nob = llvm.icmp "eq" %bands, %null : !llvm.ptr
    cf.cond_br %nob, ^nomem, ^setup
  ^nomem:
    llvm.call @free(%starts) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^setup:
    %q1 = arith.subi %q, %c1 : i64
    %rq = arith.addi %g#1, %q1 : i64
    %chunks = arith.divui %rq, %q : i64
    scf.for %b = %c0 to %k step %c1 : i64 {
      %b1 = arith.addi %b, %c1 : i64
      %x0 = arith.muli %b, %chunks : i64
      %ch0 = arith.divui %x0, %k : i64
      %x1 = arith.muli %b1, %chunks : i64
      %ch1 = arith.divui %x1, %k : i64
      %u0 = arith.muli %ch0, %q : i64
      %u1a = arith.muli %ch1, %q : i64
      %u1 = arith.minui %u1a, %g#1 : i64
      %n0 = arith.muli %u0, %g#0 : i64
      %iv = arith.divui %n0, %ri : i64
      %sp = llvm.getelementptr %starts[%iv] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %start = llvm.load %sp : !llvm.ptr -> i64
      func.call @band_set(%bands, %b, %u0, %u1, %true, %start) : (!llvm.ptr, i64, i64, i64, i1, i64) -> ()
    }
    llvm.call @free(%starts) : (!llvm.ptr) -> ()
    %rr = func.call @run_bands(%d, %bands, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @bands_free(%bands, %k) : (!llvm.ptr, i64) -> ()
    layout.store %endp, %d, @jpeg_dec::@pos : i64, !llvm.ptr
    cf.br ^ret(%rr : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Decodes the current scan; its data starts at the parser's position.
  // A scan after the frame was completed is malformed (each component
  // belongs to exactly one sequential scan, B.2.3).
  func.func private @decode_scan(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %done = layout.load %d, @jpeg_dec::@done : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %done, %c0 : i64
    cf.cond_br %fresh, ^kind, ^bad
  ^kind:
    %prog = layout.load %d, @jpeg_dec::@progressive : !llvm.ptr -> i64
    %ns = layout.load %d, @jpeg_dec::@ns : !llvm.ptr -> i64
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %seq = arith.cmpi eq, %prog, %c0 : i64
    %all = arith.cmpi eq, %ns, %nf : i64
    %whole = arith.andi %seq, %all : i1
    cf.cond_br %whole, ^whole, ^store
  ^whole:
    %w = func.call @scan_whole(%d) : (!llvm.ptr) -> i64
    return %w : i64
  ^store:
    %isprog = arith.cmpi ne, %prog, %c0 : i64
    cf.cond_br %isprog, ^prog, ^seqstore
  ^prog:
    %p = func.call @prog_scan(%d) : (!llvm.ptr) -> i64
    return %p : i64
  ^seqstore:
    %s = func.call @scan_store(%d) : (!llvm.ptr) -> i64
    return %s : i64
  ^bad:
    return %einval : i64
  }

  //===-- progressive scan DAG --------------------------------------------===//

  // Width of the frame's progressive scan decoding: the caller's task
  // limit, or (0: automatic) sched_parallel_width() (at most the CPU
  // count); 1 when less than 2 * JPEG_SCAN_MIN_BYTES of data follow the
  // first SOS (too little to split).
  func.func private @scan_width(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %want = layout.load %d, @jpeg_dec::@tasks : !llvm.ptr -> i64
    %auto = arith.cmpi sle, %want, %c0 : i64
    %w = scf.if %auto -> (i64) {
      %pw = func.call @sched_parallel_width() : () -> i64
      scf.yield %pw : i64
    } else {
      scf.yield %want : i64
    }
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %pos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    %rest = arith.subi %len, %pos : i64
    %min = layout.constant @JPEG_SCAN_MIN_BYTES
    %min2 = arith.muli %min, %c2 : i64
    %small = arith.cmpi slt, %rest, %min2 : i64
    %w1 = arith.select %small, %c1, %w : i64
    %r = arith.maxui %w1, %c1 : i64
    return %r : i64
  }

  // True when scans a and b (decoder snapshots) touch a common
  // coefficient: a shared component and overlapping spectral bands.
  func.func private @scan_conflict(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %ass = layout.load %a, @jpeg_dec::@ss : !llvm.ptr -> i64
    %ase = layout.load %a, @jpeg_dec::@se : !llvm.ptr -> i64
    %bss = layout.load %b, @jpeg_dec::@ss : !llvm.ptr -> i64
    %bse = layout.load %b, @jpeg_dec::@se : !llvm.ptr -> i64
    %o1 = arith.cmpi sle, %ass, %bse : i64
    %o2 = arith.cmpi sle, %bss, %ase : i64
    %over = arith.andi %o1, %o2 : i1
    %ans = layout.load %a, @jpeg_dec::@ns : !llvm.ptr -> i64
    %bns = layout.load %b, @jpeg_dec::@ns : !llvm.ptr -> i64
    %shared = scf.for %i = %c0 to %ans step %c1 iter_args(%s = %false) -> (i1) : i64 {
      %ci = layout.load %a, @jpeg_dec::@scomp[%i] : !llvm.ptr -> i64
      %t = scf.for %j = %c0 to %bns step %c1 iter_args(%s2 = %s) -> (i1) : i64 {
        %cj = layout.load %b, @jpeg_dec::@scomp[%j] : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %ci, %cj : i64
        %s3 = arith.ori %s2, %eq : i1
        scf.yield %s3 : i1
      }
      scf.yield %t : i1
    }
    %r = arith.andi %over, %shared : i1
    return %r : i1
  }

  // A progressive scan at its SOS: decoded at once at width 1, else
  // snapshotted with its dependencies on the pending scans (the pending
  // batch decodes first when full); the parser then skips its data.
  func.func private @prog_scan(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w0 = layout.load %d, @jpeg_dec::@swidth : !llvm.ptr -> i64
    %unset = arith.cmpi eq, %w0, %c0 : i64
    %w = scf.if %unset -> (i64) {
      %x = func.call @scan_width(%d) : (!llvm.ptr) -> i64
      layout.store %x, %d, @jpeg_dec::@swidth : i64, !llvm.ptr
      scf.yield %x : i64
    } else {
      scf.yield %w0 : i64
    }
    %one = arith.cmpi eq, %w, %c1 : i64
    cf.cond_br %one, ^serial, ^defer
  ^serial:
    %s = func.call @scan_store(%d) : (!llvm.ptr) -> i64
    cf.br ^ret(%s : i64)
  ^defer:
    // The snapshot shares the coefficients, so they exist first.
    %rc = func.call @coefs(%d) : (!llvm.ptr) -> i64
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^dag, ^ret(%rc : i64)
  ^dag:
    %g0 = layout.load %d, @jpeg_dec::@sdag : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %g0, %null : !llvm.ptr
    cf.cond_br %none, ^new, ^have(%g0 : !llvm.ptr)
  ^new:
    %gsz = layout.size @jpeg_sdag
    %g1 = llvm.call @alloc_zeroed(%gsz) : (i64) -> !llvm.ptr
    %gnull = llvm.icmp "eq" %g1, %null : !llvm.ptr
    cf.cond_br %gnull, ^ret(%enomem : i64), ^keep
  ^keep:
    layout.store %g1, %d, @jpeg_dec::@sdag : !llvm.ptr, !llvm.ptr
    cf.br ^have(%g1 : !llvm.ptr)
  ^have(%g: !llvm.ptr):
    %n0 = layout.load %g, @jpeg_sdag::@n : !llvm.ptr -> i64
    %cap = layout.constant @JPEG_SCAN_BATCH
    %full = arith.cmpi eq, %n0, %cap : i64
    cf.cond_br %full, ^flush, ^snap
  ^flush:
    %fr = func.call @sdag_run(%d) : (!llvm.ptr) -> i64
    %fok = arith.cmpi eq, %fr, %c0 : i64
    cf.cond_br %fok, ^snap, ^ret(%fr : i64)
  ^snap:
    %n = layout.load %g, @jpeg_sdag::@n : !llvm.ptr -> i64
    %dsz = layout.size @jpeg_dec
    %sn = llvm.call @alloc(%dsz) : (i64) -> !llvm.ptr
    %snull = llvm.icmp "eq" %sn, %null : !llvm.ptr
    cf.cond_br %snull, ^ret(%enomem : i64), ^copy
  ^copy:
    %cp = llvm.call @memcpy(%sn, %d, %dsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %deps = scf.for %j = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %sj = layout.load %g, @jpeg_sdag::@scan[%j] : !llvm.ptr -> !llvm.ptr
      %cf = func.call @scan_conflict(%sj, %sn) : (!llvm.ptr, !llvm.ptr) -> i1
      %bit = arith.shli %c1, %j : i64
      %mb = arith.ori %m, %bit : i64
      %m2 = arith.select %cf, %mb, %m : i64
      scf.yield %m2 : i64
    }
    layout.store %sn, %g, @jpeg_sdag::@scan[%n] : !llvm.ptr, !llvm.ptr
    layout.store %deps, %g, @jpeg_sdag::@deps[%n] : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %g, @jpeg_sdag::@n : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // A wave task: decodes the wave's scans it claims until none is left.
  func.func private @sdag_worker(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %nw = layout.load %g, @jpeg_sdag::@nwave : !llvm.ptr -> i64
    %np = layout.addr %g, @jpeg_sdag::@next : !llvm.ptr
    %r = scf.while (%go = %true) : (i1) -> (i1) {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%x: i1):
      %k = llvm.atomicrmw add %np, %c1 monotonic : !llvm.ptr, i64
      %more = arith.cmpi slt, %k, %nw : i64
      scf.if %more {
        %i = layout.load %g, @jpeg_sdag::@wave[%k] : !llvm.ptr -> i64
        %s = layout.load %g, @jpeg_sdag::@scan[%i] : !llvm.ptr -> !llvm.ptr
        %st = func.call @scan_store(%s) : (!llvm.ptr) -> i64
        layout.store %st, %g, @jpeg_sdag::@status[%i] : i64, !llvm.ptr
      }
      scf.yield %more : i1
    }
    return %c0 : i64
  }

  // Decodes the pending scans in waves.  A wave is every pending scan
  // whose dependencies are decoded (never two conflicting scans: the later
  // one depends on the earlier; never empty: the first pending scan's
  // dependencies are all decoded), claimed by min(width, wave scans, wave
  // bytes / JPEG_SCAN_MIN_BYTES) tasks, at least 1 (the calling task is
  // one; help-first batch spawns, idle CPUs steal them), joined before the
  // next wave.  O(B) per wave for B pending scans.  Returns the status of
  // the first failed scan in stream order, else 0, and frees the batch.
  func.func private @sdag_run(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = layout.load %d, @jpeg_dec::@sdag : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %g, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%c0 : i64), ^go
  ^go:
    %n = layout.load %g, @jpeg_sdag::@n : !llvm.ptr -> i64
    %w = layout.load %d, @jpeg_dec::@swidth : !llvm.ptr -> i64
    %dpos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    %min = layout.constant @JPEG_SCAN_MIN_BYTES
    // Each scan's data size, before any decode moves the snapshots' pos.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = layout.load %g, @jpeg_sdag::@scan[%i] : !llvm.ptr -> !llvm.ptr
      %p0 = layout.load %s, @jpeg_dec::@pos : !llvm.ptr -> i64
      %i1 = arith.addi %i, %c1 : i64
      %last = arith.cmpi eq, %i1, %n : i64
      %p1 = scf.if %last -> (i64) {
        scf.yield %dpos : i64
      } else {
        %sn = layout.load %g, @jpeg_sdag::@scan[%i1] : !llvm.ptr -> !llvm.ptr
        %pn = layout.load %sn, @jpeg_dec::@pos : !llvm.ptr -> i64
        scf.yield %pn : i64
      }
      %sz = arith.subi %p1, %p0 : i64
      layout.store %sz, %g, @jpeg_sdag::@bytes[%i] : i64, !llvm.ptr
      layout.store %c0, %g, @jpeg_sdag::@status[%i] : i64, !llvm.ptr
    }
    // state: decoded scans (mask), their count
    %fin:2 = scf.while (%done = %c0, %cnt = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %cnt, %n : i64
      scf.condition(%more) %done, %cnt : i64, i64
    } do {
    ^bb0(%done: i64, %cnt: i64):
      %open = arith.xori %done, %cm1 : i64
      // (scans, bytes, mask) of the wave
      %wv:3 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %by = %c0, %wm = %c0) -> (i64, i64, i64) : i64 {
        %bit = arith.shli %c1, %i : i64
        %isdone = arith.andi %done, %bit : i64
        %pending = arith.cmpi eq, %isdone, %c0 : i64
        %dep = layout.load %g, @jpeg_sdag::@deps[%i] : !llvm.ptr -> i64
        %wait = arith.andi %dep, %open : i64
        %free = arith.cmpi eq, %wait, %c0 : i64
        %ready = arith.andi %pending, %free : i1
        %r:3 = scf.if %ready -> (i64, i64, i64) {
          layout.store %i, %g, @jpeg_sdag::@wave[%k] : i64, !llvm.ptr
          %sz = layout.load %g, @jpeg_sdag::@bytes[%i] : !llvm.ptr -> i64
          %k1 = arith.addi %k, %c1 : i64
          %by1 = arith.addi %by, %sz : i64
          %wm1 = arith.ori %wm, %bit : i64
          scf.yield %k1, %by1, %wm1 : i64, i64, i64
        } else {
          scf.yield %k, %by, %wm : i64, i64, i64
        }
        scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
      }
      layout.store %wv#0, %g, @jpeg_sdag::@nwave : i64, !llvm.ptr
      layout.store %c0, %g, @jpeg_sdag::@next : i64, !llvm.ptr
      %byk = arith.divui %wv#1, %min : i64
      %t0 = arith.minui %w, %wv#0 : i64
      %t1 = arith.minui %t0, %byk : i64
      %t = arith.maxui %t1, %c1 : i64
      scf.for %j = %c1 to %t step %c1 : i64 {
        %tk = work.spawn @sdag_worker(%g) batch
        layout.store %tk, %g, @jpeg_sdag::@task[%j] : !llvm.ptr, !llvm.ptr
      }
      %own = func.call @sdag_worker(%g) : (!llvm.ptr) -> i64
      scf.for %j = %c1 to %t step %c1 : i64 {
        %tk = layout.load %g, @jpeg_sdag::@task[%j] : !llvm.ptr -> !llvm.ptr
        %tn = llvm.icmp "eq" %tk, %null : !llvm.ptr
        scf.if %tn {
        } else {
          %y = work.join %tk
        }
      }
      %done1 = arith.ori %done, %wv#2 : i64
      %cnt1 = arith.addi %cnt, %wv#0 : i64
      scf.yield %done1, %cnt1 : i64, i64
    }
    %st = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = layout.load %g, @jpeg_sdag::@status[%i] : !llvm.ptr -> i64
      %sc = layout.load %g, @jpeg_sdag::@scan[%i] : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%sc) : (!llvm.ptr) -> ()
      %first = arith.cmpi eq, %acc, %c0 : i64
      %a = arith.select %first, %s, %acc : i64
      scf.yield %a : i64
    }
    layout.store %c0, %g, @jpeg_sdag::@n : i64, !llvm.ptr
    cf.br ^ret(%st : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- pipeline: bands -------------------------------------------------===//

  // Upsampling parameters of component i: (plane, stride, cw, ch, fx, fy,
  // mode); mode 1 h2v1 fancy, 2 h2v2 fancy, 3 h1v2 fancy, 0 replication by
  // fx, fy (libjpeg uses the h2 filters only for components wider than 2
  // samples).
  func.func private @up_params(%d: !llvm.ptr, %i: i64) -> (!llvm.ptr, i64, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %pl = layout.load %c, @jpeg_comp::@plane : !llvm.ptr -> !llvm.ptr
    %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
    %cw = layout.load %c, @jpeg_comp::@cw : !llvm.ptr -> i64
    %ch = layout.load %c, @jpeg_comp::@ch : !llvm.ptr -> i64
    %h = layout.load %c, @jpeg_comp::@h : !llvm.ptr -> i64
    %v = layout.load %c, @jpeg_comp::@v : !llvm.ptr -> i64
    %hmax = layout.load %d, @jpeg_dec::@hmax : !llvm.ptr -> i64
    %vmax = layout.load %d, @jpeg_dec::@vmax : !llvm.ptr -> i64
    %fx = arith.divui %hmax, %h : i64
    %fy = arith.divui %vmax, %v : i64
    %pw = arith.muli %bw, %c8 : i64
    %fx1 = arith.cmpi eq, %fx, %c1 : i64
    %fx2 = arith.cmpi eq, %fx, %c2 : i64
    %fy1 = arith.cmpi eq, %fy, %c1 : i64
    %fy2 = arith.cmpi eq, %fy, %c2 : i64
    %wide = arith.cmpi ugt, %cw, %c2 : i64
    %h2 = arith.andi %fx2, %wide : i1
    %m1 = arith.andi %h2, %fy1 : i1
    %m2 = arith.andi %h2, %fy2 : i1
    %m3 = arith.andi %fx1, %fy2 : i1
    %s3 = arith.select %m3, %c3, %c0 : i64
    %s2 = arith.select %m2, %c2, %s3 : i64
    %mode = arith.select %m1, %c1, %s2 : i64
    return %pl, %pw, %cw, %ch, %fx, %fy, %mode : !llvm.ptr, i64, i64, i64, i64, i64, i64
  }

  // True when some component is upsampled with a vertical triangle filter
  // (h2v2, h1v2): an output row then also reads the neighbouring chroma
  // row, which can belong to the adjacent band.
  func.func private @vfancy(%d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %nf step %c1 iter_args(%any = %false) -> (i1) : i64 {
      %p:7 = func.call @up_params(%d, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64, i64, i64, i64)
      %v = arith.cmpi uge, %p#6, %c2 : i64
      %a = arith.ori %any, %v : i1
      scf.yield %a : i1
    }
    return %r : i1
  }

  // The frame's band grid: (units per row, unit rows, output rows per unit
  // row).  A one-component frame is banded by block rows (8 output rows),
  // others by MCU rows (vmax * 8).
  func.func private @frame_grid(%d: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %one = arith.cmpi eq, %nf, %c1 : i64
    %c = func.call @comp(%d, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %cw = layout.load %c, @jpeg_comp::@cw : !llvm.ptr -> i64
    %ch = layout.load %c, @jpeg_comp::@ch : !llvm.ptr -> i64
    %cw7 = arith.addi %cw, %c7 : i64
    %bwc = arith.divui %cw7, %c8 : i64
    %ch7 = arith.addi %ch, %c7 : i64
    %bhc = arith.divui %ch7, %c8 : i64
    %mcux = layout.load %d, @jpeg_dec::@mcux : !llvm.ptr -> i64
    %mcuy = layout.load %d, @jpeg_dec::@mcuy : !llvm.ptr -> i64
    %vmax = layout.load %d, @jpeg_dec::@vmax : !llvm.ptr -> i64
    %r8 = arith.muli %vmax, %c8 : i64
    %upr = arith.select %one, %bwc, %mcux : i64
    %rows = arith.select %one, %bhc, %mcuy : i64
    %rr = arith.select %one, %c8, %r8 : i64
    return %upr, %rows, %rr : i64, i64, i64
  }

  func.func private @scaled(%d: !llvm.ptr) -> i1 {
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
    %dw = layout.load %d, @jpeg_dec::@dw : !llvm.ptr -> i64
    %dh = layout.load %d, @jpeg_dec::@dh : !llvm.ptr -> i64
    %a = arith.cmpi ne, %w, %dw : i64
    %b = arith.cmpi ne, %h, %dh : i64
    %r = arith.ori %a, %b : i1
    return %r : i1
  }

  // Tasks for this frame: the caller's limit (0: the CPUs free to take
  // them now, sched_parallel_width), at most 64,
  // and at most one per MIN_TASK_PIXELS = 65536 output pixels (about 1000
  // luma blocks: a spawn, a 64 KiB stack and a deque push, stays about 1%
  // of a band's work), at least 1.
  func.func private @task_count(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c65536 = arith.constant 65536 : i64
    %want = layout.load %d, @jpeg_dec::@tasks : !llvm.ptr -> i64
    %cpus = func.call @sched_parallel_width() : () -> i64
    %auto = arith.cmpi sle, %want, %c0 : i64
    %t0 = arith.select %auto, %cpus, %want : i64
    %t1 = arith.minui %t0, %c64 : i64
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
    %px = arith.muli %w, %h : i64
    %byp = arith.divui %px, %c65536 : i64
    %t2 = arith.minui %t1, %byp : i64
    %t = arith.maxui %t2, %c1 : i64
    return %t : i64
  }

  // Per-band scratch: one block of coefficients (128 bytes), a row of w
  // destination-format words, then one upsampled row of w + 64 bytes per
  // component.
  func.func private @scratch_size(%w: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %words = arith.muli %w, %c4 : i64
    %rw = arith.addi %w, %c64 : i64
    %rows = arith.muli %rw, %c4 : i64
    %a = arith.addi %c128, %words : i64
    %s = arith.addi %a, %rows : i64
    return %s : i64
  }

  func.func private @band(%bands: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @jpeg_band
    %o = arith.muli %i, %sz : i64
    %b = llvm.getelementptr %bands[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %b : !llvm.ptr
  }

  // k bands with their scratch; null without memory.
  func.func private @bands_new(%d: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @jpeg_band
    %bytes = arith.muli %k, %sz : i64
    %bands = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %bands, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^fill
  ^fill:
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %ss = func.call @scratch_size(%w) : (i64) -> i64
    %ok = scf.for %i = %c0 to %k step %c1 iter_args(%good = %c1) -> (i64) : i64 {
      %b = func.call @band(%bands, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %d, %b, @jpeg_band::@dec : !llvm.ptr, !llvm.ptr
      %s = llvm.call @alloc(%ss) : (i64) -> !llvm.ptr
      layout.store %s, %b, @jpeg_band::@scratch : !llvm.ptr, !llvm.ptr
      %sn = llvm.icmp "eq" %s, %null : !llvm.ptr
      %g = arith.select %sn, %c0, %good : i64
      scf.yield %g : i64
    }
    %all = arith.cmpi eq, %ok, %c1 : i64
    cf.cond_br %all, ^ret(%bands : !llvm.ptr), ^undo
  ^undo:
    func.call @bands_free(%bands, %k) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @bands_free(%bands: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %k step %c1 : i64 {
      %b = func.call @band(%bands, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %b, @jpeg_band::@scratch : !llvm.ptr -> !llvm.ptr
      %sn = llvm.icmp "eq" %s, %null : !llvm.ptr
      scf.if %sn {
      } else {
        llvm.call @free(%s) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%bands) : (!llvm.ptr) -> ()
    return
  }

  func.func private @band_set(%bands: !llvm.ptr, %i: i64, %u0: i64, %u1: i64, %entropy: i1, %start: i64) {
    %b = func.call @band(%bands, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = arith.extui %entropy : i1 to i64
    layout.store %u0, %b, @jpeg_band::@u0 : i64, !llvm.ptr
    layout.store %u1, %b, @jpeg_band::@u1 : i64, !llvm.ptr
    layout.store %e, %b, @jpeg_band::@entropy : i64, !llvm.ptr
    layout.store %start, %b, @jpeg_band::@start : i64, !llvm.ptr
    return
  }

  // Inverse DCT of the kept coefficients of unit rows [u0, u1): v block
  // rows per unit row of each component (1 in a one-component frame).
  func.func private @recon(%d: !llvm.ptr, %u0: i64, %u1: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %one = arith.cmpi eq, %nf, %c1 : i64
    scf.for %i = %c0 to %nf step %c1 : i64 {
      %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = layout.load %c, @jpeg_comp::@v : !llvm.ptr -> i64
      %bw = layout.load %c, @jpeg_comp::@bw : !llvm.ptr -> i64
      %bh = layout.load %c, @jpeg_comp::@bh : !llvm.ptr -> i64
      %coef = layout.load %c, @jpeg_comp::@coef : !llvm.ptr -> !llvm.ptr
      %bpr = arith.select %one, %c1, %v : i64
      %b0 = arith.muli %u0, %bpr : i64
      %b1a = arith.muli %u1, %bpr : i64
      %b1 = arith.minui %b1a, %bh : i64
      scf.for %by = %b0 to %b1 step %c1 : i64 {
        scf.for %bx = %c0 to %bw step %c1 : i64 {
          %row = arith.muli %by, %bw : i64
          %bi = arith.addi %row, %bx : i64
          %off = arith.muli %bi, %c64 : i64
          %blk = llvm.getelementptr %coef[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          func.call @idct_at(%d, %c, %blk, %bx, %by) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // The destination rows a band of unit rows [u0, u1) emits: those made
  // only from its own output rows, less the first and last rows when a
  // vertical triangle filter reads the neighbouring band's chroma there.
  func.func private @band_rows(%d: !llvm.ptr, %u0: i64, %u1: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %g:3 = func.call @frame_grid(%d) : (!llvm.ptr) -> (i64, i64, i64)
    %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
    %dh = layout.load %d, @jpeg_dec::@dh : !llvm.ptr -> i64
    %oy0 = arith.muli %u0, %g#2 : i64
    %oy1a = arith.muli %u1, %g#2 : i64
    %oy1 = arith.minui %oy1a, %h : i64
    %vf = func.call @vfancy(%d) : (!llvm.ptr) -> i1
    %top0 = arith.cmpi sgt, %oy0, %c0 : i64
    %bot0 = arith.cmpi slt, %oy1, %h : i64
    %top = arith.andi %vf, %top0 : i1
    %bot = arith.andi %vf, %bot0 : i1
    %ti = arith.extui %top : i1 to i64
    %bi = arith.extui %bot : i1 to i64
    %sa = arith.addi %oy0, %ti : i64
    %sb = arith.subi %oy1, %bi : i64
    %some = arith.cmpi slt, %sa, %sb : i64
    %sc = func.call @scaled(%d) : (!llvm.ptr) -> i1
    %out = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.if %some -> (i64, i64) {
      %y:2 = scf.if %sc -> (i64, i64) {
        %z = llvm.call @scale_area_rows(%h, %dh, %sa, %sb, %out) : (i64, i64, i64, i64, !llvm.ptr) -> i64
        %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %y0 = llvm.load %out : !llvm.ptr -> i64
        %y1 = llvm.load %p1 : !llvm.ptr -> i64
        scf.yield %y0, %y1 : i64, i64
      } else {
        scf.yield %sa, %sb : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // A band task: decodes (entropy set) or inverse-transforms its unit
  // rows, then emits its destination rows.
  func.func private @band_main(%b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %ecanceled = arith.constant -125 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %b, @jpeg_band::@dec : !llvm.ptr -> !llvm.ptr
    %u0 = layout.load %b, @jpeg_band::@u0 : !llvm.ptr -> i64
    %u1 = layout.load %b, @jpeg_band::@u1 : !llvm.ptr -> i64
    %entropy = layout.load %b, @jpeg_band::@entropy : !llvm.ptr -> i64
    %scratch = layout.load %b, @jpeg_band::@scratch : !llvm.ptr -> !llvm.ptr
    %cx = layout.load %d, @jpeg_dec::@cancelled atomic acquire : !llvm.ptr -> i64
    %stop = arith.cmpi ne, %cx, %c0 : i64
    cf.cond_br %stop, ^done(%ecanceled : i64), ^go
  ^go:
    %ent = arith.cmpi ne, %entropy, %c0 : i64
    cf.cond_br %ent, ^decode, ^recon
  ^decode:
    %r = layout.addr %b, @jpeg_band::@rd : !llvm.ptr
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %start = layout.load %b, @jpeg_band::@start : !llvm.ptr -> i64
    func.call @rd_init(%r, %buf, %len, %start) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %g:3 = func.call @frame_grid(%d) : (!llvm.ptr) -> (i64, i64, i64)
    %n0 = arith.muli %u0, %g#0 : i64
    %n1 = arith.muli %u1, %g#0 : i64
    %e = func.call @units(%d, %r, %n0, %n1, %true, %scratch) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
    cf.br ^emit(%e : i64)
  ^recon:
    func.call @recon(%d, %u0, %u1) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^emit(%c0 : i64)
  ^emit(%st: i64):
    // A band that started before a cancellation stops before its output.
    %cx2 = layout.load %d, @jpeg_dec::@cancelled atomic acquire : !llvm.ptr -> i64
    %late = arith.cmpi ne, %cx2, %c0 : i64
    %st2 = arith.select %late, %ecanceled, %st : i64
    %ok = arith.cmpi eq, %st2, %c0 : i64
    cf.cond_br %ok, ^rows, ^done(%st2 : i64)
  ^rows:
    %y:2 = func.call @band_rows(%d, %u0, %u1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    layout.store %y#0, %b, @jpeg_band::@y0 : i64, !llvm.ptr
    layout.store %y#1, %b, @jpeg_band::@y1 : i64, !llvm.ptr
    %em = func.call @emit(%d, %scratch, %y#0, %y#1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Progress: these rows are final.
    %hook = layout.load %d, @jpeg_dec::@hook : !llvm.ptr -> !llvm.ptr
    %hooked = llvm.icmp "ne" %hook, %null : !llvm.ptr
    %emok = arith.cmpi eq, %em, %c0 : i64
    %tell = arith.andi %hooked, %emok : i1
    scf.if %tell {
      %hc = layout.load %d, @jpeg_dec::@hook_ctx : !llvm.ptr -> !llvm.ptr
      %hr = llvm.call %hook(%hc, %y#0, %y#1) : !llvm.ptr, (!llvm.ptr, i64, i64) -> i64
      %quit = arith.cmpi ne, %hr, %c0 : i64
      scf.if %quit {
        layout.store %c1, %d, @jpeg_dec::@cancelled atomic release : i64, !llvm.ptr
      }
    }
    cf.br ^done(%em : i64)
  ^done(%x: i64):
    layout.store %x, %b, @jpeg_band::@status : i64, !llvm.ptr
    return %x : i64
  }

  // Runs bands 1 .. k - 1 as batch tasks (help-first spawn: idle CPUs
  // steal them; sched/task.mlir) and band 0 on the calling task, joins
  // them, then emits the destination rows between the bands' own (the
  // rows next to band boundaries).  A band whose task cannot be spawned
  // runs on the calling task.  Marks the frame complete.  A hook that
  // asked to stop makes the result -ECANCELED even when every band had
  // already passed its cancellation checks (bands scheduled side by side
  // all reach their output before the first report).
  func.func private @run_bands(%d: !llvm.ptr, %bands: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = func.call @planes(%d) : (!llvm.ptr) -> i64
    %pok = arith.cmpi eq, %rp, %c0 : i64
    cf.cond_br %pok, ^spawn, ^ret(%rp : i64)
  ^spawn:
    scf.for %i = %c1 to %k step %c1 : i64 {
      %b = func.call @band(%bands, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = work.spawn @band_main(%b) batch
      layout.store %t, %b, @jpeg_band::@task : !llvm.ptr, !llvm.ptr
    }
    %b0 = func.call @band(%bands, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %s0 = func.call @band_main(%b0) : (!llvm.ptr) -> i64
    %st = scf.for %i = %c1 to %k step %c1 iter_args(%acc = %s0) -> (i64) : i64 {
      %b = func.call @band(%bands, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = layout.load %b, @jpeg_band::@task : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %t, %null : !llvm.ptr
      %s = scf.if %none -> (i64) {
        %x = func.call @band_main(%b) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = work.join %t
        scf.yield %x : i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %n = arith.select %first, %s, %acc : i64
      scf.yield %n : i64
    }
    %cx = layout.load %d, @jpeg_dec::@cancelled atomic acquire : !llvm.ptr -> i64
    %stopped = arith.cmpi ne, %cx, %c0 : i64
    %ecanceled = arith.constant -125 : i64
    %stc = arith.select %stopped, %ecanceled, %st : i64
    %clean = arith.cmpi eq, %st, %c0 : i64
    %st2 = arith.select %clean, %stc, %st : i64
    %ok = arith.cmpi eq, %st2, %c0 : i64
    cf.cond_br %ok, ^gaps, ^ret(%st2 : i64)
  ^gaps:
    %scratch = layout.load %b0, @jpeg_band::@scratch : !llvm.ptr -> !llvm.ptr
    %g:2 = scf.for %i = %c0 to %k step %c1 iter_args(%cur = %c0, %err = %c0) -> (i64, i64) : i64 {
      %b = func.call @band(%bands, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %y0 = layout.load %b, @jpeg_band::@y0 : !llvm.ptr -> i64
      %y1 = layout.load %b, @jpeg_band::@y1 : !llvm.ptr -> i64
      %some = arith.cmpi slt, %y0, %y1 : i64
      %r:2 = scf.if %some -> (i64, i64) {
        %e = func.call @emit(%d, %scratch, %cur, %y0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %first = arith.cmpi eq, %err, %c0 : i64
        %ne = arith.select %first, %e, %err : i64
        scf.yield %y1, %ne : i64, i64
      } else {
        scf.yield %cur, %err : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %dh = layout.load %d, @jpeg_dec::@dh : !llvm.ptr -> i64
    %el = func.call @emit(%d, %scratch, %g#0, %dh) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %f = arith.cmpi eq, %g#1, %c0 : i64
    %res = arith.select %f, %el, %g#1 : i64
    layout.store %c1, %d, @jpeg_dec::@done : i64, !llvm.ptr
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Reconstruction of a frame whose scans kept their coefficients, after
  // the last scan: min(tasks, unit rows) bands of whole unit rows.
  func.func private @finish(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %done = layout.load %d, @jpeg_dec::@done : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %done, %c0 : i64
    cf.cond_br %fresh, ^coefs, ^ret(%c0 : i64)
  ^coefs:
    // Components no scan reached have zero coefficients.
    %rc = func.call @coefs(%d) : (!llvm.ptr) -> i64
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^bands, ^ret(%rc : i64)
  ^bands:
    %g:3 = func.call @frame_grid(%d) : (!llvm.ptr) -> (i64, i64, i64)
    %tasks = func.call @task_count(%d) : (!llvm.ptr) -> i64
    %k = arith.minui %tasks, %g#1 : i64
    %bands = func.call @bands_new(%d, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %nob = llvm.icmp "eq" %bands, %null : !llvm.ptr
    cf.cond_br %nob, ^ret(%enomem : i64), ^run
  ^run:
    scf.for %b = %c0 to %k step %c1 : i64 {
      %b1 = arith.addi %b, %c1 : i64
      %x0 = arith.muli %b, %g#1 : i64
      %u0 = arith.divui %x0, %k : i64
      %x1 = arith.muli %b1, %g#1 : i64
      %u1 = arith.divui %x1, %k : i64
      func.call @band_set(%bands, %b, %u0, %u1, %false, %c0) : (!llvm.ptr, i64, i64, i64, i1, i64) -> ()
    }
    %r = func.call @run_bands(%d, %bands, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @bands_free(%bands, %k) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- pipeline: rows --------------------------------------------------===//

  // Component i's samples for output row oy at output resolution: the
  // plane row itself at full resolution, else upsampled into the band's
  // row for component i.
  func.func private @comp_row(%d: !llvm.ptr, %scratch: !llvm.ptr, %i: i64, %oy: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %p:7 = func.call @up_params(%d, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64, i64, i64, i64)
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %words = arith.muli %w, %c4 : i64
    %rw = arith.addi %w, %c64 : i64
    %ri = arith.muli %i, %rw : i64
    %o0 = arith.addi %c128, %words : i64
    %o = arith.addi %o0, %ri : i64
    %buf = llvm.getelementptr %scratch[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fx1 = arith.cmpi eq, %p#4, %c1 : i64
    %fy1 = arith.cmpi eq, %p#5, %c1 : i64
    %full = arith.andi %fx1, %fy1 : i1
    %own = arith.muli %oy, %p#1 : i64
    %rowp = llvm.getelementptr %p#0[%own] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.cond_br %full, ^ret(%rowp : !llvm.ptr), ^up
  ^up:
    // The nearer chroma row y2 and its vertical neighbour (above for even
    // output rows, below for odd ones; edges replicate).
    %y2 = arith.shrui %oy, %c1 : i64
    %odd0 = arith.andi %oy, %c1 : i64
    %odd = arith.cmpi eq, %odd0, %c1 : i64
    %ch1 = arith.subi %p#3, %c1 : i64
    %up = arith.subi %y2, %c1 : i64
    %upc = arith.maxsi %up, %c0 : i64
    %dn = arith.addi %y2, %c1 : i64
    %dnc = arith.minsi %dn, %ch1 : i64
    %nb = arith.select %odd, %dnc, %upc : i64
    %o2 = arith.muli %y2, %p#1 : i64
    %r2 = llvm.getelementptr %p#0[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %onb = arith.muli %nb, %p#1 : i64
    %rnb = llvm.getelementptr %p#0[%onb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.switch %p#6 : i64, [
      default: ^rep,
      1: ^h2v1,
      2: ^h2v2,
      3: ^h1v2
    ]
  ^h2v1:
    llvm.call @up_h2v1_row(%rowp, %p#2, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    cf.br ^ret(%buf : !llvm.ptr)
  ^h2v2:
    llvm.call @up_h2v2_row(%r2, %rnb, %p#2, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    cf.br ^ret(%buf : !llvm.ptr)
  ^h1v2:
    %bias = arith.select %odd, %c2, %c1 : i64
    llvm.call @up_h1v2_row(%r2, %rnb, %p#2, %bias, %buf) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    cf.br ^ret(%buf : !llvm.ptr)
  ^rep:
    %ry = arith.divui %oy, %p#5 : i64
    %ory = arith.muli %ry, %p#1 : i64
    %src = llvm.getelementptr %p#0[%ory] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.for %x = %c0 to %w step %c1 : i64 {
      %sx = arith.divui %x, %p#4 : i64
      %sp = llvm.getelementptr %src[%sx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %sp : !llvm.ptr -> i8
      %dp = llvm.getelementptr %buf[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %dp : i8, !llvm.ptr
    }
    cf.br ^ret(%buf : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // C * K / 255 (Adobe's inverted CMYK: 255 is no ink), rounded.
  func.func private @ink(%c: i64, %k: i64) -> i64 {
    %c127 = arith.constant 127 : i64
    %c255 = arith.constant 255 : i64
    %p = arith.muli %c, %k : i64
    %p1 = arith.addi %p, %c127 : i64
    %r = arith.divui %p1, %c255 : i64
    return %r : i64
  }

  // Colour mode: 0 gray, 1 Y'CbCr, 2 RGB, 3 YCCK, 4 CMYK.
  func.func private @colour_mode(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cR = arith.constant 82 : i64
    %cG = arith.constant 71 : i64
    %cB = arith.constant 66 : i64
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %adobe = layout.load %d, @jpeg_dec::@adobe : !llvm.ptr -> i64
    %jfif = layout.load %d, @jpeg_dec::@jfif : !llvm.ptr -> i64
    %gray = arith.cmpi eq, %nf, %c1 : i64
    %four = arith.cmpi eq, %nf, %c4 : i64
    %ycck = arith.cmpi eq, %adobe, %c2 : i64
    %m4 = arith.select %ycck, %c3, %c4 : i64
    %a0 = arith.cmpi eq, %adobe, %c0 : i64
    %noj = arith.cmpi slt, %jfif, %c0 : i64
    %noa = arith.cmpi slt, %adobe, %c0 : i64
    %c0p = func.call @comp(%d, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %c1p = func.call @comp(%d, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %c2p = func.call @comp(%d, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %id0 = layout.load %c0p, @jpeg_comp::@id : !llvm.ptr -> i64
    %id1 = layout.load %c1p, @jpeg_comp::@id : !llvm.ptr -> i64
    %id2 = layout.load %c2p, @jpeg_comp::@id : !llvm.ptr -> i64
    %r = arith.cmpi eq, %id0, %cR : i64
    %g = arith.cmpi eq, %id1, %cG : i64
    %b = arith.cmpi eq, %id2, %cB : i64
    %rg = arith.andi %r, %g : i1
    %rgb_ids = arith.andi %rg, %b : i1
    %nomark = arith.andi %noj, %noa : i1
    %byid = arith.andi %nomark, %rgb_ids : i1
    %isrgb = arith.ori %a0, %byid : i1
    %m3 = arith.select %isrgb, %c2, %c1 : i64
    %m34 = arith.select %four, %m4, %m3 : i64
    %m = arith.select %gray, %c0, %m34 : i64
    return %m : i64
  }

  func.func private @px_st(%out: !llvm.ptr, %x: i64, %r: i64, %g: i64, %b: i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %opaque = arith.constant 4278190080 : i64
    %rs = arith.shli %r, %c16 : i64
    %gs = arith.shli %g, %c8 : i64
    %v0 = arith.ori %rs, %gs : i64
    %v1 = arith.ori %v0, %b : i64
    %v = arith.ori %v1, %opaque : i64
    %v32 = arith.trunci %v : i64 to i32
    %p = llvm.getelementptr %out[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %v32, %p : i32, !llvm.ptr
    return
  }

  // Output row oy as w 0xFFRRGGBB words at out: Y'CbCr through
  // algo.color_convert; gray, RGB, YCCK (Y'CbCr gives the inverted C, M, Y
  // as 255 - R', 255 - G', 255 - B') and Adobe CMYK per pixel.
  func.func private @colour_row(%d: !llvm.ptr, %scratch: !llvm.ptr, %oy: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %mode = func.call @colour_mode(%d) : (!llvm.ptr) -> i64
    %r0 = func.call @comp_row(%d, %scratch, %c0, %oy) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %gray = arith.cmpi eq, %mode, %c0 : i64
    cf.cond_br %gray, ^gray, ^three
  ^gray:
    scf.for %x = %c0 to %w step %c1 : i64 {
      %g = func.call @b8(%r0, %x) : (!llvm.ptr, i64) -> i64
      func.call @px_st(%out, %x, %g, %g, %g) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  ^three:
    %r1 = func.call @comp_row(%d, %scratch, %c1, %oy) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %r2 = func.call @comp_row(%d, %scratch, %c2, %oy) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    cf.switch %mode : i64, [
      default: ^ycc,
      2: ^rgb,
      3: ^ycck,
      4: ^cmyk
    ]
  ^ycc:
    algo.color_convert ycc_to_rgb %r0, %r1, %r2, %out, %w
    return
  ^rgb:
    scf.for %x = %c0 to %w step %c1 : i64 {
      %r = func.call @b8(%r0, %x) : (!llvm.ptr, i64) -> i64
      %g = func.call @b8(%r1, %x) : (!llvm.ptr, i64) -> i64
      %b = func.call @b8(%r2, %x) : (!llvm.ptr, i64) -> i64
      func.call @px_st(%out, %x, %r, %g, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  ^ycck:
    %rk = func.call @comp_row(%d, %scratch, %c3, %oy) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    algo.color_convert ycc_to_rgb %r0, %r1, %r2, %out, %w
    scf.for %x = %c0 to %w step %c1 : i64 {
      %p = llvm.getelementptr %out[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %p : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %vr0 = arith.shrui %v, %c16 : i64
      %vr = arith.andi %vr0, %c255 : i64
      %vg0 = arith.shrui %v, %c8 : i64
      %vg = arith.andi %vg0, %c255 : i64
      %vb = arith.andi %v, %c255 : i64
      %k = func.call @b8(%rk, %x) : (!llvm.ptr, i64) -> i64
      %ic = arith.subi %c255, %vr : i64
      %im = arith.subi %c255, %vg : i64
      %iy = arith.subi %c255, %vb : i64
      %yr = func.call @ink(%ic, %k) : (i64, i64) -> i64
      %yg = func.call @ink(%im, %k) : (i64, i64) -> i64
      %yb = func.call @ink(%iy, %k) : (i64, i64) -> i64
      func.call @px_st(%out, %x, %yr, %yg, %yb) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  ^cmyk:
    %rk2 = func.call @comp_row(%d, %scratch, %c3, %oy) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    scf.for %x = %c0 to %w step %c1 : i64 {
      %cc = func.call @b8(%r0, %x) : (!llvm.ptr, i64) -> i64
      %cm = func.call @b8(%r1, %x) : (!llvm.ptr, i64) -> i64
      %cy = func.call @b8(%r2, %x) : (!llvm.ptr, i64) -> i64
      %k = func.call @b8(%rk2, %x) : (!llvm.ptr, i64) -> i64
      %cr = func.call @ink(%cc, %k) : (i64, i64) -> i64
      %cg = func.call @ink(%cm, %k) : (i64, i64) -> i64
      %cb = func.call @ink(%cy, %k) : (i64, i64) -> i64
      func.call @px_st(%out, %x, %cr, %cg, %cb) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  // Planar output of output rows [ya, yb): luma row oy and, when oy starts
  // a chroma row (oy mod sy = 0), chroma row oy / sy of both chroma
  // components, copied from the planes into the @ycbcr frame f.  Every
  // output row is emitted exactly once (bands, then the rows between
  // them), so every visible sample is copied once.
  func.func private @planar_rows(%d: !llvm.ptr, %f: !llvm.ptr, %ya: i64, %yb: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %py:7 = func.call @up_params(%d, %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64, i64, i64, i64)
    %pb:7 = func.call @up_params(%d, %c1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64, i64, i64, i64)
    %pr:7 = func.call @up_params(%d, %c2) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64, i64, i64, i64)
    %y = layout.load %f, @ycbcr::@y : !llvm.ptr -> !llvm.ptr
    %cb = layout.load %f, @ycbcr::@cb : !llvm.ptr -> !llvm.ptr
    %cr = layout.load %f, @ycbcr::@cr : !llvm.ptr -> !llvm.ptr
    %ys = layout.load %f, @ycbcr::@ys : !llvm.ptr -> i64
    %cs = layout.load %f, @ycbcr::@cs : !llvm.ptr -> i64
    scf.for %oy = %ya to %yb step %c1 : i64 {
      %so = arith.muli %oy, %py#1 : i64
      %sp = llvm.getelementptr %py#0[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %do = arith.muli %oy, %ys : i64
      %dp = llvm.getelementptr %y[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dp, %sp, %w) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %rem = arith.remui %oy, %pb#5 : i64
      %starts = arith.cmpi eq, %rem, %c0 : i64
      scf.if %starts {
        %cy = arith.divui %oy, %pb#5 : i64
        %bo = arith.muli %cy, %pb#1 : i64
        %bp = llvm.getelementptr %pb#0[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ro = arith.muli %cy, %pr#1 : i64
        %rp = llvm.getelementptr %pr#0[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %co = arith.muli %cy, %cs : i64
        %cbp = llvm.getelementptr %cb[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %crp = llvm.getelementptr %cr[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m1 = llvm.call @memcpy(%cbp, %bp, %pb#2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %m2 = llvm.call @memcpy(%crp, %rp, %pr#2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    return
  }

  // Destination rows [ya, yb): colour-converted output rows written in
  // place, or (scaled) the source rows they need colour-converted into the
  // band's word row and pushed through a streaming area scaler
  // (media/scale.mlir) straight into the destination, or (planar output)
  // the rows' samples copied unconverted (planar_rows).  0 or -ENOMEM.
  func.func private @emit(%d: !llvm.ptr, %scratch: !llvm.ptr, %ya: i64, %yb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c128 = arith.constant 128 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %some = arith.cmpi slt, %ya, %yb : i64
    cf.cond_br %some, ^go, ^ret(%c0 : i64)
  ^go:
    %pf = layout.load %d, @jpeg_dec::@planar : !llvm.ptr -> !llvm.ptr
    %isplanar = llvm.icmp "ne" %pf, %null : !llvm.ptr
    cf.cond_br %isplanar, ^planar, ^words
  ^planar:
    func.call @planar_rows(%d, %pf, %ya, %yb) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^words:
    %dst = layout.load %d, @jpeg_dec::@dst : !llvm.ptr -> !llvm.ptr
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
    %dw = layout.load %d, @jpeg_dec::@dw : !llvm.ptr -> i64
    %dh = layout.load %d, @jpeg_dec::@dh : !llvm.ptr -> i64
    %sc = func.call @scaled(%d) : (!llvm.ptr) -> i1
    cf.cond_br %sc, ^scale, ^direct
  ^direct:
    scf.for %oy = %ya to %yb step %c1 : i64 {
      %o = arith.muli %oy, %w : i64
      %row = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      func.call @colour_row(%d, %scratch, %oy, %row) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^scale:
    %c4_row = arith.constant 4 : i64
    %row_bytes = arith.muli %dw, %c4_row : i64
    %s = llvm.call @scale_area_new(%dst, %row_bytes, %w, %h, %dw, %dh, %ya, %yb)
        : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^push
  ^push:
    %need = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rows = llvm.call @scale_area_need(%s, %need) : (!llvm.ptr, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %need[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %first = llvm.load %need : !llvm.ptr -> i64
    %end = llvm.load %p1 : !llvm.ptr -> i64
    %row = llvm.getelementptr %scratch[%c128] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.for %sy = %first to %end step %c1 : i64 {
      func.call @colour_row(%d, %scratch, %sy, %row) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      llvm.call @scale_area_push(%s, %row) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @scale_area_free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // SOS (B.2.3): scan components, tables, Ss, Se, Ah, Al; then the scan.
  func.func private @read_sos(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c63 = arith.constant 63 : i64
    %einval = arith.constant -22 : i64
    %frame = layout.load %d, @jpeg_dec::@frame : !llvm.ptr -> i64
    %hasf = arith.cmpi eq, %frame, %c1 : i64
    %long = arith.cmpi sge, %n, %c1 : i64
    %a0 = arith.andi %hasf, %long : i1
    cf.cond_br %a0, ^count, ^bad
  ^count:
    %ns = func.call @b8(%s, %c0) : (!llvm.ptr, i64) -> i64
    %nsok0 = arith.cmpi uge, %ns, %c1 : i64
    %nsok1 = arith.cmpi ule, %ns, %c4 : i64
    %ns2 = arith.muli %ns, %c2 : i64
    %need = arith.addi %ns2, %c4 : i64
    %fits = arith.cmpi sle, %need, %n : i64
    %a1 = arith.andi %nsok0, %nsok1 : i1
    %a2 = arith.andi %a1, %fits : i1
    cf.cond_br %a2, ^comps, ^bad
  ^comps:
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %okc = scf.for %i = %c0 to %ns step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %i2 = arith.muli %i, %c2 : i64
      %o = arith.addi %i2, %c1 : i64
      %cs = func.call @b8(%s, %o) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %o, %c1 : i64
      %t = func.call @b8(%s, %o1) : (!llvm.ptr, i64) -> i64
      %td = arith.shrui %t, %c4 : i64
      %ta = arith.andi %t, %c15 : i64
      %idx = scf.for %j = %c0 to %nf step %c1 iter_args(%f = %nf) -> (i64) : i64 {
        %cj = func.call @comp(%d, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %id = layout.load %cj, @jpeg_comp::@id : !llvm.ptr -> i64
        %same = arith.cmpi eq, %id, %cs : i64
        %unset = arith.cmpi eq, %f, %nf : i64
        %take = arith.andi %same, %unset : i1
        %f1 = arith.select %take, %j, %f : i64
        scf.yield %f1 : i64
      }
      %found = arith.cmpi ult, %idx, %nf : i64
      %tdok = arith.cmpi ule, %td, %c3 : i64
      %taok = arith.cmpi ule, %ta, %c3 : i64
      %b1 = arith.andi %found, %tdok : i1
      %b2 = arith.andi %b1, %taok : i1
      %okn = arith.select %b2, %ok, %c0 : i64
      scf.if %b2 {
        layout.store %idx, %d, @jpeg_dec::@scomp[%i] : i64, !llvm.ptr
        %c = func.call @comp(%d, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %td, %c, @jpeg_comp::@td : i64, !llvm.ptr
        layout.store %ta, %c, @jpeg_comp::@ta : i64, !llvm.ptr
      }
      scf.yield %okn : i64
    }
    %okcb = arith.cmpi eq, %okc, %c1 : i64
    cf.cond_br %okcb, ^params, ^bad
  ^params:
    %o_ss = arith.addi %ns2, %c1 : i64
    %ss = func.call @b8(%s, %o_ss) : (!llvm.ptr, i64) -> i64
    %o_se = arith.addi %ns2, %c2 : i64
    %se = func.call @b8(%s, %o_se) : (!llvm.ptr, i64) -> i64
    %o_a = arith.addi %ns2, %c3 : i64
    %ahal = func.call @b8(%s, %o_a) : (!llvm.ptr, i64) -> i64
    %ah = arith.shrui %ahal, %c4 : i64
    %al = arith.andi %ahal, %c15 : i64
    %prog = layout.load %d, @jpeg_dec::@progressive : !llvm.ptr -> i64
    %isprog = arith.cmpi eq, %prog, %c1 : i64
    // Sequential scans always cover 0..63 (B.2.3); progressive ones are
    // DC-only (Ss = Se = 0) or a single-component AC band (G.1.1.1.1).
    %dc = arith.cmpi eq, %ss, %c0 : i64
    %se0 = arith.cmpi eq, %se, %c0 : i64
    %dcok = arith.andi %dc, %se0 : i1
    %acband0 = arith.cmpi ule, %ss, %se : i64
    %acband1 = arith.cmpi ule, %se, %c63 : i64
    %one = arith.cmpi eq, %ns, %c1 : i64
    %acb = arith.andi %acband0, %acband1 : i1
    %acok0 = arith.andi %acb, %one : i1
    %notdc = arith.cmpi ne, %ss, %c0 : i64
    %acok = arith.andi %acok0, %notdc : i1
    %bandok = arith.ori %dcok, %acok : i1
    %alok = arith.cmpi ule, %al, %c13 : i64
    %pok = arith.andi %bandok, %alok : i1
    %true = arith.constant true
    %valid0 = arith.select %isprog, %pok, %true : i1
    // An interleaved scan's MCU holds at most 10 blocks (B.2.3; libjpeg's
    // D_MAX_BLOCKS_IN_MCU): the decoders size their per-MCU block lists
    // by it.
    %bpmu = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %cix = layout.load %d, @jpeg_dec::@scomp[%i] : !llvm.ptr -> i64
      %cc = func.call @comp(%d, %cix) : (!llvm.ptr, i64) -> !llvm.ptr
      %hh = layout.load %cc, @jpeg_comp::@h : !llvm.ptr -> i64
      %vv = layout.load %cc, @jpeg_comp::@v : !llvm.ptr -> i64
      %hv = arith.muli %hh, %vv : i64
      %acc1 = arith.addi %acc, %hv : i64
      scf.yield %acc1 : i64
    }
    %c10 = arith.constant 10 : i64
    %mcufit = arith.cmpi ule, %bpmu, %c10 : i64
    %mcuok = arith.ori %one, %mcufit : i1
    %valid = arith.andi %valid0, %mcuok : i1
    cf.cond_br %valid, ^tables, ^bad
  ^tables:
    %ss_s = arith.select %isprog, %ss, %c0 : i64
    %se_s = arith.select %isprog, %se, %c63 : i64
    %ah_s = arith.select %isprog, %ah, %c0 : i64
    %al_s = arith.select %isprog, %al, %c0 : i64
    layout.store %ns, %d, @jpeg_dec::@ns : i64, !llvm.ptr
    layout.store %ss_s, %d, @jpeg_dec::@ss : i64, !llvm.ptr
    layout.store %se_s, %d, @jpeg_dec::@se : i64, !llvm.ptr
    layout.store %ah_s, %d, @jpeg_dec::@ah : i64, !llvm.ptr
    layout.store %al_s, %d, @jpeg_dec::@al : i64, !llvm.ptr
    // The Huffman tables this scan uses must be defined.
    %isdc = arith.cmpi eq, %ss_s, %c0 : i64
    %ahz = arith.cmpi eq, %ah_s, %c0 : i64
    %seq = arith.xori %isprog, %true : i1
    %dcfirst = arith.andi %isdc, %ahz : i1
    %needdc = arith.ori %seq, %dcfirst : i1
    %seg0 = arith.cmpi ugt, %se_s, %c0 : i64
    %needac = arith.ori %seq, %seg0 : i1
    %have = scf.for %i = %c0 to %ns step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %ci = layout.load %d, @jpeg_dec::@scomp[%i] : !llvm.ptr -> i64
      %c = func.call @comp(%d, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
      %td = layout.load %c, @jpeg_comp::@td : !llvm.ptr -> i64
      %ta = layout.load %c, @jpeg_comp::@ta : !llvm.ptr -> i64
      %ta4 = arith.addi %ta, %c4 : i64
      %hd = func.call @huff(%d, %td) : (!llvm.ptr, i64) -> !llvm.ptr
      %ha = func.call @huff(%d, %ta4) : (!llvm.ptr, i64) -> !llvm.ptr
      %pd = layout.load %hd, @jpeg_huff::@present : !llvm.ptr -> i64
      %pa = layout.load %ha, @jpeg_huff::@present : !llvm.ptr -> i64
      %pdz = arith.cmpi eq, %pd, %c0 : i64
      %paz = arith.cmpi eq, %pa, %c0 : i64
      %missd = arith.andi %needdc, %pdz : i1
      %missa = arith.andi %needac, %paz : i1
      %miss = arith.ori %missd, %missa : i1
      %okn = arith.select %miss, %c0, %ok : i64
      scf.yield %okn : i64
    }
    %haveb = arith.cmpi eq, %have, %c1 : i64
    cf.cond_br %haveb, ^scan, ^bad
  ^scan:
    %r = func.call @decode_scan(%d) : (!llvm.ptr) -> i64
    return %r : i64
  ^bad:
    return %einval : i64
  }

  // The next marker code at or after the current position (fill bytes
  // 0xFF and stray data skipped; FF 00 is not a marker), position left
  // after it; -1 at the end of the data.
  func.func private @next_marker(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %pos0 = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    // state: position, code (-2 while searching)
    %cm2 = arith.constant -2 : i64
    %r:2 = scf.while (%p = %pos0, %m = %cm2) : (i64, i64) -> (i64, i64) {
      %searching = arith.cmpi eq, %m, %cm2 : i64
      scf.condition(%searching) %p, %m : i64, i64
    } do {
    ^bb0(%p: i64, %m: i64):
      %p1 = arith.addi %p, %c1 : i64
      %inb = arith.cmpi ult, %p1, %len : i64
      %nx:2 = scf.if %inb -> (i64, i64) {
        %b0 = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
        %b1 = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
        %ff = arith.cmpi eq, %b0, %c255 : i64
        %code = arith.cmpi ne, %b1, %c255 : i64
        %nz = arith.cmpi ne, %b1, %c0 : i64
        %c2b = arith.andi %code, %nz : i1
        %is = arith.andi %ff, %c2b : i1
        %p2 = arith.addi %p1, %c1 : i64
        %np = arith.select %is, %p2, %p1 : i64
        %nm = arith.select %is, %b1, %cm2 : i64
        scf.yield %np, %nm : i64, i64
      } else {
        scf.yield %len, %cm1 : i64, i64
      }
      scf.yield %nx#0, %nx#1 : i64, i64
    }
    layout.store %r#0, %d, @jpeg_dec::@pos : i64, !llvm.ptr
    return %r#1 : i64
  }

  // Walks the marker segments after SOI.  Decoding mode (decode = true)
  // decodes every scan and stops at EOI (or the end of the data once a
  // frame is known); header mode stops after the frame header.
  func.func private @parse(%d: !llvm.ptr, %decode: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    cf.br ^next
  ^next:
    %m = func.call @next_marker(%d) : (!llvm.ptr) -> i64
    %end = arith.cmpi slt, %m, %c0 : i64
    cf.cond_br %end, ^eoi, ^marker
  ^marker:
    // EOI ends the image; TEM, RSTn and a repeated SOI carry no segment.
    cf.switch %m : i64, [
      default: ^segment,
      217: ^eoi,
      1: ^next,
      216: ^next,
      208: ^next,
      209: ^next,
      210: ^next,
      211: ^next,
      212: ^next,
      213: ^next,
      214: ^next,
      215: ^next
    ]
  ^segment:
    %pos = layout.load %d, @jpeg_dec::@pos : !llvm.ptr -> i64
    %p2 = arith.addi %pos, %c2 : i64
    %hdr = arith.cmpi sle, %p2, %len : i64
    cf.cond_br %hdr, ^length, ^bad
  ^length:
    %l = func.call @be16(%buf, %pos) : (!llvm.ptr, i64) -> i64
    %end_seg = arith.addi %pos, %l : i64
    %lok = arith.cmpi sge, %l, %c2 : i64
    %fits = arith.cmpi sle, %end_seg, %len : i64
    %ok = arith.andi %lok, %fits : i1
    cf.cond_br %ok, ^dispatch, ^bad
  ^dispatch:
    %s = llvm.getelementptr %buf[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = arith.subi %l, %c2 : i64
    layout.store %end_seg, %d, @jpeg_dec::@pos : i64, !llvm.ptr
    cf.switch %m : i64, [
      default: ^next,
      219: ^dqt,
      196: ^dht,
      221: ^dri,
      224: ^app0,
      238: ^app14,
      192: ^sof,
      193: ^sof,
      194: ^sof,
      195: ^bad,
      197: ^bad,
      198: ^bad,
      199: ^bad,
      201: ^bad,
      202: ^bad,
      203: ^bad,
      204: ^bad,
      205: ^bad,
      206: ^bad,
      207: ^bad,
      218: ^sos
    ]
  ^dqt:
    %rq = func.call @read_dqt(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^check(%rq : i64)
  ^dht:
    %rh = func.call @read_dht(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^check(%rh : i64)
  ^dri:
    %dri_ok = arith.cmpi sge, %n, %c2 : i64
    cf.cond_br %dri_ok, ^dri_set, ^bad
  ^dri_set:
    %ri = func.call @be16(%s, %c0) : (!llvm.ptr, i64) -> i64
    layout.store %ri, %d, @jpeg_dec::@restart : i64, !llvm.ptr
    cf.br ^next
  ^app0:
    func.call @read_app0(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^next
  ^app14:
    func.call @read_app14(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^next
  ^sof:
    %rf = func.call @read_sof(%d, %s, %n, %m) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fok = arith.cmpi eq, %rf, %c0 : i64
    cf.cond_br %fok, ^sof_done, ^check(%rf : i64)
  ^sof_done:
    cf.cond_br %decode, ^next, ^ret(%c0 : i64)
  ^sos:
    cf.cond_br %decode, ^scan, ^eoi
  ^scan:
    %rs = func.call @read_sos(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^check(%rs : i64)
  ^check(%r: i64):
    %good = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %good, ^next, ^ret(%r : i64)
  ^eoi:
    %frame = layout.load %d, @jpeg_dec::@frame : !llvm.ptr -> i64
    %has = arith.cmpi eq, %frame, %c1 : i64
    cf.cond_br %has, ^ret(%c0 : i64), ^bad
  ^bad:
    cf.br ^ret(%einval : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Allocates and initialises the decoder for buf; null without memory.
  func.func private @dec_new(%buf: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %size = layout.size @jpeg_dec
    %d = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    scf.if %isnull {
    } else {
      layout.store %buf, %d, @jpeg_dec::@buf : !llvm.ptr, !llvm.ptr
      layout.store %len, %d, @jpeg_dec::@len : i64, !llvm.ptr
      layout.store %c2, %d, @jpeg_dec::@pos : i64, !llvm.ptr
      layout.store %cm1, %d, @jpeg_dec::@jfif : i64, !llvm.ptr
      layout.store %cm1, %d, @jpeg_dec::@adobe : i64, !llvm.ptr
    }
    return %d : !llvm.ptr
  }

  func.func private @dec_free(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %c = func.call @comp(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %cf = layout.load %c, @jpeg_comp::@coef : !llvm.ptr -> !llvm.ptr
      %pl = layout.load %c, @jpeg_comp::@plane : !llvm.ptr -> !llvm.ptr
      %cn = llvm.icmp "eq" %cf, %null : !llvm.ptr
      scf.if %cn {
      } else {
        llvm.call @free(%cf) : (!llvm.ptr) -> ()
      }
      %pn = llvm.icmp "eq" %pl, %null : !llvm.ptr
      scf.if %pn {
      } else {
        llvm.call @free(%pl) : (!llvm.ptr) -> ()
      }
    }
    // Scans left pending by an error, then the batch.
    %g = layout.load %d, @jpeg_dec::@sdag : !llvm.ptr -> !llvm.ptr
    %gn = llvm.icmp "eq" %g, %null : !llvm.ptr
    scf.if %gn {
    } else {
      %n = layout.load %g, @jpeg_sdag::@n : !llvm.ptr -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %s = layout.load %g, @jpeg_sdag::@scan[%i] : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%s) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%g) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  // SOI then the header-mode walk.
  func.func private @headers(%d: !llvm.ptr, %decode: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c216 = arith.constant 216 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %buf = layout.load %d, @jpeg_dec::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @jpeg_dec::@len : !llvm.ptr -> i64
    %long = arith.cmpi sge, %len, %c4 : i64
    cf.cond_br %long, ^soi, ^bad
  ^soi:
    %b0 = func.call @b8(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @b8(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %ff = arith.cmpi eq, %b0, %c255 : i64
    %d8 = arith.cmpi eq, %b1, %c216 : i64
    %is = arith.andi %ff, %d8 : i1
    cf.cond_br %is, ^walk, ^bad
  ^walk:
    %r = func.call @parse(%d, %decode) : (!llvm.ptr, i1) -> i64
    return %r : i64
  ^bad:
    return %einval : i64
  }

  func.func @jpeg_info(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %d = func.call @dec_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %isnull, ^nomem, ^parse
  ^parse:
    %r = func.call @headers(%d, %false) : (!llvm.ptr, i1) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
      %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
      %nc = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
      %pg = layout.load %d, @jpeg_dec::@progressive : !llvm.ptr -> i64
      %jf = layout.load %d, @jpeg_dec::@jfif : !llvm.ptr -> i64
      %un = layout.load %d, @jpeg_dec::@units : !llvm.ptr -> i64
      %xd = layout.load %d, @jpeg_dec::@xdensity : !llvm.ptr -> i64
      %yd = layout.load %d, @jpeg_dec::@ydensity : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %p4 = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %p5 = llvm.getelementptr %info[5] : (!llvm.ptr) -> !llvm.ptr, i64
      %p6 = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %p7 = llvm.getelementptr %info[7] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %w, %info : i64, !llvm.ptr
      llvm.store %h, %p1 : i64, !llvm.ptr
      llvm.store %nc, %p2 : i64, !llvm.ptr
      llvm.store %pg, %p3 : i64, !llvm.ptr
      llvm.store %jf, %p4 : i64, !llvm.ptr
      llvm.store %un, %p5 : i64, !llvm.ptr
      llvm.store %xd, %p6 : i64, !llvm.ptr
      llvm.store %yd, %p7 : i64, !llvm.ptr
    }
    func.call @dec_free(%d) : (!llvm.ptr) -> ()
    return %r : i64
  ^nomem:
    return %enomem : i64
  }

  //===-- API -------------------------------------------------------------===//

  // The frame's size from its header: (0 | -errno, width, height).
  func.func private @dims(%buf: !llvm.ptr, %len: i64) -> (i64, i64, i64) {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %d = func.call @dec_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %isnull, ^nomem, ^parse
  ^parse:
    %r = func.call @headers(%d, %false) : (!llvm.ptr, i1) -> i64
    %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
    func.call @dec_free(%d) : (!llvm.ptr) -> ()
    return %r, %w, %h : i64, i64, i64
  ^nomem:
    return %enomem, %c0, %c0 : i64, i64, i64
  }

  // Decodes every scan into dst at dw x dh with at most `tasks` tasks, or
  // (planar non-null, dst null, dw x dh the frame's size) into the @ycbcr
  // frame planar unconverted; hook as jpeg_decode_hook's (null: none).
  func.func private @run(%buf: !llvm.ptr, %len: i64, %dst: !llvm.ptr, %dw: i64, %dh: i64, %tasks: i64, %planar: !llvm.ptr,
                         %hook: !llvm.ptr, %hctx: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %d = func.call @dec_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %isnull, ^nomem, ^parse
  ^parse:
    layout.store %dst, %d, @jpeg_dec::@dst : !llvm.ptr, !llvm.ptr
    layout.store %dw, %d, @jpeg_dec::@dw : i64, !llvm.ptr
    layout.store %dh, %d, @jpeg_dec::@dh : i64, !llvm.ptr
    layout.store %tasks, %d, @jpeg_dec::@tasks : i64, !llvm.ptr
    layout.store %planar, %d, @jpeg_dec::@planar : !llvm.ptr, !llvm.ptr
    layout.store %hook, %d, @jpeg_dec::@hook : !llvm.ptr, !llvm.ptr
    layout.store %hctx, %d, @jpeg_dec::@hook_ctx : !llvm.ptr, !llvm.ptr
    %r = func.call @headers(%d, %true) : (!llvm.ptr, i1) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^finish, ^done(%r : i64)
  ^finish:
    // The pending progressive scans decode before the reconstruction.
    %sr = func.call @sdag_run(%d) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %sr, %c0 : i64
    cf.cond_br %sok, ^recon, ^done(%sr : i64)
  ^recon:
    %f = func.call @finish(%d) : (!llvm.ptr) -> i64
    cf.br ^done(%f : i64)
  ^done(%x: i64):
    func.call @dec_free(%d) : (!llvm.ptr) -> ()
    return %x : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @jpeg_decode_tasks(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64, %tasks: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %s:3 = func.call @dims(%buf, %len) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %ok = arith.cmpi eq, %s#0, %c0 : i64
    cf.cond_br %ok, ^size, ^ret(%s#0 : i64)
  ^size:
    %n = arith.muli %s#1, %s#2 : i64
    %fits = arith.cmpi sle, %n, %cap : i64
    cf.cond_br %fits, ^decode, ^ret(%einval : i64)
  ^decode:
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @run(%buf, %len, %out, %s#1, %s#2, %tasks, %null, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rok = arith.cmpi eq, %r, %c0 : i64
    %res = arith.select %rok, %n, %r : i64
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @jpeg_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @jpeg_decode_tasks(%buf, %len, %out, %cap, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @jpeg_decode_scaled(%buf: !llvm.ptr, %len: i64, %dst: !llvm.ptr, %dw: i64, %dh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = func.call @jpeg_decode_hook(%buf, %len, %dst, %dw, %dh, %c0, %z, %z) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @jpeg_decode_hook(%buf: !llvm.ptr, %len: i64, %dst: !llvm.ptr, %dw: i64, %dh: i64, %tasks: i64,
                              %hook: !llvm.ptr, %hctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %s:3 = func.call @dims(%buf, %len) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %ok = arith.cmpi eq, %s#0, %c0 : i64
    cf.cond_br %ok, ^size, ^ret(%s#0 : i64)
  ^size:
    %wok = arith.cmpi sgt, %dw, %c0 : i64
    %hok = arith.cmpi sgt, %dh, %c0 : i64
    %both = arith.andi %wok, %hok : i1
    cf.cond_br %both, ^decode, ^ret(%einval : i64)
  ^decode:
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @run(%buf, %len, %dst, %dw, %dh, %tasks, %null, %hook, %hctx) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rok = arith.cmpi eq, %r, %c0 : i64
    %n = arith.muli %dw, %dh : i64
    %res = arith.select %rok, %n, %r : i64
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Planar sampling of a parsed frame: (0, sx, sy) for a 3-component
  // Y'CbCr frame (colour mode 1) whose luma is at hmax x vmax and whose
  // chroma components share factors with hmax / h and vmax / v in {1, 2};
  // (-ENOTSUP, 0, 0) for any other frame.
  func.func private @ycc_sampling(%d: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enotsup = arith.constant -95 : i64
    %nf = layout.load %d, @jpeg_dec::@ncomp : !llvm.ptr -> i64
    %three = arith.cmpi eq, %nf, %c3 : i64
    cf.cond_br %three, ^mode, ^no
  ^mode:
    %m = func.call @colour_mode(%d) : (!llvm.ptr) -> i64
    %ycc = arith.cmpi eq, %m, %c1 : i64
    %hmax = layout.load %d, @jpeg_dec::@hmax : !llvm.ptr -> i64
    %vmax = layout.load %d, @jpeg_dec::@vmax : !llvm.ptr -> i64
    %k0 = func.call @comp(%d, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %k1 = func.call @comp(%d, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k2 = func.call @comp(%d, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %h0 = layout.load %k0, @jpeg_comp::@h : !llvm.ptr -> i64
    %v0 = layout.load %k0, @jpeg_comp::@v : !llvm.ptr -> i64
    %h1 = layout.load %k1, @jpeg_comp::@h : !llvm.ptr -> i64
    %v1 = layout.load %k1, @jpeg_comp::@v : !llvm.ptr -> i64
    %h2 = layout.load %k2, @jpeg_comp::@h : !llvm.ptr -> i64
    %v2 = layout.load %k2, @jpeg_comp::@v : !llvm.ptr -> i64
    %lh = arith.cmpi eq, %h0, %hmax : i64
    %lv = arith.cmpi eq, %v0, %vmax : i64
    %sh = arith.cmpi eq, %h1, %h2 : i64
    %sv = arith.cmpi eq, %v1, %v2 : i64
    %sx = arith.divui %hmax, %h1 : i64
    %sy = arith.divui %vmax, %v1 : i64
    %sxok = arith.cmpi ule, %sx, %c2 : i64
    %syok = arith.cmpi ule, %sy, %c2 : i64
    %a0 = arith.andi %ycc, %lh : i1
    %a1 = arith.andi %a0, %lv : i1
    %a2 = arith.andi %a1, %sh : i1
    %a3 = arith.andi %a2, %sv : i1
    %a4 = arith.andi %a3, %sxok : i1
    %ok = arith.andi %a4, %syok : i1
    cf.cond_br %ok, ^yes(%sx, %sy : i64, i64), ^no
  ^yes(%x: i64, %y: i64):
    return %c0, %x, %y : i64, i64, i64
  ^no:
    return %enotsup, %c0, %c0 : i64, i64, i64
  }

  func.func @jpeg_ycbcr_info(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %d = func.call @dec_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %isnull, ^ret(%enomem : i64), ^parse
  ^parse:
    %r = func.call @headers(%d, %false) : (!llvm.ptr, i1) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^sampling, ^done(%r : i64)
  ^sampling:
    %s:3 = func.call @ycc_sampling(%d) : (!llvm.ptr) -> (i64, i64, i64)
    %sok = arith.cmpi eq, %s#0, %c0 : i64
    scf.if %sok {
      %w = layout.load %d, @jpeg_dec::@width : !llvm.ptr -> i64
      %h = layout.load %d, @jpeg_dec::@height : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %w, %out : i64, !llvm.ptr
      llvm.store %h, %p1 : i64, !llvm.ptr
      llvm.store %s#1, %p2 : i64, !llvm.ptr
      llvm.store %s#2, %p3 : i64, !llvm.ptr
    }
    cf.br ^done(%s#0 : i64)
  ^done(%x: i64):
    func.call @dec_free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret(%x : i64)
  ^ret(%y: i64):
    return %y : i64
  }

  func.func @jpeg_decode_ycbcr(%buf: !llvm.ptr, %len: i64, %frame: !llvm.ptr, %tasks: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ri = func.call @jpeg_ycbcr_info(%buf, %len, %g) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %iok, ^match, ^ret(%ri : i64)
  ^match:
    %p1 = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %g[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %w = llvm.load %g : !llvm.ptr -> i64
    %h = llvm.load %p1 : !llvm.ptr -> i64
    %sx = llvm.load %p2 : !llvm.ptr -> i64
    %sy = llvm.load %p3 : !llvm.ptr -> i64
    %fw = layout.load %frame, @ycbcr::@w : !llvm.ptr -> i64
    %fh = layout.load %frame, @ycbcr::@h : !llvm.ptr -> i64
    %fsx = layout.load %frame, @ycbcr::@sx : !llvm.ptr -> i64
    %fsy = layout.load %frame, @ycbcr::@sy : !llvm.ptr -> i64
    %frange = layout.load %frame, @ycbcr::@range : !llvm.ptr -> i64
    %full = layout.constant @YCBCR_FULL
    %m0 = arith.cmpi eq, %fw, %w : i64
    %m1 = arith.cmpi eq, %fh, %h : i64
    %m2 = arith.cmpi eq, %fsx, %sx : i64
    %m3 = arith.cmpi eq, %fsy, %sy : i64
    %m4 = arith.cmpi eq, %frange, %full : i64
    %a0 = arith.andi %m0, %m1 : i1
    %a1 = arith.andi %a0, %m2 : i1
    %a2 = arith.andi %a1, %m3 : i1
    %same = arith.andi %a2, %m4 : i1
    cf.cond_br %same, ^decode, ^ret(%einval : i64)
  ^decode:
    %r = func.call @run(%buf, %len, %null, %w, %h, %tasks, %frame, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
