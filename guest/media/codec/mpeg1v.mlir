// MPEG-1 video decoder: ISO/IEC 11172-2:1993 (all picture types I, P, B
// and D, any size up to 4095 x 4095), from a video elementary stream or
// the first video stream of an ISO/IEC 11172-1 system stream.
//
// API (production caller: the video player):
//   m1v_new(buf, len) -> dec | null: buf (len bytes, which must outlive
//       the decoder) starts with a pack start code 0x000001BA (system
//       stream) or a sequence header code 0x000001B3 (elementary stream);
//       null when it is neither, has no valid sequence header, or memory
//       runs out.
//   m1v_info(dec, out): out[0..3] = width, height, frame period in ns
//       (picture_rate, Table 2-D.5; 1001-based rates rounded to the
//       nearest ns), 0.
//   m1v_next(dec, px, drop) -> display index (>= 0) | -1 at end of
//       stream | -EINVAL (-22) for a damaged or unsupported (MPEG-2)
//       stream: decodes up to the next displayed picture in display order
//       and writes it to px as width * height 0xFFRRGGBB words, row-major.
//       drop > 0 asks to skip that many upcoming displayed pictures
//       first: skipped B and D pictures are not decoded at all, skipped
//       reference (I/P) pictures are decoded (later pictures need them)
//       but not colour-converted.  The returned index tells the caller how
//       far it got.
//   m1v_next_ycbcr(dec, frame, drop) -> as m1v_next, but the shown
//       picture's planes are copied unconverted into the @ycbcr frame
//       (layout/ycbcr.mlir; for the GPU compositor, spec 18.3): w x h luma
//       and ceil(w / 2) x ceil(h / 2) samples per chroma plane (4:2:0,
//       chroma sited centred, 2.4.1).  The frame must be w x h with
//       sx = sy = 2 and range YCBCR_STUDIO (BT.601 limited range), else
//       -EINVAL.  Both share one display path; only the hand-over of the
//       shown frame slot differs.
//   m1v_stream(dec, &len) -> the video elementary stream the decoder reads
//       (the input itself, or the payload demultiplexed from a system
//       stream; valid until m1v_free), its length in len: the player's
//       per-picture index and r0mv's units (media/player.mlir) are cut
//       from it.
//   m1v_free(dec).
//
// Stream structure (2.4.2): start codes are found with the skip-3 scan
// (look at byte i + 2 of the candidate 00 00 01 at i: a byte > 1 rules
// out the next three positions; ~n/3 byte reads for n bytes).  Sequence
// headers give the size, rate and quantiser matrices (the default intra
// matrix of 2.4.3.2 when not loaded, all 16 for non-intra; they are sent
// in zig-zag order and kept in natural order); a size change is an error.
// An extension start code (0x1B5) marks MPEG-2 and is rejected.  GOP
// headers set the display index base: a picture's display index is the
// number of pictures in earlier GOPs plus its temporal_reference.
// Picture headers give the coding type, f_codes and full_pel flags; the
// picture's slices are collected up to the next non-slice start code.
//
// Reference management and display order (2.4.1, 2.4.3.5): M1V_FRAMES (5)
// frame buffers; `fwd` and `bwd` are the older and newer reference (I or
// P) pictures, the others receive B and D pictures.  An I or P picture is
// decoded into a slot that is neither reference (P predicts from bwd),
// then becomes bwd while the old bwd becomes fwd; the newer reference is
// displayed only when the next reference arrives (or at the end of the
// stream), B and D pictures are displayed at once.  So pictures come out
// in display order with one reference of reordering delay, and a
// reference frame is never overwritten while a picture that predicts
// from it can still follow.  B pictures with a missing reference (an
// open GOP at the start, or after a broken_link) and P pictures without
// one are not displayable and are dropped.
//
// Slice-parallel decode (spec 18.3): every slice restarts all predictors
// (2.4.4), so the slices of one picture are independent: they read only
// the two complete reference frames and write disjoint macroblocks of
// the destination.  A picture of at least M1V_PAR_MIN_MBS (96, about
// QCIF; layout/mpeg1.mlir) macroblocks is split into G = min(CPUs,
// slices) groups of consecutive slices with about equal coded bytes (a
// proxy for decode work), each with its own context (bit reader, slice
// state, block scratch): the caller decodes group 0 while G - 1 tasks
// spawned with work.spawn (class interactive: playback is
// latency-bound) decode the rest, and all are joined before the picture
// is used, so a reference is complete before any later picture starts.
// A spawn that fails runs its group on the caller.  Smaller pictures
// decode on the caller alone: their whole decode costs about as much as
// a task's start and the cache traffic of handing the picture to other
// CPUs.  Output is identical either way.
//
// B-picture frame threading (FFmpeg's frame threading for MPEG-1/2): B
// pictures are never references, so consecutive B pictures between two
// reference pictures depend only on those two finished frames.  When
// m1v_next reaches a B picture it parses up to M1V_B_BATCH - 1 more B
// pictures that follow it directly, each into a copy of the decoder
// record (its headers, slice list and contexts; @take) and its own
// frame slot, decodes all of them concurrently (records 1.. on spawned
// interactive tasks, each still slice-parallel inside) and returns the
// first; the next calls return the others from the queue before
// parsing on.  The picture that ended the batch is parsed again (the
// parse position and GOP state are restored).  Output is identical to
// one-at-a-time decoding (test_m1v_parallel_slices compares every
// picture of both fixtures with bbatch = 1 and no slice groups).
// test_m1v_bbatch (200 decodes of the 48x32 m1_a) checks equality only: a
// 48x32 picture is below every parallel cutoff, so it has no speedup to
// measure.
//
// System streams (ISO/IEC 11172-1 2.4.3): pack headers (12 bytes;
// MPEG-2 program stream packs are rejected), the system header and
// packets; the payload of the first video stream (stream_id 0xE0-0xEF)
// after its stuffing bytes, STD buffer field and time stamps is
// concatenated into one buffer at m1v_new.  Other streams are skipped.
//
// Parts: mpeg1vlc.mlir (code tables, bit reader), mpeg1mb.mlir (slice and
// macroblock layer, dequantisation), mpeg1dsp.mlir (IDCT and motion
// compensation, vectorised), mpeg1cc.mlir (4:2:0 to RGB, vectorised).
//
// Complexity: O(stream bytes) parsing, O(pixels) reconstruction per
// picture (bounded work per macroblock), O(pixels) colour conversion or,
// planar, a copy of 1.5 bytes per pixel;
// memory 3 x 1.5 bytes per coded pixel for the frames, 22 KiB of tables,
// one context per CPU and, for system streams, a copy of the video
// payload.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @m1v_vlc_build(!llvm.ptr)
  func.func private @m1v_get(!llvm.ptr, i64) -> i64
  func.func private @m1v_skip(!llvm.ptr, i64)
  func.func private @m1v_slice(!llvm.ptr, i64, i64)
  func.func private @m1v_yuv420_to_rgb(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr)

  // Default intra quantiser matrix (2.4.3.2), natural order.
  llvm.mlir.global internal constant @m1_intra_default(dense<[8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83]> : tensor<64xi8>) : !llvm.array<64 x i8>
  // Natural index of zig-zag position k (Figure 2-D.14).
  llvm.mlir.global internal constant @m1_scan(dense<[0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]> : tensor<64xi8>) : !llvm.array<64 x i8>
  // Frame period in ns for picture_rate 1..8 (Table 2-D.5): 23.976, 24,
  // 25, 29.97, 30, 50, 59.94, 60 Hz.
  llvm.mlir.global internal constant @m1_period(dense<[0, 41708333, 41666667, 40000000, 33366667, 33333333, 20000000, 16683333, 16666667]> : tensor<9xi64>) : !llvm.array<9 x i64>

  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  // Offset of the first start code prefix 00 00 01 at or after i whose
  // code byte is inside the buffer, or len.
  func.func private @find_sc(%p: !llvm.ptr, %len: i64, %i0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %false = arith.constant false
    %r:2 = scf.while (%i = %i0, %go = %true) : (i64, i1) -> (i64, i1) {
      %e = arith.addi %i, %c4 : i64
      %room = arith.cmpi ule, %e, %len : i64
      %more = arith.andi %room, %go : i1
      scf.condition(%more) %i, %go : i64, i1
    } do {
    ^bb0(%i: i64, %go: i1):
      %i2 = arith.addi %i, %c2 : i64
      %b2 = func.call @b8(%p, %i2) : (!llvm.ptr, i64) -> i64
      %big = arith.cmpi ugt, %b2, %c1 : i64
      %zero = arith.cmpi eq, %b2, %c0 : i64
      %o:2 = scf.if %big -> (i64, i1) {
        %n = arith.addi %i, %c3 : i64
        scf.yield %n, %true : i64, i1
      } else {
        %p2:2 = scf.if %zero -> (i64, i1) {
          %n = arith.addi %i, %c1 : i64
          scf.yield %n, %true : i64, i1
        } else {
          %b0 = func.call @b8(%p, %i) : (!llvm.ptr, i64) -> i64
          %i1 = arith.addi %i, %c1 : i64
          %b1 = func.call @b8(%p, %i1) : (!llvm.ptr, i64) -> i64
          %z0 = arith.cmpi eq, %b0, %c0 : i64
          %z1 = arith.cmpi eq, %b1, %c0 : i64
          %hit = arith.andi %z0, %z1 : i1
          %n3 = arith.addi %i, %c3 : i64
          %n = arith.select %hit, %i, %n3 : i64
          %g = arith.xori %hit, %true : i1
          scf.yield %n, %g : i64, i1
        }
        scf.yield %p2#0, %p2#1 : i64, i1
      }
      scf.yield %o#0, %o#1 : i64, i1
    }
    // Found (go cleared) or ran out of room.
    %res = arith.select %r#1, %len, %r#0 : i64
    return %res : i64
  }

  //===-- ISO/IEC 11172-1 system stream ----------------------------------===//

  // Copies the payload of the first video stream of the system stream
  // buf[0, len) to out; returns its length or -1.
  func.func private @demux(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %m1 = arith.constant -1 : i64
    %x0f = arith.constant 15 : i64
    %x20 = arith.constant 32 : i64
    %x30 = arith.constant 48 : i64
    %x40 = arith.constant 64 : i64
    %xc0 = arith.constant 192 : i64
    %xf0 = arith.constant 240 : i64
    %xff = arith.constant 255 : i64
    %xb9 = arith.constant 185 : i64
    %xba = arith.constant 186 : i64
    %xe0 = arith.constant 224 : i64
    %xef = arith.constant 239 : i64
    cf.br ^loop(%c0, %c0, %m1 : i64, i64, i64)
  ^loop(%i: i64, %n: i64, %vid: i64):
    %i4 = arith.addi %i, %c4 : i64
    %room = arith.cmpi ule, %i4, %len : i64
    cf.cond_br %room, ^code, ^done(%n : i64)
  ^code:
    %sc = func.call @find_sc(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i64
    %found = arith.cmpi ult, %sc, %len : i64
    cf.cond_br %found, ^dispatch(%sc : i64), ^done(%n : i64)
  ^dispatch(%at: i64):
    %a3 = arith.addi %at, %c3 : i64
    %c = func.call @b8(%buf, %a3) : (!llvm.ptr, i64) -> i64
    %isend = arith.cmpi eq, %c, %xb9 : i64
    cf.cond_br %isend, ^done(%n : i64), ^notend
  ^notend:
    %ispack = arith.cmpi eq, %c, %xba : i64
    cf.cond_br %ispack, ^pack, ^notpack
  ^pack:
    %a12 = arith.addi %at, %c12 : i64
    %pfit = arith.cmpi ule, %a12, %len : i64
    cf.cond_br %pfit, ^packchk, ^done(%n : i64)
  ^packchk:
    %a4 = arith.addi %at, %c4 : i64
    %pb = func.call @b8(%buf, %a4) : (!llvm.ptr, i64) -> i64
    %ph = arith.andi %pb, %xf0 : i64
    %mpeg1 = arith.cmpi eq, %ph, %x20 : i64
    cf.cond_br %mpeg1, ^loop(%a12, %n, %vid : i64, i64, i64), ^bad
  ^notpack:
    // System header 0xBB and packets 0xBC.. carry a 16-bit length.
    %sys = arith.cmpi ugt, %c, %xba : i64
    %a6 = arith.addi %at, %c6 : i64
    %hfit = arith.cmpi ule, %a6, %len : i64
    %okh = arith.andi %sys, %hfit : i1
    cf.cond_br %okh, ^packet, ^bad
  ^packet:
    %a4p = arith.addi %at, %c4 : i64
    %l0 = func.call @b8(%buf, %a4p) : (!llvm.ptr, i64) -> i64
    %a5 = arith.addi %at, %c5 : i64
    %l1 = func.call @b8(%buf, %a5) : (!llvm.ptr, i64) -> i64
    %lh = arith.shli %l0, %c8 : i64
    %plen = arith.ori %lh, %l1 : i64
    %e0 = arith.addi %a6, %plen : i64
    %e = arith.minui %e0, %len : i64
    %isv0 = arith.cmpi uge, %c, %xe0 : i64
    %isv1 = arith.cmpi ule, %c, %xef : i64
    %isv = arith.andi %isv0, %isv1 : i1
    %novid = arith.cmpi slt, %vid, %c0 : i64
    %same = arith.cmpi eq, %vid, %c : i64
    %mine0 = arith.ori %novid, %same : i1
    %mine = arith.andi %isv, %mine0 : i1
    cf.cond_br %mine, ^stuff(%a6 : i64), ^loop(%e, %n, %vid : i64, i64, i64)
  ^stuff(%p: i64):
    // stuffing_byte 0xFF ...
    %pin = arith.cmpi ult, %p, %e : i64
    cf.cond_br %pin, ^stuff1(%p : i64), ^bad
  ^stuff1(%p1: i64):
    %sb = func.call @b8(%buf, %p1) : (!llvm.ptr, i64) -> i64
    %isff = arith.cmpi eq, %sb, %xff : i64
    %pn = arith.addi %p1, %c1 : i64
    cf.cond_br %isff, ^stuff(%pn : i64), ^std(%p1, %sb : i64, i64)
  ^std(%p2: i64, %b: i64):
    // '01' STD_buffer_scale / STD_buffer_size (2 bytes)
    %top = arith.andi %b, %xc0 : i64
    %hasstd = arith.cmpi eq, %top, %x40 : i64
    %p3a = arith.addi %p2, %c2 : i64
    %p3 = arith.select %hasstd, %p3a, %p2 : i64
    %p3in = arith.cmpi ult, %p3, %e : i64
    cf.cond_br %p3in, ^ts(%p3 : i64), ^bad
  ^ts(%p4: i64):
    // '0010' PTS (5 bytes), '0011' PTS + DTS (10), or 0x0F (1).
    %tb = func.call @b8(%buf, %p4) : (!llvm.ptr, i64) -> i64
    %tt = arith.andi %tb, %xf0 : i64
    %ispts = arith.cmpi eq, %tt, %x20 : i64
    %isdts = arith.cmpi eq, %tt, %x30 : i64
    %isnone = arith.cmpi eq, %tb, %x0f : i64
    %skip0 = arith.select %isnone, %c1, %c0 : i64
    %skip1 = arith.select %isdts, %c10, %skip0 : i64
    %skip = arith.select %ispts, %c5, %skip1 : i64
    %known = arith.cmpi ne, %skip, %c0 : i64
    %pay = arith.addi %p4, %skip : i64
    %fits = arith.cmpi ule, %pay, %e : i64
    %okp = arith.andi %known, %fits : i1
    cf.cond_br %okp, ^copy(%pay : i64), ^bad
  ^copy(%q: i64):
    %cnt = arith.subi %e, %q : i64
    %src = llvm.getelementptr %buf[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %out[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%dst, %src, %cnt) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n2 = arith.addi %n, %cnt : i64
    cf.br ^loop(%e, %n2, %c : i64, i64, i64)
  ^bad:
    return %m1 : i64
  ^done(%r: i64):
    return %r : i64
  }

  //===-- headers ---------------------------------------------------------===//

  // Header parsing uses context 0's bit reader.
  func.func private @hdr_reader(%d: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %s = layout.load %d, @m1v_dec::@ctx : !llvm.ptr -> !llvm.ptr
    %b = arith.muli %off, %c8 : i64
    layout.store %b, %s, @m1v_sctx::@bit : i64, !llvm.ptr
    return %s : !llvm.ptr
  }

  // Loads a quantiser matrix (64 x 8 bits, zig-zag order) into m
  // (natural order); returns 0 or -1 when a weight is 0.
  func.func private @load_matrix(%s: !llvm.ptr, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %scan = llvm.mlir.addressof @m1_scan : !llvm.ptr
    %r = scf.for %k = %c0 to %c64 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %v = func.call @m1v_get(%s, %c8) : (!llvm.ptr, i64) -> i64
      %z = func.call @b8(%scan, %k) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %m[%z] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = arith.trunci %v : i64 to i32
      llvm.store %v32, %p : i32, !llvm.ptr
      %bad = arith.cmpi eq, %v, %c0 : i64
      %a = arith.select %bad, %m1, %acc : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  // Sequence header at byte off (2.4.2.3).  The first one sets the
  // picture geometry; later ones must repeat it.  Returns 0 or -EINVAL.
  func.func private @seq_header(%d: !llvm.ptr, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %o4 = arith.addi %off, %c4 : i64
    %s = func.call @hdr_reader(%d, %o4) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = func.call @m1v_get(%s, %c12) : (!llvm.ptr, i64) -> i64
    %h = func.call @m1v_get(%s, %c12) : (!llvm.ptr, i64) -> i64
    func.call @m1v_skip(%s, %c4) : (!llvm.ptr, i64) -> ()
    %rate = func.call @m1v_get(%s, %c4) : (!llvm.ptr, i64) -> i64
    // bit_rate, marker_bit, vbv_buffer_size, constrained_parameters_flag
    %c30 = arith.constant 30 : i64
    func.call @m1v_skip(%s, %c30) : (!llvm.ptr, i64) -> ()
    %iqp = layout.addr %d, @m1v_dec::@iq : !llvm.ptr
    %nqp = layout.addr %d, @m1v_dec::@nq : !llvm.ptr
    %li = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %hasi = arith.cmpi ne, %li, %c0 : i64
    %ri = scf.if %hasi -> (i64) {
      %r = func.call @load_matrix(%s, %iqp) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %def = llvm.mlir.addressof @m1_intra_default : !llvm.ptr
      scf.for %k = %c0 to %c64 step %c1 : i64 {
        %v = func.call @b8(%def, %k) : (!llvm.ptr, i64) -> i64
        %v32 = arith.trunci %v : i64 to i32
        layout.store %v32, %d, @m1v_dec::@iq[%k] : i32, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    %ln = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %hasn = arith.cmpi ne, %ln, %c0 : i64
    %rn = scf.if %hasn -> (i64) {
      %r = func.call @load_matrix(%s, %nqp) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %v16 = arith.constant 16 : i32
      scf.for %k = %c0 to %c64 step %c1 : i64 {
        layout.store %v16, %d, @m1v_dec::@nq[%k] : i32, !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    %wz = arith.cmpi eq, %w, %c0 : i64
    %hz = arith.cmpi eq, %h, %c0 : i64
    %rz = arith.cmpi eq, %rate, %c0 : i64
    %c8r = arith.constant 8 : i64
    %rbig = arith.cmpi ugt, %rate, %c8r : i64
    %b0 = arith.ori %wz, %hz : i1
    %b1 = arith.ori %rz, %rbig : i1
    %b2 = arith.ori %b0, %b1 : i1
    %mbad = arith.ori %ri, %rn : i64
    %mb = arith.cmpi ne, %mbad, %c0 : i64
    %bad = arith.ori %b2, %mb : i1
    %ow = layout.load %d, @m1v_dec::@width : !llvm.ptr -> i64
    %first = arith.cmpi eq, %ow, %c0 : i64
    %oh = layout.load %d, @m1v_dec::@height : !llvm.ptr -> i64
    %sw = arith.cmpi eq, %ow, %w : i64
    %sh = arith.cmpi eq, %oh, %h : i64
    %same = arith.andi %sw, %sh : i1
    %fits = arith.ori %first, %same : i1
    %good0 = arith.constant true
    %nb = arith.xori %bad, %good0 : i1
    %ok = arith.andi %nb, %fits : i1
    %r = scf.if %ok -> (i64) {
      layout.store %w, %d, @m1v_dec::@width : i64, !llvm.ptr
      layout.store %h, %d, @m1v_dec::@height : i64, !llvm.ptr
      %w15 = arith.addi %w, %c15 : i64
      %h15 = arith.addi %h, %c15 : i64
      %mbw = arith.shrui %w15, %c4 : i64
      %mbh = arith.shrui %h15, %c4 : i64
      layout.store %mbw, %d, @m1v_dec::@mbw : i64, !llvm.ptr
      layout.store %mbh, %d, @m1v_dec::@mbh : i64, !llvm.ptr
      %pt = llvm.mlir.addressof @m1_period : !llvm.ptr
      %pp = llvm.getelementptr %pt[%rate] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %per = llvm.load %pp : !llvm.ptr -> i64
      layout.store %per, %d, @m1v_dec::@period_ns : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Picture header at byte off (2.4.2.5) and the picture's slices; sets
  // pos past the picture.  Returns picture_coding_type or -EINVAL.
  func.func private @picture(%d: !llvm.ptr, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %xaf = arith.constant 175 : i64
    %xb2 = arith.constant 178 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %es = layout.load %d, @m1v_dec::@es : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @m1v_dec::@es_len : !llvm.ptr -> i64
    %o4 = arith.addi %off, %c4 : i64
    %s = func.call @hdr_reader(%d, %o4) : (!llvm.ptr, i64) -> !llvm.ptr
    %tr = func.call @m1v_get(%s, %c10) : (!llvm.ptr, i64) -> i64
    %pt = func.call @m1v_get(%s, %c3) : (!llvm.ptr, i64) -> i64
    func.call @m1v_skip(%s, %c16) : (!llvm.ptr, i64) -> ()
    %isp = arith.cmpi eq, %pt, %c2 : i64
    %isb = arith.cmpi eq, %pt, %c3 : i64
    %pb = arith.ori %isp, %isb : i1
    %fw:2 = scf.if %pb -> (i64, i64) {
      %fp = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
      %fc = func.call @m1v_get(%s, %c3) : (!llvm.ptr, i64) -> i64
      scf.yield %fp, %fc : i64, i64
    } else {
      scf.yield %c0, %c1 : i64, i64
    }
    %bw:2 = scf.if %isb -> (i64, i64) {
      %fp = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
      %fc = func.call @m1v_get(%s, %c3) : (!llvm.ptr, i64) -> i64
      scf.yield %fp, %fc : i64, i64
    } else {
      scf.yield %c0, %c1 : i64, i64
    }
    layout.store %pt, %d, @m1v_dec::@ptype : i64, !llvm.ptr
    layout.store %fw#0, %d, @m1v_dec::@fpf : i64, !llvm.ptr
    layout.store %fw#1, %d, @m1v_dec::@ffc : i64, !llvm.ptr
    layout.store %bw#0, %d, @m1v_dec::@fpb : i64, !llvm.ptr
    layout.store %bw#1, %d, @m1v_dec::@bfc : i64, !llvm.ptr
    %gb = layout.load %d, @m1v_dec::@gop_base : !llvm.ptr -> i64
    %gm = layout.load %d, @m1v_dec::@gop_max : !llvm.ptr -> i64
    %gm2 = arith.maxsi %gm, %tr : i64
    layout.store %gm2, %d, @m1v_dec::@gop_max : i64, !llvm.ptr
    %idx = arith.addi %gb, %tr : i64
    layout.store %idx, %d, @m1v_dec::@pidx : i64, !llvm.ptr
    %ptz = arith.cmpi eq, %pt, %c0 : i64
    %ptbig = arith.cmpi ugt, %pt, %c4 : i64
    %fz = arith.cmpi eq, %fw#1, %c0 : i64
    %bz = arith.cmpi eq, %bw#1, %c0 : i64
    %e0 = arith.ori %ptz, %ptbig : i1
    %e1 = arith.ori %fz, %bz : i1
    %hbad = arith.ori %e0, %e1 : i1
    // Slices up to the next start code that is none of slice, user data.
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %cap = arith.muli %mbw, %mbh : i64
    %sl = layout.load %d, @m1v_dec::@slices : !llvm.ptr -> !llvm.ptr
    %r:3 = scf.while (%j = %o4, %n = %c0, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      scf.condition(%go) %j, %n, %go : i64, i64, i1
    } do {
    ^bb0(%j: i64, %n: i64, %go: i1):
      %k = func.call @find_sc(%es, %len, %j) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi ult, %k, %len : i64
      %o:3 = scf.if %found -> (i64, i64, i1) {
        %k3 = arith.addi %k, %c3 : i64
        %c = func.call @b8(%es, %k3) : (!llvm.ptr, i64) -> i64
        %k4 = arith.addi %k, %c4 : i64
        %isl0 = arith.cmpi uge, %c, %c1 : i64
        %isl1 = arith.cmpi ule, %c, %xaf : i64
        %isl = arith.andi %isl0, %isl1 : i1
        %isud = arith.cmpi eq, %c, %xb2 : i64
        %room = arith.cmpi ult, %n, %cap : i64
        %store = arith.andi %isl, %room : i1
        scf.if %store {
          %p = llvm.getelementptr %sl[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %k, %p : i64, !llvm.ptr
        }
        %n1 = arith.addi %n, %c1 : i64
        %nn = arith.select %isl, %n1, %n : i64
        %cont = arith.ori %isl, %isud : i1
        %nj = arith.select %cont, %k4, %k : i64
        scf.yield %nj, %nn, %cont : i64, i64, i1
      } else {
        %f = arith.constant false
        scf.yield %len, %n, %f : i64, i64, i1
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i1
    }
    layout.store %r#0, %d, @m1v_dec::@pic_end : i64, !llvm.ptr
    layout.store %r#0, %d, @m1v_dec::@pos : i64, !llvm.ptr
    %ncap = arith.minui %r#1, %cap : i64
    layout.store %ncap, %d, @m1v_dec::@nslices : i64, !llvm.ptr
    // More slices than macroblocks cannot be valid.
    %over = arith.cmpi ugt, %r#1, %cap : i64
    %bad = arith.ori %hbad, %over : i1
    %res = arith.select %bad, %einval, %pt : i64
    return %res : i64
  }

  // Parses headers up to the next picture with its slices.  Returns its
  // picture_coding_type, 0 at the end of the stream, or -EINVAL.
  func.func private @next_picture(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c25 = arith.constant 25 : i64
    %m1 = arith.constant -1 : i64
    %xb3 = arith.constant 179 : i64
    %xb5 = arith.constant 181 : i64
    %xb8 = arith.constant 184 : i64
    %einval = arith.constant -22 : i64
    %es = layout.load %d, @m1v_dec::@es : !llvm.ptr -> !llvm.ptr
    %len = layout.load %d, @m1v_dec::@es_len : !llvm.ptr -> i64
    %pos0 = layout.load %d, @m1v_dec::@pos : !llvm.ptr -> i64
    cf.br ^scan(%pos0 : i64)
  ^scan(%pos: i64):
    %i = func.call @find_sc(%es, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
    %found = arith.cmpi ult, %i, %len : i64
    cf.cond_br %found, ^code(%i : i64), ^end
  ^code(%at: i64):
    %a3 = arith.addi %at, %c3 : i64
    %a4 = arith.addi %at, %c4 : i64
    %c = func.call @b8(%es, %a3) : (!llvm.ptr, i64) -> i64
    %ispic = arith.cmpi eq, %c, %c0 : i64
    cf.cond_br %ispic, ^pic(%at : i64), ^other
  ^pic(%pat: i64):
    %pt = func.call @picture(%d, %pat) : (!llvm.ptr, i64) -> i64
    return %pt : i64
  ^other:
    %isseq = arith.cmpi eq, %c, %xb3 : i64
    cf.cond_br %isseq, ^seq, ^notseq
  ^seq:
    %r = func.call @seq_header(%d, %at) : (!llvm.ptr, i64) -> i64
    %sbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %sbad, ^fail, ^scan(%a4 : i64)
  ^notseq:
    %isext = arith.cmpi eq, %c, %xb5 : i64
    cf.cond_br %isext, ^fail, ^notext
  ^notext:
    %isgop = arith.cmpi eq, %c, %xb8 : i64
    cf.cond_br %isgop, ^gop, ^scan(%a4 : i64)
  ^gop:
    // time_code (25 bits), closed_gop, broken_link
    %gb = layout.load %d, @m1v_dec::@gop_base : !llvm.ptr -> i64
    %gm = layout.load %d, @m1v_dec::@gop_max : !llvm.ptr -> i64
    %gm1 = arith.addi %gm, %c1 : i64
    %nb = arith.addi %gb, %gm1 : i64
    layout.store %nb, %d, @m1v_dec::@gop_base : i64, !llvm.ptr
    layout.store %m1, %d, @m1v_dec::@gop_max : i64, !llvm.ptr
    %s = func.call @hdr_reader(%d, %a4) : (!llvm.ptr, i64) -> !llvm.ptr
    %c26 = arith.constant 26 : i64
    func.call @m1v_skip(%s, %c26) : (!llvm.ptr, i64) -> ()
    %bl = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %isbl = arith.cmpi ne, %bl, %c0 : i64
    scf.if %isbl {
      layout.store %c1, %d, @m1v_dec::@broken : i64, !llvm.ptr
    }
    cf.br ^scan(%a4 : i64)
  ^fail:
    layout.store %a4, %d, @m1v_dec::@pos : i64, !llvm.ptr
    return %einval : i64
  ^end:
    layout.store %len, %d, @m1v_dec::@pos : i64, !llvm.ptr
    return %c0 : i64
  }

  //===-- slice-parallel picture decode ------------------------------------===//

  // Decodes the context's slices first .. last - 1; 0 or -EINVAL.
  func.func private @group(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %d = layout.load %s, @m1v_sctx::@dec : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %d, @m1v_dec::@slices : !llvm.ptr -> !llvm.ptr
    %n = layout.load %d, @m1v_dec::@nslices : !llvm.ptr -> i64
    %pend = layout.load %d, @m1v_dec::@pic_end : !llvm.ptr -> i64
    %first = layout.load %s, @m1v_sctx::@first : !llvm.ptr -> i64
    %last = layout.load %s, @m1v_sctx::@last : !llvm.ptr -> i64
    layout.store %c0, %s, @m1v_sctx::@err : i64, !llvm.ptr
    %r = scf.for %k = %first to %last step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %acc, %c0 : i64
      %v = scf.if %ok -> (i64) {
        %p = llvm.getelementptr %sl[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %off = llvm.load %p : !llvm.ptr -> i64
        %k1 = arith.addi %k, %c1 : i64
        %more = arith.cmpi ult, %k1, %n : i64
        %end = scf.if %more -> (i64) {
          %q = llvm.getelementptr %sl[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %e = llvm.load %q : !llvm.ptr -> i64
          scf.yield %e : i64
        } else {
          scf.yield %pend : i64
        }
        func.call @m1v_slice(%s, %off, %end) : (!llvm.ptr, i64, i64) -> ()
        %err = layout.load %s, @m1v_sctx::@err : !llvm.ptr -> i64
        %bad = arith.cmpi ne, %err, %c0 : i64
        %x = arith.select %bad, %einval, %c0 : i64
        scf.yield %x : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @ctx_at(%d: !llvm.ptr, %g: i64) -> !llvm.ptr {
    %base = layout.load %d, @m1v_dec::@ctx : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @m1v_sctx
    %o = arith.muli %g, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Decodes the current picture's slices into frame slot `cur`.
  func.func private @decode_picture(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %d, @m1v_dec::@nslices : !llvm.ptr -> i64
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %nmb = arith.muli %mbw, %mbh : i64
    %pmin = layout.load %d, @m1v_dec::@par_mbs : !llvm.ptr -> i64
    %nctx = layout.load %d, @m1v_dec::@nctx : !llvm.ptr -> i64
    %small = arith.cmpi ult, %nmb, %pmin : i64
    %g0 = arith.minui %nctx, %n : i64
    %g1 = arith.maxui %g0, %c1 : i64
    %groups = arith.select %small, %c1, %g1 : i64
    %sl = layout.load %d, @m1v_dec::@slices : !llvm.ptr -> !llvm.ptr
    %pend = layout.load %d, @m1v_dec::@pic_end : !llvm.ptr -> i64
    %hasn = arith.cmpi ugt, %n, %c0 : i64
    %start = scf.if %hasn -> (i64) {
      %v = llvm.load %sl : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %pend : i64
    }
    %total = arith.subi %pend, %start : i64
    // Group g takes the slices starting before start + total (g + 1) / G.
    %lastg = arith.subi %groups, %c1 : i64
    %kend = scf.for %g = %c0 to %groups step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %s = func.call @ctx_at(%d, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %g1p = arith.addi %g, %c1 : i64
      %num = arith.muli %total, %g1p : i64
      %part = arith.divui %num, %groups : i64
      %target = arith.addi %start, %part : i64
      %isl = arith.cmpi eq, %g, %lastg : i64
      %kn = scf.if %isl -> (i64) {
        scf.yield %n : i64
      } else {
        %w = scf.while (%j = %k) : (i64) -> i64 {
          %in = arith.cmpi ult, %j, %n : i64
          %c = scf.if %in -> (i1) {
            %p = llvm.getelementptr %sl[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o = llvm.load %p : !llvm.ptr -> i64
            %b = arith.cmpi ult, %o, %target : i64
            scf.yield %b : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%c) %j : i64
        } do {
        ^bb0(%j: i64):
          %j1 = arith.addi %j, %c1 : i64
          scf.yield %j1 : i64
        }
        scf.yield %w : i64
      }
      layout.store %k, %s, @m1v_sctx::@first : i64, !llvm.ptr
      layout.store %kn, %s, @m1v_sctx::@last : i64, !llvm.ptr
      scf.yield %kn : i64
    }
    // Groups 1.. on spawned tasks (inline when the spawn fails).
    scf.for %g = %c1 to %groups step %c1 : i64 {
      %s = func.call @ctx_at(%d, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = work.spawn @group(%s) interactive
      layout.store %t, %s, @m1v_sctx::@task : !llvm.ptr, !llvm.ptr
      %failed = llvm.icmp "eq" %t, %z : !llvm.ptr
      scf.if %failed {
        %r = func.call @group(%s) : (!llvm.ptr) -> i64
        %e = arith.cmpi ne, %r, %c0 : i64
        %ev = arith.extui %e : i1 to i64
        layout.store %ev, %s, @m1v_sctx::@err : i64, !llvm.ptr
      }
    }
    %s0 = func.call @ctx_at(%d, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %r0 = func.call @group(%s0) : (!llvm.ptr) -> i64
    %res = scf.for %g = %c1 to %groups step %c1 iter_args(%acc = %r0) -> (i64) : i64 {
      %s = func.call @ctx_at(%d, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = layout.load %s, @m1v_sctx::@task : !llvm.ptr -> !llvm.ptr
      %spawned = llvm.icmp "ne" %t, %z : !llvm.ptr
      %r = scf.if %spawned -> (i64) {
        %j = work.join %t
        scf.yield %j : i64
      } else {
        %e = layout.load %s, @m1v_sctx::@err : !llvm.ptr -> i64
        %bad = arith.cmpi ne, %e, %c0 : i64
        %x = arith.select %bad, %einval, %c0 : i64
        scf.yield %x : i64
      }
      %bad = arith.cmpi ne, %r, %c0 : i64
      %a = arith.select %bad, %einval, %acc : i64
      scf.yield %a : i64
    }
    return %res : i64
  }

  //===-- frames ----------------------------------------------------------===//

  // Hands the picture in frame slot `slot` over: colour-converted into px
  // (w * h 0xFFRRGGBB words, m1v_yuv420_to_rgb), or with a non-null
  // @ycbcr frame f its visible planes copied unconverted (w x h luma,
  // ceil(w / 2) x ceil(h / 2) per chroma plane; f's own strides).
  func.func private @convert(%d: !llvm.ptr, %slot: i64, %px: !llvm.ptr, %fr: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %w = layout.load %d, @m1v_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @m1v_dec::@height : !llvm.ptr -> i64
    %f = layout.addr %d, @m1v_dec::@frames[%slot] : !llvm.ptr
    %y = layout.load %f, @m1v_frame::@y : !llvm.ptr -> !llvm.ptr
    %cb = layout.load %f, @m1v_frame::@cb : !llvm.ptr -> !llvm.ptr
    %cr = layout.load %f, @m1v_frame::@cr : !llvm.ptr -> !llvm.ptr
    %ys = arith.muli %mbw, %c16 : i64
    %cs = arith.muli %mbw, %c8 : i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %nmb = arith.muli %mbw, %mbh : i64
    %pmin = layout.load %d, @m1v_dec::@par_mbs : !llvm.ptr -> i64
    %small = arith.cmpi ult, %nmb, %pmin : i64
    %hc1 = arith.addi %h, %c1 : i64
    %hc = arith.shrui %hc1, %c1 : i64
    %ygrain = arith.select %small, %h, %c0 : i64
    %cgrain = arith.select %small, %hc, %c0 : i64
    %planar = llvm.icmp "ne" %fr, %null : !llvm.ptr
    scf.if %planar {
      %fy = layout.load %fr, @ycbcr::@y : !llvm.ptr -> !llvm.ptr
      %fcb = layout.load %fr, @ycbcr::@cb : !llvm.ptr -> !llvm.ptr
      %fcr = layout.load %fr, @ycbcr::@cr : !llvm.ptr -> !llvm.ptr
      %fys = layout.load %fr, @ycbcr::@ys : !llvm.ptr -> i64
      %fcs = layout.load %fr, @ycbcr::@cs : !llvm.ptr -> i64
      // Rows are independent copies: one work.parallel_for over the luma
      // rows and one over the chroma rows (a single grain below
      // M1V_PAR_MIN_MBS macroblocks, as the conversion).
      work.parallel_for %c0 to %h grain %ygrain class interactive {
      ^bb0(%r: i64):
        %so = arith.muli %r, %ys : i64
        %sp = llvm.getelementptr %y[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %do = arith.muli %r, %fys : i64
        %dp = llvm.getelementptr %fy[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%dp, %sp, %w) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        work.parallel_yield
      }
      %w1 = arith.addi %w, %c1 : i64
      %cw = arith.shrui %w1, %c1 : i64
      %h1 = arith.addi %h, %c1 : i64
      %ch = arith.shrui %h1, %c1 : i64
      work.parallel_for %c0 to %ch grain %cgrain class interactive {
      ^bb0(%r: i64):
        %so = arith.muli %r, %cs : i64
        %bp = llvm.getelementptr %cb[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rp = llvm.getelementptr %cr[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %do = arith.muli %r, %fcs : i64
        %dbp = llvm.getelementptr %fcb[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %drp = llvm.getelementptr %fcr[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m1 = llvm.call @memcpy(%dbp, %bp, %cw) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %m2 = llvm.call @memcpy(%drp, %rp, %cw) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        work.parallel_yield
      }
    } else {
      %tmp = layout.load %d, @m1v_dec::@scratch : !llvm.ptr -> !llvm.ptr
      func.call @m1v_yuv420_to_rgb(%y, %ys, %cb, %cr, %cs, %w, %h, %px, %tmp)
        : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // The k-th frame slot (in slot order) that is neither reference.
  func.func private @free_slot(%d: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %nf = layout.constant @M1V_FRAMES
    %f = layout.load %d, @m1v_dec::@fwd : !llvm.ptr -> i64
    %b = layout.load %d, @m1v_dec::@bwd : !llvm.ptr -> i64
    %r:2 = scf.for %i = %c0 to %nf step %c1 iter_args(%seen = %c0, %got = %m1) -> (i64, i64) : i64 {
      %isf = arith.cmpi eq, %i, %f : i64
      %isb = arith.cmpi eq, %i, %b : i64
      %ref = arith.ori %isf, %isb : i1
      %hit0 = arith.cmpi eq, %seen, %k : i64
      %t = arith.constant true
      %nref = arith.xori %ref, %t : i1
      %hit = arith.andi %hit0, %nref : i1
      %ng = arith.select %hit, %i, %got : i64
      %s1 = arith.addi %seen, %c1 : i64
      %ns = arith.select %ref, %seen, %s1 : i64
      scf.yield %ns, %ng : i64, i64
    }
    return %r#1 : i64
  }

  //===-- B-picture frame threading ----------------------------------------===//

  // Picture record j of the batch.
  func.func private @brec(%d: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %base = layout.load %d, @m1v_dec::@bdec : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @m1v_dec
    %o = arith.muli %j, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Copies the picture just parsed into record j: the whole decoder
  // record (headers, quantiser matrices, frame pointers), its own slice
  // list and contexts, frame slot = the j-th free one, references fwd and
  // bwd.
  func.func private @take(%d: !llvm.ptr, %j: i64) {
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rec = func.call @brec(%d, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %sz = layout.size @m1v_dec
    "llvm.intr.memcpy"(%rec, %d, %sz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %nctx = layout.load %d, @m1v_dec::@nctx : !llvm.ptr -> i64
    %ssz = layout.size @m1v_sctx
    %cb = arith.muli %nctx, %ssz : i64
    %co = arith.muli %cb, %j : i64
    %bctx = layout.load %d, @m1v_dec::@bctx : !llvm.ptr -> !llvm.ptr
    %ctx = llvm.getelementptr %bctx[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %ctx, %rec, @m1v_dec::@ctx : !llvm.ptr, !llvm.ptr
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %nmb = arith.muli %mbw, %mbh : i64
    %so = arith.muli %nmb, %j : i64
    %bsl = layout.load %d, @m1v_dec::@bslices : !llvm.ptr -> !llvm.ptr
    %sl = llvm.getelementptr %bsl[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %src = layout.load %d, @m1v_dec::@slices : !llvm.ptr -> !llvm.ptr
    %ns = layout.load %d, @m1v_dec::@nslices : !llvm.ptr -> i64
    %nsb = arith.muli %ns, %c8 : i64
    "llvm.intr.memcpy"(%sl, %src, %nsb) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    layout.store %sl, %rec, @m1v_dec::@slices : !llvm.ptr, !llvm.ptr
    layout.store %z, %rec, @m1v_dec::@bdec : !llvm.ptr, !llvm.ptr
    %slot = func.call @free_slot(%d, %j) : (!llvm.ptr, i64) -> i64
    %f = layout.load %d, @m1v_dec::@fwd : !llvm.ptr -> i64
    %b = layout.load %d, @m1v_dec::@bwd : !llvm.ptr -> i64
    layout.store %slot, %rec, @m1v_dec::@cur : i64, !llvm.ptr
    layout.store %f, %rec, @m1v_dec::@rf : i64, !llvm.ptr
    layout.store %b, %rec, @m1v_dec::@rb : i64, !llvm.ptr
    return
  }

  // The B picture just parsed and up to bbatch - 1 B pictures following
  // it (no reference picture between them, so all predict from the same
  // two finished references: FFmpeg's frame threading for MPEG-1/2)
  // become records 0 .. k - 1 and decode concurrently: records 1 .. k - 1
  // on spawned tasks (interactive), record 0 on the caller, each with
  // its own slice-parallel groups.  The picture that ends the batch (a
  // reference, a B picture that cannot be shown, the end or an error) is
  // parsed again later: the parse position and GOP state are restored.
  // Records 1 .. k - 1 are queued for the next m1v_next calls.  0 or
  // -EINVAL.
  func.func private @b_batch(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nb = layout.load %d, @m1v_dec::@bbatch : !llvm.ptr -> i64
    func.call @take(%d, %c0) : (!llvm.ptr, i64) -> ()
    %k:2 = scf.while (%j = %c1, %go = %c1) : (i64, i64) -> (i64, i64) {
      %room = arith.cmpi ult, %j, %nb : i64
      %on = arith.cmpi ne, %go, %c0 : i64
      %c = arith.andi %room, %on : i1
      scf.condition(%c) %j, %go : i64, i64
    } do {
    ^bb0(%j: i64, %go: i64):
      %pos = layout.load %d, @m1v_dec::@pos : !llvm.ptr -> i64
      %gb = layout.load %d, @m1v_dec::@gop_base : !llvm.ptr -> i64
      %gm = layout.load %d, @m1v_dec::@gop_max : !llvm.ptr -> i64
      %br = layout.load %d, @m1v_dec::@broken : !llvm.ptr -> i64
      %pt = func.call @next_picture(%d) : (!llvm.ptr) -> i64
      %br2 = layout.load %d, @m1v_dec::@broken : !llvm.ptr -> i64
      %isb = arith.cmpi eq, %pt, %c3 : i64
      %brk = arith.cmpi eq, %br2, %c2 : i64
      %t = arith.constant true
      %nbrk = arith.xori %brk, %t : i1
      %ok = arith.andi %isb, %nbrk : i1
      %r:2 = scf.if %ok -> (i64, i64) {
        func.call @take(%d, %j) : (!llvm.ptr, i64) -> ()
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1, %c1 : i64, i64
      } else {
        layout.store %pos, %d, @m1v_dec::@pos : i64, !llvm.ptr
        layout.store %gb, %d, @m1v_dec::@gop_base : i64, !llvm.ptr
        layout.store %gm, %d, @m1v_dec::@gop_max : i64, !llvm.ptr
        layout.store %br, %d, @m1v_dec::@broken : i64, !llvm.ptr
        scf.yield %j, %c0 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %n = arith.addi %k#0, %c0 : i64
    // Records 1 .. n - 1 on their own tasks (inline when a spawn fails); a
    // record's own bdec field holds its task, bq_n an inline result.
    scf.for %j = %c1 to %n step %c1 : i64 {
      %rec = func.call @brec(%d, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = work.spawn @decode_picture(%rec) interactive
      layout.store %t, %rec, @m1v_dec::@bdec : !llvm.ptr, !llvm.ptr
      %failed = llvm.icmp "eq" %t, %z : !llvm.ptr
      scf.if %failed {
        %r = func.call @decode_picture(%rec) : (!llvm.ptr) -> i64
        layout.store %r, %rec, @m1v_dec::@bq_n : i64, !llvm.ptr
      }
    }
    %rec0 = func.call @brec(%d, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %r0 = func.call @decode_picture(%rec0) : (!llvm.ptr) -> i64
    %res = scf.for %j = %c1 to %n step %c1 iter_args(%acc = %r0) -> (i64) : i64 {
      %rec = func.call @brec(%d, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = layout.load %rec, @m1v_dec::@bdec : !llvm.ptr -> !llvm.ptr
      %spawned = llvm.icmp "ne" %t, %z : !llvm.ptr
      %r = scf.if %spawned -> (i64) {
        %x = work.join %t
        scf.yield %x : i64
      } else {
        %x = layout.load %rec, @m1v_dec::@bq_n : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      %bad = arith.cmpi ne, %r, %c0 : i64
      %a = arith.select %bad, %einval, %acc : i64
      scf.yield %a : i64
    }
    layout.store %c1, %d, @m1v_dec::@bq_i : i64, !llvm.ptr
    layout.store %n, %d, @m1v_dec::@bq_n : i64, !llvm.ptr
    return %res : i64
  }

  //===-- API -------------------------------------------------------------===//

  func.func @m1v_new(%buf: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %m1 = arith.constant -1 : i64
    %xb3 = arith.constant 179 : i64
    %xba = arith.constant 186 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %short = arith.cmpi ult, %len, %c4 : i64
    cf.cond_br %short, ^none, ^sniff
  ^sniff:
    %b0 = func.call @b8(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @b8(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %b2 = func.call @b8(%buf, %c2) : (!llvm.ptr, i64) -> i64
    %b3 = func.call @b8(%buf, %c3) : (!llvm.ptr, i64) -> i64
    %p01 = arith.ori %b0, %b1 : i64
    %z01 = arith.cmpi eq, %p01, %c0 : i64
    %one2 = arith.cmpi eq, %b2, %c1 : i64
    %pre = arith.andi %z01, %one2 : i1
    %isps = arith.cmpi eq, %b3, %xba : i64
    %ises = arith.cmpi eq, %b3, %xb3 : i64
    %known = arith.ori %isps, %ises : i1
    %ok = arith.andi %pre, %known : i1
    cf.cond_br %ok, ^alloc, ^none
  ^alloc:
    %dsz = layout.size @m1v_dec
    %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %z : !llvm.ptr
    cf.cond_br %nod, ^none, ^input
  ^input:
    layout.store %m1, %d, @m1v_dec::@gop_max : i64, !llvm.ptr
    layout.store %m1, %d, @m1v_dec::@fwd : i64, !llvm.ptr
    layout.store %m1, %d, @m1v_dec::@bwd : i64, !llvm.ptr
    %pmin = layout.constant @M1V_PAR_MIN_MBS
    layout.store %pmin, %d, @m1v_dec::@par_mbs : i64, !llvm.ptr
    cf.cond_br %isps, ^demux, ^es
  ^demux:
    %own = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %noown = llvm.icmp "eq" %own, %z : !llvm.ptr
    cf.cond_br %noown, ^fail, ^demux2
  ^demux2:
    layout.store %own, %d, @m1v_dec::@own : !llvm.ptr, !llvm.ptr
    %n = func.call @demux(%buf, %len, %own) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %dbad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %dbad, ^fail, ^setes(%own, %n : !llvm.ptr, i64)
  ^es:
    cf.br ^setes(%buf, %len : !llvm.ptr, i64)
  ^setes(%es: !llvm.ptr, %elen: i64):
    layout.store %es, %d, @m1v_dec::@es : !llvm.ptr, !llvm.ptr
    layout.store %elen, %d, @m1v_dec::@es_len : i64, !llvm.ptr
    %vsz = layout.size @m1v_vlc
    %vlc = llvm.call @alloc(%vsz) : (i64) -> !llvm.ptr
    %novlc = llvm.icmp "eq" %vlc, %z : !llvm.ptr
    cf.cond_br %novlc, ^fail, ^tables
  ^tables:
    layout.store %vlc, %d, @m1v_dec::@vlc : !llvm.ptr, !llvm.ptr
    func.call @m1v_vlc_build(%vlc) : (!llvm.ptr) -> ()
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %nctx = arith.maxsi %ncpu, %c1 : i64
    %ssz = layout.size @m1v_sctx
    %cbytes = arith.muli %nctx, %ssz : i64
    %ctx = llvm.call @alloc_zeroed(%cbytes) : (i64) -> !llvm.ptr
    %noctx = llvm.icmp "eq" %ctx, %z : !llvm.ptr
    cf.cond_br %noctx, ^fail, ^contexts
  ^contexts:
    layout.store %ctx, %d, @m1v_dec::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %nctx, %d, @m1v_dec::@nctx : i64, !llvm.ptr
    scf.for %g = %c0 to %nctx step %c1 : i64 {
      %s = func.call @ctx_at(%d, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %d, %s, @m1v_sctx::@dec : !llvm.ptr, !llvm.ptr
      layout.store %es, %s, @m1v_sctx::@buf : !llvm.ptr, !llvm.ptr
      layout.store %elen, %s, @m1v_sctx::@len : i64, !llvm.ptr
    }
    // The first sequence header fixes the geometry.
    cf.br ^findseq(%c0 : i64)
  ^findseq(%from: i64):
    %at = func.call @find_sc(%es, %elen, %from) : (!llvm.ptr, i64, i64) -> i64
    %hit = arith.cmpi ult, %at, %elen : i64
    cf.cond_br %hit, ^isseq(%at : i64), ^fail
  ^isseq(%sat: i64):
    %s3 = arith.addi %sat, %c3 : i64
    %code = func.call @b8(%es, %s3) : (!llvm.ptr, i64) -> i64
    %isseq = arith.cmpi eq, %code, %xb3 : i64
    %s4 = arith.addi %sat, %c4 : i64
    cf.cond_br %isseq, ^seq(%sat : i64), ^findseq(%s4 : i64)
  ^seq(%qat: i64):
    %sr = func.call @seq_header(%d, %qat) : (!llvm.ptr, i64) -> i64
    %sbad = arith.cmpi ne, %sr, %c0 : i64
    layout.store %qat, %d, @m1v_dec::@pos : i64, !llvm.ptr
    cf.cond_br %sbad, ^fail, ^frames
  ^frames:
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %nmb = arith.muli %mbw, %mbh : i64
    %ysz = arith.muli %nmb, %c256 : i64
    %csz = arith.muli %nmb, %c16 : i64
    %csz4 = arith.muli %csz, %c4 : i64
    %fsz0 = arith.addi %ysz, %csz4 : i64
    %fsz = arith.addi %fsz0, %csz4 : i64
    %nfr = layout.constant @M1V_FRAMES
    %fok = scf.for %k = %c0 to %nfr step %c1 iter_args(%a = %c1) -> (i64) : i64 {
      %y = llvm.call @alloc_zeroed(%fsz) : (i64) -> !llvm.ptr
      %f = layout.addr %d, @m1v_dec::@frames[%k] : !llvm.ptr
      layout.store %y, %f, @m1v_frame::@y : !llvm.ptr, !llvm.ptr
      %cb = llvm.getelementptr %y[%ysz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cr = llvm.getelementptr %cb[%csz4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %cb, %f, @m1v_frame::@cb : !llvm.ptr, !llvm.ptr
      layout.store %cr, %f, @m1v_frame::@cr : !llvm.ptr, !llvm.ptr
      %no = llvm.icmp "eq" %y, %z : !llvm.ptr
      %a2 = arith.select %no, %c0, %a : i64
      scf.yield %a2 : i64
    }
    %slb = arith.muli %nmb, %c8 : i64
    %sl = llvm.call @alloc(%slb) : (i64) -> !llvm.ptr
    layout.store %sl, %d, @m1v_dec::@slices : !llvm.ptr, !llvm.ptr
    %cs = arith.muli %mbw, %c8 : i64
    // Colour conversion scratch: two rows of cs + 16 i32 per macroblock
    // row (m1v_yuv420_to_rgb's bands run concurrently).
    %tn = arith.addi %cs, %c16 : i64
    %tb1 = arith.muli %tn, %c8 : i64
    %tb = arith.muli %tb1, %mbh : i64
    %tmp = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    layout.store %tmp, %d, @m1v_dec::@scratch : !llvm.ptr, !llvm.ptr
    // B-picture batch records, their contexts and slice lists.
    %nbb = layout.constant @M1V_B_BATCH
    layout.store %nbb, %d, @m1v_dec::@bbatch : i64, !llvm.ptr
    %dsz2 = layout.size @m1v_dec
    %bdb = arith.muli %dsz2, %nbb : i64
    %bdec = llvm.call @alloc_zeroed(%bdb) : (i64) -> !llvm.ptr
    layout.store %bdec, %d, @m1v_dec::@bdec : !llvm.ptr, !llvm.ptr
    %bcb0 = arith.muli %cbytes, %nbb : i64
    %bctx = llvm.call @alloc_zeroed(%bcb0) : (i64) -> !llvm.ptr
    layout.store %bctx, %d, @m1v_dec::@bctx : !llvm.ptr, !llvm.ptr
    %bslb = arith.muli %slb, %nbb : i64
    %bsl = llvm.call @alloc(%bslb) : (i64) -> !llvm.ptr
    layout.store %bsl, %d, @m1v_dec::@bslices : !llvm.ptr, !llvm.ptr
    %nobd = llvm.icmp "eq" %bdec, %z : !llvm.ptr
    %nobc = llvm.icmp "eq" %bctx, %z : !llvm.ptr
    %nobs = llvm.icmp "eq" %bsl, %z : !llvm.ptr
    %nob0 = arith.ori %nobd, %nobc : i1
    %nob = arith.ori %nob0, %nobs : i1
    scf.if %nob {
    } else {
      // Context g of record j works for record j.
      %nall = arith.muli %nctx, %nbb : i64
      scf.for %q = %c0 to %nall step %c1 : i64 {
        %jq = arith.divui %q, %nctx : i64
        %qo = arith.muli %q, %ssz : i64
        %s = llvm.getelementptr %bctx[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ro = arith.muli %jq, %dsz2 : i64
        %rec = llvm.getelementptr %bdec[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %rec, %s, @m1v_sctx::@dec : !llvm.ptr, !llvm.ptr
        layout.store %es, %s, @m1v_sctx::@buf : !llvm.ptr, !llvm.ptr
        layout.store %elen, %s, @m1v_sctx::@len : i64, !llvm.ptr
      }
    }
    %nosl = llvm.icmp "eq" %sl, %z : !llvm.ptr
    %notmp = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    %nof = arith.cmpi eq, %fok, %c0 : i64
    %m0 = arith.ori %nosl, %notmp : i1
    %m0b = arith.ori %m0, %nob : i1
    %mfail = arith.ori %m0b, %nof : i1
    cf.cond_br %mfail, ^fail, ^done
  ^done:
    return %d : !llvm.ptr
  ^fail:
    func.call @m1v_free(%d) : (!llvm.ptr) -> ()
    cf.br ^none
  ^none:
    return %z : !llvm.ptr
  }

  func.func @m1v_info(%d: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %w = layout.load %d, @m1v_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @m1v_dec::@height : !llvm.ptr -> i64
    %p = layout.load %d, @m1v_dec::@period_ns : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %w, %out : i64, !llvm.ptr
    llvm.store %h, %o1 : i64, !llvm.ptr
    llvm.store %p, %o2 : i64, !llvm.ptr
    llvm.store %c0, %o3 : i64, !llvm.ptr
    return
  }

  func.func @m1v_stream(%d: !llvm.ptr, %len_out: !llvm.ptr) -> !llvm.ptr {
    %es = layout.load %d, @m1v_dec::@es : !llvm.ptr -> !llvm.ptr
    %n = layout.load %d, @m1v_dec::@es_len : !llvm.ptr -> i64
    llvm.store %n, %len_out : i64, !llvm.ptr
    return %es : !llvm.ptr
  }

  func.func private @free_nz(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %nz = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %nz {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @m1v_free(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %own = layout.load %d, @m1v_dec::@own : !llvm.ptr -> !llvm.ptr
    %vlc = layout.load %d, @m1v_dec::@vlc : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %d, @m1v_dec::@ctx : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %d, @m1v_dec::@slices : !llvm.ptr -> !llvm.ptr
    %tmp = layout.load %d, @m1v_dec::@scratch : !llvm.ptr -> !llvm.ptr
    func.call @free_nz(%own) : (!llvm.ptr) -> ()
    func.call @free_nz(%vlc) : (!llvm.ptr) -> ()
    func.call @free_nz(%ctx) : (!llvm.ptr) -> ()
    func.call @free_nz(%sl) : (!llvm.ptr) -> ()
    func.call @free_nz(%tmp) : (!llvm.ptr) -> ()
    %bdec = layout.load %d, @m1v_dec::@bdec : !llvm.ptr -> !llvm.ptr
    %bctx = layout.load %d, @m1v_dec::@bctx : !llvm.ptr -> !llvm.ptr
    %bsl = layout.load %d, @m1v_dec::@bslices : !llvm.ptr -> !llvm.ptr
    func.call @free_nz(%bdec) : (!llvm.ptr) -> ()
    func.call @free_nz(%bctx) : (!llvm.ptr) -> ()
    func.call @free_nz(%bsl) : (!llvm.ptr) -> ()
    %nfr = layout.constant @M1V_FRAMES
    scf.for %k = %c0 to %nfr step %c1 : i64 {
      %f = layout.addr %d, @m1v_dec::@frames[%k] : !llvm.ptr
      %y = layout.load %f, @m1v_frame::@y : !llvm.ptr -> !llvm.ptr
      func.call @free_nz(%y) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  // Decodes the current reference picture (I or P) into a free slot and
  // rotates the references; returns 0 or -EINVAL.
  func.func private @decode_ref(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %c0s = arith.constant 0 : i64
    %cur = func.call @free_slot(%d, %c0s) : (!llvm.ptr, i64) -> i64
    %bwd = layout.load %d, @m1v_dec::@bwd : !llvm.ptr -> i64
    layout.store %cur, %d, @m1v_dec::@cur : i64, !llvm.ptr
    layout.store %bwd, %d, @m1v_dec::@rf : i64, !llvm.ptr
    layout.store %m1, %d, @m1v_dec::@rb : i64, !llvm.ptr
    %r = func.call @decode_picture(%d) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      layout.store %bwd, %d, @m1v_dec::@fwd : i64, !llvm.ptr
      layout.store %cur, %d, @m1v_dec::@bwd : i64, !llvm.ptr
      %br = layout.load %d, @m1v_dec::@broken : !llvm.ptr -> i64
      %b1 = arith.cmpi eq, %br, %c1 : i64
      %b2 = arith.cmpi eq, %br, %c2 : i64
      %nb0 = arith.select %b2, %c0, %br : i64
      %nb = arith.select %b1, %c2, %nb0 : i64
      layout.store %nb, %d, @m1v_dec::@broken : i64, !llvm.ptr
    }
    return %r : i64
  }

  func.func @m1v_next(%d: !llvm.ptr, %px: !llvm.ptr, %drop: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @next(%d, %px, %null, %drop) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @m1v_next_ycbcr(%d: !llvm.ptr, %frame: !llvm.ptr, %drop: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = layout.load %d, @m1v_dec::@width : !llvm.ptr -> i64
    %h = layout.load %d, @m1v_dec::@height : !llvm.ptr -> i64
    %fw = layout.load %frame, @ycbcr::@w : !llvm.ptr -> i64
    %fh = layout.load %frame, @ycbcr::@h : !llvm.ptr -> i64
    %fsx = layout.load %frame, @ycbcr::@sx : !llvm.ptr -> i64
    %fsy = layout.load %frame, @ycbcr::@sy : !llvm.ptr -> i64
    %frange = layout.load %frame, @ycbcr::@range : !llvm.ptr -> i64
    %studio = layout.constant @YCBCR_STUDIO
    %m0 = arith.cmpi eq, %fw, %w : i64
    %m1 = arith.cmpi eq, %fh, %h : i64
    %m2 = arith.cmpi eq, %fsx, %c2 : i64
    %m3 = arith.cmpi eq, %fsy, %c2 : i64
    %m4 = arith.cmpi eq, %frange, %studio : i64
    %a0 = arith.andi %m0, %m1 : i1
    %a1 = arith.andi %a0, %m2 : i1
    %a2 = arith.andi %a1, %m3 : i1
    %same = arith.andi %a2, %m4 : i1
    cf.cond_br %same, ^next, ^bad
  ^next:
    %r = func.call @next(%d, %null, %frame, %drop) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  ^bad:
    return %einval : i64
  }

  // m1v_next's display logic; each shown picture goes through @convert
  // (px, or the planes into frame when frame is non-null).
  func.func private @next(%d: !llvm.ptr, %px: !llvm.ptr, %frame: !llvm.ptr, %drop: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %skip0 = arith.maxsi %drop, %c0 : i64
    cf.br ^top(%skip0 : i64)
  ^top(%skip: i64):
    %skipping = arith.cmpi sgt, %skip, %c0 : i64
    %skip1 = arith.subi %skip, %c1 : i64
    // B pictures decoded by the last batch come first, in order.
    %qi = layout.load %d, @m1v_dec::@bq_i : !llvm.ptr -> i64
    %qn = layout.load %d, @m1v_dec::@bq_n : !llvm.ptr -> i64
    %queued = arith.cmpi ult, %qi, %qn : i64
    cf.cond_br %queued, ^pop, ^stream
  ^pop:
    %qi1 = arith.addi %qi, %c1 : i64
    layout.store %qi1, %d, @m1v_dec::@bq_i : i64, !llvm.ptr
    cf.cond_br %skipping, ^top(%skip1 : i64), ^show_rec(%qi : i64)
  ^stream:
    %eos = layout.load %d, @m1v_dec::@eos : !llvm.ptr -> i64
    %ateos = arith.cmpi ne, %eos, %c0 : i64
    cf.cond_br %ateos, ^flush, ^parse
  ^flush:
    %held = layout.load %d, @m1v_dec::@held : !llvm.ptr -> i64
    %hasheld = arith.cmpi ne, %held, %c0 : i64
    cf.cond_br %hasheld, ^flush_held, ^end
  ^flush_held:
    layout.store %c0, %d, @m1v_dec::@held : i64, !llvm.ptr
    cf.cond_br %skipping, ^top(%skip1 : i64), ^show_held
  ^show_held:
    %hslot = layout.load %d, @m1v_dec::@bwd : !llvm.ptr -> i64
    %hidx = layout.load %d, @m1v_dec::@held_idx : !llvm.ptr -> i64
    func.call @convert(%d, %hslot, %px, %frame) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    return %hidx : i64
  ^end:
    return %m1 : i64
  ^parse:
    %pt = func.call @next_picture(%d) : (!llvm.ptr) -> i64
    %perr = arith.cmpi slt, %pt, %c0 : i64
    cf.cond_br %perr, ^err(%pt : i64), ^parsed
  ^parsed:
    %isend = arith.cmpi eq, %pt, %c0 : i64
    cf.cond_br %isend, ^mark_eos, ^kind
  ^mark_eos:
    layout.store %c1, %d, @m1v_dec::@eos : i64, !llvm.ptr
    cf.br ^top(%skip : i64)
  ^kind:
    %fwd = layout.load %d, @m1v_dec::@fwd : !llvm.ptr -> i64
    %bwd = layout.load %d, @m1v_dec::@bwd : !llvm.ptr -> i64
    %isb = arith.cmpi eq, %pt, %c3 : i64
    %isd = arith.cmpi eq, %pt, %c4 : i64
    %nonref = arith.ori %isb, %isd : i1
    cf.cond_br %nonref, ^nonref, ^ref
  ^nonref:
    // B pictures need both references and none missing (broken_link).
    %nof = arith.cmpi slt, %fwd, %c0 : i64
    %nob = arith.cmpi slt, %bwd, %c0 : i64
    %br = layout.load %d, @m1v_dec::@broken : !llvm.ptr -> i64
    %brk = arith.cmpi eq, %br, %c2 : i64
    %m0 = arith.ori %nof, %nob : i1
    %missing0 = arith.ori %m0, %brk : i1
    %missing = arith.andi %isb, %missing0 : i1
    cf.cond_br %missing, ^top(%skip : i64), ^nonref_ok
  ^nonref_ok:
    cf.cond_br %skipping, ^top(%skip1 : i64), ^nonref_dec
  ^nonref_dec:
    // Consecutive B pictures decode concurrently (@b_batch).
    %bbn = layout.load %d, @m1v_dec::@bbatch : !llvm.ptr -> i64
    %multi = arith.cmpi ugt, %bbn, %c1 : i64
    %batch = arith.andi %isb, %multi : i1
    cf.cond_br %batch, ^bbatch, ^nonref_one
  ^bbatch:
    %rbb = func.call @b_batch(%d) : (!llvm.ptr) -> i64
    %bberr = arith.cmpi ne, %rbb, %c0 : i64
    cf.cond_br %bberr, ^err(%rbb : i64), ^show_rec(%c0 : i64)
  ^show_rec(%qj: i64):
    %qrec = func.call @brec(%d, %qj) : (!llvm.ptr, i64) -> !llvm.ptr
    %qslot = layout.load %qrec, @m1v_dec::@cur : !llvm.ptr -> i64
    %qidx = layout.load %qrec, @m1v_dec::@pidx : !llvm.ptr -> i64
    func.call @convert(%d, %qslot, %px, %frame) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    return %qidx : i64
  ^nonref_one:
    %bs = func.call @free_slot(%d, %c0) : (!llvm.ptr, i64) -> i64
    layout.store %bs, %d, @m1v_dec::@cur : i64, !llvm.ptr
    layout.store %fwd, %d, @m1v_dec::@rf : i64, !llvm.ptr
    layout.store %bwd, %d, @m1v_dec::@rb : i64, !llvm.ptr
    %rb = func.call @decode_picture(%d) : (!llvm.ptr) -> i64
    %berr = arith.cmpi ne, %rb, %c0 : i64
    cf.cond_br %berr, ^err(%rb : i64), ^show_b(%bs : i64)
  ^show_b(%slot: i64):
    %bidx = layout.load %d, @m1v_dec::@pidx : !llvm.ptr -> i64
    func.call @convert(%d, %slot, %px, %frame) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    return %bidx : i64
  ^ref:
    // P pictures need a reference.
    %isp = arith.cmpi eq, %pt, %c2 : i64
    %noref = arith.cmpi slt, %bwd, %c0 : i64
    %pmiss = arith.andi %isp, %noref : i1
    cf.cond_br %pmiss, ^top(%skip : i64), ^ref_dec
  ^ref_dec:
    %pheld = layout.load %d, @m1v_dec::@held : !llvm.ptr -> i64
    %pidx = layout.load %d, @m1v_dec::@held_idx : !llvm.ptr -> i64
    %rr = func.call @decode_ref(%d) : (!llvm.ptr) -> i64
    %rerr = arith.cmpi ne, %rr, %c0 : i64
    cf.cond_br %rerr, ^err(%rr : i64), ^ref_ok
  ^ref_ok:
    %nidx = layout.load %d, @m1v_dec::@pidx : !llvm.ptr -> i64
    layout.store %c1, %d, @m1v_dec::@held : i64, !llvm.ptr
    layout.store %nidx, %d, @m1v_dec::@held_idx : i64, !llvm.ptr
    %had = arith.cmpi ne, %pheld, %c0 : i64
    cf.cond_br %had, ^prev, ^top(%skip : i64)
  ^prev:
    cf.cond_br %skipping, ^top(%skip1 : i64), ^show_prev
  ^show_prev:
    // The previous reference is now the forward one.
    %ps = layout.load %d, @m1v_dec::@fwd : !llvm.ptr -> i64
    func.call @convert(%d, %ps, %px, %frame) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    return %pidx : i64
  ^err(%e: i64):
    return %e : i64
  }
}
