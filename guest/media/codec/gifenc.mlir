// GIF89a encoder (CompuServe/W3C "Graphics Interchange Format Version 89a",
// 1990; section numbers are that spec's).
//
//   gif_encode(px, w, h, flags, out, cap) -> file bytes | -EINVAL | -ENOMEM
//       | -ENOSPC
//     one image with a global colour table.  px: w * h i32 words
//     0xAARRGGBB; w, h 1..65535; flags: GIF_DITHER (1) Floyd-Steinberg
//     error diffusion when the image needs quantising.
//   gif_encode_anim(frames, n, w, h, delays, loop, flags, out, cap) -> same
//     n >= 1 frames (frames: n pointers to w * h words), each with a local
//     colour table and a Graphic Control Extension carrying delays[i]
//     (centiseconds, 0..65535); a NETSCAPE2.0 application extension with
//     the loop count (0 = forever) unless loop < 0.
//
// Palette per image: pixels with alpha < 128 are transparent (one palette
// entry, flagged in a Graphic Control Extension, 23); the others count as
// opaque.  When the opaque pixels hold at most 256 colours (255 with
// transparency) the palette is exactly those colours in order of first
// appearance (an open-addressing set) and the image is lossless.  Otherwise
// the palette is quantised with Wu's algorithm (X. Wu, "Efficient
// statistical computations for optimal color quantization", Graphics Gems
// II, 1991): 32^3 RGB histogram with cumulative moments (count, sums of r,
// g, b and of r^2 + g^2 + b^2) so that any box's variance costs O(1); the
// box of largest variance is cut repeatedly where the summed variance of
// the two halves is smallest, along the best axis, until 256 boxes; their
// means are the colours.  Pixels map to the nearest colour (Euclidean RGB),
// cached per 6-bit-per-channel cell, optionally with Floyd-Steinberg
// error diffusion (Floyd and Steinberg, "An adaptive algorithm for spatial
// greyscale", Proc. SID 17(2), 1976: 7/16, 3/16, 5/16, 1/16, serpentine
// scan, errors in 1/16 units, exact nearest search per pixel).
//
// Image data (22, Appendix F): variable-length-code LZW, codes LSB first,
// minimum code size max(2, palette bits), Clear first, code width growing
// to 12 bits as the table fills (one bit more once the next code to assign
// reaches 2^width after a code is written, giflib's EGifCompressOutput
// rule, so the code after the last prefix of a run is read at the width
// the decoder has then reached), Clear when code 4095 would be assigned,
// End of Information last; strings are found through a 5003-slot hash of
// (prefix code, byte).  The indices are coded in segments of
// GIF_LZW_SEG: every segment starts from a fresh table and ends with its
// pending prefix and a Clear (the last: End of Information), so the
// decoder resets its table there exactly as after a full table, and each
// segment's codes depend on its own indices only.  The code stream is
// cut into data sub-blocks of at most 255 bytes (15).  Colour tables hold 2^bits entries (bits 1..8),
// unused entries black.
//
// Parallel design (work.parallel_for / parallel_reduce, sched/pfor.mlir):
//   * transparency scan: an OR reduction; exact palette: 64 Ki-pixel chunks
//     collect their distinct colours in order of first appearance, merged
//     in chunk order (the image's order), then pixels mapped in parallel
//     through the read-only merged set.
//   * Wu histogram: up to 8 parts of at least 128 Ki pixels count into
//     their own moment arrays, summed word-parallel (exact integer sums);
//     the five running-sum passes run in parallel (a five-way fork:
//     test_gif_wu_bench, a 96x64 quantised encode, median of 6 pinned
//     boots 2.43 ms against 2.53 ms with the passes inlined, faster in
//     every pair).  The box cuts are a sequential greedy choice over
//     O(33^3) cumulative moments and stay serial.
//   * plain mapping: the 6-bit cells the pixels use are marked, those
//     cells' nearest entries computed, and pixels looked up, each pass in
//     parallel (replacing the lazy shared cache with the same values).
//   * animation: rounds of up to 16 frames encoded in parallel, each into
//     its own buffer with its own state (every frame has its own palette,
//     and the frames the caller passes are whole canvases, so no frame
//     depends on another), appended in frame order.
//   * LZW: the segments (above) are coded in parallel, one encoder (hash
//     table and code stream) per segment; their bit strings are joined at
//     the exclusive scan of their lengths, the bytes wholly inside a
//     segment copied in parallel and the at most two bytes a segment
//     shares with its neighbours ORed in a serial O(segments) pass.  A
//     full 12-bit table resets every 4093 codes, fewer indices than a
//     segment's 32 Ki unless the image is mostly flat, so the extra resets
//     cost little.
//   Serial by necessity: Floyd-Steinberg dithering (serpentine error
//   diffusion: each pixel needs the errors of its left/right neighbour
//   and the row above, and changing the scan order changes the output).
// The output depends on the image and flags only, never on the CPU count
// (test_encpar_gif).
// Complexity: O(w * h) work per image for the exact palette, LZW and
// mapping (O(256) per pixel with dithering, per used 6-bit cell otherwise)
// plus O(33^3 + 256 * 32 * 3) for Wu's moments and cuts; span O(w * h / P
// + one LZW segment) for the parallel passes (plus the serial dithering
// when asked).  O(w * h + 1.5 MiB x parts + 94 KiB x LZW segments)
// scratch.
// Measured, test_encpar_bench (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR so the loaded host does not deschedule them, T1 = CPUS=1, T4 = CPUS=4, mean of 2 boots of the in-guest median of 3): gif_encode 640x480
// quantised T1 36.4 ms / T4 26.7 ms (1.4x) with one serial LZW stream,
// T4 10.5 ms with the LZW segments (one pinned boot); gif_encode_anim
// 8 x 320x240 T1 80.9 ms / T4 30.4 ms (2.7x).
module {
  llvm.mlir.global internal constant @sig("GIF89a")
  llvm.mlir.global internal constant @netscape("NETSCAPE2.0")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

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
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @ld32s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }
  func.func private @add64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %o = func.call @ld64(%p, %i) : (!llvm.ptr, i64) -> i64
    %n = arith.addi %o, %v : i64
    func.call @st64(%p, %i, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // Channel k (0 b, 1 g, 2 r, 3 a) of word v.
  func.func private @chan(%v: i64, %k: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %s = arith.muli %k, %c8 : i64
    %x = arith.shrui %v, %s : i64
    %r = arith.andi %x, %c255 : i64
    return %r : i64
  }

  // ---- output -------------------------------------------------------------

  func.func private @put_byte(%e: !llvm.ptr, %b: i64) {
    %c1 = arith.constant 1 : i64
    %pos = layout.load %e, @gif_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @gif_enc::@cap : !llvm.ptr -> i64
    %room = arith.cmpi ult, %pos, %cap : i64
    scf.if %room {
      %out = layout.load %e, @gif_enc::@out : !llvm.ptr -> !llvm.ptr
      func.call @st8(%out, %pos, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    %p1 = arith.addi %pos, %c1 : i64
    layout.store %p1, %e, @gif_enc::@pos : i64, !llvm.ptr
    return
  }
  func.func private @put16(%e: !llvm.ptr, %v: i64) {
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %lo = arith.andi %v, %c255 : i64
    %hi = arith.shrui %v, %c8 : i64
    func.call @put_byte(%e, %lo) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %hi) : (!llvm.ptr, i64) -> ()
    return
  }
  // n bytes at once (those past cap only counted, as put_byte).
  func.func private @put_bytes(%e: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %pos = layout.load %e, @gif_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @gif_enc::@cap : !llvm.ptr -> i64
    %in = arith.cmpi ult, %pos, %cap : i64
    %room0 = arith.subi %cap, %pos : i64
    %room = arith.select %in, %room0, %c0 : i64
    %k = arith.minui %n, %room : i64
    %out = layout.load %e, @gif_enc::@out : !llvm.ptr -> !llvm.ptr
    %d = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%d, %s, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p1 = arith.addi %pos, %n : i64
    layout.store %p1, %e, @gif_enc::@pos : i64, !llvm.ptr
    return
  }
  func.func private @put_str(%e: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @ld8(%s, %i) : (!llvm.ptr, i64) -> i64
      func.call @put_byte(%e, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // ---- exact palette ------------------------------------------------------
  //
  // In parallel and equal to one serial pass: each chunk of EX_CHUNK pixels
  // collects its distinct opaque colours in order of first appearance
  // (stopping past the limit); the chunk lists are merged in chunk order,
  // which is the image's order of first appearance; then every chunk maps
  // its pixels through the merged set, read-only.

  // 1 when some pixel of px[0, n) has alpha < 128: an OR reduction over
  // 64 Ki-pixel chunks.
  func.func private @any_trans(%px: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    %t = work.parallel_reduce ori %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      %a = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
        %al = func.call @chan(%v, %c3) : (i64, i64) -> i64
        %tr = arith.cmpi ult, %al, %c128 : i64
        %tz = arith.extui %tr : i1 to i64
        %a1 = arith.ori %acc, %tz : i64
        scf.yield %a1 : i64
      }
      work.reduce_yield %a
    }
    return %t : i64
  }

  // Slot of colour c (0xRRGGBB) in set (1024 slots of {u32 colour + 1,
  // u32 index}): the slot holding it or the empty slot where it belongs.
  func.func private @slot_of(%set: !llvm.ptr, %c: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c22 = arith.constant 22 : i64
    %c1023 = arith.constant 1023 : i64
    %c0 = arith.constant 0 : i64
    %mul = arith.constant 2654435761 : i64
    %m32 = arith.constant 4294967295 : i64
    %true_c = arith.constant true
    %key = arith.addi %c, %c1 : i64
    %hm = arith.muli %c, %mul : i64
    %h32 = arith.andi %hm, %m32 : i64
    %h0 = arith.shrui %h32, %c22 : i64
    %slot = scf.while (%s = %h0) : (i64) -> i64 {
      %s2 = arith.addi %s, %s : i64
      %k = func.call @ld32(%set, %s2) : (!llvm.ptr, i64) -> i64
      %empty = arith.cmpi eq, %k, %c0 : i64
      %hit = arith.cmpi eq, %k, %key : i64
      %stop = arith.ori %empty, %hit : i1
      %more = arith.xori %stop, %true_c : i1
      scf.condition(%more) %s : i64
    } do {
    ^bb0(%s: i64):
      %s1 = arith.addi %s, %c1 : i64
      %sw = arith.andi %s1, %c1023 : i64
      scf.yield %sw : i64
    }
    return %slot : i64
  }

  // Adds colour c to set as index cnt when new: (index, cnt after).
  func.func private @set_add(%set: !llvm.ptr, %c: i64, %cnt: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %slot = func.call @slot_of(%set, %c) : (!llvm.ptr, i64) -> i64
    %s2 = arith.addi %slot, %slot : i64
    %s3 = arith.addi %s2, %c1 : i64
    %k = func.call @ld32(%set, %s2) : (!llvm.ptr, i64) -> i64
    %new = arith.cmpi eq, %k, %c0 : i64
    %r:2 = scf.if %new -> (i64, i64) {
      %key = arith.addi %c, %c1 : i64
      func.call @st32(%set, %s2, %key) : (!llvm.ptr, i64, i64) -> ()
      func.call @st32(%set, %s3, %cnt) : (!llvm.ptr, i64, i64) -> ()
      %n1 = arith.addi %cnt, %c1 : i64
      scf.yield %cnt, %n1 : i64, i64
    } else {
      %pi = func.call @ld32(%set, %s3) : (!llvm.ptr, i64) -> i64
      scf.yield %pi, %cnt : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // The distinct opaque colours of px[lo, hi) in order of first appearance
  // into list (u32[256]); their count, or -1 past limit.
  func.func private @chunk_colours(%px: !llvm.ptr, %lo: i64, %hi: i64, %set: !llvm.ptr, %list: !llvm.ptr, %limit: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %c8192 = arith.constant 8192 : i64
    %cm1 = arith.constant -1 : i64
    %rgbm = arith.constant 16777215 : i64
    %z8 = arith.constant 0 : i8
    %u = llvm.call @memset(%set, %z8, %c8192) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %r:2 = scf.while (%i = %lo, %cnt = %c0) : (i64, i64) -> (i64, i64) {
      %in = arith.cmpi ult, %i, %hi : i64
      %ok = arith.cmpi sge, %cnt, %c0 : i64
      %go = arith.andi %in, %ok : i1
      scf.condition(%go) %i, %cnt : i64, i64
    } do {
    ^bb0(%i: i64, %cnt: i64):
      %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
      %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
      %tr = arith.cmpi ult, %a, %c128 : i64
      %ncnt = scf.if %tr -> (i64) {
        scf.yield %cnt : i64
      } else {
        %c = arith.andi %v, %rgbm : i64
        %slot = func.call @slot_of(%set, %c) : (!llvm.ptr, i64) -> i64
        %s2 = arith.addi %slot, %slot : i64
        %k = func.call @ld32(%set, %s2) : (!llvm.ptr, i64) -> i64
        %new = arith.cmpi eq, %k, %c0 : i64
        %res = scf.if %new -> (i64) {
          %full = arith.cmpi eq, %cnt, %limit : i64
          %res2 = scf.if %full -> (i64) {
            scf.yield %cm1 : i64
          } else {
            %key = arith.addi %c, %c1 : i64
            func.call @st32(%set, %s2, %key) : (!llvm.ptr, i64, i64) -> ()
            func.call @st32(%list, %cnt, %c) : (!llvm.ptr, i64, i64) -> ()
            %c1n = arith.addi %cnt, %c1 : i64
            scf.yield %c1n : i64
          }
          scf.yield %res2 : i64
        } else {
          scf.yield %cnt : i64
        }
        scf.yield %res : i64
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %ncnt : i64, i64
    }
    return %r#1 : i64
  }

  // Indices of px[lo, hi): opaque pixels through the read-only set,
  // transparent ones ncol.
  func.func private @map_exact(%idx: !llvm.ptr, %px: !llvm.ptr, %lo: i64, %hi: i64, %set: !llvm.ptr, %ncol: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %rgbm = arith.constant 16777215 : i64
    scf.for %i = %lo to %hi step %c1 : i64 {
      %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
      %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
      %tr = arith.cmpi ult, %a, %c128 : i64
      %ix = scf.if %tr -> (i64) {
        scf.yield %ncol : i64
      } else {
        %c = arith.andi %v, %rgbm : i64
        %slot = func.call @slot_of(%set, %c) : (!llvm.ptr, i64) -> i64
        %s2 = arith.addi %slot, %slot : i64
        %s3 = arith.addi %s2, %c1 : i64
        %pi = func.call @ld32(%set, %s3) : (!llvm.ptr, i64) -> i64
        scf.yield %pi : i64
      }
      func.call @st8(%idx, %i, %ix) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Opaque colours of px into pal / idx when there are at most 256 - anyt;
  // returns 1 then (ncol and trans set), 0 when there are more, or -ENOMEM.
  func.func private @exact(%e: !llvm.ptr, %px: !llvm.ptr, %n: i64, %anyt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %per = arith.constant 9216 : i64
    %c8192 = arith.constant 8192 : i64
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %limit = arith.subi %c256, %anyt : i64
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    // Per chunk: its set (8 KiB) and colour list (1 KiB); counts; then the
    // merged set.
    %sb = arith.muli %nch, %per : i64
    %sets = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %cb = arith.shli %nch, %c3 : i64
    %cnts = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %gset = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
    %b0 = llvm.icmp "eq" %sets, %null : !llvm.ptr
    %b1 = llvm.icmp "eq" %cnts, %null : !llvm.ptr
    %b2 = llvm.icmp "eq" %gset, %null : !llvm.ptr
    %b01 = arith.ori %b0, %b1 : i1
    %oom = arith.ori %b01, %b2 : i1
    cf.cond_br %oom, ^free(%enomem : i64), ^collect
  ^collect:
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      %so = arith.muli %k, %per : i64
      %set = llvm.getelementptr %sets[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %list = llvm.getelementptr %set[%c8192] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cnt = func.call @chunk_colours(%px, %lo, %hi, %set, %list, %limit) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %cp = llvm.getelementptr %cnts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cnt, %cp : i64, !llvm.ptr
      work.parallel_yield
    }
    // Merge in chunk order: the image's order of first appearance.
    %u = llvm.call @memset(%gset, %z8, %c8192) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %total = scf.for %k = %c0 to %nch step %c1 iter_args(%t = %c0) -> (i64) : i64 {
      %ok = arith.cmpi sge, %t, %c0 : i64
      %cp = llvm.getelementptr %cnts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cnt = llvm.load %cp : !llvm.ptr -> i64
      %over = arith.cmpi slt, %cnt, %c0 : i64
      %go = arith.andi %ok, %over : i1
      %stop = arith.cmpi slt, %t, %c0 : i64
      %t2 = scf.if %stop -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %t3 = scf.if %over -> (i64) {
          scf.yield %cm1 : i64
        } else {
          %so = arith.muli %k, %per : i64
          %set = llvm.getelementptr %sets[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %list = llvm.getelementptr %set[%c8192] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %t4 = scf.for %j = %c0 to %cnt step %c1 iter_args(%tt = %t) -> (i64) : i64 {
            %live = arith.cmpi sge, %tt, %c0 : i64
            %tn = scf.if %live -> (i64) {
              %c = func.call @ld32(%list, %j) : (!llvm.ptr, i64) -> i64
              %slot = func.call @slot_of(%gset, %c) : (!llvm.ptr, i64) -> i64
              %s2 = arith.addi %slot, %slot : i64
              %kk = func.call @ld32(%gset, %s2) : (!llvm.ptr, i64) -> i64
              %new = arith.cmpi eq, %kk, %c0 : i64
              %full = arith.cmpi eq, %tt, %limit : i64
              %bad = arith.andi %new, %full : i1
              %t5 = scf.if %bad -> (i64) {
                scf.yield %cm1 : i64
              } else {
                %r:2 = func.call @set_add(%gset, %c, %tt) : (!llvm.ptr, i64, i64) -> (i64, i64)
                scf.if %new {
                  %c32 = arith.trunci %c : i64 to i32
                  layout.store %c32, %e, @gif_enc::@pal[%tt] : i32, !llvm.ptr
                }
                scf.yield %r#1 : i64
              }
              scf.yield %t5 : i64
            } else {
              scf.yield %tt : i64
            }
            scf.yield %tn : i64
          }
          scf.yield %t4 : i64
        }
        scf.yield %t3 : i64
      }
      scf.yield %t2 : i64
    }
    %fits = arith.cmpi sge, %total, %c0 : i64
    cf.cond_br %fits, ^map, ^free(%c0 : i64)
  ^map:
    func.call @set_trans(%e, %total, %anyt) : (!llvm.ptr, i64, i64) -> ()
    %idx = layout.load %e, @gif_enc::@idx : !llvm.ptr -> !llvm.ptr
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      func.call @map_exact(%idx, %px, %lo, %hi, %gset, %total) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    cf.br ^free(%c1 : i64)
  ^free(%r: i64):
    llvm.call @free(%sets) : (!llvm.ptr) -> ()
    llvm.call @free(%cnts) : (!llvm.ptr) -> ()
    llvm.call @free(%gset) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // ncol colours; when any pixel is transparent, index ncol is the
  // transparent entry (black).
  func.func private @set_trans(%e: !llvm.ptr, %ncol: i64, %anyt: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    layout.store %ncol, %e, @gif_enc::@ncol : i64, !llvm.ptr
    %has = arith.cmpi ne, %anyt, %c0 : i64
    %t = arith.select %has, %ncol, %cm1 : i64
    layout.store %t, %e, @gif_enc::@trans : i64, !llvm.ptr
    scf.if %has {
      %zero32 = arith.constant 0 : i32
      layout.store %zero32, %e, @gif_enc::@pal[%ncol] : i32, !llvm.ptr
    }
    return
  }

  // Transparent pixels get index ncol (64 Ki-pixel chunks in parallel).
  func.func private @mark_trans(%e: !llvm.ptr, %px: !llvm.ptr, %n: i64, %ncol: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %idx = layout.load %e, @gif_enc::@idx : !llvm.ptr -> !llvm.ptr
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      scf.for %i = %lo to %hi step %c1 : i64 {
        %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
        %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
        %tr = arith.cmpi ult, %a, %c128 : i64
        scf.if %tr {
          func.call @st8(%idx, %i, %ncol) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      work.parallel_yield
    }
    return
  }

  // ---- Wu quantiser -------------------------------------------------------

  // Moment arrays are i64[33^3] at m + k * 35937: k = 0 weight, 1 r, 2 g,
  // 3 b, 4 r^2 + g^2 + b^2.  Cubes are 6 x i64 {r0, r1, g0, g1, b0, b1}
  // (exclusive lower, inclusive upper cell bounds).
  func.func private @at3(%r: i64, %g: i64, %b: i64) -> i64 {
    %c33 = arith.constant 33 : i64
    %c1089 = arith.constant 1089 : i64
    %a = arith.muli %r, %c1089 : i64
    %bb = arith.muli %g, %c33 : i64
    %s = arith.addi %a, %bb : i64
    %i = arith.addi %s, %b : i64
    return %i : i64
  }
  func.func private @mom(%m: !llvm.ptr, %k: i64, %r: i64, %g: i64, %b: i64) -> i64 {
    %c35937 = arith.constant 35937 : i64
    %base = arith.muli %k, %c35937 : i64
    %i = func.call @at3(%r, %g, %b) : (i64, i64, i64) -> i64
    %j = arith.addi %base, %i : i64
    %v = func.call @ld64(%m, %j) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  // Moment k summed over the box (r0, r1] x (g0, g1] x (b0, b1].
  func.func private @vol(%m: !llvm.ptr, %k: i64, %r0: i64, %r1: i64, %g0: i64, %g1: i64, %b0: i64, %b1: i64) -> i64 {
    %a = func.call @mom(%m, %k, %r1, %g1, %b1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %b = func.call @mom(%m, %k, %r1, %g1, %b0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %c = func.call @mom(%m, %k, %r1, %g0, %b1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %d = func.call @mom(%m, %k, %r1, %g0, %b0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e = func.call @mom(%m, %k, %r0, %g1, %b1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %f = func.call @mom(%m, %k, %r0, %g1, %b0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %g = func.call @mom(%m, %k, %r0, %g0, %b1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %h = func.call @mom(%m, %k, %r0, %g0, %b0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %s1 = arith.subi %a, %b : i64
    %s2 = arith.subi %s1, %c : i64
    %s3 = arith.addi %s2, %d : i64
    %s4 = arith.subi %s3, %e : i64
    %s5 = arith.addi %s4, %f : i64
    %s6 = arith.addi %s5, %g : i64
    %s7 = arith.subi %s6, %h : i64
    return %s7 : i64
  }
  // Moment k over cube, with the upper bound of axis dir (0 r, 1 g, 2 b)
  // replaced by pos.
  func.func private @vol_cut(%m: !llvm.ptr, %k: i64, %cube: !llvm.ptr, %dir: i64, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %r0 = func.call @ld64(%cube, %c0) : (!llvm.ptr, i64) -> i64
    %r1a = func.call @ld64(%cube, %c1) : (!llvm.ptr, i64) -> i64
    %g0 = func.call @ld64(%cube, %c2) : (!llvm.ptr, i64) -> i64
    %g1a = func.call @ld64(%cube, %c3) : (!llvm.ptr, i64) -> i64
    %b0 = func.call @ld64(%cube, %c4) : (!llvm.ptr, i64) -> i64
    %b1a = func.call @ld64(%cube, %c5) : (!llvm.ptr, i64) -> i64
    %dr = arith.cmpi eq, %dir, %c0 : i64
    %dg = arith.cmpi eq, %dir, %c1 : i64
    %db = arith.cmpi eq, %dir, %c2 : i64
    %r1 = arith.select %dr, %pos, %r1a : i64
    %g1 = arith.select %dg, %pos, %g1a : i64
    %b1 = arith.select %db, %pos, %b1a : i64
    %v = func.call @vol(%m, %k, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %v : i64
  }
  // (r^2 + g^2 + b^2) / w as f64 (0 for w = 0).
  func.func private @sq_over(%r: i64, %g: i64, %b: i64, %w: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %z = arith.constant 0.0 : f64
    %rf = arith.sitofp %r : i64 to f64
    %gf = arith.sitofp %g : i64 to f64
    %bf = arith.sitofp %b : i64 to f64
    %wf = arith.sitofp %w : i64 to f64
    %r2 = arith.mulf %rf, %rf : f64
    %g2 = arith.mulf %gf, %gf : f64
    %b2 = arith.mulf %bf, %bf : f64
    %s0 = arith.addf %r2, %g2 : f64
    %s = arith.addf %s0, %b2 : f64
    %q = arith.divf %s, %wf : f64
    %zw = arith.cmpi eq, %w, %c0 : i64
    %res = arith.select %zw, %z, %q : f64
    return %res : f64
  }
  // Variance (sum of squared deviations) of the colours in cube.
  func.func private @variance(%m: !llvm.ptr, %cube: !llvm.ptr) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %r0 = func.call @ld64(%cube, %c0) : (!llvm.ptr, i64) -> i64
    %r1 = func.call @ld64(%cube, %c1) : (!llvm.ptr, i64) -> i64
    %g0 = func.call @ld64(%cube, %c2) : (!llvm.ptr, i64) -> i64
    %g1 = func.call @ld64(%cube, %c3) : (!llvm.ptr, i64) -> i64
    %b0 = func.call @ld64(%cube, %c4) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @ld64(%cube, %c5) : (!llvm.ptr, i64) -> i64
    %w = func.call @vol(%m, %c0, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %r = func.call @vol(%m, %c1, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %g = func.call @vol(%m, %c2, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %b = func.call @vol(%m, %c3, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %x = func.call @vol(%m, %c4, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %xf = arith.sitofp %x : i64 to f64
    %q = func.call @sq_over(%r, %g, %b, %w) : (i64, i64, i64, i64) -> f64
    %v = arith.subf %xf, %q : f64
    return %v : f64
  }
  // Best cut of cube along dir: (sum of the halves' (moment^2 / weight),
  // cut position; -1 when no position splits it into two non-empty halves).
  func.func private @maximize(%m: !llvm.ptr, %cube: !llvm.ptr, %dir: i64, %wr: i64, %wg: i64, %wb: i64, %ww: i64) -> (f64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %z = arith.constant 0.0 : f64
    %d2 = arith.muli %dir, %c2 : i64
    %d21 = arith.addi %d2, %c1 : i64
    %lo = func.call @ld64(%cube, %d2) : (!llvm.ptr, i64) -> i64
    %hi = func.call @ld64(%cube, %d21) : (!llvm.ptr, i64) -> i64
    %first = arith.addi %lo, %c1 : i64
    %r:2 = scf.for %i = %first to %hi step %c1 iter_args(%best = %z, %cut = %cm1) -> (f64, i64) : i64 {
      %hw = func.call @vol_cut(%m, %c0, %cube, %dir, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %rw = arith.subi %ww, %hw : i64
      %hz = arith.cmpi eq, %hw, %c0 : i64
      %rz = arith.cmpi eq, %rw, %c0 : i64
      %skip = arith.ori %hz, %rz : i1
      %res:2 = scf.if %skip -> (f64, i64) {
        scf.yield %best, %cut : f64, i64
      } else {
        %hr = func.call @vol_cut(%m, %c1, %cube, %dir, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %hg = func.call @vol_cut(%m, %c2, %cube, %dir, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %hb = func.call @vol_cut(%m, %c3, %cube, %dir, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %rr = arith.subi %wr, %hr : i64
        %rg = arith.subi %wg, %hg : i64
        %rb = arith.subi %wb, %hb : i64
        %t1 = func.call @sq_over(%hr, %hg, %hb, %hw) : (i64, i64, i64, i64) -> f64
        %t2 = func.call @sq_over(%rr, %rg, %rb, %rw) : (i64, i64, i64, i64) -> f64
        %t = arith.addf %t1, %t2 : f64
        %gt = arith.cmpf ogt, %t, %best : f64
        %nb = arith.select %gt, %t, %best : f64
        %nc = arith.select %gt, %i, %cut : i64
        scf.yield %nb, %nc : f64, i64
      }
      scf.yield %res#0, %res#1 : f64, i64
    }
    return %r#0, %r#1 : f64, i64
  }
  // Splits set1 into set1 and set2 along the best axis; 1, or 0 when it
  // cannot be split.
  func.func private @cut(%m: !llvm.ptr, %set1: !llvm.ptr, %set2: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %r0 = func.call @ld64(%set1, %c0) : (!llvm.ptr, i64) -> i64
    %r1 = func.call @ld64(%set1, %c1) : (!llvm.ptr, i64) -> i64
    %g0 = func.call @ld64(%set1, %c2) : (!llvm.ptr, i64) -> i64
    %g1 = func.call @ld64(%set1, %c3) : (!llvm.ptr, i64) -> i64
    %b0 = func.call @ld64(%set1, %c4) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @ld64(%set1, %c5) : (!llvm.ptr, i64) -> i64
    %ww = func.call @vol(%m, %c0, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %wr = func.call @vol(%m, %c1, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %wg = func.call @vol(%m, %c2, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %wb = func.call @vol(%m, %c3, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %mr:2 = func.call @maximize(%m, %set1, %c0, %wr, %wg, %wb, %ww) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> (f64, i64)
    %mg:2 = func.call @maximize(%m, %set1, %c1, %wr, %wg, %wb, %ww) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> (f64, i64)
    %mb:2 = func.call @maximize(%m, %set1, %c2, %wr, %wg, %wb, %ww) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> (f64, i64)
    %rg = arith.cmpf oge, %mr#0, %mg#0 : f64
    %rb = arith.cmpf oge, %mr#0, %mb#0 : f64
    %isr = arith.andi %rg, %rb : i1
    %gb = arith.cmpf oge, %mg#0, %mb#0 : f64
    %dgb = arith.select %gb, %c1, %c2 : i64
    %dir = arith.select %isr, %c0, %dgb : i64
    %cgb = arith.select %gb, %mg#1, %mb#1 : i64
    %pos = arith.select %isr, %mr#1, %cgb : i64
    %none = arith.cmpi slt, %pos, %c0 : i64
    %res = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      scf.for %k = %c0 to %c6 step %c1 : i64 {
        %v = func.call @ld64(%set1, %k) : (!llvm.ptr, i64) -> i64
        func.call @st64(%set2, %k, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      %d2 = arith.muli %dir, %c2 : i64
      %d21 = arith.addi %d2, %c1 : i64
      func.call @st64(%set1, %d21, %pos) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%set2, %d2, %pos) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c1 : i64
    }
    return %res : i64
  }
  // Running sums of moment k over r, g, b (Wu's M3d).
  func.func private @cumulate(%m: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c33 = arith.constant 33 : i64
    %c264 = arith.constant 264 : i64
    %c1089 = arith.constant 1089 : i64
    %c35937 = arith.constant 35937 : i64
    %z8 = arith.constant 0 : i8
    %base = arith.muli %k, %c35937 : i64
    %area = llvm.alloca %c33 x i64 : (i64) -> !llvm.ptr
    scf.for %r = %c1 to %c33 step %c1 : i64 {
      %u = llvm.call @memset(%area, %z8, %c264) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      scf.for %g = %c1 to %c33 step %c1 : i64 {
        %l = scf.for %b = %c1 to %c33 step %c1 iter_args(%line = %c0) -> (i64) : i64 {
          %i0 = func.call @at3(%r, %g, %b) : (i64, i64, i64) -> i64
          %i = arith.addi %base, %i0 : i64
          %v = func.call @ld64(%m, %i) : (!llvm.ptr, i64) -> i64
          %line1 = arith.addi %line, %v : i64
          func.call @add64(%area, %b, %line1) : (!llvm.ptr, i64, i64) -> ()
          %ar = func.call @ld64(%area, %b) : (!llvm.ptr, i64) -> i64
          %ip = arith.subi %i, %c1089 : i64
          %pv = func.call @ld64(%m, %ip) : (!llvm.ptr, i64) -> i64
          %nv = arith.addi %pv, %ar : i64
          func.call @st64(%m, %i, %nv) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %line1 : i64
        }
      }
    }
    return
  }
  // Adds the opaque pixels px[lo, hi) to the moment arrays m (not yet
  // cumulated).
  func.func private @hist_range(%m: !llvm.ptr, %px: !llvm.ptr, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c128 = arith.constant 128 : i64
    %c35937 = arith.constant 35937 : i64
    %base1 = arith.muli %c35937, %c1 : i64
    %base2 = arith.muli %c35937, %c2 : i64
    %base3 = arith.muli %c35937, %c3 : i64
    %base4 = arith.muli %c35937, %c4 : i64
    scf.for %i = %lo to %hi step %c1 : i64 {
      %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
      %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
      %op = arith.cmpi uge, %a, %c128 : i64
      scf.if %op {
        %r = func.call @chan(%v, %c2) : (i64, i64) -> i64
        %g = func.call @chan(%v, %c1) : (i64, i64) -> i64
        %b = func.call @chan(%v, %c0) : (i64, i64) -> i64
        %r5 = arith.shrui %r, %c3 : i64
        %g5 = arith.shrui %g, %c3 : i64
        %b5 = arith.shrui %b, %c3 : i64
        %ri = arith.addi %r5, %c1 : i64
        %gi = arith.addi %g5, %c1 : i64
        %bi = arith.addi %b5, %c1 : i64
        %at = func.call @at3(%ri, %gi, %bi) : (i64, i64, i64) -> i64
        func.call @add64(%m, %at, %c1) : (!llvm.ptr, i64, i64) -> ()
        %a1 = arith.addi %at, %base1 : i64
        func.call @add64(%m, %a1, %r) : (!llvm.ptr, i64, i64) -> ()
        %a2 = arith.addi %at, %base2 : i64
        func.call @add64(%m, %a2, %g) : (!llvm.ptr, i64, i64) -> ()
        %a3 = arith.addi %at, %base3 : i64
        func.call @add64(%m, %a3, %b) : (!llvm.ptr, i64, i64) -> ()
        %rr = arith.muli %r, %r : i64
        %gg = arith.muli %g, %g : i64
        %bb = arith.muli %b, %b : i64
        %s0 = arith.addi %rr, %gg : i64
        %s = arith.addi %s0, %bb : i64
        %a4 = arith.addi %at, %base4 : i64
        func.call @add64(%m, %a4, %s) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Histogram of the n pixels into the zeroed moment arrays m: one part of
  // the pixels per task (at most 8, at least 128 Ki pixels each; one part
  // runs inline), each into its own zeroed moment arrays, then the parts
  // summed into m word-parallel.  The sums are exact integers, so m equals
  // the serial histogram.  0 or -ENOMEM.
  func.func private @histogram(%m: !llvm.ptr, %px: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %part = arith.constant 131072 : i64
    %words = arith.constant 179685 : i64
    %mbytes = arith.constant 1437480 : i64
    %wchunk = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %n1 = arith.addi %n, %part : i64
    %n2 = arith.subi %n1, %c1 : i64
    %p0 = arith.divui %n2, %part : i64
    %p1 = arith.minui %p0, %c8 : i64
    %parts = arith.maxui %p1, %c1 : i64
    %one = arith.cmpi eq, %parts, %c1 : i64
    cf.cond_br %one, ^inline, ^alloc
  ^inline:
    func.call @hist_range(%m, %px, %c0, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^alloc:
    // ext[p] for p >= 1 (ext[0] = m).
    %eb = arith.shli %parts, %c3 : i64
    %ext = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
    %noext = llvm.icmp "eq" %ext, %null : !llvm.ptr
    cf.cond_br %noext, ^ret(%enomem : i64), ^arrays
  ^arrays:
    %m0p = llvm.getelementptr %ext[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %m, %m0p : !llvm.ptr, !llvm.ptr
    %got = scf.for %p = %c1 to %parts step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %a = llvm.call @alloc(%mbytes) : (i64) -> !llvm.ptr
      %pp = llvm.getelementptr %ext[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %a, %pp : !llvm.ptr, !llvm.ptr
      %bad = llvm.icmp "eq" %a, %null : !llvm.ptr
      %z = arith.select %bad, %c0, %ok : i64
      scf.yield %z : i64
    }
    %allok = arith.cmpi ne, %got, %c0 : i64
    cf.cond_br %allok, ^count, ^release(%enomem : i64)
  ^count:
    work.parallel_for %c0 to %parts grain %c1 {
    ^bb0(%p: i64):
      %pp = llvm.getelementptr %ext[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %dst = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %first = arith.cmpi eq, %p, %c0 : i64
      scf.if %first {
      } else {
        %u = llvm.call @memset(%dst, %z8, %mbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      }
      %lo0 = arith.muli %p, %n : i64
      %lo = arith.divui %lo0, %parts : i64
      %p1n = arith.addi %p, %c1 : i64
      %hi0 = arith.muli %p1n, %n : i64
      %hi = arith.divui %hi0, %parts : i64
      func.call @hist_range(%dst, %px, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    %wc1 = arith.subi %wchunk, %c1 : i64
    %w1 = arith.addi %words, %wc1 : i64
    %nwc = arith.divui %w1, %wchunk : i64
    work.parallel_for %c0 to %nwc {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %wchunk : i64
      %hi0 = arith.addi %lo, %wchunk : i64
      %hi = arith.minui %hi0, %words : i64
      scf.for %p = %c1 to %parts step %c1 : i64 {
        %pp = llvm.getelementptr %ext[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %src = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        scf.for %i = %lo to %hi step %c1 : i64 {
          %v = func.call @ld64(%src, %i) : (!llvm.ptr, i64) -> i64
          func.call @add64(%m, %i, %v) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      work.parallel_yield
    }
    cf.br ^release(%c0 : i64)
  ^release(%rr: i64):
    scf.for %p = %c1 to %parts step %c1 : i64 {
      %pp = llvm.getelementptr %ext[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %a = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%a) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%ext) : (!llvm.ptr) -> ()
    cf.br ^ret(%rr : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Wu palette of at most maxc colours for the opaque pixels of px into
  // pal; returns the colour count, or -ENOMEM.
  func.func private @wu(%e: !llvm.ptr, %px: !llvm.ptr, %n: i64, %maxc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c128 = arith.constant 128 : i64
    %c35937 = arith.constant 35937 : i64
    %c255 = arith.constant 255 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %z = arith.constant 0.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %cells = arith.muli %c35937, %c5 : i64
    %mbytes = arith.muli %cells, %c8 : i64
    %m = llvm.call @alloc(%mbytes) : (i64) -> !llvm.ptr
    %cb = arith.muli %maxc, %c48 : i64
    %cubes = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %vb = arith.muli %maxc, %c8 : i64
    %vv = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %m, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %cubes, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %vv, %null : !llvm.ptr
    %o0 = arith.ori %n0, %n1 : i1
    %oom0 = arith.ori %o0, %n2 : i1
    %hr = scf.if %oom0 -> (i64) {
      scf.yield %enomem : i64
    } else {
      %u = llvm.call @memset(%m, %z8, %mbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %h = func.call @histogram(%m, %px, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %h : i64
    }
    %oom = arith.cmpi ne, %hr, %c0 : i64
    %res = scf.if %oom -> (i64) {
      scf.yield %hr : i64
    } else {
      // The five moments' running sums are independent.
      work.parallel_for %c0 to %c5 grain %c1 {
      ^bb0(%k: i64):
        func.call @cumulate(%m, %k) : (!llvm.ptr, i64) -> ()
        work.parallel_yield
      }
      // Cube 0 is the whole space.
      func.call @st64(%cubes, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%cubes, %c1, %c32) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%cubes, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%cubes, %c3, %c32) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%cubes, %c4, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st64(%cubes, %c5, %c32) : (!llvm.ptr, i64, i64) -> ()
      // Cut the box of largest variance until maxc boxes or none splits.
      %k:3 = scf.while (%i = %c1, %next = %c0, %go = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ult, %i, %maxc : i64
        %on = arith.cmpi ne, %go, %c0 : i64
        %c = arith.andi %more, %on : i1
        scf.condition(%c) %i, %next, %go : i64, i64, i64
      } do {
      ^bb0(%i: i64, %next: i64, %go: i64):
        %n6 = arith.muli %next, %c6 : i64
        %i6 = arith.muli %i, %c6 : i64
        %s1 = llvm.getelementptr %cubes[%n6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s2 = llvm.getelementptr %cubes[%i6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ok = func.call @cut(%m, %s1, %s2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %split = arith.cmpi ne, %ok, %c0 : i64
        %v1 = func.call @variance(%m, %s1) : (!llvm.ptr, !llvm.ptr) -> f64
        %v2 = func.call @variance(%m, %s2) : (!llvm.ptr, !llvm.ptr) -> f64
        %v1s = arith.select %split, %v1, %z : f64
        %nvv = llvm.getelementptr %vv[%next] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %v1s, %nvv : f64, !llvm.ptr
        %ivv = llvm.getelementptr %vv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        scf.if %split {
          llvm.store %v2, %ivv : f64, !llvm.ptr
        }
        %i1 = arith.addi %i, %c1 : i64
        %ni = arith.select %split, %i1, %i : i64
        // Next box: the largest variance among boxes [0, ni).
        %bst:2 = scf.for %j = %c0 to %ni step %c1 iter_args(%bv = %z, %bj = %c0) -> (f64, i64) : i64 {
          %pj = llvm.getelementptr %vv[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f64
          %vj = llvm.load %pj : !llvm.ptr -> f64
          %gt = arith.cmpf ogt, %vj, %bv : f64
          %nbv = arith.select %gt, %vj, %bv : f64
          %nbj = arith.select %gt, %j, %bj : i64
          scf.yield %nbv, %nbj : f64, i64
        }
        %pos = arith.cmpf ogt, %bst#0, %z : f64
        %ngo = arith.extui %pos : i1 to i64
        scf.yield %ni, %bst#1, %ngo : i64, i64, i64
      }
      %count = arith.addi %k#0, %c0 : i64
      // Box means.
      %used = scf.for %j = %c0 to %count step %c1 iter_args(%u2 = %c0) -> (i64) : i64 {
        %j6 = arith.muli %j, %c6 : i64
        %cube = llvm.getelementptr %cubes[%j6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r0 = func.call @ld64(%cube, %c0) : (!llvm.ptr, i64) -> i64
        %r1 = func.call @ld64(%cube, %c1) : (!llvm.ptr, i64) -> i64
        %g0 = func.call @ld64(%cube, %c2) : (!llvm.ptr, i64) -> i64
        %g1 = func.call @ld64(%cube, %c3) : (!llvm.ptr, i64) -> i64
        %b0 = func.call @ld64(%cube, %c4) : (!llvm.ptr, i64) -> i64
        %b1 = func.call @ld64(%cube, %c5) : (!llvm.ptr, i64) -> i64
        %w = func.call @vol(%m, %c0, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
        %has = arith.cmpi ne, %w, %c0 : i64
        %nu = scf.if %has -> (i64) {
          %sr = func.call @vol(%m, %c1, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
          %sg = func.call @vol(%m, %c2, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
          %sb = func.call @vol(%m, %c3, %r0, %r1, %g0, %g1, %b0, %b1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
          %hw = arith.shrui %w, %c1 : i64
          %sr1 = arith.addi %sr, %hw : i64
          %sg1 = arith.addi %sg, %hw : i64
          %sb1 = arith.addi %sb, %hw : i64
          %mr = arith.divui %sr1, %w : i64
          %mg = arith.divui %sg1, %w : i64
          %mb = arith.divui %sb1, %w : i64
          %rs = arith.shli %mr, %c16 : i64
          %gs = arith.shli %mg, %c8 : i64
          %rg = arith.ori %rs, %gs : i64
          %col = arith.ori %rg, %mb : i64
          %c32b = arith.trunci %col : i64 to i32
          layout.store %c32b, %e, @gif_enc::@pal[%u2] : i32, !llvm.ptr
          %u3 = arith.addi %u2, %c1 : i64
          scf.yield %u3 : i64
        } else {
          scf.yield %u2 : i64
        }
        scf.yield %nu : i64
      }
      scf.yield %used : i64
    }
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%cubes) : (!llvm.ptr) -> ()
    llvm.call @free(%vv) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // ---- pixel mapping ------------------------------------------------------

  // Palette entry among the first ncol nearest to (r, g, b).
  func.func private @nearest(%e: !llvm.ptr, %ncol: i64, %r: i64, %g: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %pal = layout.addr %e, @gif_enc::@pal[%c0] : !llvm.ptr
    %res:2 = scf.for %i = %c0 to %ncol step %c1 iter_args(%bd = %inf, %bi = %c0) -> (i64, i64) : i64 {
      %p = func.call @ld32(%pal, %i) : (!llvm.ptr, i64) -> i64
      %pr = func.call @chan(%p, %c2) : (i64, i64) -> i64
      %pg = func.call @chan(%p, %c1) : (i64, i64) -> i64
      %pb = func.call @chan(%p, %c0) : (i64, i64) -> i64
      %dr = arith.subi %pr, %r : i64
      %dg = arith.subi %pg, %g : i64
      %db = arith.subi %pb, %b : i64
      %r2 = arith.muli %dr, %dr : i64
      %g2 = arith.muli %dg, %dg : i64
      %b2 = arith.muli %db, %db : i64
      %s0 = arith.addi %r2, %g2 : i64
      %d = arith.addi %s0, %b2 : i64
      %lt = arith.cmpi ult, %d, %bd : i64
      %nd = arith.select %lt, %d, %bd : i64
      %ni = arith.select %lt, %i, %bi : i64
      scf.yield %nd, %ni : i64, i64
    }
    return %res#1 : i64
  }
  // Nearest entries for opaque pixels through a table of 6-bit cells
  // (2^18 cells; a cell maps to the entry nearest its centre), built in
  // parallel in three passes: the cells the pixels use are marked (64
  // Ki-pixel chunks), the marked cells' nearest entries computed (4 Ki-cell
  // chunks), and every pixel looked up (64 Ki-pixel chunks).  The table
  // entries are what the serial lazy cache would hold, so the indices are
  // the same.  0 or -ENOMEM.
  func.func private @cell_of(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %r = func.call @chan(%v, %c2) : (i64, i64) -> i64
    %g = func.call @chan(%v, %c1) : (i64, i64) -> i64
    %b = func.call @chan(%v, %c0) : (i64, i64) -> i64
    %r6 = arith.shrui %r, %c2 : i64
    %g6 = arith.shrui %g, %c2 : i64
    %b6 = arith.shrui %b, %c2 : i64
    %rs = arith.shli %r6, %c12 : i64
    %gs = arith.shli %g6, %c6 : i64
    %k0 = arith.ori %rs, %gs : i64
    %key = arith.ori %k0, %b6 : i64
    return %key : i64
  }
  func.func private @map_plain(%e: !llvm.ptr, %px: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c63 = arith.constant 63 : i64
    %c128 = arith.constant 128 : i64
    %cells = arith.constant 262144 : i64
    %cchunk = arith.constant 4096 : i64
    %ncc = arith.constant 64 : i64
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %enomem = arith.constant -12 : i64
    %one8 = arith.constant 1 : i8
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %ncol = layout.load %e, @gif_enc::@ncol : !llvm.ptr -> i64
    %idx = layout.load %e, @gif_enc::@idx : !llvm.ptr -> !llvm.ptr
    %mark = llvm.call @alloc(%cells) : (i64) -> !llvm.ptr
    %table = llvm.call @alloc(%cells) : (i64) -> !llvm.ptr
    %b0 = llvm.icmp "eq" %mark, %null : !llvm.ptr
    %b1 = llvm.icmp "eq" %table, %null : !llvm.ptr
    %oom = arith.ori %b0, %b1 : i1
    cf.cond_br %oom, ^free(%enomem : i64), ^run
  ^run:
    %u = llvm.call @memset(%mark, %z8, %cells) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      scf.for %i = %lo to %hi step %c1 : i64 {
        %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
        %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
        %op = arith.cmpi uge, %a, %c128 : i64
        scf.if %op {
          %key = func.call @cell_of(%v) : (i64) -> i64
          %mp = llvm.getelementptr %mark[%key] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %one8, %mp atomic monotonic {alignment = 1 : i64} : i8, !llvm.ptr
        }
      }
      work.parallel_yield
    }
    work.parallel_for %c0 to %ncc {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %cchunk : i64
      %hi = arith.addi %lo, %cchunk : i64
      scf.for %key = %lo to %hi step %c1 : i64 {
        %mp = llvm.getelementptr %mark[%key] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.load %mp atomic monotonic {alignment = 1 : i64} : !llvm.ptr -> i8
        %used = arith.cmpi ne, %m, %z8 : i8
        scf.if %used {
          // Nearest to the cell centre.
          %r6 = arith.shrui %key, %c12 : i64
          %g60 = arith.shrui %key, %c6 : i64
          %g6 = arith.andi %g60, %c63 : i64
          %b6 = arith.andi %key, %c63 : i64
          %rc0 = arith.shli %r6, %c2 : i64
          %gc0 = arith.shli %g6, %c2 : i64
          %bc0 = arith.shli %b6, %c2 : i64
          %rc = arith.ori %rc0, %c2 : i64
          %gc = arith.ori %gc0, %c2 : i64
          %bc = arith.ori %bc0, %c2 : i64
          %j = func.call @nearest(%e, %ncol, %rc, %gc, %bc) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          func.call @st8(%table, %key, %j) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      work.parallel_yield
    }
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      scf.for %i = %lo to %hi step %c1 : i64 {
        %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
        %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
        %op = arith.cmpi uge, %a, %c128 : i64
        scf.if %op {
          %key = func.call @cell_of(%v) : (i64) -> i64
          %j = func.call @ld8(%table, %key) : (!llvm.ptr, i64) -> i64
          func.call @st8(%idx, %i, %j) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      work.parallel_yield
    }
    cf.br ^free(%c0 : i64)
  ^free(%r: i64):
    llvm.call @free(%mark) : (!llvm.ptr) -> ()
    llvm.call @free(%table) : (!llvm.ptr) -> ()
    return %r : i64
  }
  func.func private @clamp8(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %a = arith.maxsi %v, %c0 : i64
    %b = arith.minsi %a, %c255 : i64
    return %b : i64
  }
  // Floyd-Steinberg, serpentine.  err: 2 rows of (w + 2) x 3 i32 errors in
  // 1/16 units (row y at (y & 1), column x at x + 1).
  func.func private @map_dither(%e: !llvm.ptr, %px: !llvm.ptr, %err: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %z8 = arith.constant 0 : i8
    %w = layout.load %e, @gif_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @gif_enc::@h : !llvm.ptr -> i64
    %ncol = layout.load %e, @gif_enc::@ncol : !llvm.ptr -> i64
    %idx = layout.load %e, @gif_enc::@idx : !llvm.ptr -> !llvm.ptr
    %w2 = arith.addi %w, %c2 : i64
    %row = arith.muli %w2, %c3 : i64
    %rowb = arith.muli %row, %c4 : i64
    %both = arith.muli %rowb, %c2 : i64
    %u = llvm.call @memset(%err, %z8, %both) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    scf.for %y = %c0 to %h step %c1 : i64 {
      %par = arith.andi %y, %c1 : i64
      %npar = arith.xori %par, %c1 : i64
      %cur0 = arith.muli %par, %row : i64
      %nxt0 = arith.muli %npar, %row : i64
      %cur = llvm.getelementptr %err[%cur0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %nxt = llvm.getelementptr %err[%nxt0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %u2 = llvm.call @memset(%nxt, %z8, %rowb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %rev = arith.cmpi ne, %par, %c0 : i64
      %wm1 = arith.subi %w, %c1 : i64
      %cm1 = arith.constant -1 : i64
      %dir = arith.select %rev, %cm1, %c1 : i64
      scf.for %t = %c0 to %w step %c1 : i64 {
        %xr = arith.subi %wm1, %t : i64
        %x = arith.select %rev, %xr, %t : i64
        %rowbase = arith.muli %y, %w : i64
        %i = arith.addi %rowbase, %x : i64
        %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
        %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
        %op = arith.cmpi uge, %a, %c128 : i64
        scf.if %op {
          %x1 = arith.addi %x, %c1 : i64
          %col = arith.muli %x1, %c3 : i64
          %got:3 = scf.for %k = %c0 to %c3 step %c1 iter_args(%q0 = %c0, %q1 = %c0, %q2 = %c0) -> (i64, i64, i64) : i64 {
            %ch = arith.subi %c2, %k : i64
            %s = func.call @chan(%v, %ch) : (i64, i64) -> i64
            %ci = arith.addi %col, %k : i64
            %er = func.call @ld32s(%cur, %ci) : (!llvm.ptr, i64) -> i64
            %er8 = arith.addi %er, %c8 : i64
            %ers = arith.shrsi %er8, %c4 : i64
            %sv = arith.addi %s, %ers : i64
            %cv = func.call @clamp8(%sv) : (i64) -> i64
            %is0 = arith.cmpi eq, %k, %c0 : i64
            %is1 = arith.cmpi eq, %k, %c1 : i64
            %is2 = arith.cmpi eq, %k, %c2 : i64
            %n0 = arith.select %is0, %cv, %q0 : i64
            %n1 = arith.select %is1, %cv, %q1 : i64
            %n2 = arith.select %is2, %cv, %q2 : i64
            scf.yield %n0, %n1, %n2 : i64, i64, i64
          }
          %j = func.call @nearest(%e, %ncol, %got#0, %got#1, %got#2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          func.call @st8(%idx, %i, %j) : (!llvm.ptr, i64, i64) -> ()
          %pc = layout.load %e, @gif_enc::@pal[%j] : !llvm.ptr -> i32
          %p = arith.extui %pc : i32 to i64
          %fw = arith.addi %x1, %dir : i64
          %bw = arith.subi %x1, %dir : i64
          scf.for %k = %c0 to %c3 step %c1 : i64 {
            %ch = arith.subi %c2, %k : i64
            %pv = func.call @chan(%p, %ch) : (i64, i64) -> i64
            %is0 = arith.cmpi eq, %k, %c0 : i64
            %is1 = arith.cmpi eq, %k, %c1 : i64
            %sv0 = arith.select %is1, %got#1, %got#2 : i64
            %sv = arith.select %is0, %got#0, %sv0 : i64
            %d = arith.subi %sv, %pv : i64
            %d7 = arith.muli %d, %c7 : i64
            %d3 = arith.muli %d, %c3 : i64
            %d5 = arith.muli %d, %c5 : i64
            %fi0 = arith.muli %fw, %c3 : i64
            %fi = arith.addi %fi0, %k : i64
            %bi0 = arith.muli %bw, %c3 : i64
            %bi = arith.addi %bi0, %k : i64
            %ci = arith.addi %col, %k : i64
            func.call @adderr(%cur, %fi, %d7) : (!llvm.ptr, i64, i64) -> ()
            func.call @adderr(%nxt, %bi, %d3) : (!llvm.ptr, i64, i64) -> ()
            func.call @adderr(%nxt, %ci, %d5) : (!llvm.ptr, i64, i64) -> ()
            func.call @adderr(%nxt, %fi, %d) : (!llvm.ptr, i64, i64) -> ()
          }
        }
      }
    }
    return
  }
  func.func private @adderr(%p: !llvm.ptr, %i: i64, %v: i64) {
    %o = func.call @ld32s(%p, %i) : (!llvm.ptr, i64) -> i64
    %n = arith.addi %o, %v : i64
    func.call @st32(%p, %i, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Palette and indices of one image; 0 or -ENOMEM.
  func.func private @palette(%e: !llvm.ptr, %px: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = layout.load %e, @gif_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @gif_enc::@h : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %anyt = func.call @any_trans(%px, %n) : (!llvm.ptr, i64) -> i64
    %ex = func.call @exact(%e, %px, %n, %anyt) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %done = arith.cmpi ne, %ex, %c0 : i64
    %isone = arith.cmpi eq, %ex, %c1 : i64
    %exr = arith.select %isone, %c0, %ex : i64
    cf.cond_br %done, ^ret(%exr : i64), ^quant
  ^quant:
    // More than 256 colours implies some opaque pixel; any transparent one
    // takes the last entry.
    %maxc = arith.subi %c256, %anyt : i64
    %k = func.call @wu(%e, %px, %n, %maxc) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %kbad = arith.cmpi slt, %k, %c0 : i64
    cf.cond_br %kbad, ^ret(%k : i64), ^map
  ^map:
    func.call @set_trans(%e, %k, %anyt) : (!llvm.ptr, i64, i64) -> ()
    %hast = arith.cmpi ne, %anyt, %c0 : i64
    scf.if %hast {
      func.call @mark_trans(%e, %px, %n, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    %flags = layout.load %e, @gif_enc::@flags : !llvm.ptr -> i64
    %dith = arith.andi %flags, %c1 : i64
    %isd = arith.cmpi ne, %dith, %c0 : i64
    cf.cond_br %isd, ^dither, ^plain
  ^dither:
    %w2 = arith.addi %w, %c2 : i64
    %eb = arith.muli %w2, %c12 : i64
    %eb2 = arith.muli %eb, %c2 : i64
    %err = llvm.call @alloc(%eb2) : (i64) -> !llvm.ptr
    %noe = llvm.icmp "eq" %err, %null : !llvm.ptr
    cf.cond_br %noe, ^ret(%enomem : i64), ^dodither
  ^dodither:
    func.call @map_dither(%e, %px, %err) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%err) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^plain:
    %pr = func.call @map_plain(%e, %px, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%pr : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // ---- LZW ------------------------------------------------------------------

  // Appends code at the segment's current width to its code stream.
  func.func private @code_out(%s: !llvm.ptr, %code: i64) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %bits = layout.load %s, @gif_lzw::@bits : !llvm.ptr -> i64
    %nb = layout.load %s, @gif_lzw::@nbits : !llvm.ptr -> i64
    %width = layout.load %s, @gif_lzw::@width : !llvm.ptr -> i64
    %sh = arith.shli %code, %nb : i64
    %b1 = arith.ori %bits, %sh : i64
    %n1 = arith.addi %nb, %width : i64
    %out = layout.load %s, @gif_lzw::@out : !llvm.ptr -> !llvm.ptr
    %ln = layout.load %s, @gif_lzw::@outn : !llvm.ptr -> i64
    %r:3 = scf.while (%b = %b1, %k = %n1, %l = %ln) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi uge, %k, %c8 : i64
      scf.condition(%more) %b, %k, %l : i64, i64, i64
    } do {
    ^bb0(%b: i64, %k: i64, %l: i64):
      %lo = arith.andi %b, %c255 : i64
      func.call @st8(%out, %l, %lo) : (!llvm.ptr, i64, i64) -> ()
      %b2 = arith.shrui %b, %c8 : i64
      %k2 = arith.subi %k, %c8 : i64
      %l2 = arith.addi %l, %c1 : i64
      scf.yield %b2, %k2, %l2 : i64, i64, i64
    }
    layout.store %r#0, %s, @gif_lzw::@bits : i64, !llvm.ptr
    layout.store %r#1, %s, @gif_lzw::@nbits : i64, !llvm.ptr
    layout.store %r#2, %s, @gif_lzw::@outn : i64, !llvm.ptr
    return
  }
  func.func private @hash_clear(%s: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %hs = layout.constant @GIF_HASH
    %hk = layout.load %s, @gif_lzw::@hkey : !llvm.ptr -> !llvm.ptr
    %b = arith.muli %hs, %c4 : i64
    %u = llvm.call @memset(%hk, %z8, %b) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }
  // Slot of key (prefix << 8 | byte, plus 1): its slot or the empty one
  // where it belongs (double hashing as compress(1)).
  func.func private @hash_slot(%s: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mul = arith.constant 2654435761 : i64
    %m32 = arith.constant 4294967295 : i64
    %hs = layout.constant @GIF_HASH
    %hk = layout.load %s, @gif_lzw::@hkey : !llvm.ptr -> !llvm.ptr
    %hm = arith.muli %key, %mul : i64
    %h32 = arith.andi %hm, %m32 : i64
    %h0 = arith.remui %h32, %hs : i64
    %hsm1 = arith.subi %hs, %c1 : i64
    %st0 = arith.remui %key, %hsm1 : i64
    %step = arith.addi %st0, %c1 : i64
    %r = scf.while (%t = %h0) : (i64) -> i64 {
      %k = func.call @ld32(%hk, %t) : (!llvm.ptr, i64) -> i64
      %empty = arith.cmpi eq, %k, %c0 : i64
      %hit = arith.cmpi eq, %k, %key : i64
      %stop = arith.ori %empty, %hit : i1
      %tr = arith.constant true
      %more = arith.xori %stop, %tr : i1
      scf.condition(%more) %t : i64
    } do {
    ^bb0(%t: i64):
      %t1 = arith.addi %t, %step : i64
      %t2 = arith.remui %t1, %hs : i64
      scf.yield %t2 : i64
    }
    return %r : i64
  }
  // LZW of indices [lo, hi) of idx (minimum code size min) as one segment
  // (header): a fresh table at width min + 1; Clear first when lo = 0; at
  // the end the pending prefix, then Clear (more segments follow: the
  // decoder starts the next one with a fresh table) or End of
  // Information (last).  The width grows as giflib's EGifCompressOutput
  // has it: after a code, once the next code to assign reaches 2^width,
  // also after the final prefix, so the closing code is read at the
  // width the decoder reaches.  The partial last byte stays in out[outn].
  func.func private @lzw_seg(%s: !llvm.ptr, %idx: !llvm.ptr, %lo: i64, %hi: i64, %min: i64, %last: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c4095 = arith.constant 4095 : i64
    %hk = layout.load %s, @gif_lzw::@hkey : !llvm.ptr -> !llvm.ptr
    %hv = layout.load %s, @gif_lzw::@hval : !llvm.ptr -> !llvm.ptr
    %clear = arith.shli %c1, %min : i64
    %eoi = arith.addi %clear, %c1 : i64
    %first = arith.addi %clear, %c2 : i64
    %w0 = arith.addi %min, %c1 : i64
    layout.store %c0, %s, @gif_lzw::@outn : i64, !llvm.ptr
    layout.store %c0, %s, @gif_lzw::@bits : i64, !llvm.ptr
    layout.store %c0, %s, @gif_lzw::@nbits : i64, !llvm.ptr
    layout.store %w0, %s, @gif_lzw::@width : i64, !llvm.ptr
    func.call @hash_clear(%s) : (!llvm.ptr) -> ()
    %start = arith.cmpi eq, %lo, %c0 : i64
    scf.if %start {
      func.call @code_out(%s, %clear) : (!llvm.ptr, i64) -> ()
    }
    %p0 = func.call @ld8(%idx, %lo) : (!llvm.ptr, i64) -> i64
    %lo1 = arith.addi %lo, %c1 : i64
    %r:2 = scf.for %i = %lo1 to %hi step %c1 iter_args(%prefix = %p0, %next = %first) -> (i64, i64) : i64 {
      %c = func.call @ld8(%idx, %i) : (!llvm.ptr, i64) -> i64
      %ps = arith.shli %prefix, %c8 : i64
      %k0 = arith.ori %ps, %c : i64
      %key = arith.addi %k0, %c1 : i64
      %slot = func.call @hash_slot(%s, %key) : (!llvm.ptr, i64) -> i64
      %kk = func.call @ld32(%hk, %slot) : (!llvm.ptr, i64) -> i64
      %hit = arith.cmpi eq, %kk, %key : i64
      %res:2 = scf.if %hit -> (i64, i64) {
        %code = func.call @ld16(%hv, %slot) : (!llvm.ptr, i64) -> i64
        scf.yield %code, %next : i64, i64
      } else {
        func.call @code_out(%s, %prefix) : (!llvm.ptr, i64) -> ()
        %room = arith.cmpi ult, %next, %c4095 : i64
        %nn = scf.if %room -> (i64) {
          func.call @st32(%hk, %slot, %key) : (!llvm.ptr, i64, i64) -> ()
          func.call @st16(%hv, %slot, %next) : (!llvm.ptr, i64, i64) -> ()
          %n1 = arith.addi %next, %c1 : i64
          %width = layout.load %s, @gif_lzw::@width : !llvm.ptr -> i64
          %lim = arith.shli %c1, %width : i64
          %over = arith.cmpi ugt, %n1, %lim : i64
          %small = arith.cmpi ult, %width, %c12 : i64
          %grow = arith.andi %over, %small : i1
          scf.if %grow {
            %w1 = arith.addi %width, %c1 : i64
            layout.store %w1, %s, @gif_lzw::@width : i64, !llvm.ptr
          }
          scf.yield %n1 : i64
        } else {
          func.call @code_out(%s, %clear) : (!llvm.ptr, i64) -> ()
          func.call @hash_clear(%s) : (!llvm.ptr) -> ()
          layout.store %w0, %s, @gif_lzw::@width : i64, !llvm.ptr
          scf.yield %first : i64
        }
        scf.yield %c, %nn : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    func.call @code_out(%s, %r#0) : (!llvm.ptr, i64) -> ()
    %wend = layout.load %s, @gif_lzw::@width : !llvm.ptr -> i64
    %lend = arith.shli %c1, %wend : i64
    %reach = arith.cmpi uge, %r#1, %lend : i64
    %wsmall = arith.cmpi ult, %wend, %c12 : i64
    %gend = arith.andi %reach, %wsmall : i1
    scf.if %gend {
      %wn = arith.addi %wend, %c1 : i64
      layout.store %wn, %s, @gif_lzw::@width : i64, !llvm.ptr
    }
    %close = arith.select %last, %eoi, %clear : i64
    func.call @code_out(%s, %close) : (!llvm.ptr, i64) -> ()
    %nb = layout.load %s, @gif_lzw::@nbits : !llvm.ptr -> i64
    %some = arith.cmpi ne, %nb, %c0 : i64
    scf.if %some {
      %bits = layout.load %s, @gif_lzw::@bits : !llvm.ptr -> i64
      %out = layout.load %s, @gif_lzw::@out : !llvm.ptr -> !llvm.ptr
      %ln = layout.load %s, @gif_lzw::@outn : !llvm.ptr -> i64
      func.call @st8(%out, %ln, %bits) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  // Bits [r, r + n) (n <= 8) of a segment's code stream, LSB first.
  func.func private @seg_bits(%out: !llvm.ptr, %r: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %b = arith.shrui %r, %c3 : i64
    %sh = arith.andi %r, %c7 : i64
    %x0 = func.call @ld8(%out, %b) : (!llvm.ptr, i64) -> i64
    %b1 = arith.addi %b, %c1 : i64
    %x1 = func.call @ld8(%out, %b1) : (!llvm.ptr, i64) -> i64
    %x1s = arith.shli %x1, %c8 : i64
    %x = arith.ori %x0, %x1s : i64
    %y = arith.shrui %x, %sh : i64
    %m0 = arith.shli %c1, %n : i64
    %m = arith.subi %m0, %c1 : i64
    %v = arith.andi %y, %m : i64
    return %v : i64
  }
  // Total bits of a segment's code stream.
  func.func private @seg_len(%s: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %outn = layout.load %s, @gif_lzw::@outn : !llvm.ptr -> i64
    %nb = layout.load %s, @gif_lzw::@nbits : !llvm.ptr -> i64
    %b = arith.muli %outn, %c8 : i64
    %t = arith.addi %b, %nb : i64
    return %t : i64
  }
  // Segment encoder k of e.
  func.func private @seg_of(%e: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %segs = layout.load %e, @gif_enc::@segs : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @gif_lzw
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // LZW of the n indices with minimum code size min into the code stream
  // (header): the GIF_LZW_SEG-index segments coded in parallel, then their
  // bit strings joined at the exclusive scan of their lengths: whole
  // bytes in parallel, the bytes two segments share in a serial pass.
  func.func private @lzw(%e: !llvm.ptr, %n: i64, %min: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %seg = layout.constant @GIF_LZW_SEG
    %idx = layout.load %e, @gif_enc::@idx : !llvm.ptr -> !llvm.ptr
    %lzw = layout.load %e, @gif_enc::@lzw : !llvm.ptr -> !llvm.ptr
    %n1 = arith.addi %n, %seg : i64
    %n2 = arith.subi %n1, %c1 : i64
    %nseg = arith.divui %n2, %seg : i64
    %nlast = arith.subi %nseg, %c1 : i64
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      %s = func.call @seg_of(%e, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %lo = arith.muli %k, %seg : i64
      %hi0 = arith.addi %lo, %seg : i64
      %hi = arith.minui %hi0, %n : i64
      %last = arith.cmpi eq, %k, %nlast : i64
      func.call @lzw_seg(%s, %idx, %lo, %hi, %min, %last) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
      work.parallel_yield
    }
    %total = scf.for %k = %c0 to %nseg step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %s = func.call @seg_of(%e, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %at, %s, @gif_lzw::@at : i64, !llvm.ptr
      %l = func.call @seg_len(%s) : (!llvm.ptr) -> i64
      %nat = arith.addi %at, %l : i64
      scf.yield %nat : i64
    }
    %t7 = arith.addi %total, %c7 : i64
    %bytes = arith.shrui %t7, %c3 : i64
    %u = llvm.call @memset(%lzw, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    // Bytes wholly inside a segment's bits.
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      %s = func.call @seg_of(%e, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %out = layout.load %s, @gif_lzw::@out : !llvm.ptr -> !llvm.ptr
      %at = layout.load %s, @gif_lzw::@at : !llvm.ptr -> i64
      %l = func.call @seg_len(%s) : (!llvm.ptr) -> i64
      %end = arith.addi %at, %l : i64
      %a7 = arith.addi %at, %c7 : i64
      %b0 = arith.shrui %a7, %c3 : i64
      %b1 = arith.shrui %end, %c3 : i64
      scf.for %b = %b0 to %b1 step %c1 : i64 {
        %abs = arith.shli %b, %c3 : i64
        %r = arith.subi %abs, %at : i64
        %v = func.call @seg_bits(%out, %r, %c8) : (!llvm.ptr, i64, i64) -> i64
        func.call @st8(%lzw, %b, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      work.parallel_yield
    }
    // The partial first and last bytes of every segment.
    scf.for %k = %c0 to %nseg step %c1 : i64 {
      %s = func.call @seg_of(%e, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %out = layout.load %s, @gif_lzw::@out : !llvm.ptr -> !llvm.ptr
      %at = layout.load %s, @gif_lzw::@at : !llvm.ptr -> i64
      %l = func.call @seg_len(%s) : (!llvm.ptr) -> i64
      %end = arith.addi %at, %l : i64
      %hb = arith.shrui %at, %c3 : i64
      %hoff = arith.andi %at, %c7 : i64
      %head = arith.cmpi ne, %hoff, %c0 : i64
      scf.if %head {
        %room = arith.subi %c8, %hoff : i64
        %hn = arith.minui %room, %l : i64
        %v = func.call @seg_bits(%out, %c0, %hn) : (!llvm.ptr, i64, i64) -> i64
        %vs = arith.shli %v, %hoff : i64
        %old = func.call @ld8(%lzw, %hb) : (!llvm.ptr, i64) -> i64
        %nv = arith.ori %old, %vs : i64
        func.call @st8(%lzw, %hb, %nv) : (!llvm.ptr, i64, i64) -> ()
      }
      %tb = arith.shrui %end, %c3 : i64
      %toff = arith.andi %end, %c7 : i64
      %tailp = arith.cmpi ne, %toff, %c0 : i64
      %own = arith.cmpi ne, %tb, %hb : i64
      %tru = arith.constant true
      %nohead = arith.xori %head, %tru : i1
      %fresh = arith.ori %own, %nohead : i1
      %tail = arith.andi %tailp, %fresh : i1
      scf.if %tail {
        %abs = arith.shli %tb, %c3 : i64
        %r = arith.subi %abs, %at : i64
        %v = func.call @seg_bits(%out, %r, %toff) : (!llvm.ptr, i64, i64) -> i64
        %old = func.call @ld8(%lzw, %tb) : (!llvm.ptr, i64) -> i64
        %nv = arith.ori %old, %v : i64
        func.call @st8(%lzw, %tb, %nv) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    layout.store %bytes, %e, @gif_enc::@lzwn : i64, !llvm.ptr
    return
  }

  // ---- stream -------------------------------------------------------------

  // Colour table bits (1..8) for ncol colours plus the transparent entry.
  func.func private @table_bits(%e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %ncol = layout.load %e, @gif_enc::@ncol : !llvm.ptr -> i64
    %t = layout.load %e, @gif_enc::@trans : !llvm.ptr -> i64
    %has = arith.cmpi sge, %t, %c0 : i64
    %ht = arith.extui %has : i1 to i64
    %p = arith.addi %ncol, %ht : i64
    %p2 = arith.maxui %p, %c2 : i64
    %pm1 = arith.subi %p2, %c1 : i64
    %lz = math.ctlz %pm1 : i64
    %bits = arith.subi %c64, %lz : i64
    return %bits : i64
  }
  func.func private @put_table(%e: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ncol = layout.load %e, @gif_enc::@ncol : !llvm.ptr -> i64
    %t = layout.load %e, @gif_enc::@trans : !llvm.ptr -> i64
    %has = arith.cmpi sge, %t, %c0 : i64
    %ht = arith.extui %has : i1 to i64
    %used = arith.addi %ncol, %ht : i64
    %size = arith.shli %c1, %bits : i64
    scf.for %i = %c0 to %size step %c1 : i64 {
      %in = arith.cmpi ult, %i, %used : i64
      %v = scf.if %in -> (i64) {
        %p = layout.load %e, @gif_enc::@pal[%i] : !llvm.ptr -> i32
        %pz = arith.extui %p : i32 to i64
        scf.yield %pz : i64
      } else {
        scf.yield %c0 : i64
      }
      %r = func.call @chan(%v, %c2) : (i64, i64) -> i64
      %g = func.call @chan(%v, %c1) : (i64, i64) -> i64
      %b = func.call @chan(%v, %c0) : (i64, i64) -> i64
      func.call @put_byte(%e, %r) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %g) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  // Graphic Control Extension (23): disposal method, transparency, delay.
  func.func private @put_gce(%e: !llvm.ptr, %disposal: i64, %delay: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c33 = arith.constant 33 : i64
    %c249 = arith.constant 249 : i64
    %t = layout.load %e, @gif_enc::@trans : !llvm.ptr -> i64
    %has = arith.cmpi sge, %t, %c0 : i64
    %hz = arith.extui %has : i1 to i64
    %d = arith.shli %disposal, %c2 : i64
    %packed = arith.ori %d, %hz : i64
    %ti = arith.select %has, %t, %c0 : i64
    func.call @put_byte(%e, %c33) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c249) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c4) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %packed) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %delay) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %ti) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    return
  }
  // Image Descriptor (20), optional local table (21) and the image data
  // (22) of the current indices.
  func.func private @put_image(%e: !llvm.ptr, %local: i1, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c44 = arith.constant 44 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %w = layout.load %e, @gif_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @gif_enc::@h : !llvm.ptr -> i64
    func.call @put_byte(%e, %c44) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %w) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %h) : (!llvm.ptr, i64) -> ()
    %bm1 = arith.subi %bits, %c1 : i64
    %lp = arith.ori %c128, %bm1 : i64
    %packed = arith.select %local, %lp, %c0 : i64
    func.call @put_byte(%e, %packed) : (!llvm.ptr, i64) -> ()
    scf.if %local {
      func.call @put_table(%e, %bits) : (!llvm.ptr, i64) -> ()
    }
    %min = arith.maxui %bits, %c2 : i64
    func.call @put_byte(%e, %min) : (!llvm.ptr, i64) -> ()
    %n = arith.muli %w, %h : i64
    func.call @lzw(%e, %n, %min) : (!llvm.ptr, i64, i64) -> ()
    %lzw = layout.load %e, @gif_enc::@lzw : !llvm.ptr -> !llvm.ptr
    %ln = layout.load %e, @gif_enc::@lzwn : !llvm.ptr -> i64
    %c254 = arith.constant 254 : i64
    %nblk0 = arith.addi %ln, %c254 : i64
    %nblk = arith.divui %nblk0, %c255 : i64
    scf.for %k = %c0 to %nblk step %c1 : i64 {
      %off = arith.muli %k, %c255 : i64
      %rest = arith.subi %ln, %off : i64
      %len = arith.minui %rest, %c255 : i64
      func.call @put_byte(%e, %len) : (!llvm.ptr, i64) -> ()
      %p = llvm.getelementptr %lzw[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @put_str(%e, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @put_header(%e: !llvm.ptr, %packed: i64) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %sig = llvm.mlir.addressof @sig : !llvm.ptr
    func.call @put_str(%e, %sig, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %w = layout.load %e, @gif_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @gif_enc::@h : !llvm.ptr -> i64
    func.call @put16(%e, %w) : (!llvm.ptr, i64) -> ()
    func.call @put16(%e, %h) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %packed) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    return
  }

  // Encoder state with scratch for w x h images: the indices, the code
  // stream and one LZW segment encoder per GIF_LZW_SEG indices (hash
  // table and a code stream of 2 bytes per index plus slack); null when
  // out of memory.
  func.func private @open(%w: i64, %h: i64, %flags: i64, %out: !llvm.ptr, %cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @gif_enc
    %e = llvm.call @alloc(%esz) : (i64) -> !llvm.ptr
    %n = arith.muli %w, %h : i64
    %idx = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    // At most one 12-bit code per index plus Clear codes and the tail.
    %lb0 = arith.muli %n, %c2 : i64
    %lb = arith.addi %lb0, %c64 : i64
    %lzw = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
    %seg = layout.constant @GIF_LZW_SEG
    %ns0 = arith.addi %n, %seg : i64
    %ns1 = arith.subi %ns0, %c1 : i64
    %nseg = arith.divui %ns1, %seg : i64
    %ssz = layout.size @gif_lzw
    %sb = arith.muli %nseg, %ssz : i64
    %segs = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %hs = layout.constant @GIF_HASH
    %hkb = arith.muli %hs, %c4 : i64
    %hvb = arith.muli %hs, %c2 : i64
    %ob0 = arith.muli %seg, %c2 : i64
    %ob = arith.addi %ob0, %c64 : i64
    // Each encoder's region 64-byte aligned (the hash words aligned).
    %per0 = arith.addi %hkb, %hvb : i64
    %per1 = arith.addi %per0, %ob : i64
    %c63 = arith.constant 63 : i64
    %per2 = arith.addi %per1, %c63 : i64
    %cm64 = arith.constant -64 : i64
    %per = arith.andi %per2, %cm64 : i64
    %scb = arith.muli %nseg, %per : i64
    %scratch = llvm.call @alloc(%scb) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %e, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %idx, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %segs, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %scratch, %null : !llvm.ptr
    %n4 = llvm.icmp "eq" %lzw, %null : !llvm.ptr
    %o0 = arith.ori %n0, %n1 : i1
    %o1 = arith.ori %n2, %n3 : i1
    %o2 = arith.ori %o0, %o1 : i1
    %oom = arith.ori %o2, %n4 : i1
    %r = scf.if %oom -> (!llvm.ptr) {
      llvm.call @free(%idx) : (!llvm.ptr) -> ()
      llvm.call @free(%segs) : (!llvm.ptr) -> ()
      llvm.call @free(%scratch) : (!llvm.ptr) -> ()
      llvm.call @free(%lzw) : (!llvm.ptr) -> ()
      llvm.call @free(%e) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    } else {
      %u = llvm.call @memset(%e, %z8, %esz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      layout.store %out, %e, @gif_enc::@out : !llvm.ptr, !llvm.ptr
      layout.store %cap, %e, @gif_enc::@cap : i64, !llvm.ptr
      layout.store %w, %e, @gif_enc::@w : i64, !llvm.ptr
      layout.store %h, %e, @gif_enc::@h : i64, !llvm.ptr
      layout.store %flags, %e, @gif_enc::@flags : i64, !llvm.ptr
      layout.store %idx, %e, @gif_enc::@idx : !llvm.ptr, !llvm.ptr
      layout.store %lzw, %e, @gif_enc::@lzw : !llvm.ptr, !llvm.ptr
      layout.store %segs, %e, @gif_enc::@segs : !llvm.ptr, !llvm.ptr
      layout.store %nseg, %e, @gif_enc::@nseg : i64, !llvm.ptr
      layout.store %scratch, %e, @gif_enc::@scratch : !llvm.ptr, !llvm.ptr
      scf.for %k = %c0 to %nseg step %c1 : i64 {
        %so = arith.muli %k, %ssz : i64
        %s = llvm.getelementptr %segs[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %base = arith.muli %k, %per : i64
        %hk = llvm.getelementptr %scratch[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hvo = arith.addi %base, %hkb : i64
        %hv = llvm.getelementptr %scratch[%hvo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %oo = arith.addi %hvo, %hvb : i64
        %so2 = llvm.getelementptr %scratch[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %hk, %s, @gif_lzw::@hkey : !llvm.ptr, !llvm.ptr
        layout.store %hv, %s, @gif_lzw::@hval : !llvm.ptr, !llvm.ptr
        layout.store %so2, %s, @gif_lzw::@out : !llvm.ptr, !llvm.ptr
      }
      scf.yield %e : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Trailer, size check and release: bytes | -ENOSPC | err when err < 0.
  func.func private @close(%e: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c59 = arith.constant 59 : i64
    %enospc = arith.constant -28 : i64
    func.call @put_byte(%e, %c59) : (!llvm.ptr, i64) -> ()
    %pos = layout.load %e, @gif_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @gif_enc::@cap : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %pos, %cap : i64
    %r0 = arith.select %over, %enospc, %pos : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = arith.select %bad, %err, %r0 : i64
    func.call @release(%e) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Frees e and its scratch (not its output).
  func.func private @release(%e: !llvm.ptr) {
    %idx = layout.load %e, @gif_enc::@idx : !llvm.ptr -> !llvm.ptr
    %segs = layout.load %e, @gif_enc::@segs : !llvm.ptr -> !llvm.ptr
    %scratch = layout.load %e, @gif_enc::@scratch : !llvm.ptr -> !llvm.ptr
    %lzw = layout.load %e, @gif_enc::@lzw : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%idx) : (!llvm.ptr) -> ()
    llvm.call @free(%segs) : (!llvm.ptr) -> ()
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    llvm.call @free(%lzw) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return
  }
  func.func private @dims_bad(%w: i64, %h: i64, %flags: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c65535 = arith.constant 65535 : i64
    %w0 = arith.cmpi eq, %w, %c0 : i64
    %h0 = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %c65535 : i64
    %hb = arith.cmpi ugt, %h, %c65535 : i64
    %fb = arith.cmpi ugt, %flags, %c1 : i64
    %a = arith.ori %w0, %h0 : i1
    %b = arith.ori %wb, %hb : i1
    %c = arith.ori %a, %b : i1
    %r = arith.ori %c, %fb : i1
    return %r : i1
  }

  func.func @gif_encode(%px: !llvm.ptr, %w: i64, %h: i64, %flags: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c240 = arith.constant 240 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad = func.call @dims_bad(%w, %h, %flags) : (i64, i64, i64) -> i1
    cf.cond_br %bad, ^ret(%einval : i64), ^open
  ^open:
    %e = func.call @open(%w, %h, %flags, %out, %cap) : (i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^pal
  ^pal:
    %p = func.call @palette(%e, %px) : (!llvm.ptr, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %p, %c0 : i64
    cf.cond_br %pok, ^write, ^close(%p : i64)
  ^write:
    // Logical Screen Descriptor with a global table, 8-bit colour
    // resolution.
    %bits = func.call @table_bits(%e) : (!llvm.ptr) -> i64
    %bm1 = arith.subi %bits, %c1 : i64
    %packed = arith.ori %c240, %bm1 : i64
    func.call @put_header(%e, %packed) : (!llvm.ptr, i64) -> ()
    func.call @put_table(%e, %bits) : (!llvm.ptr, i64) -> ()
    %t = layout.load %e, @gif_enc::@trans : !llvm.ptr -> i64
    %has = arith.cmpi sge, %t, %c0 : i64
    scf.if %has {
      func.call @put_gce(%e, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    %false = arith.constant false
    func.call @put_image(%e, %false, %bits) : (!llvm.ptr, i1, i64) -> ()
    cf.br ^close(%c0 : i64)
  ^close(%err: i64):
    %r = func.call @close(%e, %err) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // One animation frame (GCE, image descriptor, local table, image data)
  // encoded on its own into a new buffer: bytes, with the buffer in *bufp
  // (null and -ENOMEM when out of memory).  Frames with transparency
  // restore the background (disposal 2) so earlier frames do not show
  // through; opaque frames are left in place (1).
  func.func private @anim_frame(%w: i64, %h: i64, %flags: i64, %px: !llvm.ptr, %delay: i64, %bufp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %c1024 = arith.constant 1024 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %null, %bufp : !llvm.ptr, !llvm.ptr
    // The LZW stream is at most 2 n + 64 bytes (open), plus one length
    // byte per 255 and the headers and table.
    %n = arith.muli %w, %h : i64
    %n2 = arith.muli %n, %c2 : i64
    %sb = arith.divui %n2, %c255 : i64
    %cap0 = arith.addi %n2, %sb : i64
    %cap = arith.addi %cap0, %c1024 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^ret(%enomem : i64), ^open
  ^open:
    %f = func.call @open(%w, %h, %flags, %buf, %cap) : (i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %nof = llvm.icmp "eq" %f, %null : !llvm.ptr
    cf.cond_br %nof, ^nomem, ^pal
  ^nomem:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^pal:
    %p = func.call @palette(%f, %px) : (!llvm.ptr, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %p, %c0 : i64
    cf.cond_br %pok, ^write, ^fail(%p : i64)
  ^fail(%pe: i64):
    func.call @release(%f) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret(%pe : i64)
  ^write:
    %t = layout.load %f, @gif_enc::@trans : !llvm.ptr -> i64
    %has = arith.cmpi sge, %t, %c0 : i64
    %disp = arith.select %has, %c2, %c1 : i64
    func.call @put_gce(%f, %disp, %delay) : (!llvm.ptr, i64, i64) -> ()
    %bits = func.call @table_bits(%f) : (!llvm.ptr) -> i64
    %true = arith.constant true
    func.call @put_image(%f, %true, %bits) : (!llvm.ptr, i1, i64) -> ()
    %len = layout.load %f, @gif_enc::@pos : !llvm.ptr -> i64
    func.call @release(%f) : (!llvm.ptr) -> ()
    llvm.store %buf, %bufp : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%len : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The frames of an animation: rounds of up to 16 frames encoded in
  // parallel (each frame has its own palette, so frames are independent),
  // appended to e in frame order.  0, or the first failing frame's error.
  func.func private @anim_frames(%e: !llvm.ptr, %frames: !llvm.ptr, %n: i64, %delays: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = layout.load %e, @gif_enc::@w : !llvm.ptr -> i64
    %h = layout.load %e, @gif_enc::@h : !llvm.ptr -> i64
    %flags = layout.load %e, @gif_enc::@flags : !llvm.ptr -> i64
    %c128 = arith.constant 128 : i64
    %bufs = llvm.call @alloc(%c128) : (i64) -> !llvm.ptr
    %lens = llvm.call @alloc(%c128) : (i64) -> !llvm.ptr
    %b0 = llvm.icmp "eq" %bufs, %null : !llvm.ptr
    %b1 = llvm.icmp "eq" %lens, %null : !llvm.ptr
    %oom = arith.ori %b0, %b1 : i1
    %res = scf.if %oom -> (i64) {
      scf.yield %enomem : i64
    } else {
      %r:2 = scf.while (%i0 = %c0, %er = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %i0, %n : i64
        %ok = arith.cmpi eq, %er, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %i0, %er : i64, i64
      } do {
      ^bb0(%i: i64, %er: i64):
        %left = arith.subi %n, %i : i64
        %cnt = arith.minui %left, %c16 : i64
        work.parallel_for %c0 to %cnt grain %c1 {
        ^bb0(%j: i64):
          %fi = arith.addi %i, %j : i64
          %fp = llvm.getelementptr %frames[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %px = llvm.load %fp : !llvm.ptr -> !llvm.ptr
          %d = func.call @ld64(%delays, %fi) : (!llvm.ptr, i64) -> i64
          %bp = llvm.getelementptr %bufs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %len = func.call @anim_frame(%w, %h, %flags, %px, %d, %bp) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          func.call @st64(%lens, %j, %len) : (!llvm.ptr, i64, i64) -> ()
          work.parallel_yield
        }
        %e2 = scf.for %j = %c0 to %cnt step %c1 iter_args(%ee = %er) -> (i64) : i64 {
          %len = func.call @ld64(%lens, %j) : (!llvm.ptr, i64) -> i64
          %bp = llvm.getelementptr %bufs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          %ok = arith.cmpi eq, %ee, %c0 : i64
          %bad = arith.cmpi slt, %len, %c0 : i64
          %good = arith.cmpi sge, %len, %c0 : i64
          %put = arith.andi %ok, %good : i1
          scf.if %put {
            func.call @put_bytes(%e, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          llvm.call @free(%buf) : (!llvm.ptr) -> ()
          %first = arith.andi %ok, %bad : i1
          %ne = arith.select %first, %len, %ee : i64
          scf.yield %ne : i64
        }
        %i1 = arith.addi %i, %cnt : i64
        scf.yield %i1, %e2 : i64, i64
      }
      scf.yield %r#1 : i64
    }
    llvm.call @free(%bufs) : (!llvm.ptr) -> ()
    llvm.call @free(%lens) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @gif_encode_anim(%frames: !llvm.ptr, %n: i64, %w: i64, %h: i64, %delays: !llvm.ptr, %loop: i64,
                             %flags: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c33 = arith.constant 33 : i64
    %c112 = arith.constant 112 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad0 = func.call @dims_bad(%w, %h, %flags) : (i64, i64, i64) -> i1
    %none = arith.cmpi eq, %n, %c0 : i64
    %lbig = arith.cmpi sgt, %loop, %c65535 : i64
    %dbad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %d = func.call @ld64(%delays, %i) : (!llvm.ptr, i64) -> i64
      %out_of = arith.cmpi ugt, %d, %c65535 : i64
      %oz = arith.extui %out_of : i1 to i64
      %b1 = arith.ori %b, %oz : i64
      scf.yield %b1 : i64
    }
    %dz = arith.cmpi ne, %dbad, %c0 : i64
    %b1 = arith.ori %bad0, %none : i1
    %b2 = arith.ori %lbig, %dz : i1
    %bad = arith.ori %b1, %b2 : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^open
  ^open:
    %e = func.call @open(%w, %h, %flags, %out, %cap) : (i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^head
  ^head:
    // Screen without a global table; NETSCAPE2.0 loop extension (26).
    func.call @put_header(%e, %c112) : (!llvm.ptr, i64) -> ()
    %loops = arith.cmpi sge, %loop, %c0 : i64
    scf.if %loops {
      func.call @put_byte(%e, %c33) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %c255) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %c11) : (!llvm.ptr, i64) -> ()
      %ns = llvm.mlir.addressof @netscape : !llvm.ptr
      func.call @put_str(%e, %ns, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %c3) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %c1) : (!llvm.ptr, i64) -> ()
      func.call @put16(%e, %loop) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %c0) : (!llvm.ptr, i64) -> ()
    }
    %err = func.call @anim_frames(%e, %frames, %n, %delays) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %res = func.call @close(%e, %err) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%res : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }
}
