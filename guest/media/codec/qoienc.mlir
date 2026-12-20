// QOI encoder ("Quite OK Image", qoiformat.org specification 1.0, 2022).
//
//   qoi_encode(px, w, h, out, cap) -> file bytes | -EINVAL | -ENOSPC
//     px: w * h i32 words 0xAARRGGBB; w, h >= 1 and w * h <= 400 000 000
//     (the specification's QOI_PIXELS_MAX).  4 channels when some pixel
//     is not opaque, else 3; colour space 0 (sRGB with linear alpha).
//
// Algorithm: the reference encoder's single pass (qoi.h qoi_encode): the
// previous pixel starts as (0, 0, 0, 255), a 64-entry index hashed by
// (3r + 5g + 7b + 11a) mod 64; a repeat of the previous pixel extends a run
// (QOI_OP_RUN, flushed at 62 or the last pixel), else an index hit gives
// QOI_OP_INDEX, else with equal alpha a difference of -2..1 per channel
// gives QOI_OP_DIFF, a green difference of -32..31 with red / blue
// differences to it of -8..7 gives QOI_OP_LUMA, else QOI_OP_RGB; a change
// of alpha gives QOI_OP_RGBA.  Differences wrap modulo 256.  The stream ends
// with seven 0x00 bytes and a 0x01.  O(w * h) time, O(1) space.
//
// Parallel form (enc_par; byte-identical output).  The encoder's state at
// pixel i is a function of the pixels before it alone: the previous pixel
// is pixel i - 1, the index holds per hash slot the last pixel coded as
// anything but a run (the reference stores exactly those), and the run
// counter is the number of repeats since that pixel modulo 62 (a run is
// flushed at 62).  So chunks of QOI_CHUNK pixels are scanned in parallel
// for their last coded pixel per slot and their run shape, a prefix pass
// in chunk order derives every chunk's starting index and run counter
// (O(64) per chunk), each chunk is encoded from its state into its own
// buffer in parallel, and the buffers are copied to their prefix-sum
// offsets.  The alpha scan is a parallel_reduce.  Work O(n), span O(n / P
// + QOI_CHUNK + 64 n / QOI_CHUNK); 5 bytes of buffer per pixel (out of
// memory: the serial pass).  From QOI_PAR_MIN pixels on under
// sched_parallel_ok, else the single pass.  Measured with test_qoi_enc_par
// (guest/test/media/imgpar_test.mlir: qoi_encode of 512 x 512, 1024 x 1024
// and 2048 x 2048 photo-like pixels with alpha, serial (preemption
// disabled) against parallel, best of 3; 4 vCPUs pinned to host E-cores
// 12-15 under SCHED_RR, host load 33-37, 2026-12-18), speedup x100 at
// 256 Ki, 1 Mi and 4 Mi pixels: 99, 159, 106 (the 4 Mi run met host
// stalls); hence QOI_PAR_MIN = 512 Ki pixels in guest/layout/encode.mlir.
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @sched_parallel_ok() -> i1

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  // Byte v at out[pos] when pos < cap; returns pos + 1.
  func.func private @put(%out: !llvm.ptr, %cap: i64, %pos: i64, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %in = arith.cmpi ult, %pos, %cap : i64
    scf.if %in {
      func.call @st8(%out, %pos, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    %p1 = arith.addi %pos, %c1 : i64
    return %p1 : i64
  }
  func.func private @put32be(%out: !llvm.ptr, %cap: i64, %pos: i64, %v: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %b3 = arith.shrui %v, %c24 : i64
    %b2s = arith.shrui %v, %c16 : i64
    %b2 = arith.andi %b2s, %c255 : i64
    %b1s = arith.shrui %v, %c8 : i64
    %b1 = arith.andi %b1s, %c255 : i64
    %b0 = arith.andi %v, %c255 : i64
    %p1 = func.call @put(%out, %cap, %pos, %b3) : (!llvm.ptr, i64, i64, i64) -> i64
    %p2 = func.call @put(%out, %cap, %p1, %b2) : (!llvm.ptr, i64, i64, i64) -> i64
    %p3 = func.call @put(%out, %cap, %p2, %b1) : (!llvm.ptr, i64, i64, i64) -> i64
    %p4 = func.call @put(%out, %cap, %p3, %b0) : (!llvm.ptr, i64, i64, i64) -> i64
    return %p4 : i64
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
  // (a - b) as a signed byte.
  func.func private @sdiff(%a: i64, %b: i64) -> i64 {
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %d = arith.subi %a, %b : i64
    %d1 = arith.addi %d, %c128 : i64
    %d2 = arith.andi %d1, %c255 : i64
    %r = arith.subi %d2, %c128 : i64
    return %r : i64
  }
  func.func private @inrange(%v: i64, %lo: i64, %hi: i64) -> i1 {
    %a = arith.cmpi sge, %v, %lo : i64
    %b = arith.cmpi sle, %v, %hi : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // Chunk for pixel v after prev (index updated); returns the new position.
  func.func private @chunk(%out: !llvm.ptr, %cap: i64, %pos: i64, %v: i64, %prev: i64, %index: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %cm2 = arith.constant -2 : i64
    %cm8 = arith.constant -8 : i64
    %cm32 = arith.constant -32 : i64
    %c31 = arith.constant 31 : i64
    %op_diff = arith.constant 64 : i64
    %op_luma = arith.constant 128 : i64
    %op_rgb = arith.constant 254 : i64
    %op_rgba = arith.constant 255 : i64
    %b = func.call @chan(%v, %c0) : (i64, i64) -> i64
    %g = func.call @chan(%v, %c1) : (i64, i64) -> i64
    %r = func.call @chan(%v, %c2) : (i64, i64) -> i64
    %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
    %h0 = arith.muli %r, %c3 : i64
    %h1 = arith.muli %g, %c5 : i64
    %h2 = arith.muli %b, %c7 : i64
    %h3 = arith.muli %a, %c11 : i64
    %s0 = arith.addi %h0, %h1 : i64
    %s1 = arith.addi %s0, %h2 : i64
    %s2 = arith.addi %s1, %h3 : i64
    %slot = arith.andi %s2, %c63 : i64
    %ip = llvm.getelementptr %index[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %old32 = llvm.load %ip : !llvm.ptr -> i32
    %old = arith.extui %old32 : i32 to i64
    %hit = arith.cmpi eq, %old, %v : i64
    %res = scf.if %hit -> (i64) {
      %p = func.call @put(%out, %cap, %pos, %slot) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p : i64
    } else {
      %v32 = arith.trunci %v : i64 to i32
      llvm.store %v32, %ip : i32, !llvm.ptr
      %pb = func.call @chan(%prev, %c0) : (i64, i64) -> i64
      %pg = func.call @chan(%prev, %c1) : (i64, i64) -> i64
      %pr = func.call @chan(%prev, %c2) : (i64, i64) -> i64
      %pa = func.call @chan(%prev, %c3) : (i64, i64) -> i64
      %samea = arith.cmpi eq, %a, %pa : i64
      %p2 = scf.if %samea -> (i64) {
        %vr = func.call @sdiff(%r, %pr) : (i64, i64) -> i64
        %vg = func.call @sdiff(%g, %pg) : (i64, i64) -> i64
        %vb = func.call @sdiff(%b, %pb) : (i64, i64) -> i64
        %vgr = arith.subi %vr, %vg : i64
        %vgb = arith.subi %vb, %vg : i64
        %d0 = func.call @inrange(%vr, %cm2, %c1) : (i64, i64, i64) -> i1
        %d1 = func.call @inrange(%vg, %cm2, %c1) : (i64, i64, i64) -> i1
        %d2 = func.call @inrange(%vb, %cm2, %c1) : (i64, i64, i64) -> i1
        %d01 = arith.andi %d0, %d1 : i1
        %small = arith.andi %d01, %d2 : i1
        %l0 = func.call @inrange(%vgr, %cm8, %c7) : (i64, i64, i64) -> i1
        %l1 = func.call @inrange(%vg, %cm32, %c31) : (i64, i64, i64) -> i1
        %l2 = func.call @inrange(%vgb, %cm8, %c7) : (i64, i64, i64) -> i1
        %l01 = arith.andi %l0, %l1 : i1
        %luma = arith.andi %l01, %l2 : i1
        %p3 = scf.if %small -> (i64) {
          %er = arith.addi %vr, %c2 : i64
          %eg = arith.addi %vg, %c2 : i64
          %eb = arith.addi %vb, %c2 : i64
          %ers = arith.shli %er, %c4 : i64
          %egs = arith.shli %eg, %c2 : i64
          %x0 = arith.ori %op_diff, %ers : i64
          %x1 = arith.ori %x0, %egs : i64
          %x = arith.ori %x1, %eb : i64
          %p = func.call @put(%out, %cap, %pos, %x) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %p : i64
        } else {
          %p4 = scf.if %luma -> (i64) {
            %eg = arith.addi %vg, %c32 : i64
            %x0 = arith.ori %op_luma, %eg : i64
            %er = arith.addi %vgr, %c8 : i64
            %eb = arith.addi %vgb, %c8 : i64
            %ers = arith.shli %er, %c4 : i64
            %x1 = arith.ori %ers, %eb : i64
            %pa1 = func.call @put(%out, %cap, %pos, %x0) : (!llvm.ptr, i64, i64, i64) -> i64
            %pa2 = func.call @put(%out, %cap, %pa1, %x1) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %pa2 : i64
          } else {
            %pa1 = func.call @put(%out, %cap, %pos, %op_rgb) : (!llvm.ptr, i64, i64, i64) -> i64
            %pa2 = func.call @put(%out, %cap, %pa1, %r) : (!llvm.ptr, i64, i64, i64) -> i64
            %pa3 = func.call @put(%out, %cap, %pa2, %g) : (!llvm.ptr, i64, i64, i64) -> i64
            %pa4 = func.call @put(%out, %cap, %pa3, %b) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %pa4 : i64
          }
          scf.yield %p4 : i64
        }
        scf.yield %p3 : i64
      } else {
        %pa1 = func.call @put(%out, %cap, %pos, %op_rgba) : (!llvm.ptr, i64, i64, i64) -> i64
        %pa2 = func.call @put(%out, %cap, %pa1, %r) : (!llvm.ptr, i64, i64, i64) -> i64
        %pa3 = func.call @put(%out, %cap, %pa2, %g) : (!llvm.ptr, i64, i64, i64) -> i64
        %pa4 = func.call @put(%out, %cap, %pa3, %b) : (!llvm.ptr, i64, i64, i64) -> i64
        %pa5 = func.call @put(%out, %cap, %pa4, %a) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %pa5 : i64
      }
      scf.yield %p2 : i64
    }
    return %res : i64
  }

  // Hash slot of pixel v: (3r + 5g + 7b + 11a) mod 64.
  func.func private @slot(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %c63 = arith.constant 63 : i64
    %b = func.call @chan(%v, %c0) : (i64, i64) -> i64
    %g = func.call @chan(%v, %c1) : (i64, i64) -> i64
    %r = func.call @chan(%v, %c2) : (i64, i64) -> i64
    %a = func.call @chan(%v, %c3) : (i64, i64) -> i64
    %h0 = arith.muli %r, %c3 : i64
    %h1 = arith.muli %g, %c5 : i64
    %h2 = arith.muli %b, %c7 : i64
    %h3 = arith.muli %a, %c11 : i64
    %s0 = arith.addi %h0, %h1 : i64
    %s1 = arith.addi %s0, %h2 : i64
    %s2 = arith.addi %s1, %h3 : i64
    %s = arith.andi %s2, %c63 : i64
    return %s : i64
  }
  // Pixel i (0xAARRGGBB as i64) and its predecessor (the start pixel
  // (0, 0, 0, 255) for i = 0).
  func.func private @pix(%px: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v32 = llvm.load %p : !llvm.ptr -> i32
    %v = arith.extui %v32 : i32 to i64
    return %v : i64
  }
  func.func private @prev_of(%px: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %start = arith.constant 4278190080 : i64
    %first = arith.cmpi eq, %i, %c0 : i64
    %r = scf.if %first -> (i64) {
      scf.yield %start : i64
    } else {
      %im1 = arith.subi %i, %c1 : i64
      %v = func.call @pix(%px, %im1) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The reference encoder over pixels [lo, hi) of n from state (pos, run,
  // index; the previous pixel is pixel lo - 1): ops into out from pos, the
  // pending run flushed at 62 repeats and at pixel n - 1.  (pos, run).
  func.func private @enc_range(%px: !llvm.ptr, %lo: i64, %hi: i64, %n: i64, %out: !llvm.ptr, %cap: i64, %pos0: i64, %run0: i64, %index: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c62 = arith.constant 62 : i64
    %c192 = arith.constant 192 : i64
    %nm1 = arith.subi %n, %c1 : i64
    %prev0 = func.call @prev_of(%px, %lo) : (!llvm.ptr, i64) -> i64
    %fin:3 = scf.for %i = %lo to %hi step %c1 iter_args(%pos = %pos0, %prev = %prev0, %run = %run0) -> (i64, i64, i64) : i64 {
      %v = func.call @pix(%px, %i) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %v, %prev : i64
      %r:2 = scf.if %same -> (i64, i64) {
        %run1 = arith.addi %run, %c1 : i64
        %full = arith.cmpi eq, %run1, %c62 : i64
        %last = arith.cmpi eq, %i, %nm1 : i64
        %flush = arith.ori %full, %last : i1
        %rr:2 = scf.if %flush -> (i64, i64) {
          %rm1 = arith.subi %run1, %c1 : i64
          %op = arith.ori %c192, %rm1 : i64
          %np = func.call @put(%out, %cap, %pos, %op) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %np, %c0 : i64, i64
        } else {
          scf.yield %pos, %run1 : i64, i64
        }
        scf.yield %rr#0, %rr#1 : i64, i64
      } else {
        %pending = arith.cmpi ne, %run, %c0 : i64
        %p1 = scf.if %pending -> (i64) {
          %rm1 = arith.subi %run, %c1 : i64
          %op = arith.ori %c192, %rm1 : i64
          %np = func.call @put(%out, %cap, %pos, %op) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %np : i64
        } else {
          scf.yield %pos : i64
        }
        %p2 = func.call @chunk(%out, %cap, %p1, %v, %prev, %index) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
        scf.yield %p2, %c0 : i64, i64
      }
      scf.yield %r#0, %v, %r#1 : i64, i64, i64
    }
    return %fin#0, %fin#2 : i64, i64
  }

  // Pass 1 of the parallel form over chunk record q = pixels [lo, hi):
  // per hash slot the last pixel the chunk codes as anything but a run
  // (exactly the pixels the reference encoder stores in its index), whether
  // every pixel repeats its predecessor, and the repeats ending the chunk.
  func.func private @scan_part(%px: !llvm.ptr, %lo: i64, %hi: i64, %q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %prev0 = func.call @prev_of(%px, %lo) : (!llvm.ptr, i64) -> i64
    %r:4 = scf.for %i = %lo to %hi step %c1 iter_args(%prev = %prev0, %mask = %c0, %trail = %c0, %coded = %c0) -> (i64, i64, i64, i64) : i64 {
      %v = func.call @pix(%px, %i) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %v, %prev : i64
      %o:3 = scf.if %same -> (i64, i64, i64) {
        %t1 = arith.addi %trail, %c1 : i64
        scf.yield %mask, %t1, %coded : i64, i64, i64
      } else {
        %s = func.call @slot(%v) : (i64) -> i64
        %v32 = arith.trunci %v : i64 to i32
        layout.store %v32, %q, @qoi_part::@last[%s] : i32, !llvm.ptr
        %bit = arith.shli %c1, %s : i64
        %m1 = arith.ori %mask, %bit : i64
        scf.yield %m1, %c0, %c1 : i64, i64, i64
      }
      scf.yield %v, %o#0, %o#1, %o#2 : i64, i64, i64, i64
    }
    layout.store %r#1, %q, @qoi_part::@mask : i64, !llvm.ptr
    layout.store %r#2, %q, @qoi_part::@trail : i64, !llvm.ptr
    %allrun = arith.cmpi eq, %r#3, %c0 : i64
    %ar = arith.extui %allrun : i1 to i64
    layout.store %ar, %q, @qoi_part::@allrun : i64, !llvm.ptr
    return
  }

  // Parallel form over n pixels in K = ceil(n / QOI_CHUNK) chunks (the
  // index and run counter at a chunk's start are functions of the pixels
  // before it): pass 1 (parallel) scans every chunk; a prefix pass in chunk
  // order, O(64 K), gives each chunk its starting index (the previous
  // chunk's, overwritten by the slots it set) and run counter (the
  // previous chunk's plus its length when it is all repeats, else its
  // trailing repeats, modulo 62, the flush length); pass 2 (parallel) runs
  // the reference encoder on every chunk from that state into its own
  // buffer (at most 5 bytes per pixel); the buffers are copied to their
  // offsets (a prefix sum of the lengths) in parallel.  The bytes equal
  // the single pass's.  Returns the end position (bytes past cap counted)
  // or -ENOMEM when the buffers do not fit (the caller encodes serially).
  func.func private @enc_par(%px: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64, %pos0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c62 = arith.constant 62 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ch = layout.constant @QOI_CHUNK
    %chm1 = arith.subi %ch, %c1 : i64
    %n1 = arith.addi %n, %chm1 : i64
    %k = arith.divui %n1, %ch : i64
    %qsz = layout.size @qoi_part
    %qb = arith.muli %k, %qsz : i64
    %parts = llvm.call @alloc_zeroed(%qb) : (i64) -> !llvm.ptr
    %nop = llvm.icmp "eq" %parts, %null : !llvm.ptr
    %res = scf.if %nop -> (i64) {
      scf.yield %enomem : i64
    } else {
      work.parallel_for %c0 to %k grain %c1 {
      ^bb0(%j: i64):
        %qo = arith.muli %j, %qsz : i64
        %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lo = arith.muli %j, %ch : i64
        %hi0 = arith.addi %lo, %ch : i64
        %hi = arith.minui %hi0, %n : i64
        func.call @scan_part(%px, %lo, %hi, %q) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        %len = arith.subi %hi, %lo : i64
        %bytes = arith.muli %len, %c5 : i64
        %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        layout.store %b, %q, @qoi_part::@buf : !llvm.ptr, !llvm.ptr
        work.parallel_yield
      }
      // Starting states in chunk order (chunk 0: empty index, no run).
      scf.for %j = %c1 to %k step %c1 : i64 {
        %jm1 = arith.subi %j, %c1 : i64
        %po = arith.muli %jm1, %qsz : i64
        %p = llvm.getelementptr %parts[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %qo = arith.muli %j, %qsz : i64
        %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mask = layout.load %p, @qoi_part::@mask : !llvm.ptr -> i64
        scf.for %s = %c0 to %c64 step %c1 : i64 {
          %bit0 = arith.shrui %mask, %s : i64
          %bit = arith.andi %bit0, %c1 : i64
          %set = arith.cmpi ne, %bit, %c0 : i64
          %a = layout.load %p, @qoi_part::@last[%s] : !llvm.ptr -> i32
          %b = layout.load %p, @qoi_part::@index[%s] : !llvm.ptr -> i32
          %v = arith.select %set, %a, %b : i32
          layout.store %v, %q, @qoi_part::@index[%s] : i32, !llvm.ptr
        }
        %ar = layout.load %p, @qoi_part::@allrun : !llvm.ptr -> i64
        %all = arith.cmpi ne, %ar, %c0 : i64
        %r0 = layout.load %p, @qoi_part::@run : !llvm.ptr -> i64
        %lo = arith.muli %jm1, %ch : i64
        %hi0 = arith.addi %lo, %ch : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %sum = arith.addi %r0, %len : i64
        %tr = layout.load %p, @qoi_part::@trail : !llvm.ptr -> i64
        %r1 = arith.select %all, %sum, %tr : i64
        %r = arith.remui %r1, %c62 : i64
        layout.store %r, %q, @qoi_part::@run : i64, !llvm.ptr
      }
      %oom = scf.for %j = %c0 to %k step %c1 iter_args(%o = %c0) -> (i64) : i64 {
        %qo = arith.muli %j, %qsz : i64
        %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = layout.load %q, @qoi_part::@buf : !llvm.ptr -> !llvm.ptr
        %none = llvm.icmp "eq" %b, %null : !llvm.ptr
        %x = arith.extui %none : i1 to i64
        %o2 = arith.ori %o, %x : i64
        scf.yield %o2 : i64
      }
      %ok = arith.cmpi eq, %oom, %c0 : i64
      %r = scf.if %ok -> (i64) {
        work.parallel_for %c0 to %k grain %c1 {
        ^bb0(%j: i64):
          %qo = arith.muli %j, %qsz : i64
          %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %lo = arith.muli %j, %ch : i64
          %hi0 = arith.addi %lo, %ch : i64
          %hi = arith.minui %hi0, %n : i64
          %len = arith.subi %hi, %lo : i64
          %bytes = arith.muli %len, %c5 : i64
          %b = layout.load %q, @qoi_part::@buf : !llvm.ptr -> !llvm.ptr
          %idx = layout.addr %q, @qoi_part::@index : !llvm.ptr
          %run = layout.load %q, @qoi_part::@run : !llvm.ptr -> i64
          %e:2 = func.call @enc_range(%px, %lo, %hi, %n, %b, %bytes, %c0, %run, %idx) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
          layout.store %e#0, %q, @qoi_part::@len : i64, !llvm.ptr
          work.parallel_yield
        }
        // Offsets: chunk j starts after the header and chunks before it;
        // run counts reuse @run as the offset.
        %end = scf.for %j = %c0 to %k step %c1 iter_args(%off = %pos0) -> (i64) : i64 {
          %qo = arith.muli %j, %qsz : i64
          %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %off, %q, @qoi_part::@run : i64, !llvm.ptr
          %len = layout.load %q, @qoi_part::@len : !llvm.ptr -> i64
          %o2 = arith.addi %off, %len : i64
          scf.yield %o2 : i64
        }
        work.parallel_for %c0 to %k grain %c1 {
        ^bb0(%j: i64):
          %qo = arith.muli %j, %qsz : i64
          %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %off = layout.load %q, @qoi_part::@run : !llvm.ptr -> i64
          %len = layout.load %q, @qoi_part::@len : !llvm.ptr -> i64
          %b = layout.load %q, @qoi_part::@buf : !llvm.ptr -> !llvm.ptr
          %in = arith.cmpi ult, %off, %cap : i64
          scf.if %in {
            %room = arith.subi %cap, %off : i64
            %cp = arith.minui %len, %room : i64
            %dst = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            "llvm.intr.memcpy"(%dst, %b, %cp) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          work.parallel_yield
        }
        scf.yield %end : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.for %j = %c0 to %k step %c1 : i64 {
        %qo = arith.muli %j, %qsz : i64
        %q = llvm.getelementptr %parts[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = layout.load %q, @qoi_part::@buf : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%parts) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }

  // 1 when some pixel of px[0, n) is not opaque (alpha below 255).
  func.func private @any_alpha(%px: !llvm.ptr, %n: i64, %par: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %ch = layout.constant @QOI_CHUNK
    %r = scf.if %par -> (i64) {
      %chm1 = arith.subi %ch, %c1 : i64
      %n1 = arith.addi %n, %chm1 : i64
      %k = arith.divui %n1, %ch : i64
      %x = work.parallel_reduce ori %c0 to %k grain %c1 {
      ^bb0(%j: i64):
        %lo = arith.muli %j, %ch : i64
        %hi0 = arith.addi %lo, %ch : i64
        %hi = arith.minui %hi0, %n : i64
        %t = scf.for %i = %lo to %hi step %c1 iter_args(%a0 = %c0) -> (i64) : i64 {
          %v = func.call @pix(%px, %i) : (!llvm.ptr, i64) -> i64
          %a = arith.shrui %v, %c24 : i64
          %na = arith.cmpi ne, %a, %c255 : i64
          %nz = arith.extui %na : i1 to i64
          %a1 = arith.ori %a0, %nz : i64
          scf.yield %a1 : i64
        }
        work.reduce_yield %t
      }
      scf.yield %x : i64
    } else {
      %t = scf.for %i = %c0 to %n step %c1 iter_args(%a0 = %c0) -> (i64) : i64 {
        %v = func.call @pix(%px, %i) : (!llvm.ptr, i64) -> i64
        %a = arith.shrui %v, %c24 : i64
        %na = arith.cmpi ne, %a, %c255 : i64
        %nz = arith.extui %na : i1 to i64
        %a1 = arith.ori %a0, %nz : i64
        scf.yield %a1 : i64
      }
      scf.yield %t : i64
    }
    return %r : i64
  }

  func.func @qoi_encode(%px: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %max = arith.constant 400000000 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %w0 = arith.cmpi eq, %w, %c0 : i64
    %h0 = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %max : i64
    %hb = arith.cmpi ugt, %h, %max : i64
    %b0 = arith.ori %w0, %h0 : i1
    %b1 = arith.ori %wb, %hb : i1
    %b2 = arith.ori %b0, %b1 : i1
    %n = arith.muli %w, %h : i64
    %nb = arith.cmpi ugt, %n, %max : i64
    %bad = arith.ori %b2, %nb : i1
    %res = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %pmin = layout.constant @QOI_PAR_MIN
      %big = arith.cmpi uge, %n, %pmin : i64
      %par = scf.if %big -> (i1) {
        %ok = func.call @sched_parallel_ok() : () -> i1
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %trans = func.call @any_alpha(%px, %n, %par) : (!llvm.ptr, i64, i1) -> i64
      %channels = arith.addi %c3, %trans : i64
      // "qoif" as a big-endian word.
      %mz = arith.constant 1903126886 : i64
      %q1 = func.call @put32be(%out, %cap, %c0, %mz) : (!llvm.ptr, i64, i64, i64) -> i64
      %q2 = func.call @put32be(%out, %cap, %q1, %w) : (!llvm.ptr, i64, i64, i64) -> i64
      %q3 = func.call @put32be(%out, %cap, %q2, %h) : (!llvm.ptr, i64, i64, i64) -> i64
      %q4 = func.call @put(%out, %cap, %q3, %channels) : (!llvm.ptr, i64, i64, i64) -> i64
      %q5 = func.call @put(%out, %cap, %q4, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %pe = scf.if %par -> (i64) {
        %x = func.call @enc_par(%px, %n, %out, %cap, %q5) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %enomem : i64
      }
      %serial = arith.cmpi eq, %pe, %enomem : i64
      %pos = scf.if %serial -> (i64) {
        %index = llvm.alloca %c64 x i32 : (i64) -> !llvm.ptr
        %c256 = arith.constant 256 : i64
        %u = llvm.call @memset(%index, %z8, %c256) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %e:2 = func.call @enc_range(%px, %c0, %n, %n, %out, %cap, %q5, %c0, %index) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
        scf.yield %e#0 : i64
      } else {
        scf.yield %pe : i64
      }
      %e = scf.for %k = %c0 to %c7 step %c1 iter_args(%p = %pos) -> (i64) : i64 {
        %np = func.call @put(%out, %cap, %p, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %np : i64
      }
      %end = func.call @put(%out, %cap, %e, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %over = arith.cmpi ugt, %end, %cap : i64
      %r = arith.select %over, %enospc, %end : i64
      scf.yield %r : i64
    }
    return %res : i64
  }
}
