// Image scaling for 32-bit pixels (four 8-bit channels per i32 word).
//
// scale_fit(sw, sh, dw, dh, out) stores out = {w, h}: the largest size with
// the source's aspect ratio that fits in dw x dh (w = dw and
// h = round(sh * dw / sw), or h = dh and w = round(sw * dh / sh), whichever
// fits; each at least 1).  Returns 0, or -1 for a zero dimension.  O(1).
//
// Area averaging ("pixel mixing"): destination pixel (x, y) of a dw x dh
// image made from a sw x sh source covers the source rectangle
// [x sw / dw, (x + 1) sw / dw) x [y sh / dh, (y + 1) sh / dh); each channel
// is the mean of the source pixels weighted by their overlap with it,
// computed exactly in integers (source pixel i spans [i dw, (i + 1) dw) in
// units of 1 / dw, so the weights of one destination pixel sum to sw * sh)
// and rounded to nearest.  Shrinking averages every covered pixel (no
// aliasing); enlarging replicates pixels and blends the two neighbours a
// destination pixel straddles.
//
// The scaler streams over source rows, so a producer (the JPEG decoder's
// fused colour conversion, media/codec/jpeg.mlir) never needs the whole
// source image: the weight wx * wy of a source pixel factors, so each
// pushed source row is first reduced horizontally to h[x] = sum wx * c
// per destination column, then added with weight wy to every destination
// row it overlaps.  Destination rows are disjoint intervals of the source's
// vertical axis, so at most one of them spans the boundary between two
// source rows: its partial sums are the only state kept between pushes.  A
// row whose last source row arrived is rounded and written.  All sums are
// exact integers, so the result does not depend on how the rows are split
// between scalers (bit-identical to one scale_area call).
//
//   scale_area_rows(sh, dh, a, b, out)  out = {y0, y1}: the destination rows
//       that source rows [a, b) determine completely (y0 = ceil(a dh / sh),
//       y1 = floor(b dh / sh); none when y1 <= y0).  O(1).
//   scale_area_new(dst, dstride, sw, sh, dw, dh, y0, y1) -> st | null (no
//       memory): a scaler writing destination rows [y0, y1) of dst (dw
//       words per row, rows dstride bytes apart: a sub-rectangle of a
//       larger surface when dstride > dw * 4).  O(dw) space.
//   scale_area_need(st, out) -> y1 - y0: out = {first, end}, the source rows
//       it needs.  O(1).
//   scale_area_push(st, row): the next source row (sw words), starting at
//       `first`; every row of [first, end) exactly once, in order.
//       O(dw (sw / dw + 2) + dw (dh / sh + 2)).
//   scale_area_free(st)
//   scale_area(src, sw, sh, dst, dstride, dw, dh) -> dw * dh | -ENOMEM:
//       scale_area_hook without a hook.
//   scale_area_hook(src, sw, sh, dst, dstride, dw, dh, hook, ctx) -> dw * dh
//       | -ENOMEM | -ECANCELED: the whole image (rows dstride bytes apart), split into bands of 32 destination rows that run as one
//       work.parallel_for (task context only); each band has its own scaler
//       and pushes the source rows it needs (a source row straddling two
//       bands is reduced by both).  O(sh (sw + dw) + dh dw) work plus
//       O((dh / 32) sw) for the shared rows, O(dw) space per running band.
//       Measured (test_scale_hook, 4096x3072 -> 1280x960, CPUS=1 vs 4)
//       (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots): 250 / 77 ms (3.3x).
module {
  llvm.func @sched_membw_note(i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func @scale_fit(%sw: i64, %sh: i64, %dw: i64, %dh: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %z1 = arith.cmpi eq, %sw, %c0 : i64
    %z2 = arith.cmpi eq, %sh, %c0 : i64
    %z3 = arith.cmpi eq, %dw, %c0 : i64
    %z4 = arith.cmpi eq, %dh, %c0 : i64
    %za = arith.ori %z1, %z2 : i1
    %zb = arith.ori %z3, %z4 : i1
    %zero = arith.ori %za, %zb : i1
    cf.cond_br %zero, ^bad, ^fit
  ^fit:
    // Width-limited when sw * dh >= sh * dw.
    %a = arith.muli %sw, %dh : i64
    %b = arith.muli %sh, %dw : i64
    %wide = arith.cmpi uge, %a, %b : i64
    %hsw = arith.shrui %sw, %c1 : i64
    %hn = arith.muli %sh, %dw : i64
    %hn1 = arith.addi %hn, %hsw : i64
    %h0 = arith.divui %hn1, %sw : i64
    %hsh = arith.shrui %sh, %c1 : i64
    %wn = arith.muli %sw, %dh : i64
    %wn1 = arith.addi %wn, %hsh : i64
    %w0 = arith.divui %wn1, %sh : i64
    %w1 = arith.select %wide, %dw, %w0 : i64
    %h1 = arith.select %wide, %h0, %dh : i64
    %w2 = arith.maxui %w1, %c1 : i64
    %h2 = arith.maxui %h1, %c1 : i64
    %w = arith.minui %w2, %dw : i64
    %h = arith.minui %h2, %dh : i64
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %out : i64, !llvm.ptr
    llvm.store %h, %p1 : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %cm1 : i64
  }

  // Overlap of source cell i ([i d, (i + 1) d)) with [lo, hi).
  func.func private @overlap(%i: i64, %d: i64, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = arith.muli %i, %d : i64
    %i1 = arith.addi %i, %c1 : i64
    %e = arith.muli %i1, %d : i64
    %a = arith.maxsi %s, %lo : i64
    %b = arith.minsi %e, %hi : i64
    %len = arith.subi %b, %a : i64
    %r = arith.maxsi %len, %c0 : i64
    return %r : i64
  }

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  func.func @scale_area_rows(%sh: i64, %dh: i64, %a: i64, %b: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ad = arith.muli %a, %dh : i64
    %sh1 = arith.subi %sh, %c1 : i64
    %ad1 = arith.addi %ad, %sh1 : i64
    %y0 = arith.divui %ad1, %sh : i64
    %bd = arith.muli %b, %dh : i64
    %y1 = arith.divui %bd, %sh : i64
    func.call @st(%out, %c0, %y0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %y1) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  func.func @scale_area_new(%dst: !llvm.ptr, %dstride: i64, %sw: i64, %sh: i64, %dw: i64, %dh: i64, %y0: i64, %y1: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rows = arith.subi %y1, %y0 : i64
    %some = arith.cmpi sgt, %rows, %c0 : i64
    // first = y0 sh / dh, end = ((y1 sh - 1) / dh) + 1; nothing when empty.
    %f0 = arith.muli %y0, %sh : i64
    %first0 = arith.divui %f0, %dh : i64
    %e0 = arith.muli %y1, %sh : i64
    %e1 = arith.subi %e0, %c1 : i64
    %e2 = arith.divui %e1, %dh : i64
    %end0 = arith.addi %e2, %c1 : i64
    %first = arith.select %some, %first0, %c0 : i64
    %end = arith.select %some, %end0, %c0 : i64
    %hdr = layout.size @scale_st
    %row = arith.muli %dw, %c32 : i64
    %sums = arith.addi %row, %row : i64
    %bytes = arith.addi %hdr, %sums : i64
    %s = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %s, %null : !llvm.ptr
    scf.if %isnull {
    } else {
      %hs = llvm.getelementptr %s[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ac = llvm.getelementptr %hs[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %dst, %s, @scale_st::@dst : !llvm.ptr, !llvm.ptr
      layout.store %dstride, %s, @scale_st::@dstride : i64, !llvm.ptr
      layout.store %sw, %s, @scale_st::@sw : i64, !llvm.ptr
      layout.store %sh, %s, @scale_st::@sh : i64, !llvm.ptr
      layout.store %dw, %s, @scale_st::@dw : i64, !llvm.ptr
      layout.store %dh, %s, @scale_st::@dh : i64, !llvm.ptr
      layout.store %y0, %s, @scale_st::@y0 : i64, !llvm.ptr
      layout.store %y1, %s, @scale_st::@y1 : i64, !llvm.ptr
      layout.store %first, %s, @scale_st::@first : i64, !llvm.ptr
      layout.store %end, %s, @scale_st::@end : i64, !llvm.ptr
      layout.store %first, %s, @scale_st::@next : i64, !llvm.ptr
      layout.store %hs, %s, @scale_st::@hsum : !llvm.ptr, !llvm.ptr
      layout.store %ac, %s, @scale_st::@acc : !llvm.ptr, !llvm.ptr
    }
    return %s : !llvm.ptr
  }

  func.func @scale_area_need(%s: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %first = layout.load %s, @scale_st::@first : !llvm.ptr -> i64
    %end = layout.load %s, @scale_st::@end : !llvm.ptr -> i64
    %y0 = layout.load %s, @scale_st::@y0 : !llvm.ptr -> i64
    %y1 = layout.load %s, @scale_st::@y1 : !llvm.ptr -> i64
    func.call @st(%out, %c0, %first) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %end) : (!llvm.ptr, i64, i64) -> ()
    %n = arith.subi %y1, %y0 : i64
    %r = arith.maxsi %n, %c0 : i64
    return %r : i64
  }

  func.func @scale_area_free(%s: !llvm.ptr) {
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }

  // h[4 x + k] = sum over the source pixels sx overlapping destination
  // column x of wx * channel k (B, G, R, A).
  func.func private @hpass(%row: !llvm.ptr, %sw: i64, %dw: i64, %h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    scf.for %x = %c0 to %dw step %c1 : i64 {
      %xlo = arith.muli %x, %sw : i64
      %x1 = arith.addi %x, %c1 : i64
      %xhi = arith.muli %x1, %sw : i64
      %sx0 = arith.divui %xlo, %dw : i64
      %xhi1 = arith.subi %xhi, %c1 : i64
      %sx1 = arith.divui %xhi1, %dw : i64
      %sx_end = arith.addi %sx1, %c1 : i64
      %acc:4 = scf.for %sx = %sx0 to %sx_end step %c1 iter_args(%ab = %c0, %ag = %c0, %ar = %c0, %aa = %c0) -> (i64, i64, i64, i64) : i64 {
        %wx = func.call @overlap(%sx, %dw, %xlo, %xhi) : (i64, i64, i64, i64) -> i64
        %sp = llvm.getelementptr %row[%sx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v32 = llvm.load %sp : !llvm.ptr -> i32
        %v = arith.extui %v32 : i32 to i64
        %b = arith.andi %v, %c255 : i64
        %g0 = arith.shrui %v, %c8 : i64
        %g = arith.andi %g0, %c255 : i64
        %r0 = arith.shrui %v, %c16 : i64
        %r = arith.andi %r0, %c255 : i64
        %a = arith.shrui %v, %c24 : i64
        %bw = arith.muli %b, %wx : i64
        %gw = arith.muli %g, %wx : i64
        %rw = arith.muli %r, %wx : i64
        %aw = arith.muli %a, %wx : i64
        %nb = arith.addi %ab, %bw : i64
        %ng = arith.addi %ag, %gw : i64
        %nr = arith.addi %ar, %rw : i64
        %na = arith.addi %aa, %aw : i64
        scf.yield %nb, %ng, %nr, %na : i64, i64, i64, i64
      }
      %i = arith.muli %x, %c4 : i64
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %i3 = arith.addi %i, %c3 : i64
      func.call @st(%h, %i, %acc#0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%h, %i1, %acc#1) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%h, %i2, %acc#2) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%h, %i3, %acc#3) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // acc + wy h for sum k of column x; when `final`, the rounded mean (and
  // acc cleared), else the new partial sum (stored in acc).
  func.func private @vsum(%acc: !llvm.ptr, %h: !llvm.ptr, %i: i64, %wy: i64, %final: i1, %half: i64, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %a = func.call @ld(%acc, %i) : (!llvm.ptr, i64) -> i64
    %hv = func.call @ld(%h, %i) : (!llvm.ptr, i64) -> i64
    %p = arith.muli %hv, %wy : i64
    %s = arith.addi %a, %p : i64
    %r = scf.if %final -> (i64) {
      func.call @st(%acc, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      %sh = arith.addi %s, %half : i64
      %m = arith.divui %sh, %total : i64
      scf.yield %m : i64
    } else {
      func.call @st(%acc, %i, %s) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @scale_area_push(%s: !llvm.ptr, %row: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %dst = layout.load %s, @scale_st::@dst : !llvm.ptr -> !llvm.ptr
    %dstride = layout.load %s, @scale_st::@dstride : !llvm.ptr -> i64
    %sw = layout.load %s, @scale_st::@sw : !llvm.ptr -> i64
    %sh = layout.load %s, @scale_st::@sh : !llvm.ptr -> i64
    %dw = layout.load %s, @scale_st::@dw : !llvm.ptr -> i64
    %dh = layout.load %s, @scale_st::@dh : !llvm.ptr -> i64
    %y0 = layout.load %s, @scale_st::@y0 : !llvm.ptr -> i64
    %y1 = layout.load %s, @scale_st::@y1 : !llvm.ptr -> i64
    %sy = layout.load %s, @scale_st::@next : !llvm.ptr -> i64
    %h = layout.load %s, @scale_st::@hsum : !llvm.ptr -> !llvm.ptr
    %acc = layout.load %s, @scale_st::@acc : !llvm.ptr -> !llvm.ptr
    %sy1 = arith.addi %sy, %c1 : i64
    layout.store %sy1, %s, @scale_st::@next : i64, !llvm.ptr
    %total = arith.muli %sw, %sh : i64
    %half = arith.shrui %total, %c1 : i64
    func.call @hpass(%row, %sw, %dw, %h) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    // Destination rows overlapping source row sy: [sy dh / sh,
    // ((sy + 1) dh - 1) / sh], limited to [y0, y1).
    %lo0 = arith.muli %sy, %dh : i64
    %ya0 = arith.divui %lo0, %sh : i64
    %hi0 = arith.muli %sy1, %dh : i64
    %hi1 = arith.subi %hi0, %c1 : i64
    %yb0 = arith.divui %hi1, %sh : i64
    %yb1 = arith.addi %yb0, %c1 : i64
    %ya = arith.maxsi %ya0, %y0 : i64
    %yb = arith.minsi %yb1, %y1 : i64
    scf.for %y = %ya to %yb step %c1 : i64 {
      %ylo = arith.muli %y, %sh : i64
      %yn = arith.addi %y, %c1 : i64
      %yhi = arith.muli %yn, %sh : i64
      %wy = func.call @overlap(%sy, %dh, %ylo, %yhi) : (i64, i64, i64, i64) -> i64
      // Row y is complete once its last source row, (yhi - 1) / dh, is in.
      %yhi1 = arith.subi %yhi, %c1 : i64
      %lastsrc = arith.divui %yhi1, %dh : i64
      %final = arith.cmpi eq, %lastsrc, %sy : i64
      %dro = arith.muli %y, %dstride : i64
      %drow = llvm.getelementptr %dst[%dro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %x = %c0 to %dw step %c1 : i64 {
        %i = arith.muli %x, %c4 : i64
        %i1 = arith.addi %i, %c1 : i64
        %i2 = arith.addi %i, %c2 : i64
        %i3 = arith.addi %i, %c3 : i64
        %b = func.call @vsum(%acc, %h, %i, %wy, %final, %half, %total) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64, i64) -> i64
        %g = func.call @vsum(%acc, %h, %i1, %wy, %final, %half, %total) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64, i64) -> i64
        %r = func.call @vsum(%acc, %h, %i2, %wy, %final, %half, %total) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64, i64) -> i64
        %a = func.call @vsum(%acc, %h, %i3, %wy, %final, %half, %total) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i64, i64) -> i64
        scf.if %final {
          %gs = arith.shli %g, %c8 : i64
          %rs = arith.shli %r, %c16 : i64
          %as = arith.shli %a, %c24 : i64
          %p1 = arith.ori %b, %gs : i64
          %p2 = arith.ori %p1, %rs : i64
          %p3 = arith.ori %p2, %as : i64
          %dp = llvm.getelementptr %drow[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %o32 = arith.trunci %p3 : i64 to i32
          llvm.store %o32, %dp : i32, !llvm.ptr
        }
      }
    }
    return
  }

  func.func @scale_area(%src: !llvm.ptr, %sw: i64, %sh: i64, %dst: !llvm.ptr, %dstride: i64, %dw: i64, %dh: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @scale_area_hook(%src, %sw, %sh, %dst, %dstride, %dw, %dh, %null, %null)
        : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // The banded scaler both scale_area and the background view
  // (media/view.mlir) run.  hook(ctx, y0, y1) -> stop (null: none) is
  // called with an empty range [y0, y0) before a band starts and with
  // [y0, y1) once its rows are final; a nonzero result skips every band
  // not yet started and the call returns -ECANCELED.
  func.func @scale_area_hook(%src: !llvm.ptr, %sw: i64, %sh: i64, %dst: !llvm.ptr, %dstride: i64, %dw: i64, %dh: i64, %hook: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %ecanceled = arith.constant -125 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hooked = llvm.icmp "ne" %hook, %null : !llvm.ptr
    // Bands write disjoint destination rows; an allocation failure or a
    // stop in any band is recorded in %err (atomic: bands run
    // concurrently).
    %err = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %err : i64, !llvm.ptr
    %dh31 = arith.addi %dh, %c31 : i64
    %nb = arith.divui %dh31, %c32 : i64
    work.parallel_for %c0 to %nb {
    ^bb0(%b: i64):
      %y0 = arith.muli %b, %c32 : i64
      %y0e = arith.addi %y0, %c32 : i64
      %y1 = arith.minui %y0e, %dh : i64
      %e0 = llvm.load %err atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %pre = scf.if %hooked -> (i64) {
        %q = llvm.call %hook(%ctx, %y0, %y0) : !llvm.ptr, (!llvm.ptr, i64, i64) -> i64
        scf.yield %q : i64
      } else {
        scf.yield %c0 : i64
      }
      %prestop = arith.cmpi ne, %pre, %c0 : i64
      scf.if %prestop {
        llvm.store %ecanceled, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %e0ok = arith.cmpi eq, %e0, %c0 : i64
      %pregone = arith.cmpi eq, %pre, %c0 : i64
      %go = arith.andi %e0ok, %pregone : i1
      scf.if %go {
      %s = func.call @scale_area_new(%dst, %dstride, %sw, %sh, %dw, %dh, %y0, %y1)
          : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %isnull = llvm.icmp "eq" %s, %null : !llvm.ptr
      scf.if %isnull {
        llvm.store %enomem, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        %first = layout.load %s, @scale_st::@first : !llvm.ptr -> i64
        %end = layout.load %s, @scale_st::@end : !llvm.ptr -> i64
        scf.for %sy = %first to %end step %c1 : i64 {
          %off = arith.muli %sy, %sw : i64
          %row = llvm.getelementptr %src[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          func.call @scale_area_push(%s, %row) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @scale_area_free(%s) : (!llvm.ptr) -> ()
        // Source rows read and destination rows written, 4 bytes a pixel
        // (sched/membw.mlir).
        %srows = arith.subi %end, %first : i64
        %drows = arith.subi %y1, %y0 : i64
        %sp = arith.muli %srows, %sw : i64
        %dp = arith.muli %drows, %dw : i64
        %px = arith.addi %sp, %dp : i64
        %c4b = arith.constant 4 : i64
        %bytes = arith.muli %px, %c4b : i64
        llvm.call @sched_membw_note(%bytes) : (i64) -> ()
        scf.if %hooked {
          %q = llvm.call %hook(%ctx, %y0, %y1) : !llvm.ptr, (!llvm.ptr, i64, i64) -> i64
          %stop = arith.cmpi ne, %q, %c0 : i64
          scf.if %stop {
            llvm.store %ecanceled, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
          }
        }
      }
      }
      work.parallel_yield
    }
    %e = llvm.load %err atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %failed = arith.cmpi ne, %e, %c0 : i64
    %n = arith.muli %dw, %dh : i64
    %r = arith.select %failed, %e, %n : i64
    return %r : i64
  }
}
