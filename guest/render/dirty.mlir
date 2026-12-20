// Damage tracking for one presented surface (spec §16.7: tile bitmaps and
// merged damage rectangles).  The retained scene (render/scene.mlir)
// embeds one tracker and marks every edit's old and new bounds in it; the
// compositor keeps one per flipped surface for its stale region
// (render/compositor.mlir).
//
// The surface is cut into square damage tiles of T = 64 * 2^k pixels, the
// smallest such size giving at most 64 columns and 64 rows (T = 64, the
// tile grid of render/tilebin.mlir, for surfaces up to 4096 x 4096): a
// bitmap of one 64-bit word per tile row.  Damage is the set of marked
// tiles.  A tracker is a caller-owned 560-byte object (@dirty in
// guest/layout/render.mlir): tile size, columns, rows, surface width and
// height, the number of marked tiles, then the 64 row words.  The caller
// serialises access (one task owns a tracker at a time).
//
// dirty_rects turns the marked tiles into at most `max` disjoint
// rectangles covering them, for the consumers that work per rectangle
// (one TRANSFER_TO_HOST_2D, one copy-forward blit, one bin region per
// rectangle).  Cost model: a region costs its shaded area plus a fixed
// K = 2 tiles (its transfer command with the device round trip, its copy
// and binning set-up, assumed worth about two 64 x 64 tiles of shading);
// merging regions into their bounding box saves K per region removed and
// costs the bounding box's extra (unmarked) tiles.  The tiles are scanned
// row by row, each maximal run of marked tiles in a row (found with
// count-trailing-zeros) taken in turn.  A run joins the region whose
// merge gains most, gain = K * (regions absorbed) - (tiles the merged
// box adds beyond the absorbed regions' boxes and the run's own tiles),
// where the merged box first grows to absorb every region it meets, so
// regions stay disjoint.  It joins when the gain is not negative, when it
// overlaps a region already, or when `max` regions exist; otherwise it
// starts a region.  So a run directly below a run of the same columns
// extends that box (gain K: row runs merge into boxes), runs of one row
// separated by at most K unmarked tiles merge, and far-apart damage stays
// apart: shading never exceeds the marked tiles by more than K tiles per
// region saved.  Rectangles are in pixels, clipped to the surface.
//
//   dirty_init(t, width, height)   no damage, tiles sized for the surface
//   dirty_add(t, x, y, w, h)       marks every tile meeting the rectangle
//                                  (clipped to the surface)
//   dirty_merge(t, src)            marks the pixels of src's tiles in t
//   dirty_clear(t)                 no damage
//   dirty_tiles(t) -> marked tiles
//   dirty_rects(t, out, max) -> n  n <= min(max, 64) disjoint {x, y, w,
//       h} rectangles at out covering the damage (above); t unchanged
//       (max below 1 counts as 1)
// dirty_add is O(rows of the rectangle); dirty_merge O(64 + runs of src);
// dirty_rects O(64 + runs * max^3) (max is a small caller constant; the
// compositor uses 16).
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  func.func @dirty_init(%t: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %z = arith.constant 0 : i8
    %n = layout.size @dirty
    %r = llvm.call @memset(%t, %z, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %w0 = arith.maxsi %w, %c0 : i64
    %h0 = arith.maxsi %h, %c0 : i64
    %big = arith.maxsi %w0, %h0 : i64
    // T doubles until 64 tiles of T cover the larger side.
    %tile = scf.while (%s = %c64) : (i64) -> i64 {
      %span = arith.muli %s, %c64 : i64
      %small = arith.cmpi slt, %span, %big : i64
      scf.condition(%small) %s : i64
    } do {
    ^bb0(%s: i64):
      %s2 = arith.muli %s, %c2 : i64
      scf.yield %s2 : i64
    }
    %tm1 = arith.subi %tile, %c1 : i64
    %wr = arith.addi %w0, %tm1 : i64
    %hr = arith.addi %h0, %tm1 : i64
    %cols = arith.divsi %wr, %tile : i64
    %rows = arith.divsi %hr, %tile : i64
    layout.store %tile, %t, @dirty::@tile : i64, !llvm.ptr
    layout.store %cols, %t, @dirty::@cols : i64, !llvm.ptr
    layout.store %rows, %t, @dirty::@rows : i64, !llvm.ptr
    layout.store %w0, %t, @dirty::@width : i64, !llvm.ptr
    layout.store %h0, %t, @dirty::@height : i64, !llvm.ptr
    return
  }

  func.func @dirty_clear(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = arith.constant 0 : i8
    %words = arith.constant 512 : i64
    %bits = layout.addr %t, @dirty::@bits : !llvm.ptr
    %r = llvm.call @memset(%bits, %z, %words) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %c0, %t, @dirty::@count : i64, !llvm.ptr
    return
  }

  func.func @dirty_tiles(%t: !llvm.ptr) -> i64 {
    %n = layout.load %t, @dirty::@count : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @dirty_add(%t: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %ones = arith.constant -1 : i64
    %sw = layout.load %t, @dirty::@width : !llvm.ptr -> i64
    %sh = layout.load %t, @dirty::@height : !llvm.ptr -> i64
    %tile = layout.load %t, @dirty::@tile : !llvm.ptr -> i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %x0 = arith.maxsi %x, %c0 : i64
    %y0 = arith.maxsi %y, %c0 : i64
    %x1 = arith.minsi %xe, %sw : i64
    %y1 = arith.minsi %ye, %sh : i64
    %hx = arith.cmpi slt, %x0, %x1 : i64
    %hy = arith.cmpi slt, %y0, %y1 : i64
    %some = arith.andi %hx, %hy : i1
    scf.if %some {
      %tx0 = arith.divsi %x0, %tile : i64
      %ty0 = arith.divsi %y0, %tile : i64
      %lx = arith.subi %x1, %c1 : i64
      %ly = arith.subi %y1, %c1 : i64
      %tx1 = arith.divsi %lx, %tile : i64
      %ty1 = arith.divsi %ly, %tile : i64
      // Columns tx0..tx1 (both below 64).
      %lo = arith.shli %ones, %tx0 : i64
      %sr = arith.subi %c63, %tx1 : i64
      %hi = arith.shrui %ones, %sr : i64
      %mask = arith.andi %lo, %hi : i64
      %ty1e = arith.addi %ty1, %c1 : i64
      %added = scf.for %r = %ty0 to %ty1e step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %old = layout.load %t, @dirty::@bits[%r] : !llvm.ptr -> i64
        %new = arith.ori %old, %mask : i64
        layout.store %new, %t, @dirty::@bits[%r] : i64, !llvm.ptr
        %po = math.ctpop %old : i64
        %pn = math.ctpop %new : i64
        %d = arith.subi %pn, %po : i64
        %a = arith.addi %acc, %d : i64
        scf.yield %a : i64
      }
      %n = layout.load %t, @dirty::@count : !llvm.ptr -> i64
      %n1 = arith.addi %n, %added : i64
      layout.store %n1, %t, @dirty::@count : i64, !llvm.ptr
    }
    return
  }

  // The first run of set bits in w at or after bit `from`: (start, end),
  // or (64, 64) when there is none.
  func.func private @run(%w: i64, %from: i64) -> (i64, i64) {
    %c64 = arith.constant 64 : i64
    %ones = arith.constant -1 : i64
    %end = arith.cmpi uge, %from, %c64 : i64
    %r:2 = scf.if %end -> (i64, i64) {
      scf.yield %c64, %c64 : i64, i64
    } else {
      %keep = arith.shli %ones, %from : i64
      %v = arith.andi %w, %keep : i64
      %s = math.cttz %v : i64
      %inv = arith.xori %v, %ones : i64
      %none = arith.cmpi eq, %s, %c64 : i64
      %e = scf.if %none -> (i64) {
        scf.yield %c64 : i64
      } else {
        // Clear the bits below s in the complement: the first zero at or
        // after s ends the run.
        %below = arith.shli %ones, %s : i64
        %z = arith.andi %inv, %below : i64
        %e2 = math.cttz %z : i64
        scf.yield %e2 : i64
      }
      scf.yield %s, %e : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @dirty_merge(%t: !llvm.ptr, %src: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %rows = layout.load %src, @dirty::@rows : !llvm.ptr -> i64
    %tile = layout.load %src, @dirty::@tile : !llvm.ptr -> i64
    scf.for %r = %c0 to %rows step %c1 : i64 {
      %w = layout.load %src, @dirty::@bits[%r] : !llvm.ptr -> i64
      %y = arith.muli %r, %tile : i64
      %fin = scf.while (%from = %c0) : (i64) -> i64 {
        %more = arith.cmpi ult, %from, %c64 : i64
        scf.condition(%more) %from : i64
      } do {
      ^bb0(%f: i64):
        %s, %e = func.call @run(%w, %f) : (i64, i64) -> (i64, i64)
        %found = arith.cmpi ult, %s, %c64 : i64
        scf.if %found {
          %x = arith.muli %s, %tile : i64
          %n = arith.subi %e, %s : i64
          %pw = arith.muli %n, %tile : i64
          func.call @dirty_add(%t, %x, %y, %pw, %tile) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        }
        scf.yield %e : i64
      }
    }
    return
  }

  // Region k of the scratch list: 4 words {x0, y0, x1, y1} in tile units
  // (x1, y1 exclusive).
  func.func private @reg(%g: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %o = arith.muli %k, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @word(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @set_word(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @meets(%a0: i64, %b0: i64, %a1: i64, %b1: i64, %r: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %x0 = func.call @word(%r, %c0) : (!llvm.ptr, i64) -> i64
    %y0 = func.call @word(%r, %c1) : (!llvm.ptr, i64) -> i64
    %x1 = func.call @word(%r, %c2) : (!llvm.ptr, i64) -> i64
    %y1 = func.call @word(%r, %c3) : (!llvm.ptr, i64) -> i64
    %p = arith.cmpi slt, %x0, %a1 : i64
    %q = arith.cmpi slt, %a0, %x1 : i64
    %u = arith.cmpi slt, %y0, %b1 : i64
    %v = arith.cmpi slt, %b0, %y1 : i64
    %pq = arith.andi %p, %q : i1
    %uv = arith.andi %u, %v : i1
    %m = arith.andi %pq, %uv : i1
    return %m : i1
  }

  // The box of region k grown by the run [rx0, rx1) x [ry, ry + 1) until
  // it meets no further region of the n: bits of `taken` (one per region)
  // name the absorbed regions.  Returns the box, the taken set and the
  // summed area of the absorbed regions' boxes.
  func.func private @closure(%g: !llvm.ptr, %n: i64, %k: i64, %rx0: i64, %ry: i64, %rx1: i64) -> (i64, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %false = arith.constant false
    %r = func.call @reg(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %kx0 = func.call @word(%r, %c0) : (!llvm.ptr, i64) -> i64
    %ky0 = func.call @word(%r, %c1) : (!llvm.ptr, i64) -> i64
    %kx1 = func.call @word(%r, %c2) : (!llvm.ptr, i64) -> i64
    %ky1 = func.call @word(%r, %c3) : (!llvm.ptr, i64) -> i64
    %ry1 = arith.addi %ry, %c1 : i64
    %bx0 = arith.minsi %kx0, %rx0 : i64
    %by0 = arith.minsi %ky0, %ry : i64
    %bx1 = arith.maxsi %kx1, %rx1 : i64
    %by1 = arith.maxsi %ky1, %ry1 : i64
    %kw = arith.subi %kx1, %kx0 : i64
    %kh = arith.subi %ky1, %ky0 : i64
    %ka = arith.muli %kw, %kh : i64
    %kbit = arith.shli %c1, %k : i64
    %res:7 = scf.while (%x0 = %bx0, %y0 = %by0, %x1 = %bx1, %y1 = %by1, %set = %kbit, %area = %ka, %grew = %true)
        : (i64, i64, i64, i64, i64, i64, i1) -> (i64, i64, i64, i64, i64, i64, i1) {
      scf.condition(%grew) %x0, %y0, %x1, %y1, %set, %area, %grew : i64, i64, i64, i64, i64, i64, i1
    } do {
    ^bb0(%x0: i64, %y0: i64, %x1: i64, %y1: i64, %set: i64, %area: i64, %g0: i1):
      %o:7 = scf.for %j = %c0 to %n step %c1 iter_args(%a0 = %x0, %b0 = %y0, %a1 = %x1, %b1 = %y1, %s = %set, %ar = %area, %gr = %false)
          -> (i64, i64, i64, i64, i64, i64, i1) : i64 {
        %jb = arith.shli %c1, %j : i64
        %in = arith.andi %s, %jb : i64
        %fresh = arith.cmpi eq, %in, %c0 : i64
        %rj = func.call @reg(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %m = func.call @meets(%a0, %b0, %a1, %b1, %rj) : (i64, i64, i64, i64, !llvm.ptr) -> i1
        %take = arith.andi %fresh, %m : i1
        %nx:7 = scf.if %take -> (i64, i64, i64, i64, i64, i64, i1) {
          %jx0 = func.call @word(%rj, %c0) : (!llvm.ptr, i64) -> i64
          %jy0 = func.call @word(%rj, %c1) : (!llvm.ptr, i64) -> i64
          %jx1 = func.call @word(%rj, %c2) : (!llvm.ptr, i64) -> i64
          %jy1 = func.call @word(%rj, %c3) : (!llvm.ptr, i64) -> i64
          %u0 = arith.minsi %a0, %jx0 : i64
          %v0 = arith.minsi %b0, %jy0 : i64
          %u1 = arith.maxsi %a1, %jx1 : i64
          %v1 = arith.maxsi %b1, %jy1 : i64
          %jw = arith.subi %jx1, %jx0 : i64
          %jh = arith.subi %jy1, %jy0 : i64
          %ja = arith.muli %jw, %jh : i64
          %s2 = arith.ori %s, %jb : i64
          %ar2 = arith.addi %ar, %ja : i64
          scf.yield %u0, %v0, %u1, %v1, %s2, %ar2, %true : i64, i64, i64, i64, i64, i64, i1
        } else {
          scf.yield %a0, %b0, %a1, %b1, %s, %ar, %gr : i64, i64, i64, i64, i64, i64, i1
        }
        scf.yield %nx#0, %nx#1, %nx#2, %nx#3, %nx#4, %nx#5, %nx#6 : i64, i64, i64, i64, i64, i64, i1
      }
      scf.yield %o#0, %o#1, %o#2, %o#3, %o#4, %o#5, %o#6 : i64, i64, i64, i64, i64, i64, i1
    }
    return %res#0, %res#1, %res#2, %res#3, %res#4, %res#5 : i64, i64, i64, i64, i64, i64
  }

  // Adds the run [rx0, rx1) of tile row ry to the n regions (max at most
  // 64); returns the new count.
  func.func private @place(%g: !llvm.ptr, %n: i64, %max: i64, %rx0: i64, %ry: i64, %rx1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    // K: the fixed cost of a region in tiles (header).
    %kcost = arith.constant 2 : i64
    %min = arith.constant -9223372036854775808 : i64
    %false = arith.constant false
    %true = arith.constant true
    %ry1 = arith.addi %ry, %c1 : i64
    %len = arith.subi %rx1, %rx0 : i64
    // Best gain over the regions, and whether the run meets any of them.
    %best:3 = scf.for %k = %c0 to %n step %c1 iter_args(%bg = %min, %bk = %c0, %hit = %false) -> (i64, i64, i1) : i64 {
      %cl:6 = func.call @closure(%g, %n, %k, %rx0, %ry, %rx1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64)
      %w = arith.subi %cl#2, %cl#0 : i64
      %h = arith.subi %cl#3, %cl#1 : i64
      %area = arith.muli %w, %h : i64
      %grown = arith.subi %area, %cl#5 : i64
      %extra = arith.subi %grown, %len : i64
      %cnt = math.ctpop %cl#4 : i64
      %save = arith.muli %cnt, %kcost : i64
      %gain = arith.subi %save, %extra : i64
      %better = arith.cmpi sgt, %gain, %bg : i64
      %ng = arith.select %better, %gain, %bg : i64
      %nk = arith.select %better, %k, %bk : i64
      %r = func.call @reg(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %m = func.call @meets(%rx0, %ry, %rx1, %ry1, %r) : (i64, i64, i64, i64, !llvm.ptr) -> i1
      %h2 = arith.ori %hit, %m : i1
      scf.yield %ng, %nk, %h2 : i64, i64, i1
    }
    %some = arith.cmpi sgt, %n, %c0 : i64
    %pays = arith.cmpi sge, %best#0, %c0 : i64
    %full = arith.cmpi sge, %n, %max : i64
    %w0 = arith.ori %pays, %best#2 : i1
    %w1 = arith.ori %w0, %full : i1
    %join = arith.andi %some, %w1 : i1
    %res = scf.if %join -> (i64) {
      %cl:6 = func.call @closure(%g, %n, %best#1, %rx0, %ry, %rx1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64)
      // The merged region replaces the absorbed ones; the others are
      // compacted in order.
      %kept = scf.for %j = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %jb = arith.shli %c1, %j : i64
        %in = arith.andi %cl#4, %jb : i64
        %stay = arith.cmpi eq, %in, %c0 : i64
        %m1 = scf.if %stay -> (i64) {
          %src = func.call @reg(%g, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %dst = func.call @reg(%g, %m) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.for %i = %c0 to %c4 step %c1 : i64 {
            %v = func.call @word(%src, %i) : (!llvm.ptr, i64) -> i64
            func.call @set_word(%dst, %i, %v) : (!llvm.ptr, i64, i64) -> ()
          }
          %mp = arith.addi %m, %c1 : i64
          scf.yield %mp : i64
        } else {
          scf.yield %m : i64
        }
        scf.yield %m1 : i64
      }
      %dst = func.call @reg(%g, %kept) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_word(%dst, %c0, %cl#0) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%dst, %c1, %cl#1) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%dst, %c2, %cl#2) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%dst, %c3, %cl#3) : (!llvm.ptr, i64, i64) -> ()
      %kn = arith.addi %kept, %c1 : i64
      scf.yield %kn : i64
    } else {
      %dst = func.call @reg(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_word(%dst, %c0, %rx0) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%dst, %c1, %ry) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%dst, %c2, %rx1) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%dst, %c3, %ry1) : (!llvm.ptr, i64, i64) -> ()
      %n1 = arith.addi %n, %c1 : i64
      scf.yield %n1 : i64
    }
    return %res : i64
  }

  func.func @dirty_rects(%t: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %rows = layout.load %t, @dirty::@rows : !llvm.ptr -> i64
    %tile = layout.load %t, @dirty::@tile : !llvm.ptr -> i64
    %sw = layout.load %t, @dirty::@width : !llvm.ptr -> i64
    %sh = layout.load %t, @dirty::@height : !llvm.ptr -> i64
    %regions = layout.constant @DIRTY_REGIONS_MAX
    %m0 = arith.maxsi %max, %c1 : i64
    %cap = arith.minsi %m0, %regions : i64
    // At most @DIRTY_REGIONS_MAX regions (one bit each in closure's set),
    // 32 bytes each.
    %c32 = arith.constant 32 : i64
    %gb = arith.muli %regions, %c32 : i64
    %g = llvm.alloca %gb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = scf.for %r = %c0 to %rows step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %w = layout.load %t, @dirty::@bits[%r] : !llvm.ptr -> i64
      %fin:2 = scf.while (%from = %c0, %k = %cnt) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %from, %c64 : i64
        scf.condition(%more) %from, %k : i64, i64
      } do {
      ^bb0(%f: i64, %k0: i64):
        %s, %e = func.call @run(%w, %f) : (i64, i64) -> (i64, i64)
        %found = arith.cmpi ult, %s, %c64 : i64
        %k1 = scf.if %found -> (i64) {
          %kk = func.call @place(%g, %k0, %cap, %s, %r, %e) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
          scf.yield %kk : i64
        } else {
          scf.yield %k0 : i64
        }
        scf.yield %e, %k1 : i64, i64
      }
      scf.yield %fin#1 : i64
    }
    scf.for %k = %c0 to %n step %c1 : i64 {
      %r = func.call @reg(%g, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %tx0 = func.call @word(%r, %c0) : (!llvm.ptr, i64) -> i64
      %ty0 = func.call @word(%r, %c1) : (!llvm.ptr, i64) -> i64
      %tx1 = func.call @word(%r, %c2) : (!llvm.ptr, i64) -> i64
      %ty1 = func.call @word(%r, %c3) : (!llvm.ptr, i64) -> i64
      %x0 = arith.muli %tx0, %tile : i64
      %y0 = arith.muli %ty0, %tile : i64
      %px1 = arith.muli %tx1, %tile : i64
      %py1 = arith.muli %ty1, %tile : i64
      %x1 = arith.minsi %px1, %sw : i64
      %y1 = arith.minsi %py1, %sh : i64
      %w = arith.subi %x1, %x0 : i64
      %h = arith.subi %y1, %y0 : i64
      %o = arith.muli %k, %c4 : i64
      func.call @set_word(%out, %o, %x0) : (!llvm.ptr, i64, i64) -> ()
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      func.call @set_word(%out, %o1, %y0) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%out, %o2, %w) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_word(%out, %o3, %h) : (!llvm.ptr, i64, i64) -> ()
    }
    return %n : i64
  }
}
