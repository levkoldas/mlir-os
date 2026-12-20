// Vector paths (spec §16.1, §16.3): Bézier paths in user space, flattened
// under an affine transform into device-space line segments, filled
// (non-zero or even-odd) or stroked, and rasterised per 64-pixel tile from
// the tile's stored edge segments (render/tilebin.mlir) by exact
// signed-area accumulation.
//
// A path (@path, guest/layout/render.mlir) is a growable list of elements
// in user space: move, line, quadratic and cubic Bézier, close.  It is
// reference counted; the scene keeps it as the source of every path
// command so that a changed transform (render/scene.mlir
// scene_set_transform) flattens it again.
//
// Flattening (scene_path_new) maps the path through the 2 x 3 matrix
// m = (a, b, c, d, e, f) (device x = a x + c y + e, y = b x + d y + f, the
// SVG / Canvas 2D convention) after subdividing each curve into
// n = ceil(sqrt(d (d - 1) / (8 tol) max |second difference|)) uniform
// steps (Wang's formula, S. Wang, "Exact Subdivision of Bezier Curves",
// 1985, as used by Skia and Vello: d = 2 for quadratics, 3 for cubics; n
// at most 256), so the polyline stays within tol = 1/4 device pixel of the
// curve; the user-space tolerance is tol / s with s the matrix's larger
// column norm.  Fills close every subpath implicitly.  Strokes (width w,
// in user units, transformed with the geometry) are the union of one
// rectangle of half-width w / 2 per polyline edge, a round join (a disc
// sector between the two edges' offset normals, both sides) at every
// vertex and round caps (half discs) at open ends; every piece is emitted
// with positive orientation, so the non-zero rule fills their union (the
// pen model of PostScript's stroke with round joins and caps).  Arcs are
// polygons whose chord deviation stays within the tolerance (sector steps
// of at most 2 sqrt(2 tol / r) radians).  Horizontal segments carry no
// winding but are kept (only points are dropped): where one crosses a
// tile's left edge it closes the chain the tile-local vertical edges
// below stand for (the sides of a stroke's rectangle or cap cut by the
// edge; dropping them left those tiles' winding open).  The result (@scene_path) is immutable and
// reference counted, shared by the live scene and frame snapshots; it
// holds its source path, the stroke width, the paint image (or none) with
// the user-space rectangle the image fills, the matrix, and the
// device-to-texel map of the paint.
//
// Coverage (path_draw): per 64-pixel tile of the target's clip, the
// tile's local segments and its backdrop (the winding number at the
// tile's top-left corner) are accumulated by R. Levien's font-rs scheme
// (the signed area each segment covers to the right of each cell it
// crosses; the running sum of a row is the exact signed area coverage of
// every pixel) into a 65-cell-per-row binary32 buffer, the row sums
// starting at the backdrop; coverage is min(|sum|, 1) for non-zero and
// |sum - 2 floor(sum / 2 + 1/2)| for even-odd.  The tile-local segments are
// those of Vello / piet-gpu's coarse rasteriser: each segment is clipped
// to the tile's band of rows and to the tile; the part left of the tile
// is replaced by a vertical edge on the tile's left boundary from the
// crossing to the band's bottom (downwards when the segment leaves the
// tile leftwards, upwards when it enters from the left; a horizontal
// segment crossing the left edge inside the band gives the same edge from
// its row), and every
// crossing of the band's top edge left of the tile adds its direction to
// the backdrop, so only segments meeting the tile are visited
// (path_seg_tile).  render/tilebin.mlir bins them once per frame; without
// bins a tile visits every segment.  Coverage becomes an 8-bit mask
// composited with the colour (canvas_fill_mask) or, for an image paint,
// with the image sampled bilinearly through the affine map
// (canvas_fill_image_mask): the GPU renderer's path pipelines evaluate the
// same segments per pixel.
//
//   path_new() -> path | null              one reference
//   path_retain(p), path_release(p)        (release: null ignored)
//   path_move_to(p, x, y), path_line_to(p, x, y),
//   path_quad_to(p, cx, cy, x, y),
//   path_cubic_to(p, c1x, c1y, c2x, c2y, x, y), path_close(p)
//       -> 0 | -ENOMEM   (binary32 user coordinates; a drawing element
//       before any move starts at (0, 0))
//   scene_path_new(src, style, width, img, ix, iy, iw, ih, m) -> sp | null
//       style PATH_FILL_NONZERO, PATH_FILL_EVENODD or PATH_STROKE (width
//       > 0); img null (solid colour) or an image filling the user-space
//       rectangle (ix, iy, iw, ih) (iw, ih > 0); m: 6 binary64.  Null on
//       bad arguments or out of memory.  Takes references to src and img.
//   scene_path_rebuild(sp, m) -> sp' | null   the same source under m
//   scene_path_retain(sp), scene_path_release(sp)
//   path_seg_tile(x0, y0, x1, y1, tx, ty, size, out) -> (pieces, backdrop)
//       the tile-local segments (at most 2, binary32 at out) of segment
//       (x0, y0)-(x1, y1) for the tile with top-left corner (tx, ty), and
//       its contribution to the tile's backdrop
//   path_draw(sp, canvas, color, bins, id)   path command id within the
//       canvas clip; bins: the scene's tile bins (null: none), whose
//       stored segments are used for the tiles they hold
// Costs: flattening O(elements + segments); path_draw O(segments meeting
// each tile + tile pixels) per tile (O(all segments) per tile without
// bins); no allocation in path_draw.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @canvas_fill_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_image_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @tilebin_seg_find(!llvm.ptr, i64, i64, !llvm.ptr) -> i1
  llvm.func @tilebin_seg_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @tilebin_cols(!llvm.ptr) -> i64
  llvm.func @tilebin_tile_size(!llvm.ptr) -> i64

  //===-- paths ------------------------------------------------------------===//

  func.func @path_new() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @path
    %p = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      layout.store %c1, %p, @path::@refs : i64, !llvm.ptr
    }
    return %p : !llvm.ptr
  }

  func.func @path_retain(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %p, @path::@refs : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @path_release(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %some {
      %rp = layout.addr %p, @path::@refs : !llvm.ptr
      %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %o, %c1 : i64
      scf.if %last {
        %w = layout.load %p, @path::@words : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%w) : (!llvm.ptr) -> ()
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Appends the first k of the words w0..w6.  0 or -ENOMEM.
  func.func private @put(%p: !llvm.ptr, %k: i64, %w0: f32, %w1: f32, %w2: f32, %w3: f32, %w4: f32, %w5: f32, %w6: f32) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %p, @path::@n : !llvm.ptr -> i64
    %cap = layout.load %p, @path::@cap : !llvm.ptr -> i64
    %need = arith.addi %n, %k : i64
    %fits = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %fits, ^store, ^grow
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap0 = arith.maxui %dbl, %need : i64
    %ncap = arith.maxui %ncap0, %c64 : i64
    %bytes = arith.muli %ncap, %c4 : i64
    %nw = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nw, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^copy
  ^copy:
    %old = layout.load %p, @path::@words : !llvm.ptr -> !llvm.ptr
    %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %hold {
      %ob = arith.muli %n, %c4 : i64
      %d = llvm.call @memcpy(%nw, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%old) : (!llvm.ptr) -> ()
    }
    layout.store %nw, %p, @path::@words : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %p, @path::@cap : i64, !llvm.ptr
    cf.br ^store
  ^store:
    %w = layout.load %p, @path::@words : !llvm.ptr -> !llvm.ptr
    %b = llvm.getelementptr %w[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %vals = llvm.alloca %c1 x !llvm.array<7 x f32> : (i64) -> !llvm.ptr
    %v1 = llvm.getelementptr %vals[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %v2 = llvm.getelementptr %vals[2] : (!llvm.ptr) -> !llvm.ptr, f32
    %v3 = llvm.getelementptr %vals[3] : (!llvm.ptr) -> !llvm.ptr, f32
    %v4 = llvm.getelementptr %vals[4] : (!llvm.ptr) -> !llvm.ptr, f32
    %v5 = llvm.getelementptr %vals[5] : (!llvm.ptr) -> !llvm.ptr, f32
    %v6 = llvm.getelementptr %vals[6] : (!llvm.ptr) -> !llvm.ptr, f32
    llvm.store %w0, %vals : f32, !llvm.ptr
    llvm.store %w1, %v1 : f32, !llvm.ptr
    llvm.store %w2, %v2 : f32, !llvm.ptr
    llvm.store %w3, %v3 : f32, !llvm.ptr
    llvm.store %w4, %v4 : f32, !llvm.ptr
    llvm.store %w5, %v5 : f32, !llvm.ptr
    llvm.store %w6, %v6 : f32, !llvm.ptr
    %kb = arith.muli %k, %c4 : i64
    %d2 = llvm.call @memcpy(%b, %vals, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %need, %p, @path::@n : i64, !llvm.ptr
    return %c0 : i64
  ^oom:
    return %enomem : i64
  }

  func.func private @verb(%v: i64) -> f32 {
    %f = arith.sitofp %v : i64 to f32
    return %f : f32
  }

  func.func @path_move_to(%p: !llvm.ptr, %x: f32, %y: f32) -> i64 {
    %k = arith.constant 3 : i64
    %v = layout.constant @PATH_MOVE
    %z = arith.constant 0.0 : f32
    %vf = func.call @verb(%v) : (i64) -> f32
    %r = func.call @put(%p, %k, %vf, %x, %y, %z, %z, %z, %z) : (!llvm.ptr, i64, f32, f32, f32, f32, f32, f32, f32) -> i64
    return %r : i64
  }
  func.func @path_line_to(%p: !llvm.ptr, %x: f32, %y: f32) -> i64 {
    %k = arith.constant 3 : i64
    %v = layout.constant @PATH_LINE
    %z = arith.constant 0.0 : f32
    %vf = func.call @verb(%v) : (i64) -> f32
    %r = func.call @put(%p, %k, %vf, %x, %y, %z, %z, %z, %z) : (!llvm.ptr, i64, f32, f32, f32, f32, f32, f32, f32) -> i64
    return %r : i64
  }
  func.func @path_quad_to(%p: !llvm.ptr, %cx: f32, %cy: f32, %x: f32, %y: f32) -> i64 {
    %k = arith.constant 5 : i64
    %v = layout.constant @PATH_QUAD
    %z = arith.constant 0.0 : f32
    %vf = func.call @verb(%v) : (i64) -> f32
    %r = func.call @put(%p, %k, %vf, %cx, %cy, %x, %y, %z, %z) : (!llvm.ptr, i64, f32, f32, f32, f32, f32, f32, f32) -> i64
    return %r : i64
  }
  func.func @path_cubic_to(%p: !llvm.ptr, %c1x: f32, %c1y: f32, %c2x: f32, %c2y: f32, %x: f32, %y: f32) -> i64 {
    %k = arith.constant 7 : i64
    %v = layout.constant @PATH_CUBIC
    %vf = func.call @verb(%v) : (i64) -> f32
    %r = func.call @put(%p, %k, %vf, %c1x, %c1y, %c2x, %c2y, %x, %y) : (!llvm.ptr, i64, f32, f32, f32, f32, f32, f32, f32) -> i64
    return %r : i64
  }
  func.func @path_close(%p: !llvm.ptr) -> i64 {
    %k = arith.constant 1 : i64
    %v = layout.constant @PATH_CLOSE
    %z = arith.constant 0.0 : f32
    %vf = func.call @verb(%v) : (i64) -> f32
    %r = func.call @put(%p, %k, %vf, %z, %z, %z, %z, %z, %z) : (!llvm.ptr, i64, f32, f32, f32, f32, f32, f32, f32) -> i64
    return %r : i64
  }

  //===-- flattening --------------------------------------------------------===//

  // Latches -ENOMEM.
  func.func private @oom(%b: !llvm.ptr) {
    %e = arith.constant -12 : i64
    layout.store %e, %b, @path_build::@err : i64, !llvm.ptr
    return
  }

  // Appends the user-space edge (x0, y0)-(x1, y1) as a device segment.
  func.func private @edge(%b: !llvm.ptr, %x0: f64, %y0: f64, %x1: f64, %y1: f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ma = layout.load %b, @path_build::@m[%c0] : !llvm.ptr -> f64
    %mb = layout.load %b, @path_build::@m[%c1] : !llvm.ptr -> f64
    %mc = layout.load %b, @path_build::@m[%c2] : !llvm.ptr -> f64
    %md = layout.load %b, @path_build::@m[%c3] : !llvm.ptr -> f64
    %me = layout.load %b, @path_build::@m[%c4] : !llvm.ptr -> f64
    %mf = layout.load %b, @path_build::@m[%c5] : !llvm.ptr -> f64
    %ax0 = arith.mulf %ma, %x0 : f64
    %ax1 = arith.mulf %mc, %y0 : f64
    %ax2 = arith.addf %ax0, %ax1 : f64
    %X0d = arith.addf %ax2, %me : f64
    %ay0 = arith.mulf %mb, %x0 : f64
    %ay1 = arith.mulf %md, %y0 : f64
    %ay2 = arith.addf %ay0, %ay1 : f64
    %Y0d = arith.addf %ay2, %mf : f64
    %bx0 = arith.mulf %ma, %x1 : f64
    %bx1 = arith.mulf %mc, %y1 : f64
    %bx2 = arith.addf %bx0, %bx1 : f64
    %X1d = arith.addf %bx2, %me : f64
    %by0 = arith.mulf %mb, %x1 : f64
    %by1 = arith.mulf %md, %y1 : f64
    %by2 = arith.addf %by0, %by1 : f64
    %Y1d = arith.addf %by2, %mf : f64
    // Device coordinates stay within the canvas range +-16384.
    %lim = arith.constant 16384.0 : f64
    %nlim = arith.constant -16384.0 : f64
    %X0c = arith.minimumf %X0d, %lim : f64
    %X0 = arith.maximumf %X0c, %nlim : f64
    %Y0c = arith.minimumf %Y0d, %lim : f64
    %Y0 = arith.maximumf %Y0c, %nlim : f64
    %X1c = arith.minimumf %X1d, %lim : f64
    %X1 = arith.maximumf %X1c, %nlim : f64
    %Y1c = arith.minimumf %Y1d, %lim : f64
    %Y1 = arith.maximumf %Y1c, %nlim : f64
    %fx0 = arith.truncf %X0 : f64 to f32
    %fy0 = arith.truncf %Y0 : f64 to f32
    %fx1 = arith.truncf %X1 : f64 to f32
    %fy1 = arith.truncf %Y1 : f64 to f32
    // A horizontal segment stays (path_seg_tile needs it where it crosses
    // a tile's left edge); only a point is dropped.
    %samey = arith.cmpf oeq, %fy0, %fy1 : f32
    %samex = arith.cmpf oeq, %fx0, %fx1 : f32
    %flat = arith.andi %samey, %samex : i1
    scf.if %flat {
    } else {
      %n = layout.load %b, @path_build::@n : !llvm.ptr -> i64
      %cap = layout.load %b, @path_build::@cap : !llvm.ptr -> i64
      %full = arith.cmpi uge, %n, %cap : i64
      %room = scf.if %full -> (i1) {
        %dbl = arith.muli %cap, %c2 : i64
        %ncap = arith.maxui %dbl, %c256 : i64
        %bytes = arith.muli %ncap, %c16 : i64
        %ns = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %none = llvm.icmp "eq" %ns, %z : !llvm.ptr
        %ok = scf.if %none -> (i1) {
          func.call @oom(%b) : (!llvm.ptr) -> ()
          %f = arith.constant false
          scf.yield %f : i1
        } else {
          %old = layout.load %b, @path_build::@segs : !llvm.ptr -> !llvm.ptr
          %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
          scf.if %hold {
            %ob = arith.muli %n, %c16 : i64
            %d = llvm.call @memcpy(%ns, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.call @free(%old) : (!llvm.ptr) -> ()
          }
          layout.store %ns, %b, @path_build::@segs : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %b, @path_build::@cap : i64, !llvm.ptr
          %t = arith.constant true
          scf.yield %t : i1
        }
        scf.yield %ok : i1
      } else {
        %t = arith.constant true
        scf.yield %t : i1
      }
      scf.if %room {
        %segs = layout.load %b, @path_build::@segs : !llvm.ptr -> !llvm.ptr
        %o = arith.muli %n, %c4 : i64
        %q0 = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %q3 = llvm.getelementptr %q0[3] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %fx0, %q0 : f32, !llvm.ptr
        llvm.store %fy0, %q1 : f32, !llvm.ptr
        llvm.store %fx1, %q2 : f32, !llvm.ptr
        llvm.store %fy1, %q3 : f32, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %b, @path_build::@n : i64, !llvm.ptr
        %mnx = layout.load %b, @path_build::@minx : !llvm.ptr -> f64
        %mny = layout.load %b, @path_build::@miny : !llvm.ptr -> f64
        %mxx = layout.load %b, @path_build::@maxx : !llvm.ptr -> f64
        %mxy = layout.load %b, @path_build::@maxy : !llvm.ptr -> f64
        %ex0 = arith.extf %fx0 : f32 to f64
        %ey0 = arith.extf %fy0 : f32 to f64
        %ex1 = arith.extf %fx1 : f32 to f64
        %ey1 = arith.extf %fy1 : f32 to f64
        %a0 = arith.minimumf %mnx, %ex0 : f64
        %a1 = arith.minimumf %a0, %ex1 : f64
        %b0 = arith.minimumf %mny, %ey0 : f64
        %b1 = arith.minimumf %b0, %ey1 : f64
        %c0f = arith.maximumf %mxx, %ex0 : f64
        %c1f = arith.maximumf %c0f, %ex1 : f64
        %d0 = arith.maximumf %mxy, %ey0 : f64
        %d1 = arith.maximumf %d0, %ey1 : f64
        layout.store %a1, %b, @path_build::@minx : f64, !llvm.ptr
        layout.store %b1, %b, @path_build::@miny : f64, !llvm.ptr
        layout.store %c1f, %b, @path_build::@maxx : f64, !llvm.ptr
        layout.store %d1, %b, @path_build::@maxy : f64, !llvm.ptr
      }
    }
    return
  }

  // Polyline point k (user space).
  func.func private @pt(%b: !llvm.ptr, %k: i64) -> (f64, f64) {
    %c2 = arith.constant 2 : i64
    %pts = layout.load %b, @path_build::@pts : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %k, %c2 : i64
    %p = llvm.getelementptr %pts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, f64
    %x = llvm.load %p : !llvm.ptr -> f64
    %y = llvm.load %q : !llvm.ptr -> f64
    return %x, %y : f64, f64
  }

  // Appends a polyline point unless it repeats the last one.
  func.func private @add_pt(%b: !llvm.ptr, %x: f64, %y: f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %b, @path_build::@npts : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %n, %c0 : i64
    %dup = scf.if %has -> (i1) {
      %l = arith.subi %n, %c1 : i64
      %px, %py = func.call @pt(%b, %l) : (!llvm.ptr, i64) -> (f64, f64)
      %ex = arith.cmpf oeq, %px, %x : f64
      %ey = arith.cmpf oeq, %py, %y : f64
      %e = arith.andi %ex, %ey : i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %dup {
    } else {
      %cap = layout.load %b, @path_build::@ptcap : !llvm.ptr -> i64
      %full = arith.cmpi uge, %n, %cap : i64
      %room = scf.if %full -> (i1) {
        %dbl = arith.muli %cap, %c2 : i64
        %ncap = arith.maxui %dbl, %c64 : i64
        %bytes = arith.muli %ncap, %c16 : i64
        %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %none = llvm.icmp "eq" %np, %z : !llvm.ptr
        %ok = scf.if %none -> (i1) {
          func.call @oom(%b) : (!llvm.ptr) -> ()
          %f = arith.constant false
          scf.yield %f : i1
        } else {
          %old = layout.load %b, @path_build::@pts : !llvm.ptr -> !llvm.ptr
          %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
          scf.if %hold {
            %ob = arith.muli %n, %c16 : i64
            %d = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.call @free(%old) : (!llvm.ptr) -> ()
          }
          layout.store %np, %b, @path_build::@pts : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %b, @path_build::@ptcap : i64, !llvm.ptr
          %t = arith.constant true
          scf.yield %t : i1
        }
        scf.yield %ok : i1
      } else {
        %t = arith.constant true
        scf.yield %t : i1
      }
      scf.if %room {
        %pts = layout.load %b, @path_build::@pts : !llvm.ptr -> !llvm.ptr
        %o = arith.muli %n, %c2 : i64
        %p = llvm.getelementptr %pts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, f64
        llvm.store %x, %p : f64, !llvm.ptr
        llvm.store %y, %q : f64, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %b, @path_build::@npts : i64, !llvm.ptr
      }
    }
    return
  }

  // Wang's subdivision count for a second difference of length dd and
  // degree factor k = d (d - 1) / 8: ceil(sqrt(k dd / tol)) in 1..256.
  func.func private @steps(%b: !llvm.ptr, %dd: f64, %k: f64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %tol = layout.load %b, @path_build::@tol : !llvm.ptr -> f64
    %a = arith.mulf %k, %dd : f64
    %q = arith.divf %a, %tol : f64
    %s = math.sqrt %q : f64
    %cl = math.ceil %s : f64
    %big = arith.constant 256.0 : f64
    %cm = arith.minimumf %cl, %big : f64
    %n0 = arith.fptosi %cm : f64 to i64
    %n1 = arith.maxsi %n0, %c1 : i64
    %n = arith.minsi %n1, %c256 : i64
    return %n : i64
  }

  func.func private @len2(%x: f64, %y: f64) -> f64 {
    %a = arith.mulf %x, %x : f64
    %b = arith.mulf %y, %y : f64
    %s = arith.addf %a, %b : f64
    %r = math.sqrt %s : f64
    return %r : f64
  }

  // A quadratic from (x0, y0) through control (cx, cy) to (x1, y1): its
  // points after the first.
  func.func private @quad(%b: !llvm.ptr, %x0: f64, %y0: f64, %cx: f64, %cy: f64, %x1: f64, %y1: f64) {
    %c1 = arith.constant 1 : i64
    %two = arith.constant 2.0 : f64
    %one = arith.constant 1.0 : f64
    %quarter = arith.constant 0.25 : f64
    %t2x = arith.mulf %two, %cx : f64
    %t2y = arith.mulf %two, %cy : f64
    %ddx0 = arith.subf %x0, %t2x : f64
    %ddx = arith.addf %ddx0, %x1 : f64
    %ddy0 = arith.subf %y0, %t2y : f64
    %ddy = arith.addf %ddy0, %y1 : f64
    %dd = func.call @len2(%ddx, %ddy) : (f64, f64) -> f64
    %n = func.call @steps(%b, %dd, %quarter) : (!llvm.ptr, f64, f64) -> i64
    %nf = arith.sitofp %n : i64 to f64
    %n1 = arith.addi %n, %c1 : i64
    scf.for %i = %c1 to %n1 step %c1 : i64 {
      %if = arith.sitofp %i : i64 to f64
      %t = arith.divf %if, %nf : f64
      %u = arith.subf %one, %t : f64
      %uu = arith.mulf %u, %u : f64
      %ut = arith.mulf %u, %t : f64
      %ut2 = arith.mulf %ut, %two : f64
      %tt = arith.mulf %t, %t : f64
      %px0 = arith.mulf %uu, %x0 : f64
      %px1 = arith.mulf %ut2, %cx : f64
      %px2 = arith.mulf %tt, %x1 : f64
      %pxa = arith.addf %px0, %px1 : f64
      %px = arith.addf %pxa, %px2 : f64
      %py0 = arith.mulf %uu, %y0 : f64
      %py1 = arith.mulf %ut2, %cy : f64
      %py2 = arith.mulf %tt, %y1 : f64
      %pya = arith.addf %py0, %py1 : f64
      %py = arith.addf %pya, %py2 : f64
      // The last point is exactly the end point.
      %last = arith.cmpi eq, %i, %n : i64
      %qx = arith.select %last, %x1, %px : f64
      %qy = arith.select %last, %y1, %py : f64
      func.call @add_pt(%b, %qx, %qy) : (!llvm.ptr, f64, f64) -> ()
    }
    return
  }

  // A cubic from (x0, y0) with controls (ax, ay), (bx, by) to (x1, y1).
  func.func private @cubic(%b: !llvm.ptr, %x0: f64, %y0: f64, %ax: f64, %ay: f64, %bx: f64, %by: f64, %x1: f64, %y1: f64) {
    %c1 = arith.constant 1 : i64
    %two = arith.constant 2.0 : f64
    %three = arith.constant 3.0 : f64
    %one = arith.constant 1.0 : f64
    %k = arith.constant 0.75 : f64
    %a2x = arith.mulf %two, %ax : f64
    %a2y = arith.mulf %two, %ay : f64
    %b2x = arith.mulf %two, %bx : f64
    %b2y = arith.mulf %two, %by : f64
    %d0x0 = arith.subf %x0, %a2x : f64
    %d0x = arith.addf %d0x0, %bx : f64
    %d0y0 = arith.subf %y0, %a2y : f64
    %d0y = arith.addf %d0y0, %by : f64
    %d1x0 = arith.subf %ax, %b2x : f64
    %d1x = arith.addf %d1x0, %x1 : f64
    %d1y0 = arith.subf %ay, %b2y : f64
    %d1y = arith.addf %d1y0, %y1 : f64
    %l0 = func.call @len2(%d0x, %d0y) : (f64, f64) -> f64
    %l1 = func.call @len2(%d1x, %d1y) : (f64, f64) -> f64
    %dd = arith.maximumf %l0, %l1 : f64
    %n = func.call @steps(%b, %dd, %k) : (!llvm.ptr, f64, f64) -> i64
    %nf = arith.sitofp %n : i64 to f64
    %n1 = arith.addi %n, %c1 : i64
    scf.for %i = %c1 to %n1 step %c1 : i64 {
      %if = arith.sitofp %i : i64 to f64
      %t = arith.divf %if, %nf : f64
      %u = arith.subf %one, %t : f64
      %uu = arith.mulf %u, %u : f64
      %uuu = arith.mulf %uu, %u : f64
      %tt = arith.mulf %t, %t : f64
      %ttt = arith.mulf %tt, %t : f64
      %uut = arith.mulf %uu, %t : f64
      %w1 = arith.mulf %uut, %three : f64
      %utt = arith.mulf %u, %tt : f64
      %w2 = arith.mulf %utt, %three : f64
      %px0 = arith.mulf %uuu, %x0 : f64
      %px1 = arith.mulf %w1, %ax : f64
      %px2 = arith.mulf %w2, %bx : f64
      %px3 = arith.mulf %ttt, %x1 : f64
      %pxa = arith.addf %px0, %px1 : f64
      %pxb = arith.addf %px2, %px3 : f64
      %px = arith.addf %pxa, %pxb : f64
      %py0 = arith.mulf %uuu, %y0 : f64
      %py1 = arith.mulf %w1, %ay : f64
      %py2 = arith.mulf %w2, %by : f64
      %py3 = arith.mulf %ttt, %y1 : f64
      %pya = arith.addf %py0, %py1 : f64
      %pyb = arith.addf %py2, %py3 : f64
      %py = arith.addf %pya, %pyb : f64
      %last = arith.cmpi eq, %i, %n : i64
      %qx = arith.select %last, %x1, %px : f64
      %qy = arith.select %last, %y1, %py : f64
      func.call @add_pt(%b, %qx, %qy) : (!llvm.ptr, f64, f64) -> ()
    }
    return
  }

  // A polygon of k user-space points at buf (binary64 {x, y}) as edges,
  // reversed when its signed area is negative (positive orientation).
  func.func private @poly(%b: !llvm.ptr, %buf: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zf = arith.constant 0.0 : f64
    %area = scf.for %i = %c0 to %k step %c1 iter_args(%a = %zf) -> (f64) : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %j = arith.remui %i1, %k : i64
      %x0, %y0 = func.call @bp(%buf, %i) : (!llvm.ptr, i64) -> (f64, f64)
      %x1, %y1 = func.call @bp(%buf, %j) : (!llvm.ptr, i64) -> (f64, f64)
      %p = arith.mulf %x0, %y1 : f64
      %q = arith.mulf %x1, %y0 : f64
      %d = arith.subf %p, %q : f64
      %a1 = arith.addf %a, %d : f64
      scf.yield %a1 : f64
    }
    %neg = arith.cmpf olt, %area, %zf : f64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %j = arith.remui %i1, %k : i64
      %x0, %y0 = func.call @bp(%buf, %i) : (!llvm.ptr, i64) -> (f64, f64)
      %x1, %y1 = func.call @bp(%buf, %j) : (!llvm.ptr, i64) -> (f64, f64)
      scf.if %neg {
        func.call @edge(%b, %x1, %y1, %x0, %y0) : (!llvm.ptr, f64, f64, f64, f64) -> ()
      } else {
        func.call @edge(%b, %x0, %y0, %x1, %y1) : (!llvm.ptr, f64, f64, f64, f64) -> ()
      }
    }
    return
  }

  func.func private @bp(%buf: !llvm.ptr, %i: i64) -> (f64, f64) {
    %c2 = arith.constant 2 : i64
    %o = arith.muli %i, %c2 : i64
    %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, f64
    %x = llvm.load %p : !llvm.ptr -> f64
    %y = llvm.load %q : !llvm.ptr -> f64
    return %x, %y : f64, f64
  }
  func.func private @bset(%buf: !llvm.ptr, %i: i64, %x: f64, %y: f64) {
    %c2 = arith.constant 2 : i64
    %o = arith.muli %i, %c2 : i64
    %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, f64
    llvm.store %x, %p : f64, !llvm.ptr
    llvm.store %y, %q : f64, !llvm.ptr
    return
  }

  // Unit vector of (x, y) ((0, 0) stays).
  func.func private @unit(%x: f64, %y: f64) -> (f64, f64) {
    %zf = arith.constant 0.0 : f64
    %l = func.call @len2(%x, %y) : (f64, f64) -> f64
    %z = arith.cmpf oeq, %l, %zf : f64
    %one = arith.constant 1.0 : f64
    %ls = arith.select %z, %one, %l : f64
    %ux = arith.divf %x, %ls : f64
    %uy = arith.divf %y, %ls : f64
    return %ux, %uy : f64, f64
  }

  // The disc sector of radius r at (px, py) from unit direction u to unit
  // direction v through the unit direction w between them (each half at
  // most a quarter turn), as one polygon.
  func.func private @sector(%b: !llvm.ptr, %buf: !llvm.ptr, %r: f64, %px: f64, %py: f64, %ux: f64, %uy: f64, %wx: f64, %wy: f64, %vx: f64, %vy: f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %two = arith.constant 2.0 : f64
    %one = arith.constant 1.0 : f64
    %k15 = arith.constant 1.5 : f64
    %half = arith.constant 1.5707963267948966 : f64
    %tol = layout.load %b, @path_build::@tol : !llvm.ptr -> f64
    // Step angle 2 sqrt(2 tol / r) (a quarter turn at most).
    %t2 = arith.mulf %tol, %two : f64
    %q = arith.divf %t2, %r : f64
    %sq = math.sqrt %q : f64
    %st0 = arith.mulf %sq, %two : f64
    %st = arith.minimumf %st0, %half : f64
    // Steps per half from the chord |u - w| (an upper bound on the
    // angle with the normalized-lerp spacing).
    %dx = arith.subf %ux, %wx : f64
    %dy = arith.subf %uy, %wy : f64
    %ch = func.call @len2(%dx, %dy) : (f64, f64) -> f64
    %m0 = arith.mulf %ch, %k15 : f64
    %m1 = arith.divf %m0, %st : f64
    %m2 = math.ceil %m1 : f64
    %mi0 = arith.fptosi %m2 : f64 to i64
    %mi1 = arith.maxsi %mi0, %c1 : i64
    %m = arith.minsi %mi1, %c32 : i64
    %mf = arith.sitofp %m : i64 to f64
    func.call @bset(%buf, %c0, %px, %py) : (!llvm.ptr, i64, f64, f64) -> ()
    %m1i = arith.addi %m, %c1 : i64
    // u .. w (m + 1 points), then w .. v without w (m points).
    scf.for %k = %c0 to %m1i step %c1 : i64 {
      %kf = arith.sitofp %k : i64 to f64
      %t = arith.divf %kf, %mf : f64
      %ax = arith.subf %wx, %ux : f64
      %ay = arith.subf %wy, %uy : f64
      %bx0 = arith.mulf %ax, %t : f64
      %by0 = arith.mulf %ay, %t : f64
      %bx = arith.addf %ux, %bx0 : f64
      %by = arith.addf %uy, %by0 : f64
      %nx, %ny = func.call @unit(%bx, %by) : (f64, f64) -> (f64, f64)
      %rx = arith.mulf %nx, %r : f64
      %ry = arith.mulf %ny, %r : f64
      %x = arith.addf %px, %rx : f64
      %y = arith.addf %py, %ry : f64
      %i = arith.addi %k, %c1 : i64
      func.call @bset(%buf, %i, %x, %y) : (!llvm.ptr, i64, f64, f64) -> ()
    }
    scf.for %k = %c1 to %m1i step %c1 : i64 {
      %kf = arith.sitofp %k : i64 to f64
      %t = arith.divf %kf, %mf : f64
      %ax = arith.subf %vx, %wx : f64
      %ay = arith.subf %vy, %wy : f64
      %bx0 = arith.mulf %ax, %t : f64
      %by0 = arith.mulf %ay, %t : f64
      %bx = arith.addf %wx, %bx0 : f64
      %by = arith.addf %wy, %by0 : f64
      %nx, %ny = func.call @unit(%bx, %by) : (f64, f64) -> (f64, f64)
      %rx = arith.mulf %nx, %r : f64
      %ry = arith.mulf %ny, %r : f64
      %x = arith.addf %px, %rx : f64
      %y = arith.addf %py, %ry : f64
      %i0 = arith.addi %k, %m : i64
      %i = arith.addi %i0, %c1 : i64
      func.call @bset(%buf, %i, %x, %y) : (!llvm.ptr, i64, f64, f64) -> ()
    }
    %np0 = arith.muli %m, %c2 : i64
    %np = arith.addi %np0, %c2 : i64
    func.call @poly(%b, %buf, %np) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // The sector from unit u to unit v (the shorter way; a half turn through
  // the side given by hint (hx, hy) when they are opposite).
  func.func private @arc(%b: !llvm.ptr, %buf: !llvm.ptr, %r: f64, %px: f64, %py: f64, %ux: f64, %uy: f64, %vx: f64, %vy: f64, %hx: f64, %hy: f64) {
    %zf = arith.constant 0.0 : f64
    %d0 = arith.mulf %ux, %vx : f64
    %d1 = arith.mulf %uy, %vy : f64
    %dot = arith.addf %d0, %d1 : f64
    %x0 = arith.mulf %ux, %vy : f64
    %x1 = arith.mulf %uy, %vx : f64
    %cross = arith.subf %x0, %x1 : f64
    %acute = arith.cmpf oge, %dot, %zf : f64
    // Obtuse: the quarter turn from u towards v; opposite: the hint.
    %nuy = arith.negf %uy : f64
    %nux = arith.negf %ux : f64
    %left = arith.cmpf ogt, %cross, %zf : f64
    %right = arith.cmpf olt, %cross, %zf : f64
    %qx = arith.select %left, %nuy, %uy : f64
    %qy = arith.select %left, %ux, %nux : f64
    %straight = arith.ori %left, %right : i1
    %ox = arith.select %straight, %qx, %hx : f64
    %oy = arith.select %straight, %qy, %hy : f64
    %sx = arith.addf %ux, %vx : f64
    %sy = arith.addf %uy, %vy : f64
    %mx, %my = func.call @unit(%sx, %sy) : (f64, f64) -> (f64, f64)
    %wx = arith.select %acute, %mx, %ox : f64
    %wy = arith.select %acute, %my, %oy : f64
    func.call @sector(%b, %buf, %r, %px, %py, %ux, %uy, %wx, %wy, %vx, %vy) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
    return
  }

  // The rectangle of half-width r around the edge from point i to j.
  func.func private @slab(%b: !llvm.ptr, %buf: !llvm.ptr, %r: f64, %x0: f64, %y0: f64, %x1: f64, %y1: f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %dx = arith.subf %x1, %x0 : f64
    %dy = arith.subf %y1, %y0 : f64
    %ux, %uy = func.call @unit(%dx, %dy) : (f64, f64) -> (f64, f64)
    %nx0 = arith.negf %uy : f64
    %nx = arith.mulf %nx0, %r : f64
    %ny = arith.mulf %ux, %r : f64
    %ax = arith.addf %x0, %nx : f64
    %ay = arith.addf %y0, %ny : f64
    %bx = arith.addf %x1, %nx : f64
    %by = arith.addf %y1, %ny : f64
    %cx = arith.subf %x1, %nx : f64
    %cy = arith.subf %y1, %ny : f64
    %ex = arith.subf %x0, %nx : f64
    %ey = arith.subf %y0, %ny : f64
    func.call @bset(%buf, %c0, %ax, %ay) : (!llvm.ptr, i64, f64, f64) -> ()
    func.call @bset(%buf, %c1, %bx, %by) : (!llvm.ptr, i64, f64, f64) -> ()
    func.call @bset(%buf, %c2, %cx, %cy) : (!llvm.ptr, i64, f64, f64) -> ()
    func.call @bset(%buf, %c3, %ex, %ey) : (!llvm.ptr, i64, f64, f64) -> ()
    func.call @poly(%b, %buf, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Unit direction of the polyline edge from point i to point j.
  func.func private @dir(%b: !llvm.ptr, %i: i64, %j: i64) -> (f64, f64) {
    %x0, %y0 = func.call @pt(%b, %i) : (!llvm.ptr, i64) -> (f64, f64)
    %x1, %y1 = func.call @pt(%b, %j) : (!llvm.ptr, i64) -> (f64, f64)
    %dx = arith.subf %x1, %x0 : f64
    %dy = arith.subf %y1, %y0 : f64
    %ux, %uy = func.call @unit(%dx, %dy) : (f64, f64) -> (f64, f64)
    return %ux, %uy : f64, f64
  }

  // Round join at point p between unit edge directions a (in) and c (out):
  // the sectors between the offset normals on both sides.
  func.func private @join(%b: !llvm.ptr, %buf: !llvm.ptr, %r: f64, %px: f64, %py: f64, %ax: f64, %ay: f64, %cx: f64, %cy: f64) {
    %d0 = arith.mulf %ax, %cx : f64
    %d1 = arith.mulf %ay, %cy : f64
    %dot = arith.addf %d0, %d1 : f64
    %lim = arith.constant 0.999999999999 : f64
    %straight = arith.cmpf ogt, %dot, %lim : f64
    scf.if %straight {
    } else {
      %n1x = arith.negf %ay : f64
      %n2x = arith.negf %cy : f64
      %m1y = arith.negf %ax : f64
      %m2y = arith.negf %cx : f64
      func.call @arc(%b, %buf, %r, %px, %py, %n1x, %ax, %n2x, %cx, %ax, %ay) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
      func.call @arc(%b, %buf, %r, %px, %py, %ay, %m1y, %cy, %m2y, %ax, %ay) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
    }
    return
  }

  // Strokes the current polyline (closed or open) with half-width r.
  func.func private @stroke(%b: !llvm.ptr, %buf: !llvm.ptr, %r: f64, %closed0: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zf = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %n0 = layout.load %b, @path_build::@npts : !llvm.ptr -> i64
    // A closed polyline ending on its start drops the repeated point.
    %two = arith.cmpi sge, %n0, %c2 : i64
    %rep = scf.if %two -> (i1) {
      %l = arith.subi %n0, %c1 : i64
      %fx, %fy = func.call @pt(%b, %c0) : (!llvm.ptr, i64) -> (f64, f64)
      %lx, %ly = func.call @pt(%b, %l) : (!llvm.ptr, i64) -> (f64, f64)
      %ex = arith.cmpf oeq, %fx, %lx : f64
      %ey = arith.cmpf oeq, %fy, %ly : f64
      %e = arith.andi %ex, %ey : i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    // A polyline ending on its start is closed (its ends join).
    %closed = arith.ori %closed0, %rep : i1
    %drop = arith.andi %closed, %rep : i1
    %n1 = arith.subi %n0, %c1 : i64
    %n = arith.select %drop, %n1, %n0 : i64
    %one_pt = arith.cmpi eq, %n, %c1 : i64
    %many = arith.cmpi sge, %n, %c2 : i64
    scf.if %one_pt {
      // A dot: the disc.
      %px, %py = func.call @pt(%b, %c0) : (!llvm.ptr, i64) -> (f64, f64)
      %mone = arith.constant -1.0 : f64
      func.call @arc(%b, %buf, %r, %px, %py, %one, %zf, %mone, %zf, %zf, %one) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
      func.call @arc(%b, %buf, %r, %px, %py, %mone, %zf, %one, %zf, %zf, %mone) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
    }
    scf.if %many {
      %ne = arith.select %closed, %n, %n1 : i64
      // Edges (the closing one included when closed).
      scf.for %i = %c0 to %ne step %c1 : i64 {
        %i1 = arith.addi %i, %c1 : i64
        %j = arith.remui %i1, %n : i64
        %x0, %y0 = func.call @pt(%b, %i) : (!llvm.ptr, i64) -> (f64, f64)
        %x1, %y1 = func.call @pt(%b, %j) : (!llvm.ptr, i64) -> (f64, f64)
        func.call @slab(%b, %buf, %r, %x0, %y0, %x1, %y1) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64) -> ()
      }
      // Joins at the inner vertices, and at every vertex when closed.
      %first = arith.select %closed, %c0, %c1 : i64
      %nm1 = arith.subi %n, %c1 : i64
      %last = arith.select %closed, %n, %nm1 : i64
      scf.for %i = %first to %last step %c1 : i64 {
        %im0 = arith.addi %i, %n : i64
        %im = arith.subi %im0, %c1 : i64
        %ip = arith.remui %im, %n : i64
        %i1 = arith.addi %i, %c1 : i64
        %inx = arith.remui %i1, %n : i64
        %ax, %ay = func.call @dir(%b, %ip, %i) : (!llvm.ptr, i64, i64) -> (f64, f64)
        %cx, %cy = func.call @dir(%b, %i, %inx) : (!llvm.ptr, i64, i64) -> (f64, f64)
        %px, %py = func.call @pt(%b, %i) : (!llvm.ptr, i64) -> (f64, f64)
        func.call @join(%b, %buf, %r, %px, %py, %ax, %ay, %cx, %cy) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64) -> ()
      }
      // Round caps at open ends: the half discs behind the start and
      // ahead of the end.
      %open = arith.xori %closed, %many : i1
      scf.if %open {
        %ax, %ay = func.call @dir(%b, %c0, %c1) : (!llvm.ptr, i64, i64) -> (f64, f64)
        %sx, %sy = func.call @pt(%b, %c0) : (!llvm.ptr, i64) -> (f64, f64)
        %nax = arith.negf %ay : f64
        %bax = arith.negf %ax : f64
        %bay = arith.negf %ay : f64
        func.call @arc(%b, %buf, %r, %sx, %sy, %nax, %ax, %ay, %bax, %bax, %bay) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
        %l2 = arith.subi %n, %c2 : i64
        %ex, %ey = func.call @dir(%b, %l2, %nm1) : (!llvm.ptr, i64, i64) -> (f64, f64)
        %tx, %ty = func.call @pt(%b, %nm1) : (!llvm.ptr, i64) -> (f64, f64)
        %nex = arith.negf %ey : f64
        %bex = arith.negf %ex : f64
        func.call @arc(%b, %buf, %r, %tx, %ty, %nex, %ex, %ey, %bex, %ex, %ey) : (!llvm.ptr, !llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
      }
    }
    return
  }

  // Ends the current subpath: a fill closes it into a polygon, a stroke
  // strokes it (half-width r).  The polyline is emptied.
  func.func private @flush(%b: !llvm.ptr, %buf: !llvm.ptr, %style: i64, %r: f64, %closed: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %stroke = layout.constant @PATH_STROKE
    %n = layout.load %b, @path_build::@npts : !llvm.ptr -> i64
    %isst = arith.cmpi eq, %style, %stroke : i64
    scf.if %isst {
      func.call @stroke(%b, %buf, %r, %closed) : (!llvm.ptr, !llvm.ptr, f64, i1) -> ()
    } else {
      %poly = arith.cmpi sge, %n, %c2 : i64
      scf.if %poly {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %i1 = arith.addi %i, %c1 : i64
          %j = arith.remui %i1, %n : i64
          %x0, %y0 = func.call @pt(%b, %i) : (!llvm.ptr, i64) -> (f64, f64)
          %x1, %y1 = func.call @pt(%b, %j) : (!llvm.ptr, i64) -> (f64, f64)
          func.call @edge(%b, %x0, %y0, %x1, %y1) : (!llvm.ptr, f64, f64, f64, f64) -> ()
        }
      }
    }
    layout.store %c0, %b, @path_build::@npts : i64, !llvm.ptr
    return
  }

  func.func private @word(%w: !llvm.ptr, %i: i64) -> f64 {
    %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    %d = arith.extf %v : f32 to f64
    return %d : f64
  }

  // Walks the source path into b's segments.
  func.func private @walk(%b: !llvm.ptr, %src: !llvm.ptr, %style: i64, %r: f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %zf = arith.constant 0.0 : f64
    %true = arith.constant true
    %false = arith.constant false
    %sz = arith.constant 68 : i64
    %buf = llvm.alloca %sz x !llvm.array<2 x f64> : (i64) -> !llvm.ptr
    %w = layout.load %src, @path::@words : !llvm.ptr -> !llvm.ptr
    %n = layout.load %src, @path::@n : !llvm.ptr -> i64
    // State: word index, current point, subpath start.
    %fin:5 = scf.while (%i = %c0, %cx = %zf, %cy = %zf, %sx = %zf, %sy = %zf) : (i64, f64, f64, f64, f64) -> (i64, f64, f64, f64, f64) {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i, %cx, %cy, %sx, %sy : i64, f64, f64, f64, f64
    } do {
    ^bb0(%i: i64, %cx: f64, %cy: f64, %sx: f64, %sy: f64):
      %vf = func.call @word(%w, %i) : (!llvm.ptr, i64) -> f64
      %v = arith.fptosi %vf : f64 to i64
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %i3 = arith.addi %i, %c3 : i64
      %i4 = arith.addi %i, %c4 : i64
      %i5 = arith.addi %i, %c5 : i64
      %i6 = arith.addi %i, %c6 : i64
      %np = layout.load %b, @path_build::@npts : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %np, %c0 : i64
      // A drawing element without a subpath starts one at the current
      // point.
      %draw = arith.cmpi sge, %v, %c1 : i64
      %le3 = arith.cmpi sle, %v, %c3 : i64
      %drawing = arith.andi %draw, %le3 : i1
      %start = arith.andi %drawing, %empty : i1
      scf.if %start {
        func.call @add_pt(%b, %cx, %cy) : (!llvm.ptr, f64, f64) -> ()
      }
      %vi = arith.index_cast %v : i64 to index
      %res:5 = scf.index_switch %vi -> i64, f64, f64, f64, f64
      case 0 {
        func.call @flush(%b, %buf, %style, %r, %false) : (!llvm.ptr, !llvm.ptr, i64, f64, i1) -> ()
        %x = func.call @word(%w, %i1) : (!llvm.ptr, i64) -> f64
        %y = func.call @word(%w, %i2) : (!llvm.ptr, i64) -> f64
        func.call @add_pt(%b, %x, %y) : (!llvm.ptr, f64, f64) -> ()
        scf.yield %i3, %x, %y, %x, %y : i64, f64, f64, f64, f64
      }
      case 1 {
        %x = func.call @word(%w, %i1) : (!llvm.ptr, i64) -> f64
        %y = func.call @word(%w, %i2) : (!llvm.ptr, i64) -> f64
        func.call @add_pt(%b, %x, %y) : (!llvm.ptr, f64, f64) -> ()
        scf.yield %i3, %x, %y, %sx, %sy : i64, f64, f64, f64, f64
      }
      case 2 {
        %qx = func.call @word(%w, %i1) : (!llvm.ptr, i64) -> f64
        %qy = func.call @word(%w, %i2) : (!llvm.ptr, i64) -> f64
        %x = func.call @word(%w, %i3) : (!llvm.ptr, i64) -> f64
        %y = func.call @word(%w, %i4) : (!llvm.ptr, i64) -> f64
        func.call @quad(%b, %cx, %cy, %qx, %qy, %x, %y) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> ()
        scf.yield %i5, %x, %y, %sx, %sy : i64, f64, f64, f64, f64
      }
      case 3 {
        %ax = func.call @word(%w, %i1) : (!llvm.ptr, i64) -> f64
        %ay = func.call @word(%w, %i2) : (!llvm.ptr, i64) -> f64
        %bx = func.call @word(%w, %i3) : (!llvm.ptr, i64) -> f64
        %by = func.call @word(%w, %i4) : (!llvm.ptr, i64) -> f64
        %x = func.call @word(%w, %i5) : (!llvm.ptr, i64) -> f64
        %y = func.call @word(%w, %i6) : (!llvm.ptr, i64) -> f64
        func.call @cubic(%b, %cx, %cy, %ax, %ay, %bx, %by, %x, %y) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64) -> ()
        %i7 = arith.addi %i, %c7 : i64
        scf.yield %i7, %x, %y, %sx, %sy : i64, f64, f64, f64, f64
      }
      default {
        // Close: the subpath ends closed; the current point returns to
        // its start.
        func.call @flush(%b, %buf, %style, %r, %true) : (!llvm.ptr, !llvm.ptr, i64, f64, i1) -> ()
        scf.yield %i1, %sx, %sy, %sx, %sy : i64, f64, f64, f64, f64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3, %res#4 : i64, f64, f64, f64, f64
    }
    func.call @flush(%b, %buf, %style, %r, %false) : (!llvm.ptr, !llvm.ptr, i64, f64, i1) -> ()
    return
  }

  func.func private @floor_i(%v: f64) -> i64 {
    %f = math.floor %v : f64
    %i = arith.fptosi %f : f64 to i64
    return %i : i64
  }

  func.func @scene_path_new(%src: !llvm.ptr, %style: i64, %width: f64, %img: !llvm.ptr, %ix: f64, %iy: f64, %iw: f64, %ih: f64, %m: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %zf = arith.constant 0.0 : f64
    %z = llvm.mlir.zero : !llvm.ptr
    %stroke = layout.constant @PATH_STROKE
    %even = layout.constant @PATH_FILL_EVENODD
    // Arguments.
    %s0 = arith.cmpi sge, %style, %c0 : i64
    %s1 = arith.cmpi sle, %style, %stroke : i64
    %sok = arith.andi %s0, %s1 : i1
    %isst = arith.cmpi eq, %style, %stroke : i64
    %wpos = arith.cmpf ogt, %width, %zf : f64
    %nst = arith.xori %isst, %sok : i1
    %wok = arith.ori %nst, %wpos : i1
    %hasimg = llvm.icmp "ne" %img, %z : !llvm.ptr
    %iwp = arith.cmpf ogt, %iw, %zf : f64
    %ihp = arith.cmpf ogt, %ih, %zf : f64
    %rok = arith.andi %iwp, %ihp : i1
    %noimg = arith.xori %hasimg, %sok : i1
    %iok = arith.ori %noimg, %rok : i1
    %hsrc = llvm.icmp "ne" %src, %z : !llvm.ptr
    %a0 = arith.andi %sok, %wok : i1
    %a1 = arith.andi %iok, %hsrc : i1
    %valid = arith.andi %a0, %a1 : i1
    cf.cond_br %valid, ^build, ^none
  ^build:
    %bsz = layout.size @path_build
    %b = llvm.alloca %bsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %zb = arith.constant 0 : i8
    %zz = llvm.call @memset(%b, %zb, %bsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %big = arith.constant 1.0e300 : f64
    %nbig = arith.constant -1.0e300 : f64
    layout.store %big, %b, @path_build::@minx : f64, !llvm.ptr
    layout.store %big, %b, @path_build::@miny : f64, !llvm.ptr
    layout.store %nbig, %b, @path_build::@maxx : f64, !llvm.ptr
    layout.store %nbig, %b, @path_build::@maxy : f64, !llvm.ptr
    %ma = llvm.load %m : !llvm.ptr -> f64
    %pb = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, f64
    %pc = llvm.getelementptr %m[2] : (!llvm.ptr) -> !llvm.ptr, f64
    %pd = llvm.getelementptr %m[3] : (!llvm.ptr) -> !llvm.ptr, f64
    %pe = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, f64
    %pf = llvm.getelementptr %m[5] : (!llvm.ptr) -> !llvm.ptr, f64
    %mb = llvm.load %pb : !llvm.ptr -> f64
    %mc = llvm.load %pc : !llvm.ptr -> f64
    %md = llvm.load %pd : !llvm.ptr -> f64
    %me = llvm.load %pe : !llvm.ptr -> f64
    %mf = llvm.load %pf : !llvm.ptr -> f64
    layout.store %ma, %b, @path_build::@m[%c0] : f64, !llvm.ptr
    layout.store %mb, %b, @path_build::@m[%c1] : f64, !llvm.ptr
    layout.store %mc, %b, @path_build::@m[%c2] : f64, !llvm.ptr
    layout.store %md, %b, @path_build::@m[%c3] : f64, !llvm.ptr
    layout.store %me, %b, @path_build::@m[%c4] : f64, !llvm.ptr
    layout.store %mf, %b, @path_build::@m[%c5] : f64, !llvm.ptr
    // User-space tolerance: 1/4 device pixel over the larger column norm.
    %n0 = func.call @len2(%ma, %mb) : (f64, f64) -> f64
    %n1 = func.call @len2(%mc, %md) : (f64, f64) -> f64
    %sc = arith.maximumf %n0, %n1 : f64
    %tiny = arith.constant 1.0e-9 : f64
    %scl = arith.maximumf %sc, %tiny : f64
    %qt = arith.constant 0.25 : f64
    %tol = arith.divf %qt, %scl : f64
    layout.store %tol, %b, @path_build::@tol : f64, !llvm.ptr
    %half = arith.constant 0.5 : f64
    %r = arith.mulf %width, %half : f64
    func.call @walk(%b, %src, %style, %r) : (!llvm.ptr, !llvm.ptr, i64, f64) -> ()
    %pts = layout.load %b, @path_build::@pts : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pts) : (!llvm.ptr) -> ()
    %segs = layout.load %b, @path_build::@segs : !llvm.ptr -> !llvm.ptr
    %err = layout.load %b, @path_build::@err : !llvm.ptr -> i64
    %nseg = layout.load %b, @path_build::@n : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %hdr = layout.size @scene_path
    %sb = arith.muli %nseg, %c16 : i64
    %tot = arith.addi %hdr, %sb : i64
    %sp = scf.if %ok -> (!llvm.ptr) {
      %x = llvm.call @alloc_zeroed(%tot) : (i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %hs = llvm.icmp "ne" %segs, %z : !llvm.ptr
    %got = llvm.icmp "ne" %sp, %z : !llvm.ptr
    scf.if %got {
      %dst = llvm.getelementptr %sp[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %hs {
        %d = llvm.call @memcpy(%dst, %segs, %sb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      layout.store %dst, %sp, @scene_path::@segs : !llvm.ptr, !llvm.ptr
      layout.store %c1, %sp, @scene_path::@refs : i64, !llvm.ptr
      %ise = arith.cmpi eq, %style, %even : i64
      %rule = arith.select %ise, %c1, %c0 : i64
      layout.store %rule, %sp, @scene_path::@rule : i64, !llvm.ptr
      layout.store %nseg, %sp, @scene_path::@nseg : i64, !llvm.ptr
      %some = arith.cmpi sgt, %nseg, %c0 : i64
      scf.if %some {
        %mnx = layout.load %b, @path_build::@minx : !llvm.ptr -> f64
        %mny = layout.load %b, @path_build::@miny : !llvm.ptr -> f64
        %mxx = layout.load %b, @path_build::@maxx : !llvm.ptr -> f64
        %mxy = layout.load %b, @path_build::@maxy : !llvm.ptr -> f64
        %bx0 = func.call @floor_i(%mnx) : (f64) -> i64
        %by0 = func.call @floor_i(%mny) : (f64) -> i64
        %fx1 = func.call @floor_i(%mxx) : (f64) -> i64
        %fy1 = func.call @floor_i(%mxy) : (f64) -> i64
        %bx1 = arith.addi %fx1, %c1 : i64
        %by1 = arith.addi %fy1, %c1 : i64
        layout.store %bx0, %sp, @scene_path::@bx0 : i64, !llvm.ptr
        layout.store %by0, %sp, @scene_path::@by0 : i64, !llvm.ptr
        layout.store %bx1, %sp, @scene_path::@bx1 : i64, !llvm.ptr
        layout.store %by1, %sp, @scene_path::@by1 : i64, !llvm.ptr
      }
      func.call @path_retain(%src) : (!llvm.ptr) -> ()
      layout.store %src, %sp, @scene_path::@src : !llvm.ptr, !llvm.ptr
      layout.store %style, %sp, @scene_path::@style : i64, !llvm.ptr
      layout.store %width, %sp, @scene_path::@width : f64, !llvm.ptr
      layout.store %ix, %sp, @scene_path::@ix : f64, !llvm.ptr
      layout.store %iy, %sp, @scene_path::@iy : f64, !llvm.ptr
      layout.store %iw, %sp, @scene_path::@iw : f64, !llvm.ptr
      layout.store %ih, %sp, @scene_path::@ih : f64, !llvm.ptr
      layout.store %ma, %sp, @scene_path::@m[%c0] : f64, !llvm.ptr
      layout.store %mb, %sp, @scene_path::@m[%c1] : f64, !llvm.ptr
      layout.store %mc, %sp, @scene_path::@m[%c2] : f64, !llvm.ptr
      layout.store %md, %sp, @scene_path::@m[%c3] : f64, !llvm.ptr
      layout.store %me, %sp, @scene_path::@m[%c4] : f64, !llvm.ptr
      layout.store %mf, %sp, @scene_path::@m[%c5] : f64, !llvm.ptr
      scf.if %hasimg {
        llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
        layout.store %img, %sp, @scene_path::@img : !llvm.ptr, !llvm.ptr
        // Device (X, Y) -> user: the inverse matrix; user -> texel index
        // coordinates (texel i centred at i): u = (ux - ix) W / iw - 1/2.
        %one = arith.constant 1.0 : f64
        %t0 = arith.mulf %ma, %md : f64
        %t1 = arith.mulf %mb, %mc : f64
        %det = arith.subf %t0, %t1 : f64
        %dz = arith.cmpf oeq, %det, %zf : f64
        %dets = arith.select %dz, %one, %det : f64
        %ia = arith.divf %md, %dets : f64
        %nb = arith.negf %mb : f64
        %ib = arith.divf %nb, %dets : f64
        %nc = arith.negf %mc : f64
        %ic = arith.divf %nc, %dets : f64
        %id = arith.divf %ma, %dets : f64
        %e0 = arith.mulf %mc, %mf : f64
        %e1 = arith.mulf %md, %me : f64
        %e2 = arith.subf %e0, %e1 : f64
        %ie = arith.divf %e2, %dets : f64
        %f0 = arith.mulf %mb, %me : f64
        %f1 = arith.mulf %ma, %mf : f64
        %f2 = arith.subf %f0, %f1 : f64
        %if = arith.divf %f2, %dets : f64
        %wi = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
        %hi = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
        %wf = arith.sitofp %wi : i64 to f64
        %hf = arith.sitofp %hi : i64 to f64
        %su = arith.divf %wf, %iw : f64
        %sv = arith.divf %hf, %ih : f64
        %u0 = arith.mulf %ia, %su : f64
        %u1 = arith.mulf %ic, %su : f64
        %u2a = arith.subf %ie, %ix : f64
        %u2b = arith.mulf %u2a, %su : f64
        %u2 = arith.subf %u2b, %half : f64
        %v0 = arith.mulf %ib, %sv : f64
        %v1 = arith.mulf %id, %sv : f64
        %v2a = arith.subf %if, %iy : f64
        %v2b = arith.mulf %v2a, %sv : f64
        %v2 = arith.subf %v2b, %half : f64
        layout.store %u0, %sp, @scene_path::@inv[%c0] : f64, !llvm.ptr
        layout.store %u1, %sp, @scene_path::@inv[%c1] : f64, !llvm.ptr
        layout.store %u2, %sp, @scene_path::@inv[%c2] : f64, !llvm.ptr
        layout.store %v0, %sp, @scene_path::@inv[%c3] : f64, !llvm.ptr
        layout.store %v1, %sp, @scene_path::@inv[%c4] : f64, !llvm.ptr
        layout.store %v2, %sp, @scene_path::@inv[%c5] : f64, !llvm.ptr
      }
    }
    scf.if %hs {
      llvm.call @free(%segs) : (!llvm.ptr) -> ()
    }
    return %sp : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  func.func @scene_path_rebuild(%sp: !llvm.ptr, %m: !llvm.ptr) -> !llvm.ptr {
    %src = layout.load %sp, @scene_path::@src : !llvm.ptr -> !llvm.ptr
    %style = layout.load %sp, @scene_path::@style : !llvm.ptr -> i64
    %width = layout.load %sp, @scene_path::@width : !llvm.ptr -> f64
    %img = layout.load %sp, @scene_path::@img : !llvm.ptr -> !llvm.ptr
    %ix = layout.load %sp, @scene_path::@ix : !llvm.ptr -> f64
    %iy = layout.load %sp, @scene_path::@iy : !llvm.ptr -> f64
    %iw = layout.load %sp, @scene_path::@iw : !llvm.ptr -> f64
    %ih = layout.load %sp, @scene_path::@ih : !llvm.ptr -> f64
    %r = func.call @scene_path_new(%src, %style, %width, %img, %ix, %iy, %iw, %ih, %m) : (!llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, !llvm.ptr) -> !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @scene_path_retain(%sp: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %sp, @scene_path::@refs : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @scene_path_release(%sp: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %sp, %z : !llvm.ptr
    scf.if %some {
      %rp = layout.addr %sp, @scene_path::@refs : !llvm.ptr
      %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %o, %c1 : i64
      scf.if %last {
        %src = layout.load %sp, @scene_path::@src : !llvm.ptr -> !llvm.ptr
        func.call @path_release(%src) : (!llvm.ptr) -> ()
        %img = layout.load %sp, @scene_path::@img : !llvm.ptr -> !llvm.ptr
        llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
        llvm.call @free(%sp) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- tile-local segments -----------------------------------------------===//

  // Writes piece k {x0, y0, x1, y1} (binary32) at out.
  func.func private @piece(%out: !llvm.ptr, %k: i64, %x0: f64, %y0: f64, %x1: f64, %y1: f64) {
    %c4 = arith.constant 4 : i64
    %o = arith.muli %k, %c4 : i64
    %p0 = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, f32
    %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, f32
    %a = arith.truncf %x0 : f64 to f32
    %b = arith.truncf %y0 : f64 to f32
    %c = arith.truncf %x1 : f64 to f32
    %d = arith.truncf %y1 : f64 to f32
    llvm.store %a, %p0 : f32, !llvm.ptr
    llvm.store %b, %p1 : f32, !llvm.ptr
    llvm.store %c, %p2 : f32, !llvm.ptr
    llvm.store %d, %p3 : f32, !llvm.ptr
    return
  }

  func.func @path_seg_tile(%fx0: f32, %fy0: f32, %fx1: f32, %fy1: f32, %tx: i64, %ty: i64, %size: i64, %out: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zf = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %x0 = arith.extf %fx0 : f32 to f64
    %y0 = arith.extf %fy0 : f32 to f64
    %x1 = arith.extf %fx1 : f32 to f64
    %y1 = arith.extf %fy1 : f32 to f64
    %X0 = arith.sitofp %tx : i64 to f64
    %Y0 = arith.sitofp %ty : i64 to f64
    %T = arith.sitofp %size : i64 to f64
    %X1 = arith.addf %X0, %T : f64
    %Y1 = arith.addf %Y0, %T : f64
    %flat = arith.cmpf oeq, %y0, %y1 : f64
    cf.cond_br %flat, ^flat, ^go
  ^flat:
    // A horizontal segment carries no winding, but where it crosses the
    // tile's left edge inside the band a chain left of the tile starts
    // or ends: the same vertical edge as below (a rectangle cut by the
    // edge keeps its left side there).
    %fb0 = arith.cmpf oge, %y0, %Y0 : f64
    %fb1 = arith.cmpf olt, %y0, %Y1 : f64
    %flp = arith.cmpf olt, %x0, %X0 : f64
    %flq = arith.cmpf olt, %x1, %X0 : f64
    %fcx = arith.xori %flp, %flq : i1
    %fb = arith.andi %fb0, %fb1 : i1
    %fgo = arith.andi %fb, %fcx : i1
    %fn = scf.if %fgo -> (i64) {
      %fyl = arith.subf %y0, %Y0 : f64
      scf.if %flq {
        func.call @piece(%out, %c0, %zf, %fyl, %zf, %T) : (!llvm.ptr, i64, f64, f64, f64, f64) -> ()
      } else {
        func.call @piece(%out, %c0, %zf, %T, %zf, %fyl) : (!llvm.ptr, i64, f64, f64, f64, f64) -> ()
      }
      scf.yield %c1 : i64
    } else {
      scf.yield %c0 : i64
    }
    cf.br ^out(%fn, %c0 : i64, i64)
  ^go:
    %down = arith.cmpf olt, %y0, %y1 : f64
    %cm1 = arith.constant -1 : i64
    %dir = arith.select %down, %c1, %cm1 : i64
    %dx = arith.subf %x1, %x0 : f64
    %dy = arith.subf %y1, %y0 : f64
    // Crossing of the band's top edge (above: y < Y0) left of the tile.
    %ab0 = arith.cmpf olt, %y0, %Y0 : f64
    %ab1 = arith.cmpf olt, %y1, %Y0 : f64
    %crosses = arith.xori %ab0, %ab1 : i1
    %tt = arith.subf %Y0, %y0 : f64
    %tq = arith.divf %tt, %dy : f64
    %txo = arith.mulf %tq, %dx : f64
    %xt = arith.addf %x0, %txo : f64
    %leftof = arith.cmpf olt, %xt, %X0 : f64
    %bdc = arith.andi %crosses, %leftof : i1
    %bd = arith.select %bdc, %dir, %c0 : i64
    // The part inside the band [Y0, Y1].
    %ta = arith.divf %tt, %dy : f64
    %tb0 = arith.subf %Y1, %y0 : f64
    %tb = arith.divf %tb0, %dy : f64
    %tmin = arith.minimumf %ta, %tb : f64
    %tmax = arith.maximumf %ta, %tb : f64
    %tlo = arith.maximumf %tmin, %zf : f64
    %thi = arith.minimumf %tmax, %one : f64
    %inband = arith.cmpf olt, %tlo, %thi : f64
    cf.cond_br %inband, ^band, ^out(%c0, %bd : i64, i64)
  ^band:
    %pxo = arith.mulf %tlo, %dx : f64
    %px = arith.addf %x0, %pxo : f64
    %pyo = arith.mulf %tlo, %dy : f64
    %py0 = arith.addf %y0, %pyo : f64
    %qxo = arith.mulf %thi, %dx : f64
    %qx = arith.addf %x0, %qxo : f64
    %qyo = arith.mulf %thi, %dy : f64
    %qy0 = arith.addf %y0, %qyo : f64
    // Clipped ends lie exactly on the band's edges.
    %py1 = arith.maximumf %py0, %Y0 : f64
    %py = arith.minimumf %py1, %Y1 : f64
    %qy1 = arith.maximumf %qy0, %Y0 : f64
    %qy = arith.minimumf %qy1, %Y1 : f64
    // Crossing of the tile's left edge (left: x < X0): a vertical edge on
    // it from the crossing to the band's bottom, downwards when the piece
    // leaves leftwards (a chain into the left starts), upwards when it
    // enters (a chain ends).
    %lp = arith.cmpf olt, %px, %X0 : f64
    %lq = arith.cmpf olt, %qx, %X0 : f64
    %cx = arith.xori %lp, %lq : i1
    %ddx = arith.subf %qx, %px : f64
    %ddy = arith.subf %qy, %py : f64
    %sx0 = arith.subf %X0, %px : f64
    %sxx = arith.divf %sx0, %ddx : f64
    %ycd = arith.mulf %sxx, %ddy : f64
    %yc0 = arith.addf %py, %ycd : f64
    %yc1 = arith.maximumf %yc0, %Y0 : f64
    %yc = arith.minimumf %yc1, %Y1 : f64
    %ycl = arith.subf %yc, %Y0 : f64
    %n1 = scf.if %cx -> (i64) {
      %ends = arith.cmpf olt, %ycl, %T : f64
      %r = scf.if %ends -> (i64) {
        scf.if %lq {
          func.call @piece(%out, %c0, %zf, %ycl, %zf, %T) : (!llvm.ptr, i64, f64, f64, f64, f64) -> ()
        } else {
          func.call @piece(%out, %c0, %zf, %T, %zf, %ycl) : (!llvm.ptr, i64, f64, f64, f64, f64) -> ()
        }
        scf.yield %c1 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    // The part inside [X0, X1].
    %vert = arith.cmpf oeq, %ddx, %zf : f64
    %sa0 = arith.subf %X0, %px : f64
    %sa = arith.divf %sa0, %ddx : f64
    %sb0 = arith.subf %X1, %px : f64
    %sb = arith.divf %sb0, %ddx : f64
    %smin = arith.minimumf %sa, %sb : f64
    %smax = arith.maximumf %sa, %sb : f64
    %slo0 = arith.maximumf %smin, %zf : f64
    %shi0 = arith.minimumf %smax, %one : f64
    %vin0 = arith.cmpf oge, %px, %X0 : f64
    %vin1 = arith.cmpf ole, %px, %X1 : f64
    %vin = arith.andi %vin0, %vin1 : i1
    %slo = arith.select %vert, %zf, %slo0 : f64
    %shi0b = arith.select %vin, %one, %zf : f64
    %shi = arith.select %vert, %shi0b, %shi0 : f64
    %has = arith.cmpf olt, %slo, %shi : f64
    %n2 = scf.if %has -> (i64) {
      %ax0 = arith.mulf %slo, %ddx : f64
      %ax1 = arith.addf %px, %ax0 : f64
      %ay0 = arith.mulf %slo, %ddy : f64
      %ay1 = arith.addf %py, %ay0 : f64
      %bx0 = arith.mulf %shi, %ddx : f64
      %bx1 = arith.addf %px, %bx0 : f64
      %by0 = arith.mulf %shi, %ddy : f64
      %by1 = arith.addf %py, %by0 : f64
      // Tile-local, clamped to the tile.
      %lx0 = arith.subf %ax1, %X0 : f64
      %ly0 = arith.subf %ay1, %Y0 : f64
      %lx1 = arith.subf %bx1, %X0 : f64
      %ly1 = arith.subf %by1, %Y0 : f64
      %cx0a = arith.maximumf %lx0, %zf : f64
      %cx0 = arith.minimumf %cx0a, %T : f64
      %cx1a = arith.maximumf %lx1, %zf : f64
      %cx1 = arith.minimumf %cx1a, %T : f64
      %cy0a = arith.maximumf %ly0, %zf : f64
      %cy0 = arith.minimumf %cy0a, %T : f64
      %cy1a = arith.maximumf %ly1, %zf : f64
      %cy1 = arith.minimumf %cy1a, %T : f64
      %fl = arith.cmpf oeq, %cy0, %cy1 : f64
      %r = scf.if %fl -> (i64) {
        scf.yield %n1 : i64
      } else {
        func.call @piece(%out, %n1, %cx0, %cy0, %cx1, %cy1) : (!llvm.ptr, i64, f64, f64, f64, f64) -> ()
        %nn = arith.addi %n1, %c1 : i64
        scf.yield %nn : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %n1 : i64
    }
    cf.br ^out(%n2, %bd : i64, i64)
  ^out(%np: i64, %b: i64):
    return %np, %b : i64, i64
  }

  //===-- coverage ------------------------------------------------------------===//

  func.func private @acc_add(%acc: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %acc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %o = llvm.load %p : !llvm.ptr -> f32
    %s = arith.addf %o, %v : f32
    llvm.store %s, %p : f32, !llvm.ptr
    return
  }

  // font-rs draw_line of the tile-local segment into acc (65 cells per
  // row, rows r0 .. r1 - 1 of the tile at rows 0 ..).
  func.func private @acc_line(%acc: !llvm.ptr, %r0: i64, %r1: i64, %ax0: f32, %ay0: f32, %ax1: f32, %ay1: f32) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c65 = arith.constant 65 : i64
    %zf = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %onehalf = arith.constant 1.5 : f32
    %lim = arith.constant 64.0 : f32
    %eq = arith.cmpf oeq, %ay0, %ay1 : f32
    cf.cond_br %eq, ^done, ^go
  ^go:
    %x0c = arith.maximumf %ax0, %zf : f32
    %x0 = arith.minimumf %x0c, %lim : f32
    %x1c = arith.maximumf %ax1, %zf : f32
    %x1 = arith.minimumf %x1c, %lim : f32
    %down = arith.cmpf olt, %ay0, %ay1 : f32
    %mone = arith.constant -1.0 : f32
    %dir = arith.select %down, %one, %mone : f32
    %ya = arith.select %down, %ay0, %ay1 : f32
    %yb = arith.select %down, %ay1, %ay0 : f32
    %xa = arith.select %down, %x0, %x1 : f32
    %xb = arith.select %down, %x1, %x0 : f32
    %dxx = arith.subf %xb, %xa : f32
    %dyy = arith.subf %yb, %ya : f32
    %dxdy = arith.divf %dxx, %dyy : f32
    %r0f = arith.sitofp %r0 : i64 to f32
    %r1f = arith.sitofp %r1 : i64 to f32
    %ys = arith.maximumf %ya, %r0f : f32
    %ye = arith.minimumf %yb, %r1f : f32
    %some = arith.cmpf olt, %ys, %ye : f32
    cf.cond_br %some, ^rows, ^done
  ^rows:
    %ysd = arith.subf %ys, %ya : f32
    %xso = arith.mulf %ysd, %dxdy : f32
    %xs = arith.addf %xa, %xso : f32
    %ysf = math.floor %ys : f32
    %iy0 = arith.fptosi %ysf : f32 to i64
    %yec = math.ceil %ye : f32
    %iy1 = arith.fptosi %yec : f32 to i64
    %xend = scf.for %iy = %iy0 to %iy1 step %c1 iter_args(%x = %xs) -> (f32) : i64 {
      %iyf = arith.sitofp %iy : i64 to f32
      %iy1f = arith.addf %iyf, %one : f32
      %top = arith.maximumf %iyf, %ys : f32
      %bot = arith.minimumf %iy1f, %ye : f32
      %dy = arith.subf %bot, %top : f32
      %xn0 = arith.mulf %dxdy, %dy : f32
      %xn1 = arith.addf %x, %xn0 : f32
      %xn2 = arith.maximumf %xn1, %zf : f32
      %xnext = arith.minimumf %xn2, %lim : f32
      %d = arith.mulf %dy, %dir : f32
      %xl = arith.minimumf %x, %xnext : f32
      %xr = arith.maximumf %x, %xnext : f32
      %xlf = math.floor %xl : f32
      %x0i = arith.fptosi %xlf : f32 to i64
      %xrc = math.ceil %xr : f32
      %x1i = arith.fptosi %xrc : f32 to i64
      %rel = arith.subi %iy, %r0 : i64
      %base = arith.muli %rel, %c65 : i64
      %b0 = arith.addi %base, %x0i : i64
      %b1 = arith.addi %b0, %c1 : i64
      %x0i1 = arith.addi %x0i, %c1 : i64
      %narrow = arith.cmpi sle, %x1i, %x0i1 : i64
      scf.if %narrow {
        %mid0 = arith.addf %x, %xnext : f32
        %mid = arith.mulf %mid0, %half : f32
        %xmf = arith.subf %mid, %xlf : f32
        %dm = arith.mulf %d, %xmf : f32
        %dl = arith.subf %d, %dm : f32
        func.call @acc_add(%acc, %b0, %dl) : (!llvm.ptr, i64, f32) -> ()
        func.call @acc_add(%acc, %b1, %dm) : (!llvm.ptr, i64, f32) -> ()
      } else {
        %span = arith.subf %xr, %xl : f32
        %s = arith.divf %one, %span : f32
        %x0f = arith.subf %xl, %xlf : f32
        %om = arith.subf %one, %x0f : f32
        %om2 = arith.mulf %om, %om : f32
        %hs = arith.mulf %half, %s : f32
        %a0 = arith.mulf %hs, %om2 : f32
        %x1fa = arith.subf %xr, %xrc : f32
        %x1f = arith.addf %x1fa, %one : f32
        %x1f2 = arith.mulf %x1f, %x1f : f32
        %am = arith.mulf %hs, %x1f2 : f32
        %da0 = arith.mulf %d, %a0 : f32
        func.call @acc_add(%acc, %b0, %da0) : (!llvm.ptr, i64, f32) -> ()
        %x0i2 = arith.addi %x0i, %c2 : i64
        %two = arith.cmpi eq, %x1i, %x0i2 : i64
        scf.if %two {
          %t0 = arith.subf %one, %a0 : f32
          %t1 = arith.subf %t0, %am : f32
          %dt = arith.mulf %d, %t1 : f32
          func.call @acc_add(%acc, %b1, %dt) : (!llvm.ptr, i64, f32) -> ()
        } else {
          %t15 = arith.subf %onehalf, %x0f : f32
          %a1 = arith.mulf %s, %t15 : f32
          %a10 = arith.subf %a1, %a0 : f32
          %da1 = arith.mulf %d, %a10 : f32
          func.call @acc_add(%acc, %b1, %da1) : (!llvm.ptr, i64, f32) -> ()
          %ds = arith.mulf %d, %s : f32
          %x1im = arith.subi %x1i, %c1 : i64
          scf.for %xi = %x0i2 to %x1im step %c1 : i64 {
            %bi = arith.addi %base, %xi : i64
            func.call @acc_add(%acc, %bi, %ds) : (!llvm.ptr, i64, f32) -> ()
          }
          %k0 = arith.subi %x1i, %x0i : i64
          %k = arith.subi %k0, %c3 : i64
          %kf = arith.sitofp %k : i64 to f32
          %ks = arith.mulf %kf, %s : f32
          %a2 = arith.addf %a1, %ks : f32
          %u0 = arith.subf %one, %a2 : f32
          %u1 = arith.subf %u0, %am : f32
          %du = arith.mulf %d, %u1 : f32
          %bm = arith.addi %base, %x1i : i64
          %bm1 = arith.subi %bm, %c1 : i64
          func.call @acc_add(%acc, %bm1, %du) : (!llvm.ptr, i64, f32) -> ()
        }
        %be = arith.addi %base, %x1i : i64
        %dam = arith.mulf %d, %am : f32
        func.call @acc_add(%acc, %be, %dam) : (!llvm.ptr, i64, f32) -> ()
      }
      scf.yield %xnext : f32
    }
    cf.br ^done
  ^done:
    return
  }

  // The 8-bit coverage of block [bx0, bx1) x [by0, by1) of the tile at
  // (tx, ty) into mask (stride 64) from acc (rows by0 - ty ..) and the
  // backdrop.
  func.func private @resolve(%acc: !llvm.ptr, %mask: !llvm.ptr, %rule: i64, %backdrop: i64, %tx: i64, %ty: i64, %bx0: i64, %by0: i64, %bx1: i64, %by1: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %one = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    %twof = arith.constant 2.0 : f32
    %s255 = arith.constant 255.0 : f32
    %bdf = arith.sitofp %backdrop : i64 to f32
    %even = arith.cmpi ne, %rule, %c0 : i64
    %rows = arith.subi %by1, %by0 : i64
    %cx0 = arith.subi %bx0, %tx : i64
    %cx1 = arith.subi %bx1, %tx : i64
    scf.for %r = %c0 to %rows step %c1 : i64 {
      %base = arith.muli %r, %c65 : i64
      %mrow = arith.muli %r, %c64 : i64
      %e = scf.for %x = %c0 to %cx1 step %c1 iter_args(%sum = %bdf) -> (f32) : i64 {
        %i = arith.addi %base, %x : i64
        %p = llvm.getelementptr %acc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v = llvm.load %p : !llvm.ptr -> f32
        %s = arith.addf %sum, %v : f32
        %inblk = arith.cmpi sge, %x, %cx0 : i64
        scf.if %inblk {
          %a = math.absf %s : f32
          %nz = arith.minimumf %a, %one : f32
          %h = arith.mulf %a, %half : f32
          %hh = arith.addf %h, %half : f32
          %hr = math.floor %hh : f32
          %hr2 = arith.mulf %hr, %twof : f32
          %eo0 = arith.subf %a, %hr2 : f32
          %eo = math.absf %eo0 : f32
          %eo1 = arith.minimumf %eo, %one : f32
          %cov = arith.select %even, %eo1, %nz : f32
          %c8 = arith.mulf %cov, %s255 : f32
          %c8r = arith.addf %c8, %half : f32
          %ci = arith.fptosi %c8r : f32 to i64
          %c255i = arith.constant 255 : i64
          %cc = arith.minsi %ci, %c255i : i64
          %cz = arith.maxsi %cc, %c0 : i64
          %b8 = arith.trunci %cz : i64 to i8
          %mx = arith.subi %x, %cx0 : i64
          %mi = arith.addi %mrow, %mx : i64
          %mp = llvm.getelementptr %mask[%mi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b8, %mp : i8, !llvm.ptr
        }
        scf.yield %s : f32
      }
    }
    return
  }

  // The 32.32 fixed-point affine texel map of a path's image paint
  // (canvas_fill_image_mask samples pixel (x, y) at the map of its centre).
  func.func private @paint_map(%sp: !llvm.ptr, %img: !llvm.ptr, %m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c256 = arith.constant 256 : i64
    %half = arith.constant 0.5 : f64
    %s32 = arith.constant 4294967296.0 : f64
    %i0 = layout.load %sp, @scene_path::@inv[%c0] : !llvm.ptr -> f64
    %i1 = layout.load %sp, @scene_path::@inv[%c1] : !llvm.ptr -> f64
    %i2 = layout.load %sp, @scene_path::@inv[%c2] : !llvm.ptr -> f64
    %i3 = layout.load %sp, @scene_path::@inv[%c3] : !llvm.ptr -> f64
    %i4 = layout.load %sp, @scene_path::@inv[%c4] : !llvm.ptr -> f64
    %i5 = layout.load %sp, @scene_path::@inv[%c5] : !llvm.ptr -> f64
    %h0 = arith.mulf %i0, %half : f64
    %h1 = arith.mulf %i1, %half : f64
    %h01 = arith.addf %h0, %h1 : f64
    %cu = arith.addf %h01, %i2 : f64
    %h3 = arith.mulf %i3, %half : f64
    %h4 = arith.mulf %i4, %half : f64
    %h34 = arith.addf %h3, %h4 : f64
    %cv = arith.addf %h34, %i5 : f64
    %a = func.call @fx(%i0, %s32) : (f64, f64) -> i64
    %b = func.call @fx(%i1, %s32) : (f64, f64) -> i64
    %c = func.call @fx(%cu, %s32) : (f64, f64) -> i64
    %d = func.call @fx(%i3, %s32) : (f64, f64) -> i64
    %e = func.call @fx(%i4, %s32) : (f64, f64) -> i64
    %f = func.call @fx(%cv, %s32) : (f64, f64) -> i64
    layout.store %a, %m, @sh_affine::@a : i64, !llvm.ptr
    layout.store %b, %m, @sh_affine::@b : i64, !llvm.ptr
    layout.store %c, %m, @sh_affine::@c : i64, !llvm.ptr
    layout.store %d, %m, @sh_affine::@d : i64, !llvm.ptr
    layout.store %e, %m, @sh_affine::@e : i64, !llvm.ptr
    layout.store %f, %m, @sh_affine::@f : i64, !llvm.ptr
    %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    %w1 = arith.subi %w, %c1 : i64
    %h1i = arith.subi %h, %c1 : i64
    %um = arith.muli %w1, %c256 : i64
    %vm = arith.muli %h1i, %c256 : i64
    layout.store %um, %m, @sh_affine::@umax : i64, !llvm.ptr
    layout.store %vm, %m, @sh_affine::@vmax : i64, !llvm.ptr
    return
  }

  // floor(a / b) for b > 0.
  func.func private @fdiv(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %q = arith.divsi %a, %b : i64
    %r = arith.remsi %a, %b : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %q1 = arith.subi %q, %c1 : i64
    %f = arith.select %neg, %q1, %q : i64
    return %f : i64
  }

  // round(v s), clamped to +-2^62.
  func.func private @fx(%v: f64, %s: f64) -> i64 {
    %lim = arith.constant 4.0e18 : f64
    %nlim = arith.constant -4.0e18 : f64
    %x = arith.mulf %v, %s : f64
    %hf = arith.constant 0.5 : f64
    %xh = arith.addf %x, %hf : f64
    %r = math.floor %xh : f64
    %a = arith.minimumf %r, %lim : f64
    %b = arith.maximumf %a, %nlim : f64
    %i = arith.fptosi %b : f64 to i64
    return %i : i64
  }

  func.func @path_draw(%sp: !llvm.ptr, %cv: !llvm.ptr, %color: i64, %bins: !llvm.ptr, %id: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nseg = layout.load %sp, @scene_path::@nseg : !llvm.ptr -> i64
    %bx0 = layout.load %sp, @scene_path::@bx0 : !llvm.ptr -> i64
    %by0 = layout.load %sp, @scene_path::@by0 : !llvm.ptr -> i64
    %bx1 = layout.load %sp, @scene_path::@bx1 : !llvm.ptr -> i64
    %by1 = layout.load %sp, @scene_path::@by1 : !llvm.ptr -> i64
    %kx0 = layout.load %cv, @canvas::@clip_x0 : !llvm.ptr -> i64
    %ky0 = layout.load %cv, @canvas::@clip_y0 : !llvm.ptr -> i64
    %kx1 = layout.load %cv, @canvas::@clip_x1 : !llvm.ptr -> i64
    %ky1 = layout.load %cv, @canvas::@clip_y1 : !llvm.ptr -> i64
    %x0 = arith.maxsi %bx0, %kx0 : i64
    %y0 = arith.maxsi %by0, %ky0 : i64
    %x1 = arith.minsi %bx1, %kx1 : i64
    %y1 = arith.minsi %by1, %ky1 : i64
    %hx = arith.cmpi slt, %x0, %x1 : i64
    %hy = arith.cmpi slt, %y0, %y1 : i64
    %hs = arith.cmpi sgt, %nseg, %c0 : i64
    %a0 = arith.andi %hx, %hy : i1
    %some = arith.andi %a0, %hs : i1
    cf.cond_br %some, ^draw, ^done
  ^draw:
    %rule = layout.load %sp, @scene_path::@rule : !llvm.ptr -> i64
    %segs = layout.load %sp, @scene_path::@segs : !llvm.ptr -> !llvm.ptr
    %img = layout.load %sp, @scene_path::@img : !llvm.ptr -> !llvm.ptr
    %hasimg = llvm.icmp "ne" %img, %z : !llvm.ptr
    %px = scf.if %hasimg -> (!llvm.ptr) {
      %p = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    // A planar image whose conversion cannot be allocated is not drawn.
    %nopx = llvm.icmp "eq" %px, %z : !llvm.ptr
    %skip = arith.andi %hasimg, %nopx : i1
    cf.cond_br %skip, ^done, ^tiles
  ^tiles:
    %msz = layout.size @sh_affine
    %map = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.if %hasimg {
      func.call @paint_map(%sp, %img, %map) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %iw = scf.if %hasimg -> (i64) {
      %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %ih = scf.if %hasimg -> (i64) {
      %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
      scf.yield %h : i64
    } else {
      scf.yield %c0 : i64
    }
    %accn = arith.constant 4162 : i64
    %acc = llvm.alloca %accn x f32 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %mask = llvm.alloca %c1 x !llvm.array<4096 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %pieces = llvm.alloca %c1 x !llvm.array<8 x f32> : (i64) -> !llvm.ptr
    %ent = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %hasb = llvm.icmp "ne" %bins, %z : !llvm.ptr
    %usable = scf.if %hasb -> (i1) {
      %ts = llvm.call @tilebin_tile_size(%bins) : (!llvm.ptr) -> i64
      %u = arith.cmpi eq, %ts, %c64 : i64
      scf.yield %u : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %cols = scf.if %usable -> (i64) {
      %k = llvm.call @tilebin_cols(%bins) : (!llvm.ptr) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %c0 : i64
    }
    %bsegs = scf.if %usable -> (!llvm.ptr) {
      %d = llvm.call @tilebin_seg_data(%bins) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %d : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    // 64-pixel tiles of the surface grid meeting [x0, x1) x [y0, y1).
    %ty0 = func.call @fdiv(%y0, %c64) : (i64, i64) -> i64
    %tx0 = func.call @fdiv(%x0, %c64) : (i64, i64) -> i64
    %ylast = arith.subi %y1, %c1 : i64
    %xlast = arith.subi %x1, %c1 : i64
    %ty1a = func.call @fdiv(%ylast, %c64) : (i64, i64) -> i64
    %tx1a = func.call @fdiv(%xlast, %c64) : (i64, i64) -> i64
    %ty1 = arith.addi %ty1a, %c1 : i64
    %tx1 = arith.addi %tx1a, %c1 : i64
    %zero8 = arith.constant 0 : i8
    scf.for %ty = %ty0 to %ty1 step %c1 : i64 {
      scf.for %tx = %tx0 to %tx1 step %c1 : i64 {
        %ox = arith.muli %tx, %c64 : i64
        %oy = arith.muli %ty, %c64 : i64
        %ox1 = arith.addi %ox, %c64 : i64
        %oy1 = arith.addi %oy, %c64 : i64
        %qx0 = arith.maxsi %ox, %x0 : i64
        %qy0 = arith.maxsi %oy, %y0 : i64
        %qx1 = arith.minsi %ox1, %x1 : i64
        %qy1 = arith.minsi %oy1, %y1 : i64
        %r0 = arith.subi %qy0, %oy : i64
        %r1 = arith.subi %qy1, %oy : i64
        %nrow = arith.subi %r1, %r0 : i64
        %accb0 = arith.muli %nrow, %c65 : i64
        %accb1 = arith.addi %accb0, %c1 : i64
        %accb = arith.muli %accb1, %c4 : i64
        %zz = llvm.call @memset(%acc, %zero8, %accb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %t0 = arith.muli %ty, %cols : i64
        %t = arith.addi %t0, %tx : i64
        %found = scf.if %usable -> (i1) {
          %f = llvm.call @tilebin_seg_find(%bins, %id, %t, %ent) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
          scf.yield %f : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %bd = scf.if %found -> (i64) {
          %first = llvm.load %ent : !llvm.ptr -> i64
          %e1 = llvm.getelementptr %ent[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %e2 = llvm.getelementptr %ent[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %cnt = llvm.load %e1 : !llvm.ptr -> i64
          %bdv = llvm.load %e2 : !llvm.ptr -> i64
          %end = arith.addi %first, %cnt : i64
          scf.for %k = %first to %end step %c1 : i64 {
            %o = arith.muli %k, %c4 : i64
            %q = llvm.getelementptr %bsegs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %q1 = llvm.getelementptr %q[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %q3 = llvm.getelementptr %q[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %sx0 = llvm.load %q : !llvm.ptr -> f32
            %sy0 = llvm.load %q1 : !llvm.ptr -> f32
            %sx1 = llvm.load %q2 : !llvm.ptr -> f32
            %sy1 = llvm.load %q3 : !llvm.ptr -> f32
            func.call @acc_line(%acc, %r0, %r1, %sx0, %sy0, %sx1, %sy1) : (!llvm.ptr, i64, i64, f32, f32, f32, f32) -> ()
          }
          scf.yield %bdv : i64
        } else {
          // Unbinned: every segment's pieces in this tile.
          %sum = scf.for %k = %c0 to %nseg step %c1 iter_args(%acc_bd = %c0) -> (i64) : i64 {
            %o = arith.muli %k, %c4 : i64
            %q = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %q1 = llvm.getelementptr %q[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %q3 = llvm.getelementptr %q[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %sx0 = llvm.load %q : !llvm.ptr -> f32
            %sy0 = llvm.load %q1 : !llvm.ptr -> f32
            %sx1 = llvm.load %q2 : !llvm.ptr -> f32
            %sy1 = llvm.load %q3 : !llvm.ptr -> f32
            %np, %b = func.call @path_seg_tile(%sx0, %sy0, %sx1, %sy1, %ox, %oy, %c64, %pieces) : (f32, f32, f32, f32, i64, i64, i64, !llvm.ptr) -> (i64, i64)
            scf.for %j = %c0 to %np step %c1 : i64 {
              %po = arith.muli %j, %c4 : i64
              %pp = llvm.getelementptr %pieces[%po] : (!llvm.ptr, i64) -> !llvm.ptr, f32
              %pp1 = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %pp2 = llvm.getelementptr %pp[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %pp3 = llvm.getelementptr %pp[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %lx0 = llvm.load %pp : !llvm.ptr -> f32
              %ly0 = llvm.load %pp1 : !llvm.ptr -> f32
              %lx1 = llvm.load %pp2 : !llvm.ptr -> f32
              %ly1 = llvm.load %pp3 : !llvm.ptr -> f32
              func.call @acc_line(%acc, %r0, %r1, %lx0, %ly0, %lx1, %ly1) : (!llvm.ptr, i64, i64, f32, f32, f32, f32) -> ()
            }
            %nb = arith.addi %acc_bd, %b : i64
            scf.yield %nb : i64
          }
          scf.yield %sum : i64
        }
        func.call @resolve(%acc, %mask, %rule, %bd, %ox, %oy, %qx0, %qy0, %qx1, %qy1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        %w = arith.subi %qx1, %qx0 : i64
        scf.if %hasimg {
          llvm.call @canvas_fill_image_mask(%cv, %mask, %c64, %w, %nrow, %qx0, %qy0, %px, %iw, %ih, %map) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
        } else {
          llvm.call @canvas_fill_mask(%cv, %mask, %c64, %w, %nrow, %qx0, %qy0, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
        }
      }
    }
    cf.br ^done
  ^done:
    return
  }
}
