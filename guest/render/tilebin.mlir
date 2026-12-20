// Uniform tile-grid binning (spec §16.2, §16.7): every active tile of a
// surface gets the ordered list of records whose bounding box meets its
// clip box, allocated without an append lock: count per tile, exclusive
// prefix sum into offsets, then fill each tile's disjoint range
// [offset t, offset t+1) in record order (Blelloch, "Prefix Sums and Their
// Applications", 1990), chunk-parallel as Vello's coarse binning: the
// records are split into K contiguous chunks of about TILEBIN_PAIR_GRAIN
// (record, tile) pairs (estimated by a parallel reduction over the
// records' tile boxes; K at most 8 per CPU free to take one when the
// build starts, sched_parallel_width), each chunk counts its pairs
// per tile into its own row of a K x tiles matrix (count pass: one
// work.parallel_for iteration per chunk), each tile sums its chunks
// (parallel over tiles), one exclusive scan over the tiles gives the
// offsets, each tile turns its chunk counts into chunk cursors in chunk
// order (parallel over tiles), and each chunk fills its disjoint
// sub-ranges (parallel over chunks).  Chunk order is record order, so each
// tile lists its records in draw order, exactly as one serial pass would
// (K = 1 is that serial pass: the grain cutoff for small scenes).
//
// A build bins a list of rectangles (the frame's damage regions), each
// clipped to a clip box and the surface: a tile is active when a clipped
// rectangle meets it, and its clip box is the bounding box of the clipped
// rectangles' parts inside it (exactly their union when the rectangles
// are whole tiles, as damage regions are).  A record is listed in tile t
// exactly when its bounds meet t's clip box.  Inactive tiles get no
// references.  Active tiles are kept in a list, in the order the
// rectangles first reach them (row-major within a rectangle).
//
// Occlusion culling: every record also carries an opaque box, a rectangle
// its drawing covers with opaque pixels (empty when it has none).  When a
// record's opaque box contains a tile's clip box, everything drawn there
// before it is hidden: the tile's list drops every earlier record and
// starts with it, and tilebin_occluded tells the renderer to skip the
// background too.  The output is unchanged (an opaque cover replaces every
// pixel whatever lies below).  The test rides on the passes binning makes
// anyway: one containment check per (record, tile) pair the count pass
// visits (a chunk restarts its count at its last occluder of the tile; a
// tile's occluder is that of the last chunk holding one, and its range
// takes that chunk's count and every later chunk's), and the fill pass
// skips the records before the tile's last occluder, so culling costs
// O(record-tile pairs), less than shading even one dropped command.
//
// A bin set is heap memory owned by the caller; header (@tilebin in
// guest/layout/render.mlir): width, height, tile size, cols, rows, tiles,
// counts (tiles + 1 words; fill cursors during a build), offsets (tiles +
// 1 words), refs and their capacity, clip boxes (4 words per tile, empty
// when inactive), the active list and its length, the active tiles'
// bounding box, and per tile the index of its last occluder (or -1).
// Records (@bin_rec) are two boxes of 4 signed words {x0, y0, x1, y1}
// (x1/y1 exclusive), the bounds and the opaque box, at `recs + i * stride`
// bytes; a record with empty bounds is never listed.
//
//   tilebin_new(width, height, tile) -> bins, or null (no memory, or a
//       size not positive)
//   tilebin_free(b)
//   tilebin_build(b, recs, stride, n, rects, nrects, clip) -> 0 |
//       -ENOMEM  bins records 0..n-1 over the nrects {x, y, w, h}
//       rectangles at rects, clipped to the @box at clip; the reference
//       array grows geometrically and is reused across builds
//   tilebin_tile_size / tilebin_cols (b)
//   tilebin_count(b, t)  tilebin_first(b, t)  tilebin_ref(b, i)
//   tilebin_covers(b, x0, y0, x1, y1) -> i1   every tile meeting the box
//       is active with a clip box holding the box's part in it (so the
//       lists are complete inside the box)
//   tilebin_active(b) -> active tiles
//   tilebin_active_tile(b, i) -> tile index of the i-th of them
//   tilebin_clip(b, t, out)   tile t's clip box as an @box at out
//   tilebin_occluded(b, t) -> i1   tile t's list starts with a record
//       whose opaque box contains the clip box
// Stored edge segments (spec §16.7; the coarse rasterisation of Vello /
// piet-gpu): a path command's device-space segments (render/path.mlir)
// are binned into the 64-pixel tiles of its bounding box as tile-local
// segments (render/path.mlir path_seg_tile: the segment clipped to the
// tile, a vertical edge on the tile's left boundary for the part left of
// it; a horizontal segment only that edge, in the tiles of its band whose
// left edge it crosses) plus a backdrop per tile, the winding number at its top-left
// corner, from each band's top-edge crossings as a prefix sum along the
// row; raster and the GPU renderer then visit only a tile's own
// segments.  Paths are binned independently, by any number of workers at
// once, each with its own local append buffer (@seg_local: records
// tagged with the path-local tile, per-tile counters and backdrop
// deltas, reused across builds): a worker bins a path into its buffer
// without touching shared memory, then reserves the path's segments and
// tile entries in the shared arrays with one atomic fetch-and-add each
// and fills its disjoint ranges by a counting sort of its records, so no
// append lock and no global count / prefix pass is needed.  Shared
// arrays are sized when a build begins to the totals the previous build
// reserved (reservations keep counting past the capacity), so a path
// that does not fit is left unbinned (its tiles visit all its segments)
// for one frame only.
//
//   tilebin_seg_find(b, id, t, out) -> i1   tile t of path id: out = {first
//       segment, count, backdrop}; false when not binned
//   tilebin_seg_data(b) -> the shared segment array (binary32 {x0, y0, x1,
//       y1}, tile-local)
// Binning a path costs O(segments + tile pieces + tiles of its box).
//
//   tilebin_seg_pool_new() -> pool | null   tilebin_seg_pool_free(pool)
//       local buffers for segment passes (@seg_pool: one cached buffer per
//       CPU, taken with an atomic exchange and returned with a
//       compare-and-swap, an overflow list under a spin lock behind them)
//   tilebin_seg_paths(b, pool, scene, x0, y0, x1, y1) -> 0 | -ENOSPC | -ENOMEM
//       begins a segment build for the scene's commands and bins every
//       path command whose bounds meet [x0, x1) x [y0, y1) or that lies in
//       an effect group, one command per iteration of a work.parallel_for
//       loop; -ENOSPC when a path did not fit the shared arrays (sized by
//       this build's reservations for the next), -ENOMEM when one ran out
//       of memory.  The segment pass of both renderers.
//
// A build is O(K tiles + tiles of the rectangles + record-tile pairs
// inside the active tiles' bounding box + references) work, culling
// included, with span O(record-tile pairs / K + K + tiles); queries are
// O(1) (covers: O(tiles meeting the box)).
module {
  func.func private @sched_parallel_width() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @cpu_id() -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  func.func private @path_seg_tile(f32, f32, f32, f32, i64, i64, i64, !llvm.ptr) -> (i64, i64)

  func.func @tilebin_new(%w: i64, %h: i64, %tile: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %hsz = layout.size @tilebin
    %null = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %tp = arith.cmpi sgt, %tile, %c0 : i64
    %a = arith.andi %wp, %hp : i1
    %ok = arith.andi %a, %tp : i1
    cf.cond_br %ok, ^alloc, ^fail
  ^alloc:
    %tm1 = arith.subi %tile, %c1 : i64
    %wr = arith.addi %w, %tm1 : i64
    %hr = arith.addi %h, %tm1 : i64
    %cols = arith.divsi %wr, %tile : i64
    %rows = arith.divsi %hr, %tile : i64
    %n = arith.muli %cols, %rows : i64
    %n1 = arith.addi %n, %c1 : i64
    %bytes = arith.muli %n1, %c8 : i64
    %cbytes = arith.muli %n, %c32 : i64
    %ibytes = arith.muli %n, %c8 : i64
    %b = llvm.call @alloc_zeroed(%hsz) : (i64) -> !llvm.ptr
    // The chunk matrix of one chunk (tilebin_build grows it).
    %kwords = arith.muli %n, %c2 : i64
    %kbytes = arith.muli %kwords, %c8 : i64
    %counts = llvm.call @alloc_zeroed(%kbytes) : (i64) -> !llvm.ptr
    %offs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %clips = llvm.call @alloc_zeroed(%cbytes) : (i64) -> !llvm.ptr
    %items = llvm.call @alloc_zeroed(%ibytes) : (i64) -> !llvm.ptr
    %occ = llvm.call @alloc_zeroed(%ibytes) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %b, %null : !llvm.ptr
    %nc = llvm.icmp "eq" %counts, %null : !llvm.ptr
    %no = llvm.icmp "eq" %offs, %null : !llvm.ptr
    %nk = llvm.icmp "eq" %clips, %null : !llvm.ptr
    %ni = llvm.icmp "eq" %items, %null : !llvm.ptr
    %nq = llvm.icmp "eq" %occ, %null : !llvm.ptr
    %n0 = arith.ori %nb, %nc : i1
    %n2 = arith.ori %n0, %no : i1
    %n3 = arith.ori %n2, %nk : i1
    %n4 = arith.ori %n3, %nq : i1
    %bad = arith.ori %n4, %ni : i1
    cf.cond_br %bad, ^nomem, ^init
  ^init:
    layout.store %w, %b, @tilebin::@width : i64, !llvm.ptr
    layout.store %h, %b, @tilebin::@height : i64, !llvm.ptr
    layout.store %tile, %b, @tilebin::@tile : i64, !llvm.ptr
    layout.store %cols, %b, @tilebin::@cols : i64, !llvm.ptr
    layout.store %rows, %b, @tilebin::@rows : i64, !llvm.ptr
    layout.store %n, %b, @tilebin::@tiles : i64, !llvm.ptr
    layout.store %counts, %b, @tilebin::@kc : !llvm.ptr, !llvm.ptr
    layout.store %kwords, %b, @tilebin::@kc_cap : i64, !llvm.ptr
    layout.store %offs, %b, @tilebin::@offsets : !llvm.ptr, !llvm.ptr
    layout.store %clips, %b, @tilebin::@clips : !llvm.ptr, !llvm.ptr
    layout.store %items, %b, @tilebin::@items : !llvm.ptr, !llvm.ptr
    layout.store %occ, %b, @tilebin::@occ : !llvm.ptr, !llvm.ptr
    return %b : !llvm.ptr
  ^nomem:
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%counts) : (!llvm.ptr) -> ()
    llvm.call @free(%offs) : (!llvm.ptr) -> ()
    llvm.call @free(%clips) : (!llvm.ptr) -> ()
    llvm.call @free(%items) : (!llvm.ptr) -> ()
    llvm.call @free(%occ) : (!llvm.ptr) -> ()
    return %null : !llvm.ptr
  ^fail:
    return %null : !llvm.ptr
  }

  func.func @tilebin_free(%b: !llvm.ptr) {
    %counts = layout.load %b, @tilebin::@kc : !llvm.ptr -> !llvm.ptr
    %offs = layout.load %b, @tilebin::@offsets : !llvm.ptr -> !llvm.ptr
    %refs = layout.load %b, @tilebin::@refs : !llvm.ptr -> !llvm.ptr
    %clips = layout.load %b, @tilebin::@clips : !llvm.ptr -> !llvm.ptr
    %items = layout.load %b, @tilebin::@items : !llvm.ptr -> !llvm.ptr
    %occ = layout.load %b, @tilebin::@occ : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%occ) : (!llvm.ptr) -> ()
    %sg = layout.load %b, @tilebin::@segs : !llvm.ptr -> !llvm.ptr
    %en = layout.load %b, @tilebin::@ents : !llvm.ptr -> !llvm.ptr
    %pt = layout.load %b, @tilebin::@ptab : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%sg) : (!llvm.ptr) -> ()
    llvm.call @free(%en) : (!llvm.ptr) -> ()
    llvm.call @free(%pt) : (!llvm.ptr) -> ()
    llvm.call @free(%counts) : (!llvm.ptr) -> ()
    llvm.call @free(%offs) : (!llvm.ptr) -> ()
    llvm.call @free(%clips) : (!llvm.ptr) -> ()
    llvm.call @free(%items) : (!llvm.ptr) -> ()
    llvm.call @free(%refs) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return
  }

  func.func @tilebin_tile_size(%b: !llvm.ptr) -> i64 {
    %v = layout.load %b, @tilebin::@tile : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @tilebin_cols(%b: !llvm.ptr) -> i64 {
    %v = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @tilebin_first(%b: !llvm.ptr, %t: i64) -> i64 {
    %offs = layout.load %b, @tilebin::@offsets : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %offs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @tilebin_count(%b: !llvm.ptr, %t: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %offs = layout.load %b, @tilebin::@offsets : !llvm.ptr -> !llvm.ptr
    %t1 = arith.addi %t, %c1 : i64
    %pa = llvm.getelementptr %offs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %a = llvm.load %pa : !llvm.ptr -> i64
    %pe = llvm.getelementptr %offs[%t1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %e = llvm.load %pe : !llvm.ptr -> i64
    %n = arith.subi %e, %a : i64
    return %n : i64
  }
  func.func @tilebin_ref(%b: !llvm.ptr, %i: i64) -> i64 {
    %refs = layout.load %b, @tilebin::@refs : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %refs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @tilebin_active(%b: !llvm.ptr) -> i64 {
    %n = layout.load %b, @tilebin::@nitems : !llvm.ptr -> i64
    return %n : i64
  }
  func.func @tilebin_active_tile(%b: !llvm.ptr, %i: i64) -> i64 {
    %items = layout.load %b, @tilebin::@items : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %items[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %t = llvm.load %p : !llvm.ptr -> i64
    return %t : i64
  }

  // Tile t's occluder word.
  func.func private @occ_of(%b: !llvm.ptr, %t: i64) -> !llvm.ptr {
    %occ = layout.load %b, @tilebin::@occ : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %occ[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @tilebin_occluded(%b: !llvm.ptr, %t: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %p = func.call @occ_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    %r = arith.cmpi sge, %v, %c0 : i64
    return %r : i1
  }

  // Tile t's clip box record.
  func.func private @clip_of(%b: !llvm.ptr, %t: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %clips = layout.load %b, @tilebin::@clips : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %t, %c4 : i64
    %p = llvm.getelementptr %clips[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @tilebin_clip(%b: !llvm.ptr, %t: i64, %out: !llvm.ptr) {
    %k = func.call @clip_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    %x0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
    layout.store %x0, %out, @box::@x0 : i64, !llvm.ptr
    layout.store %y0, %out, @box::@y0 : i64, !llvm.ptr
    layout.store %x1, %out, @box::@x1 : i64, !llvm.ptr
    layout.store %y1, %out, @box::@y1 : i64, !llvm.ptr
    return
  }

  // Tile range [tx0, tx1) x [ty0, ty1) of the non-empty box [x0, x1) x
  // [y0, y1) (non-negative coordinates).
  func.func private @tiles_of(%b: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64) -> (i64, i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %tile = layout.load %b, @tilebin::@tile : !llvm.ptr -> i64
    %tx0 = arith.divsi %x0, %tile : i64
    %ty0 = arith.divsi %y0, %tile : i64
    %lx = arith.subi %x1, %c1 : i64
    %ly = arith.subi %y1, %c1 : i64
    %tlx = arith.divsi %lx, %tile : i64
    %tly = arith.divsi %ly, %tile : i64
    %tx1 = arith.addi %tlx, %c1 : i64
    %ty1 = arith.addi %tly, %c1 : i64
    return %tx0, %ty0, %tx1, %ty1 : i64, i64, i64, i64
  }

  func.func @tilebin_covers(%b: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %sw = layout.load %b, @tilebin::@width : !llvm.ptr -> i64
    %sh = layout.load %b, @tilebin::@height : !llvm.ptr -> i64
    %tile = layout.load %b, @tilebin::@tile : !llvm.ptr -> i64
    %cols = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    %a0 = arith.cmpi sge, %x0, %c0 : i64
    %a1 = arith.cmpi sge, %y0, %c0 : i64
    %a2 = arith.cmpi sle, %x1, %sw : i64
    %a3 = arith.cmpi sle, %y1, %sh : i64
    %a4 = arith.cmpi slt, %x0, %x1 : i64
    %a5 = arith.cmpi slt, %y0, %y1 : i64
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %a4, %a5 : i1
    %b01 = arith.andi %b0, %b1 : i1
    %inside = arith.andi %b01, %b2 : i1
    %r = scf.if %inside -> (i1) {
      %tr:4 = func.call @tiles_of(%b, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %all = scf.for %ty = %tr#1 to %tr#3 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
        %row = scf.for %tx = %tr#0 to %tr#2 step %c1 iter_args(%ok2 = %ok) -> (i1) : i64 {
          %rw = arith.muli %ty, %cols : i64
          %t = arith.addi %rw, %tx : i64
          %k = func.call @clip_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
          %kx0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
          %ky0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
          %kx1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
          %ky1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
          // The box's part in tile t.
          %ux = arith.muli %tx, %tile : i64
          %uy = arith.muli %ty, %tile : i64
          %ux1 = arith.addi %ux, %tile : i64
          %uy1 = arith.addi %uy, %tile : i64
          %px0 = arith.maxsi %x0, %ux : i64
          %py0 = arith.maxsi %y0, %uy : i64
          %px1 = arith.minsi %x1, %ux1 : i64
          %py1 = arith.minsi %y1, %uy1 : i64
          %c0b = arith.cmpi sge, %px0, %kx0 : i64
          %c1b = arith.cmpi sge, %py0, %ky0 : i64
          %c2b = arith.cmpi sle, %px1, %kx1 : i64
          %c3b = arith.cmpi sle, %py1, %ky1 : i64
          %live = arith.cmpi slt, %kx0, %kx1 : i64
          %d0 = arith.andi %c0b, %c1b : i1
          %d1 = arith.andi %c2b, %c3b : i1
          %d2 = arith.andi %d0, %d1 : i1
          %d3 = arith.andi %d2, %live : i1
          %ok3 = arith.andi %ok2, %d3 : i1
          scf.yield %ok3 : i1
        }
        scf.yield %row : i1
      }
      scf.yield %all : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Marks the tiles of rectangle (x, y, w, h) clipped to [cx0, cx1) x
  // [cy0, cy1) and the surface active, growing their clip boxes.
  func.func private @activate(%b: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %cx0: i64, %cy0: i64, %cx1: i64, %cy1: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sw = layout.load %b, @tilebin::@width : !llvm.ptr -> i64
    %sh = layout.load %b, @tilebin::@height : !llvm.ptr -> i64
    %tile = layout.load %b, @tilebin::@tile : !llvm.ptr -> i64
    %cols = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    %items = layout.load %b, @tilebin::@items : !llvm.ptr -> !llvm.ptr
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %l0 = arith.maxsi %x, %cx0 : i64
    %t0 = arith.maxsi %y, %cy0 : i64
    %l1 = arith.minsi %xe, %cx1 : i64
    %t1 = arith.minsi %ye, %cy1 : i64
    %x0 = arith.maxsi %l0, %c0 : i64
    %y0 = arith.maxsi %t0, %c0 : i64
    %x1 = arith.minsi %l1, %sw : i64
    %y1 = arith.minsi %t1, %sh : i64
    %hx = arith.cmpi slt, %x0, %x1 : i64
    %hy = arith.cmpi slt, %y0, %y1 : i64
    %some = arith.andi %hx, %hy : i1
    scf.if %some {
      %ax0 = layout.load %b, @tilebin::@ax0 : !llvm.ptr -> i64
      %ay0 = layout.load %b, @tilebin::@ay0 : !llvm.ptr -> i64
      %ax1 = layout.load %b, @tilebin::@ax1 : !llvm.ptr -> i64
      %ay1 = layout.load %b, @tilebin::@ay1 : !llvm.ptr -> i64
      %nx0 = arith.minsi %ax0, %x0 : i64
      %ny0 = arith.minsi %ay0, %y0 : i64
      %nx1 = arith.maxsi %ax1, %x1 : i64
      %ny1 = arith.maxsi %ay1, %y1 : i64
      layout.store %nx0, %b, @tilebin::@ax0 : i64, !llvm.ptr
      layout.store %ny0, %b, @tilebin::@ay0 : i64, !llvm.ptr
      layout.store %nx1, %b, @tilebin::@ax1 : i64, !llvm.ptr
      layout.store %ny1, %b, @tilebin::@ay1 : i64, !llvm.ptr
      %tr:4 = func.call @tiles_of(%b, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      scf.for %ty = %tr#1 to %tr#3 step %c1 : i64 {
        scf.for %tx = %tr#0 to %tr#2 step %c1 : i64 {
          %rw = arith.muli %ty, %cols : i64
          %t = arith.addi %rw, %tx : i64
          %ux = arith.muli %tx, %tile : i64
          %uy = arith.muli %ty, %tile : i64
          %ux1 = arith.addi %ux, %tile : i64
          %uy1 = arith.addi %uy, %tile : i64
          %px0 = arith.maxsi %x0, %ux : i64
          %py0 = arith.maxsi %y0, %uy : i64
          %px1 = arith.minsi %x1, %ux1 : i64
          %py1 = arith.minsi %y1, %uy1 : i64
          %k = func.call @clip_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
          %kx0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
          %ky0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
          %kx1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
          %ky1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
          %fresh = arith.cmpi sge, %kx0, %kx1 : i64
          %r:4 = scf.if %fresh -> (i64, i64, i64, i64) {
            %n = layout.load %b, @tilebin::@nitems : !llvm.ptr -> i64
            %ip = llvm.getelementptr %items[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %t, %ip : i64, !llvm.ptr
            %n1 = arith.addi %n, %c1 : i64
            layout.store %n1, %b, @tilebin::@nitems : i64, !llvm.ptr
            %m1 = arith.constant -1 : i64
            %op = func.call @occ_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %m1, %op : i64, !llvm.ptr
            scf.yield %px0, %py0, %px1, %py1 : i64, i64, i64, i64
          } else {
            %m0 = arith.minsi %kx0, %px0 : i64
            %m1 = arith.minsi %ky0, %py0 : i64
            %m2 = arith.maxsi %kx1, %px1 : i64
            %m3 = arith.maxsi %ky1, %py1 : i64
            scf.yield %m0, %m1, %m2, %m3 : i64, i64, i64, i64
          }
          layout.store %r#0, %k, @box::@x0 : i64, !llvm.ptr
          layout.store %r#1, %k, @box::@y0 : i64, !llvm.ptr
          layout.store %r#2, %k, @box::@x1 : i64, !llvm.ptr
          layout.store %r#3, %k, @box::@y1 : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // Empties every active tile's clip box and the active list.
  func.func private @deactivate(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %b, @tilebin::@nitems : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = func.call @tilebin_active_tile(%b, %i) : (!llvm.ptr, i64) -> i64
      %k = func.call @clip_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c0, %k, @box::@x0 : i64, !llvm.ptr
      layout.store %c0, %k, @box::@y0 : i64, !llvm.ptr
      layout.store %c0, %k, @box::@x1 : i64, !llvm.ptr
      layout.store %c0, %k, @box::@y1 : i64, !llvm.ptr
    }
    %sw = layout.load %b, @tilebin::@width : !llvm.ptr -> i64
    %sh = layout.load %b, @tilebin::@height : !llvm.ptr -> i64
    layout.store %c0, %b, @tilebin::@nitems : i64, !llvm.ptr
    layout.store %sw, %b, @tilebin::@ax0 : i64, !llvm.ptr
    layout.store %sh, %b, @tilebin::@ay0 : i64, !llvm.ptr
    layout.store %c0, %b, @tilebin::@ax1 : i64, !llvm.ptr
    layout.store %c0, %b, @tilebin::@ay1 : i64, !llvm.ptr
    return
  }

  // The active tiles of record i (bounds at rec) that its bounds meet:
  // calls visit(t) for each, in row-major order, as a loop the callers
  // below inline.  Returns the tile range of its box inside the active
  // tiles' bounding box (empty when it misses them).
  func.func private @rec_tiles(%b: !llvm.ptr, %rec: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %ax0 = layout.load %b, @tilebin::@ax0 : !llvm.ptr -> i64
    %ay0 = layout.load %b, @tilebin::@ay0 : !llvm.ptr -> i64
    %ax1 = layout.load %b, @tilebin::@ax1 : !llvm.ptr -> i64
    %ay1 = layout.load %b, @tilebin::@ay1 : !llvm.ptr -> i64
    %bx0 = layout.load %rec, @box::@x0 : !llvm.ptr -> i64
    %by0 = layout.load %rec, @box::@y0 : !llvm.ptr -> i64
    %bx1 = layout.load %rec, @box::@x1 : !llvm.ptr -> i64
    %by1 = layout.load %rec, @box::@y1 : !llvm.ptr -> i64
    %ix0 = arith.maxsi %bx0, %ax0 : i64
    %iy0 = arith.maxsi %by0, %ay0 : i64
    %ix1 = arith.minsi %bx1, %ax1 : i64
    %iy1 = arith.minsi %by1, %ay1 : i64
    %hx = arith.cmpi slt, %ix0, %ix1 : i64
    %hy = arith.cmpi slt, %iy0, %iy1 : i64
    %hit = arith.andi %hx, %hy : i1
    cf.cond_br %hit, ^tiles, ^none
  ^tiles:
    %tr:4 = func.call @tiles_of(%b, %ix0, %iy0, %ix1, %iy1) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %tr#0, %tr#1, %tr#2, %tr#3 : i64, i64, i64, i64
  ^none:
    return %c0, %c0, %c0, %c0 : i64, i64, i64, i64
  }

  // Whether record bounds at rec meet tile t's clip box.
  func.func private @meets_clip(%b: !llvm.ptr, %rec: !llvm.ptr, %t: i64) -> i1 {
    %k = func.call @clip_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    %kx0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
    %ky0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
    %kx1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
    %ky1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
    %bx0 = layout.load %rec, @box::@x0 : !llvm.ptr -> i64
    %by0 = layout.load %rec, @box::@y0 : !llvm.ptr -> i64
    %bx1 = layout.load %rec, @box::@x1 : !llvm.ptr -> i64
    %by1 = layout.load %rec, @box::@y1 : !llvm.ptr -> i64
    %m0 = arith.cmpi slt, %bx0, %kx1 : i64
    %m1 = arith.cmpi slt, %by0, %ky1 : i64
    %m2 = arith.cmpi sgt, %bx1, %kx0 : i64
    %m3 = arith.cmpi sgt, %by1, %ky0 : i64
    %m01 = arith.andi %m0, %m1 : i1
    %m23 = arith.andi %m2, %m3 : i1
    %meets = arith.andi %m01, %m23 : i1
    return %meets : i1
  }

  // Whether the opaque box of the record at rec contains tile t's clip.
  func.func private @covers_clip(%b: !llvm.ptr, %rec: !llvm.ptr, %t: i64) -> i1 {
    %k = func.call @clip_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    %kx0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
    %ky0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
    %kx1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
    %ky1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
    %ob = layout.addr %rec, @bin_rec::@opaque : !llvm.ptr
    %ox0 = layout.load %ob, @box::@x0 : !llvm.ptr -> i64
    %oy0 = layout.load %ob, @box::@y0 : !llvm.ptr -> i64
    %ox1 = layout.load %ob, @box::@x1 : !llvm.ptr -> i64
    %oy1 = layout.load %ob, @box::@y1 : !llvm.ptr -> i64
    %q0 = arith.cmpi sle, %ox0, %kx0 : i64
    %q1 = arith.cmpi sle, %oy0, %ky0 : i64
    %q2 = arith.cmpi sge, %ox1, %kx1 : i64
    %q3 = arith.cmpi sge, %oy1, %ky1 : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %covers = arith.andi %q01, %q23 : i1
    return %covers : i1
  }

  // Count pass of chunk [lo, hi) into its own words: cnt[t] counts the
  // (record, tile) pairs since the chunk's last occluder of t (restarting
  // at 1 there), occk[t] is that occluder (-1: none in the chunk).
  func.func private @count_chunk(%b: !llvm.ptr, %bounds: !llvm.ptr, %stride: i64, %lo: i64, %hi: i64, %cnt: !llvm.ptr, %occk: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %m8 = arith.constant -1 : i8
    %tiles = layout.load %b, @tilebin::@tiles : !llvm.ptr -> i64
    %cols = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    %bytes = arith.muli %tiles, %c8 : i64
    %zc = llvm.call @memset(%cnt, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %zo = llvm.call @memset(%occk, %m8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    scf.for %i = %lo to %hi step %c1 : i64 {
      %o = arith.muli %i, %stride : i64
      %rec = llvm.getelementptr %bounds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tr:4 = func.call @rec_tiles(%b, %rec) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64)
      scf.for %ty = %tr#1 to %tr#3 step %c1 : i64 {
        %row = arith.muli %ty, %cols : i64
        scf.for %tx = %tr#0 to %tr#2 step %c1 : i64 {
          %t = arith.addi %row, %tx : i64
          %meets = func.call @meets_clip(%b, %rec, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.if %meets {
            %cp = llvm.getelementptr %cnt[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %kc = llvm.load %cp : !llvm.ptr -> i64
            %kc1 = arith.addi %kc, %c1 : i64
            %covers = func.call @covers_clip(%b, %rec, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            %nc = arith.select %covers, %c1, %kc1 : i64
            llvm.store %nc, %cp : i64, !llvm.ptr
            scf.if %covers {
              %op = llvm.getelementptr %occk[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              llvm.store %i, %op : i64, !llvm.ptr
            }
          }
        }
      }
    }
    return
  }

  // Fill pass of chunk [lo, hi): each listed (record, tile) pair at the
  // chunk's cursor of the tile (cur[t], advanced); records before the
  // tile's last occluder are hidden.
  func.func private @fill_chunk(%b: !llvm.ptr, %bounds: !llvm.ptr, %stride: i64, %lo: i64, %hi: i64, %cur: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %cols = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    %refs = layout.load %b, @tilebin::@refs : !llvm.ptr -> !llvm.ptr
    scf.for %i = %lo to %hi step %c1 : i64 {
      %o = arith.muli %i, %stride : i64
      %rec = llvm.getelementptr %bounds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tr:4 = func.call @rec_tiles(%b, %rec) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64)
      scf.for %ty = %tr#1 to %tr#3 step %c1 : i64 {
        %row = arith.muli %ty, %cols : i64
        scf.for %tx = %tr#0 to %tr#2 step %c1 : i64 {
          %t = arith.addi %row, %tx : i64
          %meets = func.call @meets_clip(%b, %rec, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %op = func.call @occ_of(%b, %t) : (!llvm.ptr, i64) -> !llvm.ptr
          %last = llvm.load %op : !llvm.ptr -> i64
          %shown = arith.cmpi sge, %i, %last : i64
          %put = arith.andi %meets, %shown : i1
          scf.if %put {
            %cp = llvm.getelementptr %cur[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %kc = llvm.load %cp : !llvm.ptr -> i64
            %kc1 = arith.addi %kc, %c1 : i64
            llvm.store %kc1, %cp : i64, !llvm.ptr
            %rp = llvm.getelementptr %refs[%kc] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %i, %rp : i64, !llvm.ptr
          }
        }
      }
    }
    return
  }

  // Chunk k's first record of n records in K chunks.
  func.func private @chunk_lo(%k: i64, %n: i64, %nk: i64) -> i64 {
    %m = arith.muli %k, %n : i64
    %lo = arith.divui %m, %nk : i64
    return %lo : i64
  }

  // The last chunk (< nk) holding an occluder of tile t, or -1; chunk k's
  // words: counts at kc[k tiles], occluders at kc[(nk + k) tiles].
  func.func private @last_occ_chunk(%kc: !llvm.ptr, %tiles: i64, %nk: i64, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %r = scf.for %k = %c0 to %nk step %c1 iter_args(%ks = %m1) -> (i64) : i64 {
      %kk = arith.addi %nk, %k : i64
      %base = arith.muli %kk, %tiles : i64
      %i = arith.addi %base, %t : i64
      %p = llvm.getelementptr %kc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %has = arith.cmpi sge, %v, %c0 : i64
      %nks = arith.select %has, %k, %ks : i64
      scf.yield %nks : i64
    }
    return %r : i64
  }

  func.func @tilebin_build(%b: !llvm.ptr, %bounds: !llvm.ptr, %stride: i64, %n: i64, %rects: !llvm.ptr, %nrects: i64, %clip: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %z8 = arith.constant 0 : i8
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tiles = layout.load %b, @tilebin::@tiles : !llvm.ptr -> i64
    %offs = layout.load %b, @tilebin::@offsets : !llvm.ptr -> !llvm.ptr
    %occ = layout.load %b, @tilebin::@occ : !llvm.ptr -> !llvm.ptr
    %cx0 = layout.load %clip, @box::@x0 : !llvm.ptr -> i64
    %cy0 = layout.load %clip, @box::@y0 : !llvm.ptr -> i64
    %cx1 = layout.load %clip, @box::@x1 : !llvm.ptr -> i64
    %cy1 = layout.load %clip, @box::@y1 : !llvm.ptr -> i64
    func.call @deactivate(%b) : (!llvm.ptr) -> ()
    scf.for %r = %c0 to %nrects step %c1 : i64 {
      %o = arith.muli %r, %c4 : i64
      %p0 = llvm.getelementptr %rects[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %x = llvm.load %p0 : !llvm.ptr -> i64
      %y = llvm.load %p1 : !llvm.ptr -> i64
      %w = llvm.load %p2 : !llvm.ptr -> i64
      %h = llvm.load %p3 : !llvm.ptr -> i64
      func.call @activate(%b, %x, %y, %w, %h, %cx0, %cy0, %cx1, %cy1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    // Chunks: about TILEBIN_PAIR_GRAIN (record, tile) pairs each (the
    // pairs estimated from the records' tile boxes), at most 8 per CPU
    // of the parallel width (1 + idle CPUs; 1 under host steal: one chunk,
    // no matrix) and one per record.
    %pairs = work.parallel_reduce addi %c0 to %n {
    ^bb0(%i: i64):
      %o = arith.muli %i, %stride : i64
      %rec = llvm.getelementptr %bounds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tr:4 = func.call @rec_tiles(%b, %rec) : (!llvm.ptr, !llvm.ptr) -> (i64, i64, i64, i64)
      %tw = arith.subi %tr#2, %tr#0 : i64
      %th = arith.subi %tr#3, %tr#1 : i64
      %ta = arith.muli %tw, %th : i64
      work.reduce_yield %ta
    }
    %grain = layout.constant @TILEBIN_PAIR_GRAIN
    %g1 = arith.subi %grain, %c1 : i64
    %pr = arith.addi %pairs, %g1 : i64
    %want = arith.divui %pr, %grain : i64
    %ncpu = func.call @sched_parallel_width() : () -> i64
    %most = arith.muli %ncpu, %c8 : i64
    %k0 = arith.minui %want, %most : i64
    %k1 = arith.minui %k0, %n : i64
    %nk = arith.maxsi %k1, %c1 : i64
    // The chunk matrix: 2 nk words per tile.
    %need0 = arith.muli %nk, %tiles : i64
    %need = arith.muli %need0, %c2 : i64
    %kcap = layout.load %b, @tilebin::@kc_cap : !llvm.ptr -> i64
    %kold = layout.load %b, @tilebin::@kc : !llvm.ptr -> !llvm.ptr
    %kc, %kcn = func.call @regrow(%kold, %kcap, %need, %c8, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    layout.store %kc, %b, @tilebin::@kc : !llvm.ptr, !llvm.ptr
    layout.store %kcn, %b, @tilebin::@kc_cap : i64, !llvm.ptr
    %nokc = llvm.icmp "eq" %kc, %z : !llvm.ptr
    cf.cond_br %nokc, ^nomem, ^count
  ^count:
    work.parallel_for %c0 to %nk grain %c1 {
    ^bb0(%k: i64):
      %lo = func.call @chunk_lo(%k, %n, %nk) : (i64, i64, i64) -> i64
      %k1x = arith.addi %k, %c1 : i64
      %hi = func.call @chunk_lo(%k1x, %n, %nk) : (i64, i64, i64) -> i64
      %co = arith.muli %k, %tiles : i64
      %cnt = llvm.getelementptr %kc[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kk = arith.addi %nk, %k : i64
      %oo = arith.muli %kk, %tiles : i64
      %occk = llvm.getelementptr %kc[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @count_chunk(%b, %bounds, %stride, %lo, %hi, %cnt, %occk) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      work.parallel_yield
    }
    // Per tile: its last occluder (the last chunk holding one) and its
    // count, that chunk's count plus every later chunk's, into offs[t + 1].
    work.parallel_for %c0 to %tiles {
    ^bb0(%t: i64):
      %ks = func.call @last_occ_chunk(%kc, %tiles, %nk, %t) : (!llvm.ptr, i64, i64, i64) -> i64
      %has = arith.cmpi sge, %ks, %c0 : i64
      %from = arith.maxsi %ks, %c0 : i64
      %tot = scf.for %k = %from to %nk step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %co = arith.muli %k, %tiles : i64
        %i = arith.addi %co, %t : i64
        %p = llvm.getelementptr %kc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        %a = arith.addi %acc, %v : i64
        scf.yield %a : i64
      }
      %t1 = arith.addi %t, %c1 : i64
      %op = llvm.getelementptr %offs[%t1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %tot, %op : i64, !llvm.ptr
      %oc = scf.if %has -> (i64) {
        %kk = arith.addi %nk, %ks : i64
        %oo = arith.muli %kk, %tiles : i64
        %i = arith.addi %oo, %t : i64
        %p = llvm.getelementptr %kc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        scf.yield %m1 : i64
      }
      %qp = llvm.getelementptr %occ[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %oc, %qp : i64, !llvm.ptr
      work.parallel_yield
    }
    // Exclusive prefix sum over the tiles: O(tiles) additions, below one
    // stealable unit of the passes around it.
    llvm.store %c0, %offs : i64, !llvm.ptr
    %total = scf.for %t = %c0 to %tiles step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %t1 = arith.addi %t, %c1 : i64
      %op = llvm.getelementptr %offs[%t1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %op : !llvm.ptr -> i64
      %nacc = arith.addi %acc, %k : i64
      llvm.store %nacc, %op : i64, !llvm.ptr
      scf.yield %nacc : i64
    }
    %cap = layout.load %b, @tilebin::@refs_cap : !llvm.ptr -> i64
    %grow = arith.cmpi ugt, %total, %cap : i64
    cf.cond_br %grow, ^grow, ^cursors
  ^grow:
    %old = layout.load %b, @tilebin::@refs : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %dbl = arith.muli %cap, %c2 : i64
    %gm0 = arith.maxui %total, %dbl : i64
    %ncap = arith.maxui %gm0, %c64 : i64
    %nbytes = arith.muli %ncap, %c8 : i64
    %refs = llvm.call @alloc(%nbytes) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %refs, %z : !llvm.ptr
    layout.store %refs, %b, @tilebin::@refs : !llvm.ptr, !llvm.ptr
    %kept = arith.select %nr, %c0, %ncap : i64
    layout.store %kept, %b, @tilebin::@refs_cap : i64, !llvm.ptr
    cf.cond_br %nr, ^nomem, ^cursors
  ^cursors:
    // Each chunk's counts become its fill cursors: tile t's range starts
    // with the chunk of its last occluder, then the later chunks in order.
    work.parallel_for %c0 to %tiles {
    ^bb0(%t: i64):
      %ks = func.call @last_occ_chunk(%kc, %tiles, %nk, %t) : (!llvm.ptr, i64, i64, i64) -> i64
      %from = arith.maxsi %ks, %c0 : i64
      %sp = llvm.getelementptr %offs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %start = llvm.load %sp : !llvm.ptr -> i64
      %e = scf.for %k = %from to %nk step %c1 iter_args(%run = %start) -> (i64) : i64 {
        %co = arith.muli %k, %tiles : i64
        %i = arith.addi %co, %t : i64
        %p = llvm.getelementptr %kc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        llvm.store %run, %p : i64, !llvm.ptr
        %nrun = arith.addi %run, %v : i64
        scf.yield %nrun : i64
      }
      work.parallel_yield
    }
    work.parallel_for %c0 to %nk grain %c1 {
    ^bb0(%k: i64):
      %lo = func.call @chunk_lo(%k, %n, %nk) : (i64, i64, i64) -> i64
      %k1x = arith.addi %k, %c1 : i64
      %hi = func.call @chunk_lo(%k1x, %n, %nk) : (i64, i64, i64) -> i64
      %co = arith.muli %k, %tiles : i64
      %cur = llvm.getelementptr %kc[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @fill_chunk(%b, %bounds, %stride, %lo, %hi, %cur) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      work.parallel_yield
    }
    return %c0 : i64
  ^nomem:
    // No references: no tile stays active, so none is complete.
    %t1b = arith.addi %tiles, %c1 : i64
    %bytes = arith.muli %t1b, %c8 : i64
    %zo = llvm.call @memset(%offs, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @deactivate(%b) : (!llvm.ptr) -> ()
    return %enomem : i64
  }

  //===-- stored edge segments ---------------------------------------------===//

  // A heap array of at least need elements of esz bytes replacing old
  // (contents dropped) when cap < need: (array, capacity), (null, 0) when
  // out of memory.
  func.func private @regrow(%old: !llvm.ptr, %cap: i64, %need: i64, %esz: i64, %floor: i64) -> (!llvm.ptr, i64) {
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = arith.cmpi uge, %cap, %need : i64
    %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
    %keep = arith.andi %ok, %hold : i1
    cf.cond_br %keep, ^same, ^new
  ^same:
    return %old, %cap : !llvm.ptr, i64
  ^new:
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %dbl = arith.muli %cap, %c2 : i64
    %n0 = arith.maxui %dbl, %need : i64
    %n = arith.maxui %n0, %floor : i64
    %bytes = arith.muli %n, %esz : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %p, %z : !llvm.ptr
    %nc = arith.select %none, %c0, %n : i64
    return %p, %nc : !llvm.ptr, i64
  }

  // Starts a segment build for command ids 0 .. ncmd - 1 (every path
  // unbinned): 0 | -ENOMEM.
  func.func private @tilebin_seg_begin(%b: !llvm.ptr, %ncmd: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @path_tile
    %psz = layout.size @path_tab
    %fs = arith.constant 4096 : i64
    %fe = arith.constant 1024 : i64
    %fp = arith.constant 256 : i64
    // The last build's reservations size this one's arrays.
    %ns = layout.load %b, @tilebin::@nsegs : !llvm.ptr -> i64
    %ne = layout.load %b, @tilebin::@nents : !llvm.ptr -> i64
    %so = layout.load %b, @tilebin::@segs : !llvm.ptr -> !llvm.ptr
    %sc = layout.load %b, @tilebin::@segs_cap : !llvm.ptr -> i64
    %sp, %scap = func.call @regrow(%so, %sc, %ns, %c16, %fs) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    layout.store %sp, %b, @tilebin::@segs : !llvm.ptr, !llvm.ptr
    layout.store %scap, %b, @tilebin::@segs_cap : i64, !llvm.ptr
    %eo = layout.load %b, @tilebin::@ents : !llvm.ptr -> !llvm.ptr
    %ec = layout.load %b, @tilebin::@ents_cap : !llvm.ptr -> i64
    %ep, %ecap = func.call @regrow(%eo, %ec, %ne, %esz, %fe) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    layout.store %ep, %b, @tilebin::@ents : !llvm.ptr, !llvm.ptr
    layout.store %ecap, %b, @tilebin::@ents_cap : i64, !llvm.ptr
    %po = layout.load %b, @tilebin::@ptab : !llvm.ptr -> !llvm.ptr
    %pc = layout.load %b, @tilebin::@ptab_cap : !llvm.ptr -> i64
    %pp, %pcap = func.call @regrow(%po, %pc, %ncmd, %psz, %fp) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    layout.store %pp, %b, @tilebin::@ptab : !llvm.ptr, !llvm.ptr
    layout.store %pcap, %b, @tilebin::@ptab_cap : i64, !llvm.ptr
    layout.store %c0, %b, @tilebin::@nsegs : i64, !llvm.ptr
    layout.store %c0, %b, @tilebin::@nents : i64, !llvm.ptr
    %neg = arith.constant -1 : i64
    scf.for %i = %c0 to %pcap step %c1 : i64 {
      %o = arith.muli %i, %psz : i64
      %t = llvm.getelementptr %pp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %neg, %t, @path_tab::@ent : i64, !llvm.ptr
    }
    %n1 = llvm.icmp "eq" %sp, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %ep, %z : !llvm.ptr
    %n3 = llvm.icmp "eq" %pp, %z : !llvm.ptr
    %n12 = arith.ori %n1, %n2 : i1
    %bad = arith.ori %n12, %n3 : i1
    %r = arith.select %bad, %enomem, %c0 : i64
    return %r : i64
  }

  func.func @tilebin_seg_data(%b: !llvm.ptr) -> !llvm.ptr {
    %p = layout.load %b, @tilebin::@segs : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Frees a local buffer's memory.
  func.func private @tilebin_local_free(%l: !llvm.ptr) {
    %r = layout.load %l, @seg_local::@recs : !llvm.ptr -> !llvm.ptr
    %c = layout.load %l, @seg_local::@counts : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return
  }

  //===-- segment passes: parallel path binning ------------------------===//

  func.func @tilebin_seg_pool_new() -> !llvm.ptr {
    %sz = layout.size @seg_pool
    %p = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Frees one buffer of a pool (its local arrays and itself).
  func.func private @buf_free(%l: !llvm.ptr) {
    %sl = layout.addr %l, @seg_buf::@local : !llvm.ptr
    func.call @tilebin_local_free(%sl) : (!llvm.ptr) -> ()
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    return
  }

  // No segment pass may be running.
  func.func @tilebin_seg_pool_free(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ncpu = layout.constant @MAX_CPUS
    scf.for %k = %c0 to %ncpu step %c1 : i64 {
      %sl = layout.addr %p, @seg_pool::@slots[%k] : !llvm.ptr
      %b = layout.load %sl, @seg_slot::@buf : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.if %has {
        func.call @buf_free(%b) : (!llvm.ptr) -> ()
      }
    }
    %l0 = layout.load %p, @seg_pool::@lfree : !llvm.ptr -> !llvm.ptr
    %e = scf.while (%l = %l0) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %l, %z : !llvm.ptr
      scf.condition(%more) %l : !llvm.ptr
    } do {
    ^bb0(%l: !llvm.ptr):
      %nx = layout.load %l, @seg_buf::@next : !llvm.ptr -> !llvm.ptr
      func.call @buf_free(%l) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }

  // A buffer for this iteration: the running CPU's cached one (one atomic
  // exchange), else one of the overflow list, else a new one; null when
  // out of memory.
  func.func private @buf_take(%p: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cpu = llvm.call @cpu_id() : () -> i64
    %sl = layout.addr %p, @seg_pool::@slots[%cpu] : !llvm.ptr
    %bp = layout.addr %sl, @seg_slot::@buf : !llvm.ptr
    %mine = llvm.atomicrmw xchg %bp, %z acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %hit = llvm.icmp "ne" %mine, %z : !llvm.ptr
    cf.cond_br %hit, ^done(%mine : !llvm.ptr), ^list
  ^list:
    %lk = layout.addr %p, @seg_pool::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %h = layout.load %p, @seg_pool::@lfree : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %h, %z : !llvm.ptr
    scf.if %has {
      %nx = layout.load %h, @seg_buf::@next : !llvm.ptr -> !llvm.ptr
      layout.store %nx, %p, @seg_pool::@lfree : !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.cond_br %has, ^done(%h : !llvm.ptr), ^make
  ^make:
    %sz = layout.size @seg_buf
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %made = llvm.icmp "ne" %n, %z : !llvm.ptr
    scf.if %made {
      %np = layout.addr %p, @seg_pool::@nbuf : !llvm.ptr
      %o = llvm.atomicrmw add %np, %c1 monotonic : !llvm.ptr, i64
    }
    cf.br ^done(%n : !llvm.ptr)
  ^done(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // Returns buffer l: into the running CPU's slot when it is empty (one
  // compare-and-swap), else onto the overflow list.
  func.func private @buf_give(%p: !llvm.ptr, %l: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %cpu = llvm.call @cpu_id() : () -> i64
    %sl = layout.addr %p, @seg_pool::@slots[%cpu] : !llvm.ptr
    %bp = layout.addr %sl, @seg_slot::@buf : !llvm.ptr
    %res = llvm.cmpxchg %bp, %z, %l release monotonic : !llvm.ptr, !llvm.ptr
    %ok = llvm.extractvalue %res[1] : !llvm.struct<(ptr, i1)>
    scf.if %ok {
    } else {
      %lk = layout.addr %p, @seg_pool::@lock : !llvm.ptr
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %h = layout.load %p, @seg_pool::@lfree : !llvm.ptr -> !llvm.ptr
      layout.store %h, %l, @seg_buf::@next : !llvm.ptr, !llvm.ptr
      layout.store %l, %p, @seg_pool::@lfree : !llvm.ptr, !llvm.ptr
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @tilebin_seg_paths(%b: !llvm.ptr, %p: !llvm.ptr, %s: !llvm.ptr, %bx0: i64, %by0: i64, %bx1: i64, %by1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @scene_cmd
    %rb = func.call @tilebin_seg_begin(%b, %n) : (!llvm.ptr, i64) -> i64
    %bok = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %bok, ^bin, ^out(%rb : i64)
  ^bin:
    // Bit 0: a path ran out of memory; bit 1: one did not fit the shared
    // arrays.  Iterations run concurrently, so they OR into it.
    %flags = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %flags : i64, !llvm.ptr
    work.parallel_for %c0 to %n {
    ^bb0(%id: i64):
      %o = arith.muli %id, %csz : i64
      %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %grp = layout.load %c, @scene_cmd::@group : !llvm.ptr -> i64
      %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
      %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
      %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
      %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
      %m0 = arith.cmpi slt, %x0, %bx1 : i64
      %m1 = arith.cmpi slt, %y0, %by1 : i64
      %m2 = arith.cmpi sgt, %x1, %bx0 : i64
      %m3 = arith.cmpi sgt, %y1, %by0 : i64
      %m01 = arith.andi %m0, %m1 : i1
      %m23 = arith.andi %m2, %m3 : i1
      %meets = arith.andi %m01, %m23 : i1
      %ing = arith.cmpi sge, %grp, %c0 : i64
      %want = arith.ori %meets, %ing : i1
      %isp = arith.cmpi eq, %kind, %c11 : i64
      %take = arith.andi %isp, %want : i1
      scf.if %take {
        %sp = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        %l = func.call @buf_take(%p) : (!llvm.ptr) -> !llvm.ptr
        %has = llvm.icmp "ne" %l, %z : !llvm.ptr
        %r = scf.if %has -> (i64) {
          %sl = layout.addr %l, @seg_buf::@local : !llvm.ptr
          %x = func.call @tilebin_seg_path(%b, %sl, %id, %sp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          func.call @buf_give(%p, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %x : i64
        } else {
          scf.yield %enomem : i64
        }
        %isnm = arith.cmpi eq, %r, %enomem : i64
        %issp = arith.cmpi eq, %r, %enospc : i64
        %f0 = arith.select %isnm, %c1, %c0 : i64
        %f1 = arith.select %issp, %c2, %f0 : i64
        %bad = arith.cmpi ne, %f1, %c0 : i64
        scf.if %bad {
          %old = llvm.atomicrmw _or %flags, %f1 monotonic : !llvm.ptr, i64
        }
      }
      work.parallel_yield
    }
    %f = llvm.load %flags : !llvm.ptr -> i64
    %nm = arith.andi %f, %c1 : i64
    %fsp = arith.andi %f, %c2 : i64
    %hnm = arith.cmpi ne, %nm, %c0 : i64
    %hsp = arith.cmpi ne, %fsp, %c0 : i64
    %e1 = arith.select %hsp, %enospc, %c0 : i64
    %e2 = arith.select %hnm, %enomem, %e1 : i64
    cf.br ^out(%e2 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func private @floordiv(%v: f64, %t: f64) -> i64 {
    %q = arith.divf %v, %t : f64
    %f = math.floor %q : f64
    %i = arith.fptosi %f : f64 to i64
    return %i : i64
  }
  func.func private @fdivi(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %q = arith.divsi %a, %b : i64
    %r = arith.remsi %a, %b : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %q1 = arith.subi %q, %c1 : i64
    %f = arith.select %neg, %q1, %q : i64
    return %f : i64
  }

  // Room for two more records in l: false when out of memory.
  func.func private @local_room(%l: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @seg_rec
    %n = layout.load %l, @seg_local::@n : !llvm.ptr -> i64
    %cap = layout.load %l, @seg_local::@cap : !llvm.ptr -> i64
    %need = arith.addi %n, %c2 : i64
    %fits = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %fits, ^ok, ^grow
  ^ok:
    %t = arith.constant true
    return %t : i1
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %nc0 = arith.maxui %dbl, %need : i64
    %nc = arith.maxui %nc0, %c256 : i64
    %bytes = arith.muli %nc, %rsz : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %p, %z : !llvm.ptr
    cf.cond_br %none, ^fail, ^copy
  ^copy:
    %old = layout.load %l, @seg_local::@recs : !llvm.ptr -> !llvm.ptr
    %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %hold {
      %ob = arith.muli %n, %rsz : i64
      %d = llvm.call @memcpy(%p, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%old) : (!llvm.ptr) -> ()
    }
    layout.store %p, %l, @seg_local::@recs : !llvm.ptr, !llvm.ptr
    layout.store %nc, %l, @seg_local::@cap : i64, !llvm.ptr
    %t2 = arith.constant true
    return %t2 : i1
  ^fail:
    %f = arith.constant false
    return %f : i1
  }

  // Segment (sx0, sy0)-(sx1, sy1)'s pieces in tile column c of the band
  // at row Yi (path_seg_tile, out: its scratch) appended to l's records
  // for path-local tile `tile` and counted in cnts: err, or -ENOMEM.
  func.func private @bin_pieces(%l: !llvm.ptr, %cnts: !llvm.ptr, %sx0: f32, %sy0: f32, %sx1: f32, %sy1: f32, %c: i64, %Yi: i64, %T: i64, %tile: i64, %out: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %rsz = layout.size @seg_rec
    %X0 = arith.muli %c, %T : i64
    %np, %bd = func.call @path_seg_tile(%sx0, %sy0, %sx1, %sy1, %X0, %Yi, %T, %out) : (f32, f32, f32, f32, i64, i64, i64, !llvm.ptr) -> (i64, i64)
    %has = arith.cmpi sgt, %np, %c0 : i64
    %r = scf.if %has -> (i64) {
      %room = func.call @local_room(%l) : (!llvm.ptr) -> i1
      %e = scf.if %room -> (i64) {
        %recs = layout.load %l, @seg_local::@recs : !llvm.ptr -> !llvm.ptr
        %n = layout.load %l, @seg_local::@n : !llvm.ptr -> i64
        scf.for %j = %c0 to %np step %c1 : i64 {
          %ri = arith.addi %n, %j : i64
          %ro = arith.muli %ri, %rsz : i64
          %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %tile, %rec, @seg_rec::@tile : i64, !llvm.ptr
          %po = arith.muli %j, %c4 : i64
          %pp = llvm.getelementptr %out[%po] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %dst = layout.addr %rec, @seg_rec::@x0 : !llvm.ptr
          %d = llvm.call @memcpy(%dst, %pp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %n2 = arith.addi %n, %np : i64
        layout.store %n2, %l, @seg_local::@n : i64, !llvm.ptr
        %cp = llvm.getelementptr %cnts[%tile] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cv = llvm.load %cp : !llvm.ptr -> i64
        %cn = arith.addi %cv, %np : i64
        llvm.store %cn, %cp : i64, !llvm.ptr
        scf.yield %err : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %e : i64
    } else {
      scf.yield %err : i64
    }
    return %r : i64
  }

  // Bins path command id (@scene_path sp) over the tiles of its bounds on
  // the surface: 0 | -ENOSPC (shared arrays full: unbinned) | -ENOMEM;
  // callable concurrently for different ids, each caller with its own
  // local buffer l.
  func.func private @tilebin_seg_path(%b: !llvm.ptr, %l: !llvm.ptr, %id: i64, %sp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %zf = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %T = layout.load %b, @tilebin::@tile : !llvm.ptr -> i64
    %cols = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    %rows = layout.load %b, @tilebin::@rows : !llvm.ptr -> i64
    %Tf = arith.sitofp %T : i64 to f64
    %nseg = layout.load %sp, @scene_path::@nseg : !llvm.ptr -> i64
    %bx0 = layout.load %sp, @scene_path::@bx0 : !llvm.ptr -> i64
    %by0 = layout.load %sp, @scene_path::@by0 : !llvm.ptr -> i64
    %bx1 = layout.load %sp, @scene_path::@bx1 : !llvm.ptr -> i64
    %by1 = layout.load %sp, @scene_path::@by1 : !llvm.ptr -> i64
    %segs = layout.load %sp, @scene_path::@segs : !llvm.ptr -> !llvm.ptr
    %bx1m = arith.subi %bx1, %c1 : i64
    %by1m = arith.subi %by1, %c1 : i64
    %ftx0 = func.call @fdivi(%bx0, %T) : (i64, i64) -> i64
    %fty0 = func.call @fdivi(%by0, %T) : (i64, i64) -> i64
    %ftx1 = func.call @fdivi(%bx1m, %T) : (i64, i64) -> i64
    %fty1 = func.call @fdivi(%by1m, %T) : (i64, i64) -> i64
    %colsm = arith.subi %cols, %c1 : i64
    %rowsm = arith.subi %rows, %c1 : i64
    %tx0 = arith.maxsi %ftx0, %c0 : i64
    %ty0 = arith.maxsi %fty0, %c0 : i64
    %tx1 = arith.minsi %ftx1, %colsm : i64
    %ty1 = arith.minsi %fty1, %rowsm : i64
    %hx = arith.cmpi sle, %tx0, %tx1 : i64
    %hy = arith.cmpi sle, %ty0, %ty1 : i64
    %hs = arith.cmpi sgt, %nseg, %c0 : i64
    %h0 = arith.andi %hx, %hy : i1
    %some = arith.andi %h0, %hs : i1
    cf.cond_br %some, ^setup, ^none
  ^none:
    return %c0 : i64
  ^setup:
    %tcols0 = arith.subi %tx1, %tx0 : i64
    %tcols = arith.addi %tcols0, %c1 : i64
    %trows0 = arith.subi %ty1, %ty0 : i64
    %trows = arith.addi %trows0, %c1 : i64
    %ntile = arith.muli %tcols, %trows : i64
    // counts[ntile] then backdrop deltas[ntile] in the local buffer.
    %need = arith.muli %ntile, %c2 : i64
    %cold = layout.load %l, @seg_local::@counts : !llvm.ptr -> !llvm.ptr
    %ccap = layout.load %l, @seg_local::@ccap : !llvm.ptr -> i64
    %cnts, %ncap = func.call @regrow(%cold, %ccap, %need, %c8, %c16) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    layout.store %cnts, %l, @seg_local::@counts : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %l, @seg_local::@ccap : i64, !llvm.ptr
    %nc = llvm.icmp "eq" %cnts, %z : !llvm.ptr
    cf.cond_br %nc, ^oom, ^bin
  ^oom:
    return %enomem : i64
  ^bin:
    %zb = arith.constant 0 : i8
    %nb = arith.muli %need, %c8 : i64
    %zz = llvm.call @memset(%cnts, %zb, %nb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %delta = llvm.getelementptr %cnts[%ntile] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    layout.store %c0, %l, @seg_local::@n : i64, !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<8 x f32> : (i64) -> !llvm.ptr
    %rsz = layout.size @seg_rec
    %lerr = scf.for %k = %c0 to %nseg step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %o = arith.muli %k, %c4 : i64
      %q = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %q1 = llvm.getelementptr %q[1] : (!llvm.ptr) -> !llvm.ptr, f32
      %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, f32
      %q3 = llvm.getelementptr %q[3] : (!llvm.ptr) -> !llvm.ptr, f32
      %sx0 = llvm.load %q : !llvm.ptr -> f32
      %sy0 = llvm.load %q1 : !llvm.ptr -> f32
      %sx1 = llvm.load %q2 : !llvm.ptr -> f32
      %sy1 = llvm.load %q3 : !llvm.ptr -> f32
      %x0 = arith.extf %sx0 : f32 to f64
      %y0 = arith.extf %sy0 : f32 to f64
      %x1 = arith.extf %sx1 : f32 to f64
      %y1 = arith.extf %sy1 : f32 to f64
      %flat = arith.cmpf oeq, %y0, %y1 : f64
      %e1 = scf.if %flat -> (i64) {
        // Horizontal: only the tiles of its band whose left edge it
        // crosses get a piece (path_seg_tile's vertical edge).
        %fr = func.call @floordiv(%y0, %Tf) : (f64, f64) -> i64
        %fin0 = arith.cmpi sge, %fr, %ty0 : i64
        %fin1 = arith.cmpi sle, %fr, %ty1 : i64
        %fin = arith.andi %fin0, %fin1 : i1
        %fxl = arith.minimumf %x0, %x1 : f64
        %fxr = arith.maximumf %x0, %x1 : f64
        %ffc0 = func.call @floordiv(%fxl, %Tf) : (f64, f64) -> i64
        %ffc1 = func.call @floordiv(%fxr, %Tf) : (f64, f64) -> i64
        %fca0 = arith.addi %ffc0, %c1 : i64
        %fca = arith.maxsi %fca0, %tx0 : i64
        %fcb0 = arith.minsi %ffc1, %tx1 : i64
        %fcb = arith.addi %fcb0, %c1 : i64
        %fe = scf.if %fin -> (i64) {
          %fYi = arith.muli %fr, %T : i64
          %frl = arith.subi %fr, %ty0 : i64
          %frowb = arith.muli %frl, %tcols : i64
          %fe2 = scf.for %c = %fca to %fcb step %c1 iter_args(%ec = %err) -> (i64) : i64 {
            %cl = arith.subi %c, %tx0 : i64
            %tile = arith.addi %frowb, %cl : i64
            %e5 = func.call @bin_pieces(%l, %cnts, %sx0, %sy0, %sx1, %sy1, %c, %fYi, %T, %tile, %out, %ec) : (!llvm.ptr, !llvm.ptr, f32, f32, f32, f32, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
            scf.yield %e5 : i64
          }
          scf.yield %fe2 : i64
        } else {
          scf.yield %err : i64
        }
        scf.yield %fe : i64
      } else {
        %down = arith.cmpf olt, %y0, %y1 : f64
        %cm1 = arith.constant -1 : i64
        %dir = arith.select %down, %c1, %cm1 : i64
        %dx = arith.subf %x1, %x0 : f64
        %dy = arith.subf %y1, %y0 : f64
        %ylo = arith.minimumf %y0, %y1 : f64
        %yhi = arith.maximumf %y0, %y1 : f64
        %fr0 = func.call @floordiv(%ylo, %Tf) : (f64, f64) -> i64
        %fr1 = func.call @floordiv(%yhi, %Tf) : (f64, f64) -> i64
        %r0 = arith.maxsi %fr0, %ty0 : i64
        %r1a = arith.minsi %fr1, %ty1 : i64
        %r1 = arith.addi %r1a, %c1 : i64
        %e2 = scf.for %r = %r0 to %r1 step %c1 iter_args(%er = %err) -> (i64) : i64 {
          %Yi = arith.muli %r, %T : i64
          %Y0 = arith.sitofp %Yi : i64 to f64
          %Y1 = arith.addf %Y0, %Tf : f64
          %rl = arith.subi %r, %ty0 : i64
          %rowb = arith.muli %rl, %tcols : i64
          // Backdrop: a crossing of the band's top edge counts for every
          // tile whose left edge lies right of it (path_seg_tile's rule).
          %ab0 = arith.cmpf olt, %y0, %Y0 : f64
          %ab1 = arith.cmpf olt, %y1, %Y0 : f64
          %crosses = arith.xori %ab0, %ab1 : i1
          %tt = arith.subf %Y0, %y0 : f64
          scf.if %crosses {
            %tq = arith.divf %tt, %dy : f64
            %txo = arith.mulf %tq, %dx : f64
            %xt = arith.addf %x0, %txo : f64
            %fc = func.call @floordiv(%xt, %Tf) : (f64, f64) -> i64
            %cs = arith.addi %fc, %c1 : i64
            %ci0 = arith.subi %cs, %tx0 : i64
            %ci = arith.maxsi %ci0, %c0 : i64
            %inrow = arith.cmpi slt, %ci, %tcols : i64
            scf.if %inrow {
              %di = arith.addi %rowb, %ci : i64
              %dp = llvm.getelementptr %delta[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %dv = llvm.load %dp : !llvm.ptr -> i64
              %dn = arith.addi %dv, %dir : i64
              llvm.store %dn, %dp : i64, !llvm.ptr
            }
          }
          // The band piece's columns (the same clip as path_seg_tile).
          %ta = arith.divf %tt, %dy : f64
          %tb0 = arith.subf %Y1, %y0 : f64
          %tb = arith.divf %tb0, %dy : f64
          %tmin = arith.minimumf %ta, %tb : f64
          %tmax = arith.maximumf %ta, %tb : f64
          %tlo = arith.maximumf %tmin, %zf : f64
          %thi = arith.minimumf %tmax, %one : f64
          %inband = arith.cmpf olt, %tlo, %thi : f64
          %e3 = scf.if %inband -> (i64) {
            %pxo = arith.mulf %tlo, %dx : f64
            %px = arith.addf %x0, %pxo : f64
            %qxo = arith.mulf %thi, %dx : f64
            %qx = arith.addf %x0, %qxo : f64
            %xl = arith.minimumf %px, %qx : f64
            %xr = arith.maximumf %px, %qx : f64
            %fc0 = func.call @floordiv(%xl, %Tf) : (f64, f64) -> i64
            %fc1 = func.call @floordiv(%xr, %Tf) : (f64, f64) -> i64
            %c0c = arith.maxsi %fc0, %tx0 : i64
            %c1a = arith.minsi %fc1, %tx1 : i64
            %c1c = arith.addi %c1a, %c1 : i64
            %e4 = scf.for %c = %c0c to %c1c step %c1 iter_args(%ec = %er) -> (i64) : i64 {
              %cl = arith.subi %c, %tx0 : i64
              %tile = arith.addi %rowb, %cl : i64
              %e5 = func.call @bin_pieces(%l, %cnts, %sx0, %sy0, %sx1, %sy1, %c, %Yi, %T, %tile, %out, %ec) : (!llvm.ptr, !llvm.ptr, f32, f32, f32, f32, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
              scf.yield %e5 : i64
            }
            scf.yield %e4 : i64
          } else {
            scf.yield %er : i64
          }
          scf.yield %e3 : i64
        }
        scf.yield %e2 : i64
      }
      scf.yield %e1 : i64
    }
    %lok = arith.cmpi eq, %lerr, %c0 : i64
    cf.cond_br %lok, ^publish, ^lfail
  ^lfail:
    return %lerr : i64
  ^publish:
    // One reservation in each shared array (the local buffer's append
    // makes no shared write before it).
    %total = layout.load %l, @seg_local::@n : !llvm.ptr -> i64
    %nsp = layout.addr %b, @tilebin::@nsegs : !llvm.ptr
    %nep = layout.addr %b, @tilebin::@nents : !llvm.ptr
    %base = llvm.atomicrmw add %nsp, %total acq_rel : !llvm.ptr, i64
    %ebase = llvm.atomicrmw add %nep, %ntile acq_rel : !llvm.ptr, i64
    %scap = layout.load %b, @tilebin::@segs_cap : !llvm.ptr -> i64
    %ecap = layout.load %b, @tilebin::@ents_cap : !llvm.ptr -> i64
    %send = arith.addi %base, %total : i64
    %eend = arith.addi %ebase, %ntile : i64
    %sfit = arith.cmpi sle, %send, %scap : i64
    %efit = arith.cmpi sle, %eend, %ecap : i64
    %fit = arith.andi %sfit, %efit : i1
    cf.cond_br %fit, ^fill, ^full
  ^full:
    return %enospc : i64
  ^fill:
    %ents = layout.load %b, @tilebin::@ents : !llvm.ptr -> !llvm.ptr
    %gsegs = layout.load %b, @tilebin::@segs : !llvm.ptr -> !llvm.ptr
    %esz = layout.size @path_tile
    // Entries: exclusive prefix of the counts (left in counts as fill
    // cursors), backdrops as each row's prefix of its deltas.
    %run = scf.for %t = %c0 to %ntile step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %cp = llvm.getelementptr %cnts[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cv = llvm.load %cp : !llvm.ptr -> i64
      llvm.store %acc, %cp : i64, !llvm.ptr
      %ei = arith.addi %ebase, %t : i64
      %eo = arith.muli %ei, %esz : i64
      %e = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %first = arith.addi %base, %acc : i64
      layout.store %first, %e, @path_tile::@first : i64, !llvm.ptr
      layout.store %cv, %e, @path_tile::@count : i64, !llvm.ptr
      %nacc = arith.addi %acc, %cv : i64
      scf.yield %nacc : i64
    }
    scf.for %r = %c0 to %trows step %c1 : i64 {
      %rowb = arith.muli %r, %tcols : i64
      %fin = scf.for %c = %c0 to %tcols step %c1 iter_args(%bd = %c0) -> (i64) : i64 {
        %t = arith.addi %rowb, %c : i64
        %dp = llvm.getelementptr %delta[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dv = llvm.load %dp : !llvm.ptr -> i64
        %nbd = arith.addi %bd, %dv : i64
        %ei = arith.addi %ebase, %t : i64
        %eo = arith.muli %ei, %esz : i64
        %e = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %nbd, %e, @path_tile::@backdrop : i64, !llvm.ptr
        scf.yield %nbd : i64
      }
    }
    %recs = layout.load %l, @seg_local::@recs : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %total step %c1 : i64 {
      %ro = arith.muli %i, %rsz : i64
      %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = layout.load %rec, @seg_rec::@tile : !llvm.ptr -> i64
      %cp = llvm.getelementptr %cnts[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cur = llvm.load %cp : !llvm.ptr -> i64
      %cur1 = arith.addi %cur, %c1 : i64
      llvm.store %cur1, %cp : i64, !llvm.ptr
      %pos = arith.addi %base, %cur : i64
      %so = arith.muli %pos, %c16 : i64
      %dst = llvm.getelementptr %gsegs[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = layout.addr %rec, @seg_rec::@x0 : !llvm.ptr
      %d = llvm.call @memcpy(%dst, %src, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %ptab = layout.load %b, @tilebin::@ptab : !llvm.ptr -> !llvm.ptr
    %psz = layout.size @path_tab
    %po = arith.muli %id, %psz : i64
    %pe = llvm.getelementptr %ptab[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %tx0, %pe, @path_tab::@tx0 : i64, !llvm.ptr
    layout.store %ty0, %pe, @path_tab::@ty0 : i64, !llvm.ptr
    layout.store %tcols, %pe, @path_tab::@tcols : i64, !llvm.ptr
    layout.store %trows, %pe, @path_tab::@trows : i64, !llvm.ptr
    layout.store %ebase, %pe, @path_tab::@ent : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @tilebin_seg_find(%b: !llvm.ptr, %id: i64, %t: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %pcap = layout.load %b, @tilebin::@ptab_cap : !llvm.ptr -> i64
    %i0 = arith.cmpi sge, %id, %c0 : i64
    %i1 = arith.cmpi slt, %id, %pcap : i64
    %t0 = arith.cmpi sge, %t, %c0 : i64
    %ia = arith.andi %i0, %i1 : i1
    %idok = arith.andi %ia, %t0 : i1
    cf.cond_br %idok, ^tab, ^no
  ^tab:
    %ptab = layout.load %b, @tilebin::@ptab : !llvm.ptr -> !llvm.ptr
    %psz = layout.size @path_tab
    %po = arith.muli %id, %psz : i64
    %pe = llvm.getelementptr %ptab[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ent = layout.load %pe, @path_tab::@ent : !llvm.ptr -> i64
    %binned = arith.cmpi sge, %ent, %c0 : i64
    cf.cond_br %binned, ^tile, ^no
  ^tile:
    %cols = layout.load %b, @tilebin::@cols : !llvm.ptr -> i64
    %tx = arith.remsi %t, %cols : i64
    %ty = arith.divsi %t, %cols : i64
    %tx0 = layout.load %pe, @path_tab::@tx0 : !llvm.ptr -> i64
    %ty0 = layout.load %pe, @path_tab::@ty0 : !llvm.ptr -> i64
    %tcols = layout.load %pe, @path_tab::@tcols : !llvm.ptr -> i64
    %trows = layout.load %pe, @path_tab::@trows : !llvm.ptr -> i64
    %lx = arith.subi %tx, %tx0 : i64
    %ly = arith.subi %ty, %ty0 : i64
    %a0 = arith.cmpi sge, %lx, %c0 : i64
    %a1 = arith.cmpi slt, %lx, %tcols : i64
    %a2 = arith.cmpi sge, %ly, %c0 : i64
    %a3 = arith.cmpi slt, %ly, %trows : i64
    %a01 = arith.andi %a0, %a1 : i1
    %a23 = arith.andi %a2, %a3 : i1
    %in = arith.andi %a01, %a23 : i1
    cf.cond_br %in, ^hit, ^no
  ^hit:
    %ents = layout.load %b, @tilebin::@ents : !llvm.ptr -> !llvm.ptr
    %esz = layout.size @path_tile
    %row = arith.muli %ly, %tcols : i64
    %li = arith.addi %row, %lx : i64
    %ei = arith.addi %ent, %li : i64
    %eo = arith.muli %ei, %esz : i64
    %e = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %first = layout.load %e, @path_tile::@first : !llvm.ptr -> i64
    %count = layout.load %e, @path_tile::@count : !llvm.ptr -> i64
    %bd = layout.load %e, @path_tile::@backdrop : !llvm.ptr -> i64
    llvm.store %first, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %count, %o1 : i64, !llvm.ptr
    llvm.store %bd, %o2 : i64, !llvm.ptr
    %true = arith.constant true
    return %true : i1
  ^no:
    return %false : i1
  }
}
