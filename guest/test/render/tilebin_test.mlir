// Tile binning tests (guest/render/tilebin.mlir): offsets are the
// exclusive prefix sums of the counts, and every record appears exactly
// once in every tile its bounds share with the region and the surface (and
// nowhere else), in record order.  A brute-force check covers fixed
// records and 200 pseudo-random ones (which also grow the reference array)
// over one rectangle; two rectangles activate only their own tiles, two
// rectangles in one tile bin over their bounding box, and the clip box
// limits the rectangles.  Occlusion: a record whose opaque box contains a
// tile's clip box drops the earlier records from that tile only.
// test_tilebin_chunked: 20000 pseudo-random records (every 7th opaque
// over its bounds) on a 1920 x 1088 surface of 64-pixel tiles, enough
// (record, tile) pairs for the chunk-parallel build to split into many
// chunks; every tile's list and occluder equal a test-local serial
// reference (the records meeting the tile's clip box from its last
// covering opaque record on, in record order), and a rebuild over half
// the surface equals its reference too.  Bench (best of 5 builds):
//   bench: tilebin_build records 20000 pairs <references> us <t>
module {
  // References of the last build: the offset past the last tile's list
  // (offsets are the exclusive prefix sum of the per-tile counts).
  func.func private @total(%b: !llvm.ptr) -> i64 {
    %tiles = layout.load %b, @tilebin::@tiles : !llvm.ptr -> i64
    %t = llvm.call @tilebin_first(%b, %tiles) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @tilebin_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @tilebin_free(!llvm.ptr)
  llvm.func @tilebin_build(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tilebin_clip(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @tilebin_occluded(!llvm.ptr, i64) -> i1
  llvm.func @tilebin_cols(!llvm.ptr) -> i64
  llvm.func @tilebin_first(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_count(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_ref(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_covers(!llvm.ptr, i64, i64, i64, i64) -> i1
  llvm.func @tilebin_active(!llvm.ptr) -> i64
  llvm.func @tilebin_active_tile(!llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @m_bench("bench: tilebin_build records 20000 pairs \00")
  llvm.mlir.global internal constant @m_us(" us \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")

  // tilebin_build over the one rectangle (x, y, w, h), clip box
  // [cx0, cx1) x [cy0, cy1).
  func.func private @build_in(%b: !llvm.ptr, %recs: !llvm.ptr, %stride: i64, %n: i64, %x: i64, %y: i64, %w: i64, %h: i64, %cx0: i64, %cy0: i64, %cx1: i64, %cy1: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %k = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %r[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %r[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %r : i64, !llvm.ptr
    llvm.store %y, %p1 : i64, !llvm.ptr
    llvm.store %w, %p2 : i64, !llvm.ptr
    llvm.store %h, %p3 : i64, !llvm.ptr
    layout.store %cx0, %k, @box::@x0 : i64, !llvm.ptr
    layout.store %cy0, %k, @box::@y0 : i64, !llvm.ptr
    layout.store %cx1, %k, @box::@x1 : i64, !llvm.ptr
    layout.store %cy1, %k, @box::@y1 : i64, !llvm.ptr
    %v = llvm.call @tilebin_build(%b, %recs, %stride, %n, %r, %c1, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %v : i64
  }

  // tilebin_build over one rectangle, no clip beyond the surface.
  func.func private @build1(%b: !llvm.ptr, %recs: !llvm.ptr, %stride: i64, %n: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %lo = arith.constant -100000 : i64
    %hi = arith.constant 100000 : i64
    %v = func.call @build_in(%b, %recs, %stride, %n, %x, %y, %w, %h, %lo, %lo, %hi, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %v : i64
  }

  // The 4 words of box k equal (a, b, c, d).
  func.func private @box_is(%k: !llvm.ptr, %a: i64, %b: i64, %c: i64, %d: i64) -> i1 {
    %x0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %x0, %a : i64
    %e1 = arith.cmpi eq, %y0, %b : i64
    %e2 = arith.cmpi eq, %x1, %c : i64
    %e3 = arith.cmpi eq, %y1, %d : i64
    %f0 = arith.andi %e0, %e1 : i1
    %f1 = arith.andi %e2, %e3 : i1
    %r = arith.andi %f0, %f1 : i1
    return %r : i1
  }

  // Record i of r (8 words: bounds, then an opaque box left empty).
  func.func private @rec(%r: !llvm.ptr, %i: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64) {
    %c4 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %b = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %r[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    layout.store %x0, %p, @box::@x0 : i64, !llvm.ptr
    layout.store %y0, %p, @box::@y0 : i64, !llvm.ptr
    layout.store %x1, %p, @box::@x1 : i64, !llvm.ptr
    layout.store %y1, %p, @box::@y1 : i64, !llvm.ptr
    return
  }

  // Errors of the last build of b (64 x 48 surface, 16-pixel tiles: 4 x 3)
  // over records recs[0..n) and region [rx0, rx1) x [ry0, ry1).
  func.func private @verify(%b: !llvm.ptr, %recs: !llvm.ptr, %n: i64, %rx0: i64, %ry0: i64, %rx1: i64, %ry1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %r:2 = scf.for %t = %c0 to %c12 step %c1 iter_args(%err = %c0, %sum = %c0) -> (i64, i64) : i64 {
      %tx = arith.remsi %t, %c4 : i64
      %ty = arith.divsi %t, %c4 : i64
      %tx0 = arith.muli %tx, %c16 : i64
      %ty0 = arith.muli %ty, %c16 : i64
      %tx1 = arith.addi %tx0, %c16 : i64
      %ty1 = arith.addi %ty0, %c16 : i64
      %ax0 = arith.maxsi %tx0, %rx0 : i64
      %ay0 = arith.maxsi %ty0, %ry0 : i64
      %ax1a = arith.minsi %tx1, %rx1 : i64
      %ay1a = arith.minsi %ty1, %ry1 : i64
      %ax1 = arith.minsi %ax1a, %c64 : i64
      %ay1 = arith.minsi %ay1a, %c48 : i64
      %first = llvm.call @tilebin_first(%b, %t) : (!llvm.ptr, i64) -> i64
      %cnt = llvm.call @tilebin_count(%b, %t) : (!llvm.ptr, i64) -> i64
      %end = arith.addi %first, %cnt : i64
      // Prefix property: the next tile starts where this one ends.
      %t1 = arith.addi %t, %c1 : i64
      %nf = llvm.call @tilebin_first(%b, %t1) : (!llvm.ptr, i64) -> i64
      %pre = arith.cmpi ne, %nf, %end : i64
      %pre64 = arith.extui %pre : i1 to i64
      // Strictly increasing references (draw order, no duplicates).
      %ord:2 = scf.for %k = %first to %end step %c1 iter_args(%prev = %m1, %bad = %c0) -> (i64, i64) : i64 {
        %ref = llvm.call @tilebin_ref(%b, %k) : (!llvm.ptr, i64) -> i64
        %up = arith.cmpi sgt, %ref, %prev : i64
        %inc = arith.select %up, %c0, %c1 : i64
        %nb = arith.addi %bad, %inc : i64
        scf.yield %ref, %nb : i64, i64
      }
      // Each record listed exactly when it intersects the tile's share.
      %miss = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %o = arith.muli %i, %c8 : i64
        %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %bx0 = layout.load %rp, @box::@x0 : !llvm.ptr -> i64
        %by0 = layout.load %rp, @box::@y0 : !llvm.ptr -> i64
        %bx1 = layout.load %rp, @box::@x1 : !llvm.ptr -> i64
        %by1 = layout.load %rp, @box::@y1 : !llvm.ptr -> i64
        %ix0 = arith.maxsi %bx0, %ax0 : i64
        %iy0 = arith.maxsi %by0, %ay0 : i64
        %ix1 = arith.minsi %bx1, %ax1 : i64
        %iy1 = arith.minsi %by1, %ay1 : i64
        %hx = arith.cmpi slt, %ix0, %ix1 : i64
        %hy = arith.cmpi slt, %iy0, %iy1 : i64
        %hit = arith.andi %hx, %hy : i1
        %want = arith.extui %hit : i1 to i64
        %seen = scf.for %k = %first to %end step %c1 iter_args(%sn = %c0) -> (i64) : i64 {
          %ref = llvm.call @tilebin_ref(%b, %k) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %ref, %i : i64
          %e64 = arith.extui %eq : i1 to i64
          %s2 = arith.addi %sn, %e64 : i64
          scf.yield %s2 : i64
        }
        %wrong = arith.cmpi ne, %seen, %want : i64
        %w64 = arith.extui %wrong : i1 to i64
        %na = arith.addi %acc, %w64 : i64
        scf.yield %na : i64
      }
      %e0 = arith.addi %err, %pre64 : i64
      %e1 = arith.addi %e0, %ord#1 : i64
      %e2 = arith.addi %e1, %miss : i64
      %nsum = arith.addi %sum, %cnt : i64
      scf.yield %e2, %nsum : i64, i64
    }
    %total = func.call @total(%b) : (!llvm.ptr) -> i64
    %f0 = llvm.call @tilebin_first(%b, %c0) : (!llvm.ptr, i64) -> i64
    %tz = arith.cmpi ne, %total, %r#1 : i64
    %fz = arith.cmpi ne, %f0, %c0 : i64
    %tz64 = arith.extui %tz : i1 to i64
    %fz64 = arith.extui %fz : i1 to i64
    %x0 = arith.addi %r#0, %tz64 : i64
    %x1 = arith.addi %x0, %fz64 : i64
    return %x1 : i64
  }

  func.func @test_tilebin() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c70 = arith.constant 70 : i64
    %c90 = arith.constant 90 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %m10 = arith.constant -10 : i64
    %bytes = arith.constant 12800 : i64
    %recs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    func.call @rec(%recs, %c0, %c0, %c0, %c16, %c16) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%recs, %c1, %c10, %c10, %c40, %c20) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%recs, %c2, %c5, %c5, %c5, %c9) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%recs, %c3, %m10, %m10, %c3, %c3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%recs, %c4, %c60, %c40, %c100, %c100) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%recs, %c5, %c70, %c0, %c90, %c10) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%recs, %c6, %c0, %c0, %c64, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    // Records 7..199: x0 in [-20, 80), y0 in [-20, 60), sizes in [0, 40)
    // from a 64-bit LCG (Knuth's MMIX constants).
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %seed = arith.constant 12345 : i64
    %c33 = arith.constant 33 : i64
    %c80 = arith.constant 80 : i64
    %c100r = arith.constant 100 : i64
    %c47 = arith.constant 47 : i64
    %c17 = arith.constant 17 : i64
    %last = scf.for %i = %c7 to %c200 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c33 : i64
      %ra = arith.remui %h, %c100r : i64
      %rb0 = arith.shrui %h, %c8 : i64
      %rb = arith.remui %rb0, %c80 : i64
      %rc0 = arith.shrui %h, %c16 : i64
      %rc = arith.remui %rc0, %c40 : i64
      %rd0 = arith.shrui %h, %c21 : i64
      %rd = arith.remui %rd0, %c40 : i64
      %px0 = arith.subi %ra, %c20 : i64
      %py0 = arith.subi %rb, %c20 : i64
      %px1 = arith.addi %px0, %rc : i64
      %py1 = arith.addi %py0, %rd : i64
      func.call @rec(%recs, %i, %px0, %py0, %px1, %py1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      scf.yield %x2 : i64
    }
    %b = llvm.call @tilebin_new(%c64, %c48, %c16) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %b, %z : !llvm.ptr
    cf.cond_br %nb, ^out(%c1 : i64), ^go
  ^go:
    %tiles = layout.load %b, @tilebin::@tiles : !llvm.ptr -> i64
    %cols = llvm.call @tilebin_cols(%b) : (!llvm.ptr) -> i64
    %g0 = arith.cmpi eq, %tiles, %c12 : i64
    %g1 = arith.cmpi eq, %cols, %c4 : i64
    %ok2 = arith.andi %g0, %g1 : i1
    %e2 = func.call @t_expect(%c0, %ok2, %c2) : (i64, i1, i64) -> i64
    // Fixed records over the whole surface.
    %r3 = func.call @build1(%b, %recs, %c64, %c7, %c0, %c0, %c64, %c48) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %v3 = func.call @verify(%b, %recs, %c7, %c0, %c0, %c64, %c48) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok3a = arith.cmpi eq, %r3, %c0 : i64
    %ok3b = arith.cmpi eq, %v3, %c0 : i64
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // Tile 0 lists 0, 1, 3, 6; tile 11 lists 4, 6; 21 references.
    %n0 = llvm.call @tilebin_count(%b, %c0) : (!llvm.ptr, i64) -> i64
    %q0 = llvm.call @tilebin_ref(%b, %c0) : (!llvm.ptr, i64) -> i64
    %q1 = llvm.call @tilebin_ref(%b, %c1) : (!llvm.ptr, i64) -> i64
    %q2 = llvm.call @tilebin_ref(%b, %c2) : (!llvm.ptr, i64) -> i64
    %q3 = llvm.call @tilebin_ref(%b, %c3) : (!llvm.ptr, i64) -> i64
    %n11 = llvm.call @tilebin_count(%b, %c11) : (!llvm.ptr, i64) -> i64
    %tot = func.call @total(%b) : (!llvm.ptr) -> i64
    %h0 = arith.cmpi eq, %n0, %c4 : i64
    %h1 = arith.cmpi eq, %q0, %c0 : i64
    %h2 = arith.cmpi eq, %q1, %c1 : i64
    %h3 = arith.cmpi eq, %q2, %c3 : i64
    %h4 = arith.cmpi eq, %q3, %c6 : i64
    %h5 = arith.cmpi eq, %n11, %c2 : i64
    %h6 = arith.cmpi eq, %tot, %c21 : i64
    %i0 = arith.andi %h0, %h1 : i1
    %i1 = arith.andi %h2, %h3 : i1
    %i2 = arith.andi %h4, %h5 : i1
    %i3 = arith.andi %i0, %i1 : i1
    %i4 = arith.andi %i2, %h6 : i1
    %ok4 = arith.andi %i3, %i4 : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // All 200 records (the reference array grows past 64 entries).
    %r5 = func.call @build1(%b, %recs, %c64, %c200, %c0, %c0, %c64, %c48) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %v5 = func.call @verify(%b, %recs, %c200, %c0, %c0, %c64, %c48) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %tot5 = func.call @total(%b) : (!llvm.ptr) -> i64
    %ok5a = arith.cmpi eq, %r5, %c0 : i64
    %ok5b = arith.cmpi eq, %v5, %c0 : i64
    %ok5c = arith.cmpi sgt, %tot5, %c64 : i64
    %ok5d = arith.andi %ok5a, %ok5b : i1
    %ok5 = arith.andi %ok5d, %ok5c : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Region [20, 30)^2 lies in tile 5 only; record 1 ends at y 20.
    %r6 = func.call @build1(%b, %recs, %c64, %c7, %c20, %c20, %c10, %c10) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %v6 = func.call @verify(%b, %recs, %c7, %c20, %c20, %c30, %c30) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %act = llvm.call @tilebin_active(%b) : (!llvm.ptr) -> i64
    %at = llvm.call @tilebin_active_tile(%b, %c0) : (!llvm.ptr, i64) -> i64
    %n5 = llvm.call @tilebin_count(%b, %c5) : (!llvm.ptr, i64) -> i64
    %in = llvm.call @tilebin_covers(%b, %c20, %c20, %c30, %c30) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %all = llvm.call @tilebin_covers(%b, %c0, %c0, %c64, %c48) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %j0 = arith.cmpi eq, %r6, %c0 : i64
    %j1 = arith.cmpi eq, %v6, %c0 : i64
    %j2 = arith.cmpi eq, %act, %c1 : i64
    %j3 = arith.cmpi eq, %at, %c5 : i64
    %j4 = arith.cmpi eq, %n5, %c1 : i64
    %true = arith.constant true
    %j5 = arith.xori %all, %true : i1
    %k0 = arith.andi %j0, %j1 : i1
    %k1 = arith.andi %j2, %j3 : i1
    %k2 = arith.andi %j4, %in : i1
    %k3 = arith.andi %k0, %k1 : i1
    %k4 = arith.andi %k2, %j5 : i1
    %ok6 = arith.andi %k3, %k4 : i1
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    // Random records over region (5, 13) 50 x 30: tiles x 0..3, y 0..2.
    %c35 = arith.constant 35 : i64
    %c43 = arith.constant 43 : i64
    %c55 = arith.constant 55 : i64
    %r7 = func.call @build1(%b, %recs, %c64, %c200, %c5, %c13, %c50, %c30) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %v7 = func.call @verify(%b, %recs, %c200, %c5, %c13, %c55, %c43) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %act7 = llvm.call @tilebin_active(%b) : (!llvm.ptr) -> i64
    %l0 = arith.cmpi eq, %r7, %c0 : i64
    %l1 = arith.cmpi eq, %v7, %c0 : i64
    %l2 = arith.cmpi eq, %act7, %c12 : i64
    %l01 = arith.andi %l0, %l1 : i1
    %ok7 = arith.andi %l01, %l2 : i1
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    // An empty region bins nothing.
    %r8 = func.call @build1(%b, %recs, %c64, %c200, %c70, %c0, %c10, %c10) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %act8 = llvm.call @tilebin_active(%b) : (!llvm.ptr) -> i64
    %tot8 = func.call @total(%b) : (!llvm.ptr) -> i64
    %m0 = arith.cmpi eq, %r8, %c0 : i64
    %m1 = arith.cmpi eq, %act8, %c0 : i64
    %m2 = arith.cmpi eq, %tot8, %c0 : i64
    %m01 = arith.andi %m0, %m1 : i1
    %ok8 = arith.andi %m01, %m2 : i1
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    // Two rectangles: (2, 2) 4 x 4 in tile 0 and (50, 35) 4 x 4 in tile
    // 11: only those two tiles are active, in rectangle order, each
    // listing what meets its clip box.
    %two = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %whole = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %c54 = arith.constant 54 : i64
    %c39 = arith.constant 39 : i64
    %t1p = llvm.getelementptr %two[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2p = llvm.getelementptr %two[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t3p = llvm.getelementptr %two[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %t4p = llvm.getelementptr %two[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %t5p = llvm.getelementptr %two[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %t6p = llvm.getelementptr %two[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %t7p = llvm.getelementptr %two[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c2, %two : i64, !llvm.ptr
    llvm.store %c2, %t1p : i64, !llvm.ptr
    llvm.store %c4, %t2p : i64, !llvm.ptr
    llvm.store %c4, %t3p : i64, !llvm.ptr
    llvm.store %c50, %t4p : i64, !llvm.ptr
    llvm.store %c35, %t5p : i64, !llvm.ptr
    llvm.store %c4, %t6p : i64, !llvm.ptr
    llvm.store %c4, %t7p : i64, !llvm.ptr
    layout.store %c0, %whole, @box::@x0 : i64, !llvm.ptr
    layout.store %c0, %whole, @box::@y0 : i64, !llvm.ptr
    layout.store %c64, %whole, @box::@x1 : i64, !llvm.ptr
    layout.store %c48, %whole, @box::@y1 : i64, !llvm.ptr
    %r10 = llvm.call @tilebin_build(%b, %recs, %c64, %c7, %two, %c2, %whole) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %act10 = llvm.call @tilebin_active(%b) : (!llvm.ptr) -> i64
    %a10 = llvm.call @tilebin_active_tile(%b, %c0) : (!llvm.ptr, i64) -> i64
    %b10 = llvm.call @tilebin_active_tile(%b, %c1) : (!llvm.ptr, i64) -> i64
    // Tile 0's clip box (2, 2)-(6, 6) meets records 0, 3 and 6 (record 1
    // starts at x 10, record 2 is empty); tile 11's (50, 35)-(54, 39)
    // meets only record 6 (record 4 starts at x 60), where the whole
    // tile would also list 4.
    %n0b = llvm.call @tilebin_count(%b, %c0) : (!llvm.ptr, i64) -> i64
    %n11b = llvm.call @tilebin_count(%b, %c11) : (!llvm.ptr, i64) -> i64
    %n5b = llvm.call @tilebin_count(%b, %c5) : (!llvm.ptr, i64) -> i64
    llvm.call @tilebin_clip(%b, %c11, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %kok = func.call @box_is(%kb, %c50, %c35, %c54, %c39) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %o0 = arith.cmpi eq, %r10, %c0 : i64
    %o1 = arith.cmpi eq, %act10, %c2 : i64
    %o2 = arith.cmpi eq, %a10, %c0 : i64
    %o3 = arith.cmpi eq, %b10, %c11 : i64
    %o4 = arith.cmpi eq, %n0b, %c3 : i64
    %o5 = arith.cmpi eq, %n11b, %c1 : i64
    %o6 = arith.cmpi eq, %n5b, %c0 : i64
    %p01 = arith.andi %o0, %o1 : i1
    %p23 = arith.andi %o2, %o3 : i1
    %p45 = arith.andi %o4, %o5 : i1
    %p0123 = arith.andi %p01, %p23 : i1
    %p456 = arith.andi %p45, %o6 : i1
    %p6k = arith.andi %p456, %kok : i1
    %ok10 = arith.andi %p0123, %p6k : i1
    %e10 = func.call @t_expect(%e8, %ok10, %c10) : (i64, i1, i64) -> i64
    // Two rectangles in tile 5 ((20, 20) and (28, 26), 2 x 2 each): one
    // active tile whose clip box is their bounding box.
    %c22 = arith.constant 22 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    llvm.store %c20, %two : i64, !llvm.ptr
    llvm.store %c20, %t1p : i64, !llvm.ptr
    llvm.store %c2, %t2p : i64, !llvm.ptr
    llvm.store %c2, %t3p : i64, !llvm.ptr
    llvm.store %c28, %t4p : i64, !llvm.ptr
    llvm.store %c26, %t5p : i64, !llvm.ptr
    llvm.store %c2, %t6p : i64, !llvm.ptr
    llvm.store %c2, %t7p : i64, !llvm.ptr
    %r11 = llvm.call @tilebin_build(%b, %recs, %c64, %c7, %two, %c2, %whole) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %act11 = llvm.call @tilebin_active(%b) : (!llvm.ptr) -> i64
    llvm.call @tilebin_clip(%b, %c5, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %c30b = arith.constant 30 : i64
    %c28b = arith.constant 28 : i64
    %kok11 = func.call @box_is(%kb, %c20, %c20, %c30b, %c28b) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %cov11 = llvm.call @tilebin_covers(%b, %c20, %c20, %c30b, %c28b) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %w0 = arith.cmpi eq, %r11, %c0 : i64
    %w1 = arith.cmpi eq, %act11, %c1 : i64
    %w01 = arith.andi %w0, %w1 : i1
    %w2 = arith.andi %kok11, %cov11 : i1
    %ok11 = arith.andi %w01, %w2 : i1
    %e11 = func.call @t_expect(%e10, %ok11, %c11) : (i64, i1, i64) -> i64
    // The clip box (16, 16)-(32, 32) limits the whole-surface rectangle
    // to tile 5.
    %c16b = arith.constant 16 : i64
    %r12 = func.call @build_in(%b, %recs, %c64, %c7, %c0, %c0, %c64, %c48, %c16b, %c16b, %c32, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %v12 = func.call @verify(%b, %recs, %c7, %c16b, %c16b, %c32, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %act12 = llvm.call @tilebin_active(%b) : (!llvm.ptr) -> i64
    %s0 = arith.cmpi eq, %r12, %c0 : i64
    %s1 = arith.cmpi eq, %v12, %c0 : i64
    %s2 = arith.cmpi eq, %act12, %c1 : i64
    %s01 = arith.andi %s0, %s1 : i1
    %ok12 = arith.andi %s01, %s2 : i1
    %e12 = func.call @t_expect(%e11, %ok12, %c12) : (i64, i1, i64) -> i64
    // Occlusion over the whole surface: record 0 covers everything (no
    // opaque box), record 1 is opaque over (0, 0)-(20, 16) (all of tile 0,
    // part of tile 1), record 2 a small box in tile 0.
    %ob = arith.constant 192 : i64
    %occ2 = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
    func.call @rec(%occ2, %c0, %c0, %c0, %c64, %c48) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%occ2, %c1, %c0, %c0, %c20, %c16) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @rec(%occ2, %c2, %c2, %c2, %c4, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %r1o = llvm.getelementptr %occ2[12] : (!llvm.ptr) -> !llvm.ptr, i64
    layout.store %c0, %r1o, @box::@x0 : i64, !llvm.ptr
    layout.store %c0, %r1o, @box::@y0 : i64, !llvm.ptr
    layout.store %c20, %r1o, @box::@x1 : i64, !llvm.ptr
    layout.store %c16, %r1o, @box::@y1 : i64, !llvm.ptr
    %r13 = func.call @build1(%b, %occ2, %c64, %c3, %c0, %c0, %c64, %c48) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %h0n = llvm.call @tilebin_count(%b, %c0) : (!llvm.ptr, i64) -> i64
    %h0f = llvm.call @tilebin_first(%b, %c0) : (!llvm.ptr, i64) -> i64
    %h0r = llvm.call @tilebin_ref(%b, %h0f) : (!llvm.ptr, i64) -> i64
    %h0o = llvm.call @tilebin_occluded(%b, %c0) : (!llvm.ptr, i64) -> i1
    %h1n = llvm.call @tilebin_count(%b, %c1) : (!llvm.ptr, i64) -> i64
    %h1o = llvm.call @tilebin_occluded(%b, %c1) : (!llvm.ptr, i64) -> i1
    %u0 = arith.cmpi eq, %r13, %c0 : i64
    %u1 = arith.cmpi eq, %h0n, %c2 : i64
    %u2 = arith.cmpi eq, %h0r, %c1 : i64
    %u3 = arith.cmpi eq, %h1n, %c2 : i64
    %true13 = arith.constant true
    %u4 = arith.xori %h1o, %true13 : i1
    %u01 = arith.andi %u0, %u1 : i1
    %u23 = arith.andi %u2, %u3 : i1
    %u34 = arith.andi %u23, %u4 : i1
    %u0o = arith.andi %u01, %h0o : i1
    %ok13 = arith.andi %u0o, %u34 : i1
    %c13b = arith.constant 13 : i64
    %e13 = func.call @t_expect(%e12, %ok13, %c13b) : (i64, i1, i64) -> i64
    llvm.call @free(%occ2) : (!llvm.ptr) -> ()
    llvm.call @tilebin_free(%b) : (!llvm.ptr) -> ()
    // Sizes must be positive.
    %bad = llvm.call @tilebin_new(%c0, %c48, %c16) : (i64, i64, i64) -> !llvm.ptr
    %okn = llvm.icmp "eq" %bad, %z : !llvm.ptr
    %e9 = func.call @t_expect(%e13, %okn, %c9) : (i64, i1, i64) -> i64
    cf.br ^out(%e9 : i64)
  ^out(%e: i64):
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    return %e : i64
  }
  func.func private @xs(%s: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %s, %c13 : i64
    %s1 = arith.xori %s, %a : i64
    %b = arith.shrui %s1, %c7 : i64
    %s2 = arith.xori %s1, %b : i64
    %c = arith.shli %s2, %c17 : i64
    %s3 = arith.xori %s2, %c : i64
    return %s3 : i64
  }

  // Mismatches of tile t's list against the serial reference over n
  // records (8 words each: bounds, opaque box) and the tile's clip box.
  func.func private @ref_errors(%b: !llvm.ptr, %recs: !llvm.ptr, %n: i64, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %k = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.call @tilebin_clip(%b, %t, %k) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %kx0 = layout.load %k, @box::@x0 : !llvm.ptr -> i64
    %ky0 = layout.load %k, @box::@y0 : !llvm.ptr -> i64
    %kx1 = layout.load %k, @box::@x1 : !llvm.ptr -> i64
    %ky1 = layout.load %k, @box::@y1 : !llvm.ptr -> i64
    %live = arith.cmpi slt, %kx0, %kx1 : i64
    %r = scf.if %live -> (i64) {
      // The last record whose opaque box covers the clip box.
      %last = scf.for %i = %c0 to %n step %c1 iter_args(%l = %m1) -> (i64) : i64 {
        %o = arith.muli %i, %c8 : i64
        %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ob = layout.addr %rp, @bin_rec::@opaque : !llvm.ptr
        %ox0 = layout.load %ob, @box::@x0 : !llvm.ptr -> i64
        %oy0 = layout.load %ob, @box::@y0 : !llvm.ptr -> i64
        %ox1 = layout.load %ob, @box::@x1 : !llvm.ptr -> i64
        %oy1 = layout.load %ob, @box::@y1 : !llvm.ptr -> i64
        %bx0 = layout.load %rp, @box::@x0 : !llvm.ptr -> i64
        %by0 = layout.load %rp, @box::@y0 : !llvm.ptr -> i64
        %bx1 = layout.load %rp, @box::@x1 : !llvm.ptr -> i64
        %by1 = layout.load %rp, @box::@y1 : !llvm.ptr -> i64
        %m0 = arith.cmpi slt, %bx0, %kx1 : i64
        %m1b = arith.cmpi slt, %by0, %ky1 : i64
        %m2 = arith.cmpi sgt, %bx1, %kx0 : i64
        %m3 = arith.cmpi sgt, %by1, %ky0 : i64
        %q0 = arith.cmpi sle, %ox0, %kx0 : i64
        %q1 = arith.cmpi sle, %oy0, %ky0 : i64
        %q2 = arith.cmpi sge, %ox1, %kx1 : i64
        %q3 = arith.cmpi sge, %oy1, %ky1 : i64
        %a0 = arith.andi %m0, %m1b : i1
        %a1 = arith.andi %m2, %m3 : i1
        %a2 = arith.andi %q0, %q1 : i1
        %a3 = arith.andi %q2, %q3 : i1
        %a01 = arith.andi %a0, %a1 : i1
        %a23 = arith.andi %a2, %a3 : i1
        %cov = arith.andi %a01, %a23 : i1
        %nl = arith.select %cov, %i, %l : i64
        scf.yield %nl : i64
      }
      %first = llvm.call @tilebin_first(%b, %t) : (!llvm.ptr, i64) -> i64
      %cnt = llvm.call @tilebin_count(%b, %t) : (!llvm.ptr, i64) -> i64
      // Walk the reference list in order against the tile's list.
      %from = arith.maxsi %last, %c0 : i64
      %w:2 = scf.for %i = %from to %n step %c1 iter_args(%pos = %c0, %err = %c0) -> (i64, i64) : i64 {
        %o = arith.muli %i, %c8 : i64
        %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %bx0 = layout.load %rp, @box::@x0 : !llvm.ptr -> i64
        %by0 = layout.load %rp, @box::@y0 : !llvm.ptr -> i64
        %bx1 = layout.load %rp, @box::@x1 : !llvm.ptr -> i64
        %by1 = layout.load %rp, @box::@y1 : !llvm.ptr -> i64
        %m0 = arith.cmpi slt, %bx0, %kx1 : i64
        %m1b = arith.cmpi slt, %by0, %ky1 : i64
        %m2 = arith.cmpi sgt, %bx1, %kx0 : i64
        %m3 = arith.cmpi sgt, %by1, %ky0 : i64
        %a0 = arith.andi %m0, %m1b : i1
        %a1 = arith.andi %m2, %m3 : i1
        %meets = arith.andi %a0, %a1 : i1
        %res:2 = scf.if %meets -> (i64, i64) {
          %inr = arith.cmpi slt, %pos, %cnt : i64
          %ri = arith.addi %first, %pos : i64
          %rv = scf.if %inr -> (i64) {
            %v = llvm.call @tilebin_ref(%b, %ri) : (!llvm.ptr, i64) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %m1 : i64
          }
          %bad = arith.cmpi ne, %rv, %i : i64
          %b64 = arith.extui %bad : i1 to i64
          %e1 = arith.addi %err, %b64 : i64
          %p1 = arith.addi %pos, %c1 : i64
          scf.yield %p1, %e1 : i64, i64
        } else {
          scf.yield %pos, %err : i64, i64
        }
        scf.yield %res#0, %res#1 : i64, i64
      }
      %lenbad = arith.cmpi ne, %w#0, %cnt : i64
      %lb = arith.extui %lenbad : i1 to i64
      %occ = llvm.call @tilebin_occluded(%b, %t) : (!llvm.ptr, i64) -> i1
      %want = arith.cmpi sge, %last, %c0 : i64
      %ob = arith.cmpi ne, %occ, %want : i1
      %ob64 = arith.extui %ob : i1 to i64
      %e2 = arith.addi %w#1, %lb : i64
      %e3 = arith.addi %e2, %ob64 : i64
      scf.yield %e3 : i64
    } else {
      %cnt = llvm.call @tilebin_count(%b, %t) : (!llvm.ptr, i64) -> i64
      scf.yield %cnt : i64
    }
    return %r : i64
  }

  func.func @test_tilebin_chunked() -> i64 attributes {test.cases = "base", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %W = arith.constant 1920 : i64
    %H = arith.constant 1088 : i64
    %n = arith.constant 20000 : i64
    %spanmax = arith.constant 400 : i64
    %b = llvm.call @tilebin_new(%W, %H, %c64) : (i64, i64, i64) -> !llvm.ptr
    %rb = arith.muli %n, %c64 : i64
    %recs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %seed0 = arith.constant 88172645463325252 : i64
    %fin = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed0) -> (i64) : i64 {
      %s1 = func.call @xs(%s) : (i64) -> i64
      %s2 = func.call @xs(%s1) : (i64) -> i64
      %s3 = func.call @xs(%s2) : (i64) -> i64
      %s4 = func.call @xs(%s3) : (i64) -> i64
      %x = arith.remui %s1, %W : i64
      %y = arith.remui %s2, %H : i64
      %w0 = arith.remui %s3, %spanmax : i64
      %h0 = arith.remui %s4, %spanmax : i64
      %w = arith.addi %w0, %c1 : i64
      %h = arith.addi %h0, %c1 : i64
      %x1 = arith.addi %x, %w : i64
      %y1 = arith.addi %y, %h : i64
      func.call @rec(%recs, %i, %x, %y, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %r7 = arith.remui %i, %c7 : i64
      %op = arith.cmpi eq, %r7, %c0 : i64
      scf.if %op {
        %o = arith.muli %i, %c8 : i64
        %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ob = layout.addr %rp, @bin_rec::@opaque : !llvm.ptr
        layout.store %x, %ob, @box::@x0 : i64, !llvm.ptr
        layout.store %y, %ob, @box::@y0 : i64, !llvm.ptr
        layout.store %x1, %ob, @box::@x1 : i64, !llvm.ptr
        layout.store %y1, %ob, @box::@y1 : i64, !llvm.ptr
      }
      scf.yield %s4 : i64
    }
    %stride = arith.constant 64 : i64
    // Whole surface: every tile active.
    %best = scf.for %k = %c0 to %c5 step %c1 iter_args(%bt = %c0) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %v = func.call @build1(%b, %recs, %stride, %n, %c0, %c0, %W, %H) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %first = arith.cmpi eq, %k, %c0 : i64
      %m = arith.minui %bt, %dt : i64
      %nb = arith.select %first, %dt, %m : i64
      scf.yield %nb : i64
    }
    %tiles = layout.load %b, @tilebin::@tiles : !llvm.ptr -> i64
    %e1 = scf.for %t = %c0 to %tiles step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = func.call @ref_errors(%b, %recs, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %a = arith.addi %acc, %e : i64
      scf.yield %a : i64
    }
    %pairs = func.call @total(%b) : (!llvm.ptr) -> i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pairs) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    %us = arith.divui %best, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %r1 = func.call @t_expect_eq(%c0, %e1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Half the surface, offset: inactive tiles list nothing.
    %hx = arith.constant 333 : i64
    %hy = arith.constant 211 : i64
    %hw = arith.constant 960 : i64
    %hh = arith.constant 500 : i64
    %v2 = func.call @build1(%b, %recs, %stride, %n, %hx, %hy, %hw, %hh) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %e2 = scf.for %t = %c0 to %tiles step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = func.call @ref_errors(%b, %recs, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %a = arith.addi %acc, %e : i64
      scf.yield %a : i64
    }
    %r2 = func.call @t_expect_eq(%r1, %e2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %v2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    llvm.call @tilebin_free(%b) : (!llvm.ptr) -> ()
    return %r3 : i64
  }
}
