// render/dirty: the damage tile bitmap and its merged rectangles (cost
// model K = 2 tiles per region).  Each test returns 0 or the number of the
// first failed check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @dirty_merge(!llvm.ptr, !llvm.ptr)
  llvm.func @dirty_clear(!llvm.ptr)
  llvm.func @dirty_tiles(!llvm.ptr) -> i64
  llvm.func @dirty_rects(!llvm.ptr, !llvm.ptr, i64) -> i64

  // Word i of out.
  func.func private @w(%out: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // 0 when rectangle k of out is (x, y, w, h), else code.
  func.func private @rect_is(%prev: i64, %out: !llvm.ptr, %k: i64, %x: i64, %y: i64, %wd: i64, %h: i64, %code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %o = arith.muli %k, %c4 : i64
    %o1 = arith.addi %o, %c1 : i64
    %o2 = arith.addi %o, %c2 : i64
    %o3 = arith.addi %o, %c3 : i64
    %a = func.call @w(%out, %o) : (!llvm.ptr, i64) -> i64
    %b = func.call @w(%out, %o1) : (!llvm.ptr, i64) -> i64
    %c = func.call @w(%out, %o2) : (!llvm.ptr, i64) -> i64
    %d = func.call @w(%out, %o3) : (!llvm.ptr, i64) -> i64
    %ea = arith.cmpi eq, %a, %x : i64
    %eb = arith.cmpi eq, %b, %y : i64
    %ec = arith.cmpi eq, %c, %wd : i64
    %ed = arith.cmpi eq, %d, %h : i64
    %e0 = arith.andi %ea, %eb : i1
    %e1 = arith.andi %ec, %ed : i1
    %ok = arith.andi %e0, %e1 : i1
    %r = func.call @t_expect(%prev, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_dirty_damage() -> i64 attributes {test.pure} {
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
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c200 = arith.constant 200 : i64
    %c256 = arith.constant 256 : i64
    %c300 = arith.constant 300 : i64
    %c320 = arith.constant 320 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %t_sz = layout.size @dirty
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %u_sz = layout.size @dirty
    %u = llvm.alloca %u_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c32b = arith.constant 32 : i64
    %out_n = layout.constant @DIRTY_RECTS
    %out_b = arith.muli %out_n, %c32b : i64
    %out = llvm.alloca %out_b x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // 640 x 480: 64-pixel tiles, 10 x 8.
    llvm.call @dirty_init(%t, %c640, %c480) : (!llvm.ptr, i64, i64) -> ()
    %tile = layout.load %t, @dirty::@tile : !llvm.ptr -> i64
    %cols = layout.load %t, @dirty::@cols : !llvm.ptr -> i64
    %rows = layout.load %t, @dirty::@rows : !llvm.ptr -> i64
    %r0a = func.call @t_expect_eq(%c0, %tile, %c64, %c1) : (i64, i64, i64, i64) -> i64
    %r0b = func.call @t_expect_eq(%r0a, %cols, %c10, %c1) : (i64, i64, i64, i64) -> i64
    %r0 = func.call @t_expect_eq(%r0b, %rows, %c8, %c1) : (i64, i64, i64, i64) -> i64
    %n0 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%r0, %n0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Two far-apart edits: two tiles, two rectangles (a single damage
    // box would cover 5 x 4 tiles).
    llvm.call @dirty_add(%t, %c10, %c10, %c5, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @dirty_add(%t, %c300, %c200, %c5, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %k1 = llvm.call @dirty_tiles(%t) : (!llvm.ptr) -> i64
    %r2 = func.call @t_expect_eq(%r1, %k1, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %n1 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %n1, %c2, %c4) : (i64, i64, i64, i64) -> i64
    %r4a = func.call @rect_is(%r3, %out, %c0, %c0, %c0, %c64, %c64, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %r4 = func.call @rect_is(%r4a, %out, %c1, %c256, %c192, %c64, %c64, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // A rectangle over a tile corner marks four tiles; with (0, 0) they
    // form one 128 x 128 box.
    llvm.call @dirty_add(%t, %c60, %c60, %c10, %c10) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %k2 = llvm.call @dirty_tiles(%t) : (!llvm.ptr) -> i64
    %r5 = func.call @t_expect_eq(%r4, %k2, %c5, %c5) : (i64, i64, i64, i64) -> i64
    %n2 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r6a = func.call @t_expect_eq(%r5, %n2, %c2, %c6) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @rect_is(%r6a, %out, %c0, %c0, %c0, %c128, %c128, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // An L of 3 + 1 tiles: one 3 x 2 box costs 2 extra tiles, no more
    // than a region (K = 2): merged.  An L of 5 + 1 would cost 4: two.
    llvm.call @dirty_clear(%t) : (!llvm.ptr) -> ()
    %k3 = llvm.call @dirty_tiles(%t) : (!llvm.ptr) -> i64
    %r7 = func.call @t_expect_eq(%r6, %k3, %c0, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @dirty_add(%t, %c0, %c0, %c192, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @dirty_add(%t, %c0, %c64, %c64, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %n3 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r8a = func.call @t_expect_eq(%r7, %n3, %c1, %c8) : (i64, i64, i64, i64) -> i64
    %r8 = func.call @rect_is(%r8a, %out, %c0, %c0, %c0, %c192, %c128, %c8) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    llvm.call @dirty_add(%t, %c0, %c0, %c320, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %n4 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r9a = func.call @t_expect_eq(%r8, %n4, %c2, %c9) : (i64, i64, i64, i64) -> i64
    %r9b = func.call @rect_is(%r9a, %out, %c0, %c0, %c0, %c320, %c64, %c9) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %r9 = func.call @rect_is(%r9b, %out, %c1, %c0, %c64, %c64, %c64, %c9) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // Runs of a row: a 2-tile gap merges (cost 2), a 3-tile gap does not.
    llvm.call @dirty_clear(%t) : (!llvm.ptr) -> ()
    llvm.call @dirty_add(%t, %c0, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @dirty_add(%t, %c192, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %n5 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c256w = arith.constant 256 : i64
    %r10a = func.call @t_expect_eq(%r9, %n5, %c1, %c10) : (i64, i64, i64, i64) -> i64
    %r10 = func.call @rect_is(%r10a, %out, %c0, %c0, %c0, %c256w, %c64, %c10) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    llvm.call @dirty_clear(%t) : (!llvm.ptr) -> ()
    llvm.call @dirty_add(%t, %c0, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @dirty_add(%t, %c256, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %n6 = llvm.call @dirty_rects(%t, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r11 = func.call @t_expect_eq(%r10, %n6, %c2, %c11) : (i64, i64, i64, i64) -> i64
    // At most `max` rectangles: every other tile of the surface asked
    // for in 3 still yields disjoint rectangles covering all 40 tiles.
    llvm.call @dirty_clear(%t) : (!llvm.ptr) -> ()
    scf.for %ty = %c0 to %c8 step %c1 : i64 {
      scf.for %tx = %c0 to %c10 step %c2 : i64 {
        %odd = arith.andi %ty, %c1 : i64
        %sx = arith.addi %tx, %odd : i64
        %px = arith.muli %sx, %c64 : i64
        %py = arith.muli %ty, %c64 : i64
        llvm.call @dirty_add(%t, %px, %py, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    %k7 = llvm.call @dirty_tiles(%t) : (!llvm.ptr) -> i64
    %c40 = arith.constant 40 : i64
    %r12a = func.call @t_expect_eq(%r11, %k7, %c40, %c12) : (i64, i64, i64, i64) -> i64
    %n7 = llvm.call @dirty_rects(%t, %out, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %le3 = arith.cmpi sle, %n7, %c3 : i64
    %ge1 = arith.cmpi sge, %n7, %c1 : i64
    %nok = arith.andi %le3, %ge1 : i1
    %r12b = func.call @t_expect(%r12a, %nok, %c12) : (i64, i1, i64) -> i64
    // Covering and disjoint: pixel (1, 1) of every tile lies in at most
    // one rectangle, and in one when the tile is marked (the last tile
    // row is 32 pixels high).
    %cover = scf.for %ty = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rowbad = scf.for %tx = %c0 to %c10 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %cx0 = arith.muli %tx, %c64 : i64
        %cy0 = arith.muli %ty, %c64 : i64
        %cx = arith.addi %cx0, %c1 : i64
        %cy = arith.addi %cy0, %c1 : i64
        %hits = scf.for %k = %c0 to %n7 step %c1 iter_args(%hh = %c0) -> (i64) : i64 {
          %o = arith.muli %k, %c4 : i64
          %o1 = arith.addi %o, %c1 : i64
          %o2 = arith.addi %o, %c2 : i64
          %o3 = arith.addi %o, %c3 : i64
          %x = func.call @w(%out, %o) : (!llvm.ptr, i64) -> i64
          %y = func.call @w(%out, %o1) : (!llvm.ptr, i64) -> i64
          %wd = func.call @w(%out, %o2) : (!llvm.ptr, i64) -> i64
          %h = func.call @w(%out, %o3) : (!llvm.ptr, i64) -> i64
          %xe = arith.addi %x, %wd : i64
          %ye = arith.addi %y, %h : i64
          %a0 = arith.cmpi sge, %cx, %x : i64
          %a1 = arith.cmpi slt, %cx, %xe : i64
          %a2 = arith.cmpi sge, %cy, %y : i64
          %a3 = arith.cmpi slt, %cy, %ye : i64
          %a01 = arith.andi %a0, %a1 : i1
          %a23 = arith.andi %a2, %a3 : i1
          %in = arith.andi %a01, %a23 : i1
          %in64 = arith.extui %in : i1 to i64
          %h2 = arith.addi %hh, %in64 : i64
          scf.yield %h2 : i64
        }
        // Marked: (tx + ty) even.
        %s = arith.addi %tx, %ty : i64
        %par = arith.andi %s, %c1 : i64
        %marked = arith.cmpi eq, %par, %c0 : i64
        %many = arith.cmpi sgt, %hits, %c1 : i64
        %none = arith.cmpi eq, %hits, %c0 : i64
        %lost = arith.andi %marked, %none : i1
        %bad = arith.ori %many, %lost : i1
        %b64 = arith.extui %bad : i1 to i64
        %a = arith.addi %acc2, %b64 : i64
        scf.yield %a : i64
      }
      scf.yield %rowbad : i64
    }
    %r12 = func.call @t_expect_eq(%r12b, %cover, %c0, %c12) : (i64, i64, i64, i64) -> i64
    // Merging into another tracker of the same surface keeps the tiles.
    llvm.call @dirty_init(%u, %c640, %c480) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_add(%u, %c0, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @dirty_merge(%u, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    %k8 = llvm.call @dirty_tiles(%u) : (!llvm.ptr) -> i64
    %r13 = func.call @t_expect_eq(%r12, %k8, %c40, %c13) : (i64, i64, i64, i64) -> i64
    // Edge tiles are clipped to the surface; damage outside is dropped;
    // a 5000-pixel-wide surface gets 128-pixel tiles (at most 64 columns).
    %c70 = arith.constant 70 : i64
    %c90 = arith.constant 90 : i64
    %c100 = arith.constant 100 : i64
    %c36 = arith.constant 36 : i64
    llvm.call @dirty_init(%u, %c100, %c70) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_add(%u, %c90, %c60, %c60, %c60) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @dirty_add(%u, %c200, %c200, %c5, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %n9 = llvm.call @dirty_rects(%u, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r14a = func.call @t_expect_eq(%r13, %n9, %c1, %c14) : (i64, i64, i64, i64) -> i64
    %r14 = func.call @rect_is(%r14a, %out, %c0, %c64, %c0, %c36, %c70, %c14) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %c5000 = arith.constant 5000 : i64
    llvm.call @dirty_init(%u, %c5000, %c300) : (!llvm.ptr, i64, i64) -> ()
    %tile2 = layout.load %u, @dirty::@tile : !llvm.ptr -> i64
    %cols2 = layout.load %u, @dirty::@cols : !llvm.ptr -> i64
    %c15 = arith.constant 15 : i64
    %r15a = func.call @t_expect_eq(%r14, %tile2, %c128, %c15) : (i64, i64, i64, i64) -> i64
    %r15 = func.call @t_expect_eq(%r15a, %cols2, %c40, %c15) : (i64, i64, i64, i64) -> i64
    return %r15 : i64
  }
}
