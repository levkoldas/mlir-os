// Retained scene tests (guest/render/scene.mlir): stable ids, bounds per
// command kind, damage from edits (the tiles of the old and new bounds,
// clamped to the surface), capacity, snapshots and render_tile output
// (test_scene_edit); line, shadow and image commands, image reference
// counts across edits and snapshots (test_scene_kinds); opaque boxes for
// occlusion culling, none for an image below opacity 255, and an image
// swap without damage (test_scene_opaque); moving a text command
// (test_scene_origin); a text command's own layout, its size and the
// layout a new text replaces it with (test_scene_text_layout).  Command
// counts
// and bounds are read through the @scene / @scene_cmd layout.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @s_text("ring")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_triangle(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_add_line(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_line(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_shadow(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_image(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_swap_image(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_damage(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_copy(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_push_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_clip(!llvm.ptr) -> i64
  llvm.func @render_tile(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @scene_text_layout(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @text_layout_size(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @s_wrap("ring ring ring")

  // Pixel (x, y) of canvas c, or -1 outside its surface.
  func.func private @pix(%c: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %w = layout.load %c, @canvas::@width : !llvm.ptr -> i64
    %h = layout.load %c, @canvas::@height : !llvm.ptr -> i64
    %a = arith.cmpi sge, %x, %c0 : i64
    %b = arith.cmpi slt, %x, %w : i64
    %d = arith.cmpi sge, %y, %c0 : i64
    %e = arith.cmpi slt, %y, %h : i64
    %ab = arith.andi %a, %b : i1
    %de = arith.andi %d, %e : i1
    %in = arith.andi %ab, %de : i1
    %r = scf.if %in -> (i64) {
      %px = layout.load %c, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
      %stride = layout.load %c, @canvas::@stride : !llvm.ptr -> i64
      %ro = arith.muli %y, %stride : i64
      %co = arith.muli %x, %c4 : i64
      %o = arith.addi %ro, %co : i64
      %p = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p : !llvm.ptr -> i32
      %v64 = arith.extui %v : i32 to i64
      scf.yield %v64 : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  // The 4 words at p equal (a, b, c, d).
  func.func private @quad(%p: !llvm.ptr, %a: i64, %b: i64, %c: i64, %d: i64) -> i1 {
    %v0 = llvm.load %p : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %v1 = llvm.load %p1 : !llvm.ptr -> i64
    %v2 = llvm.load %p2 : !llvm.ptr -> i64
    %v3 = llvm.load %p3 : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %v0, %a : i64
    %e1 = arith.cmpi eq, %v1, %b : i64
    %e2 = arith.cmpi eq, %v2, %c : i64
    %e3 = arith.cmpi eq, %v3, %d : i64
    %x0 = arith.andi %e0, %e1 : i1
    %x1 = arith.andi %e2, %e3 : i1
    %r = arith.andi %x0, %x1 : i1
    return %r : i1
  }
  // A damage tracker for s's surface holding the damage taken from s;
  // returns it and the number of damaged tiles the take reported.
  func.func private @take(%s: !llvm.ptr, %d: !llvm.ptr) -> i64 {
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%d, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    %got = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    return %got : i64
  }
  // Damage taken from s is exactly the tiles of (x, y, w, h) (clamped to
  // the surface).
  func.func private @damage_is(%s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %d_sz = layout.size @dirty
    %d = llvm.alloca %d_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e_sz = layout.size @dirty
    %e = llvm.alloca %e_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %got = func.call @take(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%e, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_add(%e, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %want = layout.load %e, @dirty::@count : !llvm.ptr -> i64
    %n = layout.load %d, @dirty::@count : !llvm.ptr -> i64
    %some = arith.cmpi ne, %got, %c0 : i64
    %k0 = arith.cmpi eq, %got, %want : i64
    %k1 = arith.cmpi eq, %n, %want : i64
    %same = scf.for %r = %c0 to %c64 step %c1 iter_args(%ok = %k1) -> (i1) : i64 {
      %a = layout.load %d, @dirty::@bits[%r] : !llvm.ptr -> i64
      %b = layout.load %e, @dirty::@bits[%r] : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %ok2 = arith.andi %ok, %eq : i1
      scf.yield %ok2 : i1
    }
    %k01 = arith.andi %some, %k0 : i1
    %r = arith.andi %k01, %same : i1
    return %r : i1
  }
  func.func private @no_damage(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d_sz = layout.size @dirty
    %d = llvm.alloca %d_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %got = func.call @take(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %r = arith.cmpi eq, %got, %c0 : i64
    return %r : i1
  }
  // Command id's bounds {x0, y0, x1, y1} are (x0, y0, x1, y1).
  func.func private @bounds_are(%s: !llvm.ptr, %id: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64) -> i1 {
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %box = layout.addr %c, @scene_cmd::@x0 : !llvm.ptr
    %q = func.call @quad(%box, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    return %q : i1
  }

  func.func @test_scene_edit() -> i64 attributes {test.pure} {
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
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c33 = arith.constant 33 : i64
    %c35 = arith.constant 35 : i64
    %c40 = arith.constant 40 : i64
    %c47 = arith.constant 47 : i64
    %c60 = arith.constant 60 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c66 = arith.constant 66 : i64
    %c70 = arith.constant 70 : i64
    %c256 = arith.constant 256 : i64
    %m1 = arith.constant -1 : i64
    %m10 = arith.constant -10 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %black = arith.constant 0xFF000000 : i64
    %red = arith.constant 0xFFFF0000 : i64
    %green = arith.constant 0xFF00FF00 : i64
    %blue = arith.constant 0xFF0000FF : i64
    %s = llvm.call @scene_new(%c64, %c64, %c4, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    // A new scene is damaged everywhere, once.
    %a1 = func.call @damage_is(%s, %c0, %c0, %c64, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %a2 = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    %a12 = arith.andi %a1, %a2 : i1
    %e1 = func.call @t_expect(%c0, %a12, %c1) : (i64, i1, i64) -> i64
    // Ids are indices; adding damages the bounds.
    %id0 = llvm.call @scene_add_rect(%s, %c10, %c10, %c5, %c5, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b1 = arith.cmpi eq, %id0, %c0 : i64
    %b2 = func.call @damage_is(%s, %c10, %c10, %c5, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %b12 = arith.andi %b1, %b2 : i1
    %e2 = func.call @t_expect(%e1, %b12, %c2) : (i64, i1, i64) -> i64
    %id1 = llvm.call @scene_add_circle(%s, %c40, %c40, %c6, %green) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %d1 = arith.cmpi eq, %id1, %c1 : i64
    %d2 = func.call @bounds_are(%s, %c1, %c33, %c33, %c47, %c47) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %d12 = arith.andi %d1, %d2 : i1
    %e3 = func.call @t_expect(%e2, %d12, %c3) : (i64, i1, i64) -> i64
    // Moving rect 0 damages old and new bounds: (10,10)-(24,24).
    %t = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    %r4 = llvm.call @scene_set_rect(%s, %id0, %c20, %c20, %c4, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %f1 = arith.cmpi eq, %r4, %c0 : i64
    %f2 = func.call @damage_is(%s, %c10, %c10, %c14, %c14) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %f12 = arith.andi %f1, %f2 : i1
    %e4 = func.call @t_expect(%e3, %f12, %c4) : (i64, i1, i64) -> i64
    // Invalid edits.
    %g1 = llvm.call @scene_set_rect(%s, %id1, %c0, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %g2 = llvm.call @scene_set_rect(%s, %c7, %c0, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %g3 = llvm.call @scene_set_color(%s, %m1, %red) : (!llvm.ptr, i64, i64) -> i64
    %g4 = llvm.call @scene_set_line(%s, %id0, %c0, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %h1 = arith.cmpi eq, %g1, %einval : i64
    %h2 = arith.cmpi eq, %g2, %einval : i64
    %h3 = arith.cmpi eq, %g3, %einval : i64
    %h4 = arith.cmpi eq, %g4, %einval : i64
    %h12 = arith.andi %h1, %h2 : i1
    %h34 = arith.andi %h3, %h4 : i1
    %h5 = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    %h1234 = arith.andi %h12, %h34 : i1
    %hall = arith.andi %h1234, %h5 : i1
    %e5 = func.call @t_expect(%e4, %hall, %c5) : (i64, i1, i64) -> i64
    // Triangle bounds keep a one-pixel margin.
    %c15 = arith.constant 15 : i64
    %id2 = llvm.call @scene_add_triangle(%s, %c5, %c6, %c15, %c6, %c5, %c16, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %rm = llvm.call @scene_set_color(%s, %id2, %blue) : (!llvm.ptr, i64, i64) -> i64
    %i1 = arith.cmpi eq, %id2, %c2 : i64
    %i2 = arith.cmpi eq, %rm, %c0 : i64
    %i3 = func.call @bounds_are(%s, %c2, %c4, %c5, %c16, %c17) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %i12 = arith.andi %i1, %i2 : i1
    %i123 = arith.andi %i12, %i3 : i1
    %e6 = func.call @t_expect(%e5, %i123, %c6) : (i64, i1, i64) -> i64
    // Text bounds: "ring" at 16 px per em in Geist (FACE_SANS) is 29
    // pixels wide (its HarfBuzz advances 349, 250, 569, 594 units of 1000,
    // rounded to 1/64 pixel each: 1804 / 64, rounded up) and one 21-pixel
    // line (the natural ceil((1005 + 295) 16 / 1000)), grown by one em
    // (16) for ink: bounds (-14, -13) - (47, 40); the scene is full at 4.
    %str = llvm.mlir.addressof @s_text : !llvm.ptr
    %c34t = arith.constant 47 : i64
    %c22t = arith.constant 40 : i64
    %cm14 = arith.constant -14 : i64
    %cm13 = arith.constant -13 : i64
    %face1 = layout.constant @FACE_SANS
    %id3 = llvm.call @scene_add_text(%s, %c2, %c3, %str, %c4, %face1, %c16, %c0, %c0, %blue) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %full = llvm.call @scene_add_rect(%s, %c0, %c0, %c1, %c1, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %j1 = arith.cmpi eq, %id3, %c3 : i64
    %j2 = func.call @bounds_are(%s, %c3, %cm14, %cm13, %c34t, %c22t) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %j3 = arith.cmpi eq, %full, %enospc : i64
    %cnt = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %j4 = arith.cmpi eq, %cnt, %c4 : i64
    %j12 = arith.andi %j1, %j2 : i1
    %j34 = arith.andi %j3, %j4 : i1
    %jall = arith.andi %j12, %j34 : i1
    %e7 = func.call @t_expect(%e6, %jall, %c7) : (i64, i1, i64) -> i64
    // Extra damage is clamped to the surface; off-surface damage is none.
    %u = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    llvm.call @scene_damage(%s, %m10, %m10, %c20, %c20) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %k1 = func.call @damage_is(%s, %c0, %c0, %c10, %c10) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    llvm.call @scene_damage(%s, %c70, %c70, %c5, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %k2 = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    %k12 = arith.andi %k1, %k2 : i1
    %e8 = func.call @t_expect(%e7, %k12, %c8) : (i64, i1, i64) -> i64
    // Snapshots need room for every command.
    %small = llvm.call @scene_new(%c64, %c64, %c2, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %snap = llvm.call @scene_new(%c64, %c64, %c4, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %rc1 = llvm.call @scene_copy(%small, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %rc2 = llvm.call @scene_copy(%snap, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %ns = layout.load %snap, @scene::@count : !llvm.ptr -> i64
    %l1 = arith.cmpi eq, %rc1, %enospc : i64
    %l2 = arith.cmpi eq, %rc2, %c0 : i64
    %l3 = arith.cmpi eq, %ns, %c4 : i64
    %l12 = arith.andi %l1, %l2 : i1
    %lall = arith.andi %l12, %l3 : i1
    %e9 = func.call @t_expect(%e8, %lall, %c9) : (i64, i1, i64) -> i64
    // The snapshot renders: background, the moved red rect, the circle.
    %c16384 = arith.constant 16384 : i64
    %px = llvm.call @alloc_zeroed(%c16384) : (i64) -> !llvm.ptr
    %cv_sz = layout.size @canvas
    %cv = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c64, %c64, %c256) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @render_tile(%snap, %cv, %c0, %c0, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %p1 = func.call @pix(%cv, %c21, %c21) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @pix(%cv, %c40, %c40) : (!llvm.ptr, i64, i64) -> i64
    %p3 = func.call @pix(%cv, %c63, %c63) : (!llvm.ptr, i64, i64) -> i64
    %p4 = func.call @pix(%cv, %c11, %c11) : (!llvm.ptr, i64, i64) -> i64
    %m1a = arith.cmpi eq, %p1, %red : i64
    %m2a = arith.cmpi eq, %p2, %green : i64
    %m3a = arith.cmpi eq, %p3, %black : i64
    %m4a = arith.cmpi eq, %p4, %black : i64
    %m12 = arith.andi %m1a, %m2a : i1
    %m34 = arith.andi %m3a, %m4a : i1
    %mall = arith.andi %m12, %m34 : i1
    %e10 = func.call @t_expect(%e9, %mall, %c10) : (i64, i1, i64) -> i64
    // A color edit damages the command's bounds.
    %rcol = llvm.call @scene_set_color(%s, %id1, %red) : (!llvm.ptr, i64, i64) -> i64
    %n1 = arith.cmpi eq, %rcol, %c0 : i64
    %c14b = arith.constant 14 : i64
    %n2 = func.call @damage_is(%s, %c33, %c33, %c14b, %c14b) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %n12 = arith.andi %n1, %n2 : i1
    %e11 = func.call @t_expect(%e10, %n12, %c11) : (i64, i1, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%small) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%snap) : (!llvm.ptr) -> ()
    return %e11 : i64
  }

  func.func @test_scene_kinds() -> i64 attributes {test.pure} {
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
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %black = arith.constant 0xFF000000 : i64
    %red = arith.constant 0xFFFF0000 : i64
    %shade = arith.constant 0x80000000 : i64
    %s = llvm.call @scene_new(%c64, %c64, %c8, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    // A line from (10, 20) to (30, 5): end pixels plus one of margin.
    %l = llvm.call @scene_add_line(%s, %c10, %c20, %c30, %c5, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %a1 = arith.cmpi eq, %l, %c0 : i64
    %a2 = func.call @bounds_are(%s, %l, %c9, %c4, %c32, %c22) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %rl = llvm.call @scene_set_line(%s, %l, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %a3 = arith.cmpi eq, %rl, %c0 : i64
    %a4 = func.call @bounds_are(%s, %l, %m1, %m1, %c2, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %a12 = arith.andi %a1, %a2 : i1
    %a34 = arith.andi %a3, %a4 : i1
    %a = arith.andi %a12, %a34 : i1
    %e1 = func.call @t_expect(%c0, %a, %c1) : (i64, i1, i64) -> i64
    // A shadow of a 20 x 20 rect at (10, 10), r = 1: P = 12 each way, the
    // 44 x 44 extent already whole quarter pixels.  r outside 1..10 is
    // refused.
    %sh = llvm.call @scene_add_shadow(%s, %c10, %c10, %c20, %c20, %c4, %c1, %shade) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %b1 = arith.cmpi eq, %sh, %c1 : i64
    %b2 = func.call @bounds_are(%s, %sh, %m2, %m2, %c42, %c42) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %bad = llvm.call @scene_add_shadow(%s, %c10, %c10, %c20, %c20, %c4, %c0, %shade) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %b3 = arith.cmpi eq, %bad, %einval : i64
    %b12 = arith.andi %b1, %b2 : i1
    %b = arith.andi %b12, %b3 : i1
    %e2 = func.call @t_expect(%e1, %b, %c2) : (i64, i1, i64) -> i64
    // Images: the scene, then a snapshot, take references; set_image and
    // freeing the snapshot drop them.
    %c16 = arith.constant 16 : i64
    %px = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %img = llvm.call @scene_image_new(%px, %c2, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %id = llvm.call @scene_add_image(%s, %img, %c5, %c6, %c2, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %r1 = layout.load %img, @scene_image::@refs : !llvm.ptr -> i64
    %snap = llvm.call @scene_new(%c64, %c64, %c8, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %rc = llvm.call @scene_copy(%snap, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %r2 = layout.load %img, @scene_image::@refs : !llvm.ptr -> i64
    %rc2 = llvm.call @scene_copy(%snap, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %r3 = layout.load %img, @scene_image::@refs : !llvm.ptr -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rs = llvm.call @scene_set_image(%s, %id, %z) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r4 = layout.load %img, @scene_image::@refs : !llvm.ptr -> i64
    llvm.call @scene_free(%snap) : (!llvm.ptr) -> ()
    %r5 = layout.load %img, @scene_image::@refs : !llvm.ptr -> i64
    %d1 = arith.cmpi eq, %id, %c2 : i64
    %d2 = arith.cmpi eq, %r1, %c2 : i64
    %d3 = arith.cmpi eq, %r2, %c3 : i64
    %d4 = arith.cmpi eq, %r3, %c3 : i64
    %d5 = arith.cmpi eq, %r4, %c2 : i64
    %d6 = arith.cmpi eq, %r5, %c1 : i64
    %d7 = arith.cmpi eq, %rs, %c0 : i64
    %d8 = arith.cmpi eq, %rc, %c0 : i64
    %d12 = arith.andi %d1, %d2 : i1
    %d34 = arith.andi %d3, %d4 : i1
    %d56 = arith.andi %d5, %d6 : i1
    %d78 = arith.andi %d7, %d8 : i1
    %d1234 = arith.andi %d12, %d34 : i1
    %d5678 = arith.andi %d56, %d78 : i1
    %d = arith.andi %d1234, %d5678 : i1
    %e3 = func.call @t_expect(%e2, %d, %c3) : (i64, i1, i64) -> i64
    // An image command moves like a rect; set_image refuses other kinds.
    %rr = llvm.call @scene_set_rect(%s, %id, %c20, %c30, %c4, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %f1 = arith.cmpi eq, %rr, %c0 : i64
    %c24 = arith.constant 24 : i64
    %c34 = arith.constant 34 : i64
    %f2 = func.call @bounds_are(%s, %id, %c20, %c30, %c24, %c34) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %ri = llvm.call @scene_set_image(%s, %l, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f3 = arith.cmpi eq, %ri, %einval : i64
    %f12 = arith.andi %f1, %f2 : i1
    %f = arith.andi %f12, %f3 : i1
    %e4 = func.call @t_expect(%e3, %f, %c4) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  // Command id's opaque box is (x0, y0, x1, y1).
  func.func private @opaque_is(%s: !llvm.ptr, %id: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64) -> i1 {
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %box = layout.addr %c, @scene_cmd::@ox0 : !llvm.ptr
    %q = func.call @quad(%box, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    return %q : i1
  }

  func.func @test_scene_opaque() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %black = arith.constant 0xFF000000 : i64
    %solid = arith.constant 0xFF204080 : i64
    %glass = arith.constant 0x80102040 : i64
    %s = llvm.call @scene_new(%c64, %c64, %c8, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    // An opaque rect is its own box; a translucent one has none.
    %r0 = llvm.call @scene_add_rect(%s, %c10, %c12, %c20, %c8, %solid) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r1 = llvm.call @scene_add_rect(%s, %c10, %c12, %c20, %c8, %glass) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %a0 = func.call @opaque_is(%s, %r0, %c10, %c12, %c30, %c20) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %a1 = func.call @opaque_is(%s, %r1, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%c0, %a0, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %a1, %c2) : (i64, i1, i64) -> i64
    // A rounded rect (0, 0) 40 x 20 radius 4: the larger straight band,
    // [4, 36) x [0, 20) (640 pixels, against 480 for [0, 40) x [4, 16)).
    %r2 = llvm.call @scene_add_round_rect(%s, %c0, %c0, %c40, %c20, %c4, %solid) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %c36 = arith.constant 36 : i64
    %a2 = func.call @opaque_is(%s, %r2, %c4, %c0, %c36, %c20) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %a2, %c3) : (i64, i1, i64) -> i64
    // Colour edits recompute the box.
    %u = llvm.call @scene_set_color(%s, %r0, %glass) : (!llvm.ptr, i64, i64) -> i64
    %a3 = func.call @opaque_is(%s, %r0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e4 = func.call @t_expect(%e3, %a3, %c4) : (i64, i1, i64) -> i64
    // Images: opaque pixels make an opaque image command; one
    // translucent pixel does not.
    %px = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %one = arith.constant -16777216 : i32
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %one, %p : i32, !llvm.ptr
    }
    %io = llvm.call @scene_image_new(%px, %c2, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %half = arith.constant 0x80000000 : i32
    %p3 = llvm.getelementptr %px[3] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %half, %p3 : i32, !llvm.ptr
    %it = llvm.call @scene_image_new(%px, %c2, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %oo = layout.load %io, @scene_image::@opaque : !llvm.ptr -> i64
    %ot = layout.load %it, @scene_image::@opaque : !llvm.ptr -> i64
    %e5a = func.call @t_expect_eq(%e4, %oo, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e5a, %ot, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %r3 = llvm.call @scene_add_image(%s, %io, %c8, %c8, %c18, %c18) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c26 = arith.constant 26 : i64
    %a6 = func.call @opaque_is(%s, %r3, %c8, %c8, %c26, %c26) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e6 = func.call @t_expect(%e5, %a6, %c6) : (i64, i1, i64) -> i64
    %v = llvm.call @scene_set_image(%s, %r3, %it) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a7 = func.call @opaque_is(%s, %r3, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e7 = func.call @t_expect(%e6, %a7, %c7) : (i64, i1, i64) -> i64
    // An opaque image below opacity 255 covers nothing opaquely.
    %v2 = llvm.call @scene_set_image(%s, %r3, %io) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a8 = func.call @opaque_is(%s, %r3, %c8, %c8, %c26, %c26) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %c8b = arith.constant 8 : i64
    %e8 = func.call @t_expect(%e7, %a8, %c8b) : (i64, i1, i64) -> i64
    %halfop = arith.constant 0x80000000 : i64
    %sc = llvm.call @scene_set_color(%s, %r3, %halfop) : (!llvm.ptr, i64, i64) -> i64
    %a9 = func.call @opaque_is(%s, %r3, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %c9b = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %a9, %c9b) : (i64, i1, i64) -> i64
    // scene_swap_image replaces the image and records no damage.
    %drain = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    %sw = llvm.call @scene_swap_image(%s, %r3, %it) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %quiet = func.call @no_damage(%s) : (!llvm.ptr) -> i1
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o3 = arith.muli %r3, %cmdsz : i64
    %c3p = llvm.getelementptr %cmds[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %aux = layout.load %c3p, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %isit = llvm.icmp "eq" %aux, %it : !llvm.ptr
    %swok = arith.cmpi eq, %sw, %c0 : i64
    %q0 = arith.andi %quiet, %isit : i1
    %q1 = arith.andi %q0, %swok : i1
    %e10 = func.call @t_expect(%e9, %q1, %c10) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%io) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%it) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e10 : i64
  }

  // A 64 x 64 canvas over fresh pixels, rendered from s as one tile.
  func.func private @render64(%s: !llvm.ptr, %cv: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %bytes = arith.constant 16384 : i64
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c64, %c64, %c256) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @render_tile(%s, %cv, %c0, %c0, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return %px : !llvm.ptr
  }

  // Counts over the 64 x 64 pixels of a (clipped), b (unclipped) and z
  // (background only), for the clip region membership in(x, y) given by
  // `inside`: pixels outside that differ from z, pixels inside that differ
  // from b, and pixels strictly between (differ from both z and b).
  func.func private @clip_counts(%a: !llvm.ptr, %b: !llvm.ptr, %z: !llvm.ptr, %kind: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %r:3 = scf.for %y = %c0 to %c64 step %c1 iter_args(%o0 = %c0, %i0 = %c0, %p0 = %c0) -> (i64, i64, i64) : i64 {
      %rr:3 = scf.for %x = %c0 to %c64 step %c1 iter_args(%o = %o0, %i = %i0, %p = %p0) -> (i64, i64, i64) : i64 {
        %row = arith.muli %y, %c64 : i64
        %k = arith.addi %row, %x : i64
        %pa = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %b[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pz = llvm.getelementptr %z[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %va = llvm.load %pa : !llvm.ptr -> i32
        %vb = llvm.load %pb : !llvm.ptr -> i32
        %vz = llvm.load %pz : !llvm.ptr -> i32
        %in = func.call @in_clip(%kind, %x, %y) : (i64, i64, i64) -> i64
        %ne_z = arith.cmpi ne, %va, %vz : i32
        %ne_b = arith.cmpi ne, %va, %vb : i32
        %isin = arith.cmpi eq, %in, %c1 : i64
        %isout = arith.cmpi eq, %in, %c0 : i64
        %bo = arith.andi %isout, %ne_z : i1
        %bi = arith.andi %isin, %ne_b : i1
        %bp = arith.andi %ne_z, %ne_b : i1
        %bo64 = arith.extui %bo : i1 to i64
        %bi64 = arith.extui %bi : i1 to i64
        %bp64 = arith.extui %bp : i1 to i64
        %o1 = arith.addi %o, %bo64 : i64
        %i1 = arith.addi %i, %bi64 : i64
        %p1 = arith.addi %p, %bp64 : i64
        scf.yield %o1, %i1, %p1 : i64, i64, i64
      }
      scf.yield %rr#0, %rr#1, %rr#2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Whether pixel (x, y) lies certainly outside (0), certainly inside (1)
  // or on the anti-aliased rim (2) of clip `kind`: 1 the rounded rect
  // (8, 8) 48 x 48 radius 12, 2 that rect intersected with the disc at
  // (32, 32) radius 20, 3 the rect (10, 12) 30 x 20.  Distances are
  // compared in squared half pixels from the pixel center; the rim is the
  // band within one pixel of the boundary.
  func.func private @in_clip(%kind: i64, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %isrect = arith.cmpi eq, %kind, %c3 : i64
    %r = scf.if %isrect -> (i64) {
      %a0 = arith.cmpi sge, %x, %c10 : i64
      %a1 = arith.cmpi slt, %x, %c40 : i64
      %a2 = arith.cmpi sge, %y, %c12 : i64
      %a3 = arith.cmpi slt, %y, %c32 : i64
      %a01 = arith.andi %a0, %a1 : i1
      %a23 = arith.andi %a2, %a3 : i1
      %in = arith.andi %a01, %a23 : i1
      %v = arith.extui %in : i1 to i64
      scf.yield %v : i64
    } else {
      // Rounded rect: distance from the pixel center (2x + 1, 2y + 1) to
      // the inner rect [40, 88]^2 (half pixels), against 2 * 12 = 24.
      %x2 = arith.muli %x, %c2 : i64
      %y2 = arith.muli %y, %c2 : i64
      %px = arith.addi %x2, %c1 : i64
      %py = arith.addi %y2, %c1 : i64
      %lo = arith.constant 40 : i64
      %hi = arith.constant 88 : i64
      %qx0 = arith.maxsi %px, %lo : i64
      %qx = arith.minsi %qx0, %hi : i64
      %qy0 = arith.maxsi %py, %lo : i64
      %qy = arith.minsi %qy0, %hi : i64
      %dx = arith.subi %px, %qx : i64
      %dy = arith.subi %py, %qy : i64
      %dxx = arith.muli %dx, %dx : i64
      %dyy = arith.muli %dy, %dy : i64
      %d2 = arith.addi %dxx, %dyy : i64
      // Inside when d <= 24 - 2 (one pixel), outside when d >= 24 + 2.
      %rin = arith.constant 484 : i64
      %rout = arith.constant 676 : i64
      %rrin = arith.cmpi sle, %d2, %rin : i64
      %rrout = arith.cmpi sge, %d2, %rout : i64
      // Disc: center (64, 64) half pixels, radius 40.
      %cc = arith.constant 64 : i64
      %ex = arith.subi %px, %cc : i64
      %ey = arith.subi %py, %cc : i64
      %exx = arith.muli %ex, %ex : i64
      %eyy = arith.muli %ey, %ey : i64
      %e2 = arith.addi %exx, %eyy : i64
      %cin = arith.constant 1444 : i64
      %cout = arith.constant 1764 : i64
      %ccin = arith.cmpi sle, %e2, %cin : i64
      %ccout = arith.cmpi sge, %e2, %cout : i64
      %disc = arith.cmpi eq, %kind, %c2 : i64
      %false = arith.constant false
      %true = arith.constant true
      %din = arith.select %disc, %ccin, %true : i1
      %dout = arith.select %disc, %ccout, %false : i1
      %inside = arith.andi %rrin, %din : i1
      %outside = arith.ori %rrout, %dout : i1
      %v0 = arith.select %inside, %c1, %c2 : i64
      %v = arith.select %outside, %c0, %v0 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The test scene: background, a gray rect, then under clip `kind`
  // (0: none) a translucent full rect and an opaque circle, then after
  // the clip a small rect at (0, 60) (drawn unclipped).
  func.func private @clip_scene(%kind: i64, %content: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %bg = arith.constant 0xFF102030 : i64
    %gray = arith.constant 0xFF808080 : i64
    %tr = arith.constant 0x80602000 : i64
    %op = arith.constant 0xFF20C040 : i64
    %s = llvm.call @scene_new(%c64, %c64, %c16, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %r0 = llvm.call @scene_add_rect(%s, %c0, %c0, %c32, %c64, %gray) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %isrr = arith.cmpi eq, %kind, %c1 : i64
    %isdisc = arith.cmpi eq, %kind, %c2 : i64
    %isrect = arith.cmpi eq, %kind, %c3 : i64
    %nest = arith.ori %isrr, %isdisc : i1
    scf.if %nest {
      %p = llvm.call @scene_push_clip(%s, %c2, %c8, %c8, %c48, %c48, %c12, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    }
    scf.if %isdisc {
      %p = llvm.call @scene_push_clip(%s, %c3, %c32, %c32, %c20, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    }
    scf.if %isrect {
      %p = llvm.call @scene_push_clip(%s, %c1, %c10, %c12, %c30, %c20, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    }
    scf.if %content {
      %r1 = llvm.call @scene_add_rect(%s, %c0, %c0, %c64, %c64, %tr) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %r2 = llvm.call @scene_add_circle(%s, %c24, %c24, %c20, %op) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    }
    scf.if %isdisc {
      %q = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    }
    %anyclip = arith.ori %nest, %isrect : i1
    scf.if %anyclip {
      %q = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    }
    %r3 = llvm.call @scene_add_rect(%s, %c0, %c60, %c4, %c4, %op) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %s : !llvm.ptr
  }

  func.func @test_scene_clip() -> i64 attributes {test.pure} {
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
    %true = arith.constant true
    %false = arith.constant false
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Unclipped content and the background (with the gray rect) alone.
    %sb = func.call @clip_scene(%c0, %true) : (i64, i1) -> !llvm.ptr
    %sz = func.call @clip_scene(%c0, %false) : (i64, i1) -> !llvm.ptr
    %pb = func.call @render64(%sb, %cv) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %pz = func.call @render64(%sz, %cv) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    // Rounded-rect clip: nothing outside changes, inside equals the
    // unclipped render, and the rim has partial pixels (anti-aliased).
    %s1 = func.call @clip_scene(%c1, %true) : (i64, i1) -> !llvm.ptr
    %p1 = func.call @render64(%s1, %cv) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %k1:3 = func.call @clip_counts(%p1, %pb, %pz, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %e1 = func.call @t_expect_eq(%c0, %k1#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %k1#1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %c20 = arith.constant 20 : i64
    %rim = arith.cmpi sge, %k1#2, %c20 : i64
    %e3 = func.call @t_expect(%e2, %rim, %c3) : (i64, i1, i64) -> i64
    // Nested: the rounded rect intersected with a disc.
    %s2 = func.call @clip_scene(%c2, %true) : (i64, i1) -> !llvm.ptr
    %p2 = func.call @render64(%s2, %cv) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %k2:3 = func.call @clip_counts(%p2, %pb, %pz, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %e4 = func.call @t_expect_eq(%e3, %k2#0, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %k2#1, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %rim2 = arith.cmpi sge, %k2#2, %c20 : i64
    %e6 = func.call @t_expect(%e5, %rim2, %c6) : (i64, i1, i64) -> i64
    // A rect clip (the canvas clip path): exact, no partial pixels.
    %s3 = func.call @clip_scene(%c3, %true) : (i64, i1) -> !llvm.ptr
    %p3 = func.call @render64(%s3, %cv) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %k3:3 = func.call @clip_counts(%p3, %pb, %pz, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %e7 = func.call @t_expect_eq(%e6, %k3#0, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %k3#1, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %k3#2, %c0, %c9) : (i64, i64, i64, i64) -> i64
    // Push/pop errors: an unknown shape, a pop without a push, more than
    // 8 open clips.
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %bad1 = llvm.call @scene_push_clip(%sz, %c9, %c0, %c0, %c8, %c8, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %bad2 = llvm.call @scene_pop_clip(%sz) : (!llvm.ptr) -> i64
    %e10a = func.call @t_expect_eq(%e9, %bad1, %einval, %c10) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e10a, %bad2, %einval, %c10) : (i64, i64, i64, i64) -> i64
    %deep = scf.for %i = %c0 to %c9 step %c1 iter_args(%last = %c0) -> (i64) : i64 {
      %r = llvm.call @scene_push_clip(%sz, %c1, %c0, %c0, %c8, %c8, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %r : i64
    }
    %c11 = arith.constant 11 : i64
    %e11 = func.call @t_expect_eq(%e10, %deep, %einval, %c11) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%pz) : (!llvm.ptr) -> ()
    llvm.call @free(%p1) : (!llvm.ptr) -> ()
    llvm.call @free(%p2) : (!llvm.ptr) -> ()
    llvm.call @free(%p3) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sb) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sz) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s1) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s2) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s3) : (!llvm.ptr) -> ()
    return %e11 : i64
  }

  // scene_set_origin moves a text command: the bounds move by the offset,
  // the old and new bounds are damaged, the same origin is no edit, and
  // other kinds are refused.
  func.func @test_scene_origin() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %black = arith.constant 0xFF000000 : i64
    %blue = arith.constant 0xFF0000FF : i64
    %einval = arith.constant -22 : i64
    %s = llvm.call @scene_new(%c256, %c256, %c4, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %str = llvm.mlir.addressof @s_text : !llvm.ptr
    %face = layout.constant @FACE_SANS
    // "ring" at (2, 3), 16 px: bounds (-14, -13) - (47, 40) (test_scene_edit).
    %id = llvm.call @scene_add_text(%s, %c2, %c3, %str, %c4, %face, %c16, %c0, %c0, %blue) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %r = llvm.call @scene_add_rect(%s, %c0, %c0, %c1, %c1, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = func.call @take(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %x1 = arith.constant 102 : i64
    %y1 = arith.constant 53 : i64
    %m0 = llvm.call @scene_set_origin(%s, %id, %x1, %y1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e0 = func.call @t_expect_eq(%c0, %m0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %b0 = arith.constant 86 : i64
    %b1 = arith.constant 37 : i64
    %b2 = arith.constant 147 : i64
    %b3 = arith.constant 90 : i64
    %k1 = func.call @bounds_are(%s, %id, %b0, %b1, %b2, %b3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%e0, %k1, %c2) : (i64, i1, i64) -> i64
    // Old tile (0, 0) and new tiles columns 1..2 by rows 0..1.
    %t1 = func.call @take(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %e2 = func.call @t_expect_eq(%e1, %t1, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %m1 = llvm.call @scene_set_origin(%s, %id, %x1, %y1) : (!llvm.ptr, i64, i64, i64) -> i64
    %t2 = func.call @take(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %e3 = func.call @t_expect_eq(%e2, %t2, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %m1, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %m2 = llvm.call @scene_set_origin(%s, %r, %x1, %y1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %m2, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %m3 = llvm.call @scene_set_origin(%s, %c7, %x1, %y1) : (!llvm.ptr, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %m3, %einval, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  // Width and height of a layout.
  func.func private @lsize(%l: !llvm.ptr) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %w = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %h = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.call @text_layout_size(%l, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %wv = llvm.load %w : !llvm.ptr -> i64
    %hv = llvm.load %h : !llvm.ptr -> i64
    return %wv, %hv : i64, i64
  }

  func.func @test_scene_text_layout() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c256 = arith.constant 256 : i64
    %black = arith.constant 0xFF000000 : i64
    %blue = arith.constant 0xFF0000FF : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @scene_new(%c256, %c256, %c4, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %str = llvm.mlir.addressof @s_text : !llvm.ptr
    %wrap = llvm.mlir.addressof @s_wrap : !llvm.ptr
    %face = layout.constant @FACE_MONO
    // "ring" unwrapped, 16 px on 20 px lines: one line.
    %id = llvm.call @scene_add_text(%s, %c2, %c3, %str, %c4, %face, %c16, %c20, %c0, %blue) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %r = llvm.call @scene_add_rect(%s, %c0, %c0, %c1, %c1, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %l0 = llvm.call @scene_text_layout(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %h0 = llvm.icmp "ne" %l0, %z : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %h0, %c1) : (i64, i1, i64) -> i64
    %w0, %ht0 = func.call @lsize(%l0) : (!llvm.ptr) -> (i64, i64)
    %e1 = func.call @t_expect_eq(%e0, %ht0, %c20, %c2) : (i64, i64, i64, i64) -> i64
    %wpos = arith.cmpi sgt, %w0, %c0 : i64
    %e2 = func.call @t_expect(%e1, %wpos, %c3) : (i64, i1, i64) -> i64
    // Not a text command, or no command: null.
    %lr = llvm.call @scene_text_layout(%s, %r) : (!llvm.ptr, i64) -> !llvm.ptr
    %lx = llvm.call @scene_text_layout(%s, %c7) : (!llvm.ptr, i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %lr, %z : !llvm.ptr
    %nx = llvm.icmp "eq" %lx, %z : !llvm.ptr
    %nn = arith.andi %nr, %nx : i1
    %e3 = func.call @t_expect(%e2, %nn, %c4) : (i64, i1, i64) -> i64
    // A longer text: the command's new layout is wider.
    %st = llvm.call @scene_set_text(%s, %id, %wrap, %c14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l1 = llvm.call @scene_text_layout(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %w1, %ht1 = func.call @lsize(%l1) : (!llvm.ptr) -> (i64, i64)
    %wider = arith.cmpi sgt, %w1, %w0 : i64
    %e4 = func.call @t_expect(%e3, %wider, %c5) : (i64, i1, i64) -> i64
    // Wrapped into 40 px, the three words take three lines.
    %idw = llvm.call @scene_add_text(%s, %c0, %c0, %wrap, %c14, %face, %c16, %c20, %c40, %blue) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %lw = llvm.call @scene_text_layout(%s, %idw) : (!llvm.ptr, i64) -> !llvm.ptr
    %ww, %htw = func.call @lsize(%lw) : (!llvm.ptr) -> (i64, i64)
    %c60 = arith.constant 60 : i64
    %e5 = func.call @t_expect_eq(%e4, %htw, %c60, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e5 : i64
  }
}
