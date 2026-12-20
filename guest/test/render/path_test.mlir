// Vector paths, transforms and effect groups (guest/render/path.mlir,
// render/scene.mlir, render/tilebin.mlir stored edge segments,
// render/frame.mlir effect passes) on 128 x 128 scenes over black:
// test_path_raster: an integer-aligned path rect fills exactly its pixels;
// a half-pixel edge gets half coverage (the linear-light midpoint, sRGB
// 188); even-odd leaves the hole non-zero fills; a stroke covers its
// half-width each side; the frame's binned render (segments binned per
// tile by the pool's local append buffers) is byte-identical to the
// unbinned render of an identical scene, and a binned path's tile holds
// its own segments.
// test_path_area: a long, shallow sliver (slopes 1/10 and 1/12: rows
// crossing many pixels) drawn over transparent pixels covers its exact
// area: the alpha sum is 1080 pixels within one percent.
// test_scene_transform: shapes and images inside a transform become paths
// of the transformed geometry (scale, translation, rotation by a quarter
// turn); scene_set_transform moves them and damages old and new places;
// text inside a transform is refused.
// test_scene_effects: an opacity group composites its content at its
// opacity; a blur group keeps a large shape's interior and spreads its
// edge by the blur's reach (3 r) and no further; a drop-shadow group draws
// the content over its blurred, tinted, offset shadow; an edit inside a
// group damages the group's output; the parallel frame (concurrent
// effect chains, banded layer and effect passes) equals the serial
// unbinned render (render.tile over one 1024-pixel tile).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_add_path(!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
  llvm.func @scene_push_transform(!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @scene_pop_transform(!llvm.ptr) -> i64
  llvm.func @scene_set_transform(!llvm.ptr, i64, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @scene_push_effect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_effect(!llvm.ptr) -> i64
  llvm.func @scene_bins(!llvm.ptr) -> !llvm.ptr
  llvm.func @tilebin_seg_find(!llvm.ptr, i64, i64, !llvm.ptr) -> i1
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_line_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_cubic_to(!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @scene_path_new(!llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_path_release(!llvm.ptr)
  llvm.func @path_draw(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  llvm.mlir.global internal constant @str_a("a")

  // A 128 x 128 canvas over fresh opaque-black pixels.
  func.func private @target(%c: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %stride = arith.constant 512 : i64
    %size = arith.constant 65536 : i64
    %n = arith.constant 16384 : i64
    %px = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %black = arith.constant -16777216 : i32
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %black, %p : i32, !llvm.ptr
    }
    llvm.call @canvas_init(%c, %px, %c128, %c128, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return %px : !llvm.ptr
  }

  func.func private @px(%p: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c128 = arith.constant 128 : i64
    %r = arith.muli %y, %c128 : i64
    %i = arith.addi %r, %x : i64
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %v64 = arith.extui %v : i32 to i64
    return %v64 : i64
  }

  func.func private @is(%p: !llvm.ptr, %x: i64, %y: i64, %want: i64) -> i1 {
    %v = func.call @px(%p, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %e = arith.cmpi eq, %v, %want : i64
    return %e : i1
  }

  // Channel at shift of pixel (x, y).
  func.func private @chan(%p: !llvm.ptr, %x: i64, %y: i64, %sh: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %v = func.call @px(%p, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %s = arith.shrui %v, %sh : i64
    %c = arith.andi %s, %c255 : i64
    return %c : i64
  }

  // The whole 128 x 128 surface through render_frame on pool.
  func.func private @frame(%pool: !llvm.ptr, %s: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %r = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %r[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %r[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %r : i64, !llvm.ptr
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %c128, %p2 : i64, !llvm.ptr
    llvm.store %c128, %p3 : i64, !llvm.ptr
    %n = llvm.call @render_frame(%pool, %s, %c, %r, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %n : i64
  }

  func.func private @square(%p: !llvm.ptr, %x0: f32, %y0: f32, %x1: f32, %y1: f32) {
    %a = llvm.call @path_move_to(%p, %x0, %y0) : (!llvm.ptr, f32, f32) -> i64
    %b = llvm.call @path_line_to(%p, %x1, %y0) : (!llvm.ptr, f32, f32) -> i64
    %c = llvm.call @path_line_to(%p, %x1, %y1) : (!llvm.ptr, f32, f32) -> i64
    %d = llvm.call @path_line_to(%p, %x0, %y1) : (!llvm.ptr, f32, f32) -> i64
    %e = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    return
  }

  // The raster scene: commands 0 .. 5 as in the header, then a circle of
  // cubics straddling tiles.
  func.func private @raster_scene() -> !llvm.ptr {
    %c128 = arith.constant 128 : i64
    %c16 = arith.constant 16 : i64
    %black = arith.constant 4278190080 : i64
    %white = arith.constant 4294967295 : i64
    %green = arith.constant 2147516416 : i64
    %s = llvm.call @scene_new(%c128, %c128, %c16, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %nz = layout.constant @PATH_FILL_NONZERO
    %eo = layout.constant @PATH_FILL_EVENODD
    %st = layout.constant @PATH_STROKE
    %zw = arith.constant 0.0 : f64
    %f10 = arith.constant 10.0 : f32
    %f30 = arith.constant 30.0 : f32
    %f40h = arith.constant 40.5 : f32
    %f60 = arith.constant 60.0 : f32
    %f70 = arith.constant 70.0 : f32
    %f110 = arith.constant 110.0 : f32
    %f50 = arith.constant 50.0 : f32
    %f80 = arith.constant 80.0 : f32
    %f20 = arith.constant 20.0 : f32
    %f100 = arith.constant 100.0 : f32
    %f40 = arith.constant 40.0 : f32
    %a = llvm.call @path_new() : () -> !llvm.ptr
    func.call @square(%a, %f10, %f10, %f30, %f30) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    %i0 = llvm.call @scene_add_path(%s, %a, %nz, %zw, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    %b = llvm.call @path_new() : () -> !llvm.ptr
    func.call @square(%b, %f40h, %f10, %f60, %f30) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    %i1 = llvm.call @scene_add_path(%s, %b, %nz, %zw, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    // Two nested squares of the same orientation.
    %d = llvm.call @path_new() : () -> !llvm.ptr
    func.call @square(%d, %f70, %f10, %f110, %f50) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    func.call @square(%d, %f80, %f20, %f100, %f40) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    %i2 = llvm.call @scene_add_path(%s, %d, %eo, %zw, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    %e = llvm.call @path_new() : () -> !llvm.ptr
    %f60b = arith.constant 60.0 : f32
    %f90 = arith.constant 90.0 : f32
    %f120 = arith.constant 120.0 : f32
    func.call @square(%e, %f70, %f60b, %f110, %f100) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    func.call @square(%e, %f80, %f70, %f100, %f90) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    %i3 = llvm.call @scene_add_path(%s, %e, %nz, %zw, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    // A horizontal stroke of width 4 at y = 80 (rows 78 .. 81).
    %f = llvm.call @path_new() : () -> !llvm.ptr
    %m0 = llvm.call @path_move_to(%f, %f10, %f80) : (!llvm.ptr, f32, f32) -> i64
    %m1 = llvm.call @path_line_to(%f, %f50, %f80) : (!llvm.ptr, f32, f32) -> i64
    %w4 = arith.constant 4.0 : f64
    %i4 = llvm.call @scene_add_path(%s, %f, %st, %w4, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    // A translucent circle of cubics across tile boundaries.
    %g = llvm.call @path_new() : () -> !llvm.ptr
    %k = arith.constant 11.045695 : f32
    %cx = arith.constant 64.0 : f32
    %cy = arith.constant 100.0 : f32
    %r = arith.constant 20.0 : f32
    %xr = arith.addf %cx, %r : f32
    %xl = arith.subf %cx, %r : f32
    %yb = arith.addf %cy, %r : f32
    %yt = arith.subf %cy, %r : f32
    %xk = arith.addf %cx, %k : f32
    %xmk = arith.subf %cx, %k : f32
    %yk = arith.addf %cy, %k : f32
    %ymk = arith.subf %cy, %k : f32
    %g0 = llvm.call @path_move_to(%g, %xr, %cy) : (!llvm.ptr, f32, f32) -> i64
    %g1 = llvm.call @path_cubic_to(%g, %xr, %yk, %xk, %yb, %cx, %yb) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %g2 = llvm.call @path_cubic_to(%g, %xmk, %yb, %xl, %yk, %xl, %cy) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %g3 = llvm.call @path_cubic_to(%g, %xl, %ymk, %xmk, %yt, %cx, %yt) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %g4 = llvm.call @path_cubic_to(%g, %xk, %yt, %xr, %ymk, %xr, %cy) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %i5 = llvm.call @scene_add_path(%s, %g, %nz, %zw, %green) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    llvm.call @path_release(%a) : (!llvm.ptr) -> ()
    llvm.call @path_release(%b) : (!llvm.ptr) -> ()
    llvm.call @path_release(%d) : (!llvm.ptr) -> ()
    llvm.call @path_release(%e) : (!llvm.ptr) -> ()
    llvm.call @path_release(%f) : (!llvm.ptr) -> ()
    llvm.call @path_release(%g) : (!llvm.ptr) -> ()
    return %s : !llvm.ptr
  }

  func.func @test_path_raster() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %bytes = arith.constant 65536 : i64
    %white = arith.constant 4294967295 : i64
    %black = arith.constant 4278190080 : i64
    %mid = arith.constant 4290559164 : i64
    %csz = layout.size @canvas
    %ca = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca) : (!llvm.ptr) -> !llvm.ptr
    %pb = func.call @target(%cb) : (!llvm.ptr) -> !llvm.ptr
    %sa = func.call @raster_scene() : () -> !llvm.ptr
    %sb = func.call @raster_scene() : () -> !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %t = func.call @frame(%pool, %sa, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    // Unbinned: sb never had bins.
    render.tile %sb, %cb, %c0, %c0 size 128
    %s1 = func.call @is(%pa, %c8, %c8, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c29 = arith.constant 29 : i64
    %c30 = arith.constant 30 : i64
    %s2 = func.call @is(%pa, %c10, %c10, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %s3 = func.call @is(%pa, %c29, %c29, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %s4 = func.call @is(%pa, %c30, %c20, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %r1a = arith.andi %s1, %s2 : i1
    %r1b = arith.andi %s3, %s4 : i1
    %r1 = arith.andi %r1a, %r1b : i1
    %e1 = func.call @t_expect(%c0, %r1, %c1) : (i64, i1, i64) -> i64
    // Half coverage at x = 40.5.
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %h1 = func.call @is(%pa, %c40, %c20, %mid) : (!llvm.ptr, i64, i64, i64) -> i1
    %h2 = func.call @is(%pa, %c41, %c20, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %r2 = arith.andi %h1, %h2 : i1
    %e2 = func.call @t_expect(%e1, %r2, %c2) : (i64, i1, i64) -> i64
    // Even-odd hole, non-zero fill.
    %c75 = arith.constant 75 : i64
    %c90 = arith.constant 90 : i64
    %o1 = func.call @is(%pa, %c90, %c30, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %o2 = func.call @is(%pa, %c75, %c30, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %o3 = func.call @is(%pa, %c90, %c75, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %r3a = arith.andi %o1, %o2 : i1
    %r3 = arith.andi %r3a, %o3 : i1
    %e3 = func.call @t_expect(%e2, %r3, %c3) : (i64, i1, i64) -> i64
    // Stroke rows 78 .. 81.
    %c77 = arith.constant 77 : i64
    %c78 = arith.constant 78 : i64
    %c81 = arith.constant 81 : i64
    %c82 = arith.constant 82 : i64
    %t1 = func.call @is(%pa, %c30, %c78, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %t2 = func.call @is(%pa, %c30, %c81, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %t3 = func.call @is(%pa, %c30, %c77, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %t4 = func.call @is(%pa, %c30, %c82, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %r4a = arith.andi %t1, %t2 : i1
    %r4b = arith.andi %t3, %t4 : i1
    %r4 = arith.andi %r4a, %r4b : i1
    %e4 = func.call @t_expect(%e3, %r4, %c4) : (i64, i1, i64) -> i64
    // Binned and unbinned renders agree bitwise.
    %same = func.call @t_memeq(%pa, %pb, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %same, %c5) : (i64, i1, i64) -> i64
    // The circle (command 5) was binned: its tile (1, 1) holds segments.
    %bins = llvm.call @scene_bins(%sa) : (!llvm.ptr) -> !llvm.ptr
    %ent = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %t3i = arith.constant 3 : i64
    %found = llvm.call @tilebin_seg_find(%bins, %c5, %t3i, %ent) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %e1p = llvm.getelementptr %ent[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cnt = llvm.load %e1p : !llvm.ptr -> i64
    %hasseg = arith.cmpi sgt, %cnt, %c0 : i64
    %r6 = arith.andi %found, %hasseg : i1
    %e6 = func.call @t_expect(%e5, %r6, %c6) : (i64, i1, i64) -> i64
    %okt = arith.cmpi eq, %t, %c4 : i64
    %e7 = func.call @t_expect(%e6, %okt, %c7) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sa) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sb) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    return %e7 : i64
  }

  func.func @test_path_area() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %c128 = arith.constant 128 : i64
    %stride = arith.constant 512 : i64
    %size = arith.constant 65536 : i64
    %n = arith.constant 16384 : i64
    %z8 = arith.constant 0 : i8
    %z = llvm.mlir.zero : !llvm.ptr
    %px = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %m = llvm.call @memset(%px, %z8, %size) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c128, %c128, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %x0 = arith.constant 10.0 : f32
    %y0 = arith.constant 100.0 : f32
    %x1 = arith.constant 118.0 : f32
    %y1 = arith.constant 110.8 : f32
    %y2 = arith.constant 120.0 : f32
    %a = llvm.call @path_move_to(%p, %x0, %y0) : (!llvm.ptr, f32, f32) -> i64
    %b = llvm.call @path_line_to(%p, %x1, %y1) : (!llvm.ptr, f32, f32) -> i64
    %c = llvm.call @path_line_to(%p, %x0, %y2) : (!llvm.ptr, f32, f32) -> i64
    %d = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    %m6 = llvm.alloca %c1 x !llvm.array<6 x f64> : (i64) -> !llvm.ptr
    %one = arith.constant 1.0 : f64
    %zf = arith.constant 0.0 : f64
    llvm.store %one, %m6 : f64, !llvm.ptr
    %q1 = llvm.getelementptr %m6[1] : (!llvm.ptr) -> !llvm.ptr, f64
    %q2 = llvm.getelementptr %m6[2] : (!llvm.ptr) -> !llvm.ptr, f64
    %q3 = llvm.getelementptr %m6[3] : (!llvm.ptr) -> !llvm.ptr, f64
    %q4 = llvm.getelementptr %m6[4] : (!llvm.ptr) -> !llvm.ptr, f64
    %q5 = llvm.getelementptr %m6[5] : (!llvm.ptr) -> !llvm.ptr, f64
    llvm.store %zf, %q1 : f64, !llvm.ptr
    llvm.store %zf, %q2 : f64, !llvm.ptr
    llvm.store %one, %q3 : f64, !llvm.ptr
    llvm.store %zf, %q4 : f64, !llvm.ptr
    llvm.store %zf, %q5 : f64, !llvm.ptr
    %nz = layout.constant @PATH_FILL_NONZERO
    %sp = llvm.call @scene_path_new(%p, %nz, %zf, %z, %zf, %zf, %zf, %zf, %m6) : (!llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, !llvm.ptr) -> !llvm.ptr
    %white = arith.constant 4294967295 : i64
    llvm.call @path_draw(%sp, %cv, %white, %z, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %q : !llvm.ptr -> i32
      %v64 = arith.extui %v : i32 to i64
      %al = arith.shrui %v64, %c24 : i64
      %a2 = arith.addi %acc, %al : i64
      scf.yield %a2 : i64
    }
    // 1080 pixels = 275400 alpha units, within 1 %.
    %lo = arith.constant 272646 : i64
    %hi = arith.constant 278154 : i64
    %okl = arith.cmpi sge, %sum, %lo : i64
    %okh = arith.cmpi sle, %sum, %hi : i64
    %ok = arith.andi %okl, %okh : i1
    %e = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    llvm.call @scene_path_release(%sp) : (!llvm.ptr) -> ()
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e : i64
  }

  func.func @test_scene_transform() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c128 = arith.constant 128 : i64
    %white = arith.constant 4294967295 : i64
    %black = arith.constant 4278190080 : i64
    %s = llvm.call @scene_new(%c128, %c128, %c16, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %zf = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %mone = arith.constant -1.0 : f64
    %two = arith.constant 2.0 : f64
    %f10 = arith.constant 10.0 : f64
    %f20 = arith.constant 20.0 : f64
    %f100 = arith.constant 100.0 : f64
    %f60 = arith.constant 60.0 : f64
    // Scale 2, translate (10, 20): rect (0, 0, 10, 5) -> [10, 30) x [20, 30).
    %x1 = llvm.call @scene_push_transform(%s, %two, %zf, %zf, %two, %f10, %f20) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    %r1 = llvm.call @scene_add_rect(%s, %c0, %c0, %c10, %c5, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %txt = arith.constant 1 : i64
    %str = llvm.mlir.addressof @str_a : !llvm.ptr
    %face1 = layout.constant @FACE_SANS
    %rt = llvm.call @scene_add_text(%s, %c0, %c0, %str, %txt, %face1, %c16, %c0, %c0, %white) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %p1 = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
    // A quarter turn: (x, y) -> (100 - y, 10 + x): rect (0, 0, 20, 10) ->
    // [90, 100) x [10, 30).
    %x2 = llvm.call @scene_push_transform(%s, %zf, %one, %mone, %zf, %f100, %f10) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    %r2 = llvm.call @scene_add_rect(%s, %c0, %c0, %c20, %c10, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %p2 = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
    // A 1 x 1 white image scaled by 10 at (60, 60).
    %one32 = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    %w32 = arith.constant -1 : i32
    llvm.store %w32, %one32 : i32, !llvm.ptr
    %img = llvm.call @scene_image_new(%one32, %c1, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ten = arith.constant 10.0 : f64
    %x3 = llvm.call @scene_push_transform(%s, %ten, %zf, %zf, %ten, %f60, %f60) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    %r3 = llvm.call @scene_add_image(%s, %img, %c0, %c0, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %p3 = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    %einval = arith.constant -22 : i64
    %ok0a = arith.cmpi eq, %rt, %einval : i64
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @scene_cmd
    %o3 = arith.muli %r3, %csz : i64
    %c3p = llvm.getelementptr %cmds[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k3 = layout.load %c3p, @scene_cmd::@kind : !llvm.ptr -> i64
    %ok0b = arith.cmpi eq, %k3, %c11 : i64
    %ok0 = arith.andi %ok0a, %ok0b : i1
    %e0 = func.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px = func.call @target(%cv) : (!llvm.ptr) -> !llvm.ptr
    render.tile %s, %cv, %c0, %c0 size 128
    %c9 = arith.constant 9 : i64
    %c29 = arith.constant 29 : i64
    %c30 = arith.constant 30 : i64
    %c25 = arith.constant 25 : i64
    %a1 = func.call @is(%px, %c10, %c20, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %a2 = func.call @is(%px, %c29, %c29, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %a3 = func.call @is(%px, %c30, %c25, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a4 = func.call @is(%px, %c9, %c25, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %a12 = arith.andi %a1, %a2 : i1
    %a34 = arith.andi %a3, %a4 : i1
    %ra = arith.andi %a12, %a34 : i1
    %e1 = func.call @t_expect(%e0, %ra, %c2) : (i64, i1, i64) -> i64
    %c95 = arith.constant 95 : i64
    %c101 = arith.constant 101 : i64
    %c89 = arith.constant 89 : i64
    %b1 = func.call @is(%px, %c95, %c20, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %b2 = func.call @is(%px, %c101, %c20, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %b3 = func.call @is(%px, %c89, %c20, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %b12 = arith.andi %b1, %b2 : i1
    %rb = arith.andi %b12, %b3 : i1
    %e2 = func.call @t_expect(%e1, %rb, %c3) : (i64, i1, i64) -> i64
    %c65 = arith.constant 65 : i64
    %c71 = arith.constant 71 : i64
    %i1 = func.call @is(%px, %c65, %c65, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %i2 = func.call @is(%px, %c71, %c65, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %ri = arith.andi %i1, %i2 : i1
    %e3 = func.call @t_expect(%e2, %ri, %c4) : (i64, i1, i64) -> i64
    // Moving the first transform: identity at (50, 50).
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dirty_init(%d, %c128, %c128) : (!llvm.ptr, i64, i64) -> ()
    %d0 = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @dirty_init(%d, %c128, %c128) : (!llvm.ptr, i64, i64) -> ()
    %f50 = arith.constant 50.0 : f64
    %st = llvm.call @scene_set_transform(%s, %x1, %one, %zf, %zf, %one, %f50, %f50) : (!llvm.ptr, i64, f64, f64, f64, f64, f64, f64) -> i64
    %dt = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %st, %c0 : i64
    %dok = arith.cmpi sgt, %dt, %c0 : i64
    %rs = arith.andi %sok, %dok : i1
    %e4 = func.call @t_expect(%e3, %rs, %c5) : (i64, i1, i64) -> i64
    %px2 = func.call @target(%cv) : (!llvm.ptr) -> !llvm.ptr
    render.tile %s, %cv, %c0, %c0 size 128
    %c52 = arith.constant 52 : i64
    %c55 = arith.constant 55 : i64
    %m1 = func.call @is(%px2, %c55, %c52, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %m2 = func.call @is(%px2, %c10, %c20, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %c60 = arith.constant 60 : i64
    %m3 = func.call @is(%px2, %c60, %c52, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %m12 = arith.andi %m1, %m2 : i1
    %rm = arith.andi %m12, %m3 : i1
    %e5 = func.call @t_expect(%e4, %rm, %c6) : (i64, i1, i64) -> i64
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%px2) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  // The effects scene: an opacity group (white rect at 50 %), a blur
  // group (white rect, r 2), a drop-shadow group (white rect, offset
  // (4, 4), r 1, opaque blue); returns the scene and the opacity group's
  // rect id.
  func.func private @fx_scene() -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c50 = arith.constant 50 : i64
    %c90 = arith.constant 90 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %c128a = arith.constant 128 : i64
    %white = arith.constant 4294967295 : i64
    %black = arith.constant 4278190080 : i64
    %blue = arith.constant 4278190335 : i64
    %s = llvm.call @scene_new(%c128, %c128, %c32, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %op = layout.constant @SCENE_FX_OPACITY
    %bl = layout.constant @SCENE_FX_BLUR
    %sh = layout.constant @SCENE_FX_SHADOW
    %g1 = llvm.call @scene_push_effect(%s, %op, %c128a, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r1 = llvm.call @scene_add_rect(%s, %c10, %c10, %c20, %c20, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %q1 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    %g2 = llvm.call @scene_push_effect(%s, %bl, %c2, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r2 = llvm.call @scene_add_rect(%s, %c50, %c10, %c20, %c20, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %q2 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    %g3 = llvm.call @scene_push_effect(%s, %sh, %c4, %c4, %c1, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r3 = llvm.call @scene_add_rect(%s, %c90, %c10, %c20, %c20, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %q3 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    return %s, %r1 : !llvm.ptr, i64
  }

  func.func @test_scene_effects() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c128 = arith.constant 128 : i64
    %bytes = arith.constant 65536 : i64
    %white = arith.constant 4294967295 : i64
    %black = arith.constant 4278190080 : i64
    %mid = arith.constant 4290559164 : i64
    %s, %rid = func.call @fx_scene() : () -> (!llvm.ptr, i64)
    %cvsz = layout.size @canvas
    %ca = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca) : (!llvm.ptr) -> !llvm.ptr
    %pb = func.call @target(%cb) : (!llvm.ptr) -> !llvm.ptr
    %pn = llvm.call @render_pool_new() : () -> !llvm.ptr
    %ta = func.call @frame(%pn, %s, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    // Serial reference: one unbinned 1024-pixel tile drawing the group
    // images the parallel frame left on the pops.
    render.tile %s, %cb, %c0, %c0 size 1024
    // Opacity 128: white at 50 % over black.
    %o1 = func.call @is(%pa, %c20, %c20, %mid) : (!llvm.ptr, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%c0, %o1, %c1) : (i64, i1, i64) -> i64
    // Blur r 2 (reach 6): the interior stays white, 2 pixels outside the
    // edge is lit, 7 pixels outside is black.
    %c60 = arith.constant 60 : i64
    %c48 = arith.constant 48 : i64
    %c43 = arith.constant 43 : i64
    %b1 = func.call @is(%pa, %c60, %c20, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %rb2 = func.call @chan(%pa, %c48, %c20, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
    %b2 = arith.cmpi sgt, %rb2, %c0 : i64
    %b3 = func.call @is(%pa, %c43, %c20, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %b12 = arith.andi %b1, %b2 : i1
    %rbl = arith.andi %b12, %b3 : i1
    %e2 = func.call @t_expect(%e1, %rbl, %c2) : (i64, i1, i64) -> i64
    // Shadow: the content on top, blue to its lower right, black beyond.
    %c100 = arith.constant 100 : i64
    %c111 = arith.constant 111 : i64
    %c25 = arith.constant 25 : i64
    %c120 = arith.constant 120 : i64
    %s1 = func.call @is(%pa, %c100, %c20, %white) : (!llvm.ptr, i64, i64, i64) -> i1
    %bb = func.call @chan(%pa, %c111, %c25, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %br = func.call @chan(%pa, %c111, %c25, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
    %s2a = arith.cmpi sgt, %bb, %c0 : i64
    %s2b = arith.cmpi eq, %br, %c0 : i64
    %s2 = arith.andi %s2a, %s2b : i1
    %s3 = func.call @is(%pa, %c120, %c25, %black) : (!llvm.ptr, i64, i64, i64) -> i1
    %s12 = arith.andi %s1, %s2 : i1
    %rsh = arith.andi %s12, %s3 : i1
    %e3 = func.call @t_expect(%e2, %rsh, %c3) : (i64, i1, i64) -> i64
    // The parallel frame equals the serial reference.
    %same = func.call @t_memeq(%pa, %pb, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e4 = func.call @t_expect(%e3, %same, %c4) : (i64, i1, i64) -> i64
    // An edit inside the opacity group damages the group's output.
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dirty_init(%d, %c128, %c128) : (!llvm.ptr, i64, i64) -> ()
    %d0 = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @dirty_init(%d, %c128, %c128) : (!llvm.ptr, i64, i64) -> ()
    %red = arith.constant 4294901760 : i64
    %sc = llvm.call @scene_set_color(%s, %rid, %red) : (!llvm.ptr, i64, i64) -> i64
    %dt = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %dok = arith.cmpi sgt, %dt, %c0 : i64
    %e5 = func.call @t_expect(%e4, %dok, %c5) : (i64, i1, i64) -> i64
    %okt = arith.cmpi sgt, %ta, %c0 : i64
    %e6 = func.call @t_expect(%e5, %okt, %c6) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%pn) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    return %e6 : i64
  }
}
