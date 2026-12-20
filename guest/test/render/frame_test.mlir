// Tile-parallel rendering tests (guest/render/frame.mlir) on a 640 x 480
// scene: the showcase scene (23 commands, its panel's drop shadow, its
// corner badge of paths in a shadow group inside a transform, and a
// rounded-rect clip included)
// plus 40 pseudo-random translucent shapes that straddle tile edges.  The
// parallel binned render (on a fresh pool, a second pool, and the first
// pool again with its per-CPU segment buffers warm) is byte-identical to
// the serial unbinned render
// (render.tile over one 1024-pixel tile, after the first frame has left
// the shadow's blurred image on its command); a damaged region rewrites
// exactly its pixels (and only the tiles it touches); an incremental frame
// after an edit equals a full redraw; 200 back-to-back frames on one pool
// (each with the shadow passes, the region meeting the shadow) all
// complete; two far-apart edits render only their own tiles (3 of them,
// where their bounding box spans 80) and equal a full redraw
// (test_render_damage_tiles); a tile under an opaque rect lists only that
// rect and skips the background, bitwise the unculled render
// (test_render_occlusion).
// test_render_tiles_stealable: a deadline task holding another CPU for
// 90 ms of every 100 ms (EDF runs it before any ordinary task there) does
// not hold up frames: 10 full 640 x 480 frames each finish within 40 ms
// and match the serial render.  Tile ranges are stolen only by CPUs that
// are free; a per-CPU worker pinned to the held CPU would delay a frame by
// up to the 90 ms the deadline task runs.
// test_render_shadow_par: render_shadow_image of a large shadow (its mask
// filled as parallel bands, downsampled by parallel rows, blurred by
// strips) equals a test-local serial reference (one canvas fill of the
// whole mask, a scalar 2 x 2 box average twice, boxblur_argb); a 1280 x
// 720 frame of 8 drop shadows and 2 blur groups (whose chains run as
// concurrent levels) equals the serial unbinned render.  Bench (best of 5
// full frames):
//   bench: render_frame shadows 8 groups 2 us <t>
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_triangle(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_rects(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scene_bins(!llvm.ptr) -> !llvm.ptr
  llvm.func @tilebin_count(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_first(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_ref(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_occluded(!llvm.ptr, i64) -> i1
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @showcase_scene(!llvm.ptr) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_spawn_deadline(!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_add_shadow(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_push_effect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_effect(!llvm.ptr) -> i64
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @render_shadow_image(!llvm.ptr) -> !llvm.ptr
  llvm.func @canvas_fill_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @boxblur_argb(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_fbench("bench: render_frame shadows 8 groups 2 us \00")
  llvm.mlir.global internal constant @m_fnl("\0A\00")
  func.func private @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_onecpu("needs 3 CPUs\00")
  // Deadline hog: stop flag and its handle.
  llvm.mlir.global internal @hog_stop(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @hog_task(0 : i64) {alignment = 8 : i64} : i64

  func.func private @ncpu() -> i64 {
    %g = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    return %n : i64
  }

  // The test scene: the showcase (23 commands) and 40 shapes, with room
  // for the commands the tests add.
  func.func private @build() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c33 = arith.constant 33 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c128 = arith.constant 128 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %c600 = arith.constant 600 : i64
    %c440 = arith.constant 440 : i64
    %c36 = arith.constant 36 : i64
    %c255 = arith.constant 255 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %seed = arith.constant 2024 : i64
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %sp = llvm.call @showcase_scene(%s) : (!llvm.ptr) -> i64
    %last = scf.for %i = %c0 to %c40 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c24 : i64
      %cx = arith.remui %h, %c640 : i64
      %h2 = arith.shrui %h, %c16 : i64
      %cy = arith.remui %h2, %c480 : i64
      %h3 = arith.shrui %x2, %c8 : i64
      %rr = arith.remui %h3, %c36 : i64
      %rad = arith.addi %rr, %c8 : i64
      // Premultiplied color: alpha 0x40..0xBF, channels at most alpha.
      %a0 = arith.remui %x2, %c128 : i64
      %alpha = arith.addi %a0, %c64 : i64
      %a1 = arith.addi %alpha, %c1 : i64
      %ch0 = arith.remui %h, %a1 : i64
      %ch1 = arith.remui %h2, %a1 : i64
      %ch2 = arith.remui %h3, %a1 : i64
      %sa = arith.shli %alpha, %c24 : i64
      %sr = arith.shli %ch0, %c16 : i64
      %sg = arith.shli %ch1, %c8 : i64
      %k0 = arith.ori %sa, %sr : i64
      %k1 = arith.ori %k0, %sg : i64
      %color = arith.ori %k1, %ch2 : i64
      %odd = arith.andi %i, %c1 : i64
      %tri = arith.cmpi ne, %odd, %c0 : i64
      scf.if %tri {
        %bx = arith.addi %cx, %rad : i64
        %by = arith.addi %cy, %c40 : i64
        %qx = arith.subi %cx, %c33 : i64
        %t = llvm.call @scene_add_triangle(%s, %cx, %cy, %bx, %by, %qx, %by, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
      } else {
        %t = llvm.call @scene_add_circle(%s, %cx, %cy, %rad, %color) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      scf.yield %x2 : i64
    }
    return %s : !llvm.ptr
  }

  // render_frame over the one rectangle (x, y, w, h).
  func.func private @frame1(%pool: !llvm.ptr, %s: !llvm.ptr, %c: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %r[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %r[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %r : i64, !llvm.ptr
    llvm.store %y, %p1 : i64, !llvm.ptr
    llvm.store %w, %p2 : i64, !llvm.ptr
    llvm.store %h, %p3 : i64, !llvm.ptr
    %n = llvm.call @render_frame(%pool, %s, %c, %r, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %n : i64
  }

  // Takes the scene's damage and renders it (its merged rectangles, at
  // most 16) into c; returns render_frame's result.
  func.func private @frame_damage(%pool: !llvm.ptr, %s: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %d_sz = layout.size @dirty
    %d = llvm.alloca %d_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c32b = arith.constant 32 : i64
    %rects_n = layout.constant @DIRTY_RECTS
    %rects_b = arith.muli %rects_n, %c32b : i64
    %rects = llvm.alloca %rects_b x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%d, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    %got = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %cap = layout.constant @DIRTY_RECTS
    %n = llvm.call @dirty_rects(%d, %rects, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %t = llvm.call @render_frame(%pool, %s, %c, %rects, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %t : i64
  }

  // A 640 x 480 canvas over fresh pixels filled with the byte `fill`.
  func.func private @target(%c: !llvm.ptr, %fill: i8) -> !llvm.ptr {
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %stride = arith.constant 2560 : i64
    %size = arith.constant 1228800 : i64
    %px = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %m = llvm.call @memset(%px, %fill, %size) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    llvm.call @canvas_init(%c, %px, %c640, %c480, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return %px : !llvm.ptr
  }


  func.func @test_render_parallel() -> i64 {
    // 640 x 480 x 4 bytes: the whole target.
    %fb_bytes = arith.constant 1228800 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c80 = arith.constant 80 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %c1024 = arith.constant 1024 : i64
    %z8 = arith.constant 0 : i8
    %f8 = arith.constant -1 : i8
    %s = func.call @build() : () -> !llvm.ptr
    %ca_sz = layout.size @canvas
    %ca = llvm.alloca %ca_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb_sz = layout.size @canvas
    %cb = llvm.alloca %cb_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cc_sz = layout.size @canvas
    %cc = llvm.alloca %cc_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pb = func.call @target(%cb, %f8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pc = func.call @target(%cc, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pn = llvm.call @render_pool_new() : () -> !llvm.ptr
    %p2 = llvm.call @render_pool_new() : () -> !llvm.ptr
    %tb = func.call @frame1(%pn, %s, %cb, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Reference: one 1024-pixel tile, unbinned (none of tile size 1024
    // ever exist), every command tested; the shadow draws the image the
    // frame above left on it.
    render.tile %s, %ca, %c0, %c0 size 1024
    %cnt = layout.load %s, @scene::@count : !llvm.ptr -> i64
    // The showcase's 23 commands and the 40 shapes.
    %c63 = arith.constant 63 : i64
    %built = arith.cmpi eq, %cnt, %c63 : i64
    %ok1a = arith.cmpi eq, %tb, %c80 : i64
    %ok1 = arith.andi %ok1a, %built : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %ok2 = func.call @t_memeq(%pa, %pb, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // A second pool (fresh segment buffers and arena).
    %tc = func.call @frame1(%p2, %s, %cc, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok3a = arith.cmpi eq, %tc, %c80 : i64
    %ok3b = func.call @t_memeq(%pa, %pc, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // The first pool again, its per-CPU segment buffers warm.
    %size = arith.constant 1228800 : i64
    %pd = llvm.call @memset(%pc, %z8, %size) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %td = func.call @frame1(%pn, %s, %cc, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok4a = arith.cmpi eq, %td, %c80 : i64
    %ok4b = func.call @t_memeq(%pa, %pc, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok4 = arith.andi %ok4a, %ok4b : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%pn) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%p2) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%pc) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  // Pixels of b that are wrong: inside [x0, x1) x [y0, y1) they must equal
  // a, outside they must still be `sentinel`.
  func.func private @region_errors(%a: !llvm.ptr, %b: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %sentinel: i32) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %n = scf.for %y = %c0 to %c480 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %rn = scf.for %x = %c0 to %c640 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %row = arith.muli %y, %c640 : i64
        %i = arith.addi %row, %x : i64
        %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %va = llvm.load %pa : !llvm.ptr -> i32
        %vb = llvm.load %pb : !llvm.ptr -> i32
        %ix0 = arith.cmpi sge, %x, %x0 : i64
        %ix1 = arith.cmpi slt, %x, %x1 : i64
        %iy0 = arith.cmpi sge, %y, %y0 : i64
        %iy1 = arith.cmpi slt, %y, %y1 : i64
        %ix = arith.andi %ix0, %ix1 : i1
        %iy = arith.andi %iy0, %iy1 : i1
        %in = arith.andi %ix, %iy : i1
        %want = arith.select %in, %va, %sentinel : i32
        %ne = arith.cmpi ne, %vb, %want : i32
        %ne64 = arith.extui %ne : i1 to i64
        %s = arith.addi %acc2, %ne64 : i64
        scf.yield %s : i64
      }
      scf.yield %rn : i64
    }
    return %n : i64
  }

  func.func @test_render_damage() -> i64 {
    // 640 x 480 x 4 bytes: the whole target.
    %fb_bytes = arith.constant 1228800 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c50 = arith.constant 50 : i64
    %c70 = arith.constant 70 : i64
    %c90 = arith.constant 90 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %c190 = arith.constant 190 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %z8 = arith.constant 0 : i8
    %s8 = arith.constant 90 : i8
    %sentinel = arith.constant 0x5A5A5A5A : i32
    %s = func.call @build() : () -> !llvm.ptr
    %n = func.call @ncpu() : () -> i64
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %ca_sz = layout.size @canvas
    %ca = llvm.alloca %ca_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb_sz = layout.size @canvas
    %cb = llvm.alloca %cb_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cc_sz = layout.size @canvas
    %cc = llvm.alloca %cc_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pb = func.call @target(%cb, %s8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pc = func.call @target(%cc, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %full = func.call @frame1(%pool, %s, %ca, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Region (100, 70) 90 x 50 touches tiles x 1..2 of row 1: two tiles.
    %t = func.call @frame1(%pool, %s, %cb, %c100, %c70, %c90, %c50) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %cnt = layout.load %s, @scene::@count : !llvm.ptr -> i64
    // The showcase's 23 commands and the 40 shapes.
    %c63 = arith.constant 63 : i64
    %built = arith.cmpi eq, %cnt, %c63 : i64
    %ok1a = arith.cmpi eq, %t, %c2 : i64
    %ok1 = arith.andi %ok1a, %built : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %err = func.call @region_errors(%pa, %pb, %c100, %c70, %c190, %c120, %sentinel) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i32) -> i64
    %ok2 = arith.cmpi eq, %err, %c0 : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Incremental frames: edit, render only the damage, compare with a
    // full redraw of the edited scene.
    %drop = func.call @frame_damage(%pool, %s, %cc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    // Command 6 is the showcase's red rect, 17 the first random shape.
    %first = arith.constant 17 : i64
    %red = arith.constant 6 : i64
    %c300 = arith.constant 300 : i64
    %c30 = arith.constant 30 : i64
    %r1 = llvm.call @scene_set_rect(%s, %red, %c300, %c300, %c50, %c30) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %teal = arith.constant 0x80205050 : i64
    %r2 = llvm.call @scene_set_color(%s, %first, %teal) : (!llvm.ptr, i64, i64) -> i64
    %ti = func.call @frame_damage(%pool, %s, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %tf = func.call @frame1(%pool, %s, %cc, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %g0 = arith.cmpi eq, %r1, %c0 : i64
    %g1 = arith.cmpi eq, %r2, %c0 : i64
    %g2 = arith.cmpi sgt, %ti, %c0 : i64
    %g3 = arith.cmpi slt, %ti, %tf : i64
    %g01 = arith.andi %g0, %g1 : i1
    %g23 = arith.andi %g2, %g3 : i1
    %ok3 = arith.andi %g01, %g23 : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %ok4 = func.call @t_memeq(%pa, %pc, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // An empty or off-surface region renders nothing.
    %c700 = arith.constant 700 : i64
    %t5 = func.call @frame1(%pool, %s, %cb, %c700, %c0, %c50, %c50) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok5 = arith.cmpi eq, %t5, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Back-to-back frames on one pool.
    %c200 = arith.constant 200 : i64
    %short = scf.for %i = %c0 to %c200 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %tr = func.call @frame1(%pool, %s, %cb, %c100, %c70, %c90, %c50) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %ne = arith.cmpi ne, %tr, %c2 : i64
      %ne64 = arith.extui %ne : i1 to i64
      %acc1 = arith.addi %acc, %ne64 : i64
      scf.yield %acc1 : i64
    }
    %ok6 = arith.cmpi eq, %short, %c0 : i64
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%pc) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  func.func @test_render_damage_tiles() -> i64 {
    %fb_bytes = arith.constant 1228800 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c440 = arith.constant 440 : i64
    %c480 = arith.constant 480 : i64
    %c600 = arith.constant 600 : i64
    %c640 = arith.constant 640 : i64
    %z8 = arith.constant 0 : i8
    %s = func.call @build() : () -> !llvm.ptr
    %n = func.call @ncpu() : () -> i64
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %ca_sz = layout.size @canvas
    %ca = llvm.alloca %ca_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cc_sz = layout.size @canvas
    %cc = llvm.alloca %cc_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pc = func.call @target(%cc, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    // The scene starts damaged everywhere: the first frame renders all
    // 80 tiles.
    %t0 = func.call @frame_damage(%pool, %s, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %c80 = arith.constant 80 : i64
    %ok1 = arith.cmpi eq, %t0, %c80 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Two far-apart edits: tile (0, 0) and tiles (9, 6), (9, 7).  One
    // damage box would cover all 10 x 8 tiles.
    %yellow = arith.constant 0xFFFFD000 : i64
    %r1 = llvm.call @scene_add_rect(%s, %c10, %c10, %c20, %c20, %yellow) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r2 = llvm.call @scene_add_rect(%s, %c600, %c440, %c20, %c20, %yellow) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %t1 = func.call @frame_damage(%pool, %s, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a1 = arith.cmpi sge, %r1, %c0 : i64
    %a2 = arith.cmpi sge, %r2, %c0 : i64
    %added = arith.andi %a1, %a2 : i1
    %three = arith.cmpi eq, %t1, %c3 : i64
    %ok2 = arith.andi %added, %three : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // The incremental frames equal a full redraw.
    %tf = func.call @frame1(%pool, %s, %cc, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok3 = func.call @t_memeq(%pa, %pc, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pc) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_render_occlusion() -> i64 {
    %fb_bytes = arith.constant 1228800 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c14 = arith.constant 14 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %z8 = arith.constant 0 : i8
    %f8 = arith.constant -1 : i8
    %s = func.call @build() : () -> !llvm.ptr
    // An opaque rect over tiles (1, 1)..(2, 2), on top of the showcase and
    // the random shapes; a translucent one over tile (4, 1).
    %solid = arith.constant 0xFF336699 : i64
    %glass = arith.constant 0x80402010 : i64
    %ido = llvm.call @scene_add_rect(%s, %c64, %c64, %c128, %c128, %solid) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %idg = llvm.call @scene_add_rect(%s, %c256, %c64, %c64, %c64, %glass) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %n = func.call @ncpu() : () -> i64
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %ca_sz = layout.size @canvas
    %ca = llvm.alloca %ca_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb_sz = layout.size @canvas
    %cb = llvm.alloca %cb_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pb = func.call @target(%cb, %f8) : (!llvm.ptr, i8) -> !llvm.ptr
    %tb = func.call @frame1(%pool, %s, %cb, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Tile (1, 1) lists only the opaque rect and skips the background;
    // the translucent rect hides nothing in tile (4, 1).
    %bins = llvm.call @scene_bins(%s) : (!llvm.ptr) -> !llvm.ptr
    %n11 = llvm.call @tilebin_count(%bins, %c11) : (!llvm.ptr, i64) -> i64
    %f11 = llvm.call @tilebin_first(%bins, %c11) : (!llvm.ptr, i64) -> i64
    %r11 = llvm.call @tilebin_ref(%bins, %f11) : (!llvm.ptr, i64) -> i64
    %o11 = llvm.call @tilebin_occluded(%bins, %c11) : (!llvm.ptr, i64) -> i1
    %n14 = llvm.call @tilebin_count(%bins, %c14) : (!llvm.ptr, i64) -> i64
    %o14 = llvm.call @tilebin_occluded(%bins, %c14) : (!llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect_eq(%c0, %n11, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %r11, %ido, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect(%e2, %o11, %c3) : (i64, i1, i64) -> i64
    %more = arith.cmpi sgt, %n14, %c1 : i64
    %true = arith.constant true
    %no14 = arith.xori %o14, %true : i1
    %gadd = arith.cmpi sge, %idg, %c0 : i64
    %ok4a = arith.andi %more, %no14 : i1
    %ok4 = arith.andi %ok4a, %gadd : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // Bitwise the unculled render: one 1024-pixel tile, no bins.
    render.tile %s, %ca, %c0, %c0 size 1024
    %same = func.call @t_memeq(%pa, %pb, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %same, %c5) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  // The deadline hog: spins until told to stop.
  func.func private @hog(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @hog_stop : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%run)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  // Pinned helper: starts the hog on its own CPU (90 ms per 100 ms).
  func.func private @hog_start(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %rt = arith.constant 90000000 : i64
    %per = arith.constant 100000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fp = work.fn_addr @hog
    %t = llvm.call @sched_spawn_deadline(%fp, %null, %rt, %per) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %ti = llvm.ptrtoint %t : !llvm.ptr to i64
    %g = llvm.mlir.addressof @hog_task : !llvm.ptr
    llvm.store %ti, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @test_render_tiles_stealable() -> i64 attributes {test.cases = "base,smt"} {
    %fb_bytes = arith.constant 1228800 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c80 = arith.constant 80 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %limit = arith.constant 40000000 : i64
    %z8 = arith.constant 0 : i8
    %n = func.call @ncpu() : () -> i64
    %few = arith.cmpi ult, %n, %c3 : i64
    cf.cond_br %few, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @m_onecpu : !llvm.ptr
    %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
    return %sk : i64
  ^run:
    %s = func.call @build() : () -> !llvm.ptr
    %csz = layout.size @canvas
    %ca = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @target(%ca, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %pb = func.call @target(%cb, %z8) : (!llvm.ptr, i8) -> !llvm.ptr
    %p1 = llvm.call @render_pool_new() : () -> !llvm.ptr
    %pn = llvm.call @render_pool_new() : () -> !llvm.ptr
    // A frame leaves the shadow's image on its command; the serial
    // reference is the unbinned render of one 1024-pixel tile.
    %t0 = func.call @frame1(%p1, %s, %ca, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    render.tile %s, %ca, %c0, %c0 size 1024
    // The hog on the next CPU.
    %stop = llvm.mlir.addressof @hog_stop : !llvm.ptr
    llvm.store %c0, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %ht = llvm.mlir.addressof @hog_task : !llvm.ptr
    llvm.store %c0, %ht : i64, !llvm.ptr
    %me = llvm.call @cpu_id() : () -> i64
    %me1 = arith.addi %me, %c1 : i64
    %x = arith.remui %me1, %n : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %helper = work.spawn @hog_start(%null) interactive on %x
    %hr = work.join %helper
    %worst = scf.for %i = %c0 to %c10 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
      %a = llvm.call @monotonic_ns() : () -> i64
      %k = func.call @frame1(%pn, %s, %cb, %c0, %c0, %c640, %c480) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %b = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %b, %a : i64
      %w1 = arith.maxsi %w, %d : i64
      scf.yield %w1 : i64
    }
    llvm.store %c1, %stop atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %hv = llvm.load %ht atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %hp = llvm.inttoptr %hv : i64 to !llvm.ptr
    %hj = work.join %hp
    %same = func.call @t_memeq(%pa, %pb, %fb_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect(%c0, %same, %c1) : (i64, i1, i64) -> i64
    %fast = arith.cmpi slt, %worst, %limit : i64
    %e2 = func.call @t_expect(%e1, %fast, %c2) : (i64, i1, i64) -> i64
    llvm.call @render_pool_free(%p1) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pn) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
  // Rounded 2 x 2 box average of w x h texels at src into dst (the
  // scalar reference of tex_mipmap: per channel (top + bot + 1) >> 1 of
  // the row pairs' (a + b + 1) >> 1).
  func.func private @ref_mip(%src: !llvm.ptr, %dst: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %hw = arith.divui %w, %c2 : i64
    scf.for %y = %c0 to %h step %c2 : i64 {
      scf.for %x = %c0 to %w step %c2 : i64 {
        %y1 = arith.addi %y, %c1 : i64
        %x1 = arith.addi %x, %c1 : i64
        %r0 = arith.muli %y, %w : i64
        %r1 = arith.muli %y1, %w : i64
        %i00 = arith.addi %r0, %x : i64
        %i01 = arith.addi %r0, %x1 : i64
        %i10 = arith.addi %r1, %x : i64
        %i11 = arith.addi %r1, %x1 : i64
        %p00 = llvm.getelementptr %src[%i00] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p01 = llvm.getelementptr %src[%i01] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p10 = llvm.getelementptr %src[%i10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p11 = llvm.getelementptr %src[%i11] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v00 = llvm.load %p00 : !llvm.ptr -> i32
        %v01 = llvm.load %p01 : !llvm.ptr -> i32
        %v10 = llvm.load %p10 : !llvm.ptr -> i32
        %v11 = llvm.load %p11 : !llvm.ptr -> i32
        %a = arith.extui %v00 : i32 to i64
        %b = arith.extui %v01 : i32 to i64
        %c = arith.extui %v10 : i32 to i64
        %d = arith.extui %v11 : i32 to i64
        %out = scf.for %ch = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %sh = arith.muli %ch, %c8 : i64
          %as = arith.shrui %a, %sh : i64
          %bs = arith.shrui %b, %sh : i64
          %cs = arith.shrui %c, %sh : i64
          %ds = arith.shrui %d, %sh : i64
          %a8 = arith.andi %as, %c255 : i64
          %b8 = arith.andi %bs, %c255 : i64
          %c8v = arith.andi %cs, %c255 : i64
          %d8 = arith.andi %ds, %c255 : i64
          %t0 = arith.addi %a8, %b8 : i64
          %t1 = arith.addi %t0, %c1 : i64
          %top = arith.shrui %t1, %c1 : i64
          %u0 = arith.addi %c8v, %d8 : i64
          %u1 = arith.addi %u0, %c1 : i64
          %bot = arith.shrui %u1, %c1 : i64
          %m0 = arith.addi %top, %bot : i64
          %m1 = arith.addi %m0, %c1 : i64
          %m = arith.shrui %m1, %c1 : i64
          %ms = arith.shli %m, %sh : i64
          %na = arith.ori %acc, %ms : i64
          scf.yield %na : i64
        }
        %dy = arith.divui %y, %c2 : i64
        %dx = arith.divui %x, %c2 : i64
        %dr = arith.muli %dy, %hw : i64
        %di = arith.addi %dr, %dx : i64
        %dp = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %o32 = arith.trunci %out : i64 to i32
        llvm.store %o32, %dp : i32, !llvm.ptr
      }
    }
    return
  }

  func.func @test_render_shadow_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c150 = arith.constant 150 : i64
    %c1000 = arith.constant 1000 : i64
    %W = arith.constant 1280 : i64
    %H = arith.constant 720 : i64
    %bg = arith.constant 0xFF202830 : i64
    %shc = arith.constant 0x80000000 : i64
    %s = llvm.call @scene_new(%W, %H, %c64, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    // 8 shadows of 120 x 520 rects, radius 16, blur 6.
    %w0 = arith.constant 120 : i64
    %h0 = arith.constant 520 : i64
    %c6 = arith.constant 6 : i64
    scf.for %k = %c0 to %c8 step %c1 : i64 {
      %kx = arith.muli %k, %c150 : i64
      %x = arith.addi %kx, %c40 : i64
      %id = llvm.call @scene_add_shadow(%s, %x, %c64, %w0, %h0, %c16, %c6, %shc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    }
    // 2 blur groups of 6 circles each.
    %blurk = layout.constant @SCENE_FX_BLUR
    %white = arith.constant 0xFFF0F0F0 : i64
    %c100 = arith.constant 100 : i64
    %c300 = arith.constant 300 : i64
    scf.for %g = %c0 to %c2 step %c1 : i64 {
      %pe = llvm.call @scene_push_effect(%s, %blurk, %c4, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.for %j = %c0 to %c6 step %c1 : i64 {
        %gx = arith.muli %g, %c300 : i64
        %jx = arith.muli %j, %c100 : i64
        %cx0 = arith.addi %gx, %jx : i64
        %cx = arith.addi %cx0, %c150 : i64
        %gy = arith.muli %g, %c300 : i64
        %cy = arith.addi %gy, %c150 : i64
        %cc = llvm.call @scene_add_circle(%s, %cx, %cy, %c40, %white) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      %pp = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    }
    // Shadow 0 against the serial reference.
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %img = llvm.call @render_shadow_image(%cmds) : (!llvm.ptr) -> !llvm.ptr
    %x0 = layout.load %cmds, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %cmds, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %cmds, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %cmds, @scene_cmd::@y1 : !llvm.ptr -> i64
    %sx = layout.load %cmds, @scene_cmd::@p0 : !llvm.ptr -> i64
    %sy = layout.load %cmds, @scene_cmd::@p1 : !llvm.ptr -> i64
    %sw = layout.load %cmds, @scene_cmd::@p2 : !llvm.ptr -> i64
    %sh = layout.load %cmds, @scene_cmd::@p3 : !llvm.ptr -> i64
    %rad = layout.load %cmds, @scene_cmd::@p4 : !llvm.ptr -> i64
    %br = layout.load %cmds, @scene_cmd::@p5 : !llvm.ptr -> i64
    %color = layout.load %cmds, @scene_cmd::@color : !llvm.ptr -> i64
    %mw = arith.subi %x1, %x0 : i64
    %mh = arith.subi %y1, %y0 : i64
    %mn = arith.muli %mw, %mh : i64
    %mb = arith.muli %mn, %c4 : i64
    %mask = llvm.call @alloc_zeroed(%mb) : (i64) -> !llvm.ptr
    %half = llvm.call @alloc_zeroed(%mb) : (i64) -> !llvm.ptr
    %quar = llvm.call @alloc_zeroed(%mb) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc_zeroed(%mb) : (i64) -> !llvm.ptr
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %mstride = arith.muli %mw, %c4 : i64
    llvm.call @canvas_init(%cv, %mask, %mw, %mh, %mstride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %lx = arith.subi %sx, %x0 : i64
    %ly = arith.subi %sy, %y0 : i64
    llvm.call @canvas_fill_round_rect(%cv, %lx, %ly, %sw, %sh, %rad, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    func.call @ref_mip(%mask, %half, %mw, %mh) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %hw = arith.divui %mw, %c2 : i64
    %hh = arith.divui %mh, %c2 : i64
    func.call @ref_mip(%half, %quar, %hw, %hh) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %qw = arith.divui %mw, %c4 : i64
    %qh = arith.divui %mh, %c4 : i64
    %rb = llvm.call @boxblur_argb(%quar, %tmp, %qw, %qh, %br, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %hdr = layout.size @scene_image
    %ipx = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %qn = arith.muli %qw, %qh : i64
    %qb = arith.muli %qn, %c4 : i64
    %same = func.call @t_memeq(%ipx, %quar, %qb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect(%c0, %same, %c1) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    llvm.call @free(%mask) : (!llvm.ptr) -> ()
    llvm.call @free(%half) : (!llvm.ptr) -> ()
    llvm.call @free(%quar) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    // The full frame, timed, against the serial unbinned render.
    %stride = arith.muli %W, %c4 : i64
    %fbn = arith.muli %stride, %H : i64
    %pa = llvm.call @alloc_zeroed(%fbn) : (i64) -> !llvm.ptr
    %pb = llvm.call @alloc_zeroed(%fbn) : (i64) -> !llvm.ptr
    %ca = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%ca, %pa, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_init(%cb, %pb, %W, %H, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %best = scf.for %k = %c0 to %c5 step %c1 iter_args(%bt = %c0) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %n = func.call @frame1(%pool, %s, %cb, %c0, %c0, %W, %H) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %first = arith.cmpi eq, %k, %c0 : i64
      %m = arith.minui %bt, %dt : i64
      %nb = arith.select %first, %dt, %m : i64
      scf.yield %nb : i64
    }
    render.tile %s, %ca, %c0, %c0 size 2048
    %same2 = func.call @t_memeq(%pa, %pb, %fbn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @t_expect(%e1, %same2, %c2) : (i64, i1, i64) -> i64
    %mbn = llvm.mlir.addressof @m_fbench : !llvm.ptr
    llvm.call @puts(%mbn) : (!llvm.ptr) -> ()
    %us = arith.divui %best, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mnl = llvm.mlir.addressof @m_fnl : !llvm.ptr
    llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
