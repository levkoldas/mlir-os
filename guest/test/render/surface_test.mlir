// Producer surface tests (guest/render/surface.mlir) on the CPU, composed
// into a scene of their own (no compositor; cases base and splash).
//
// test_surface_buffers checks the buffer protocol and the damage it
// records through scene commits: a 200 x 150 producer scene is committed
// (buffer A), edited and committed again, which replaces the unlatched
// commit with the other buffer B; the first surf_latch shows B in a 640 x
// 480 scene's image command at (100, 50) without scene_set_image's damage
// but with the whole placement damaged, and a second latch with nothing
// pending latches nothing; a third commit fills A; with A pending and B
// shown a fourth commit (in a task of its own) blocks until surf_latch
// shows A, and then fills B; the latch damages exactly A's commit damage
// mapped into the scene (the 64-pixel damage tile of the surface holding
// it, at the placement's offset, clipped to the placement), and scaled
// placements grow the mapped damage by a pixel each way; surf_detach
// keeps the shown buffer as the content to latch again, whole.
// test_surface_scene checks a scene surface drawn on the CPU: a 200 x
// 150 producer scene (background, a rect, a disc) is committed (a
// snapshot into buffer A), latched into a display scene and drawn by
// surf_render_cpu; A's pixels must equal a whole render of the producer
// scene.  The rect then moves and the commit goes to buffer B (its whole
// surface, B never drawn), then the disc changes colour and the commit
// returns to A, which lacked B's commit and gets that region and its own
// damage drawn; each time the shown buffer equals a fresh whole render,
// bit for bit.  Failure codes name the step.
// test_surface_render_all checks the compositor's CPU surface pass
// (surf_render_cpu_all): four 512 x 512 producer scenes (a full-surface
// rect and 24 discs each) are latched into one display scene; every round
// recolours each full rect (whole-surface damage), commits and latches,
// then draws the four surfaces one after another (surf_render_cpu per
// surface, the pass before concurrent surfaces) or with
// surf_render_cpu_all, alternating over 8 rounds.  Afterwards every shown
// buffer equals a fresh whole render of its scene, bit for bit.  Prints
// "surface render_all: surfaces 4 512x512 serial_us <s> all_us <a>"
// (fastest round of each).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @surf_latch(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_image(!llvm.ptr) -> !llvm.ptr
  llvm.func @surf_detach(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_render_cpu(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_render_cpu_all(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_ra("surface render_all: surfaces 4 512x512 serial_us \00")
  llvm.mlir.global internal constant @m_rall(" all_us \00")
  llvm.mlir.global internal constant @m_rnl("\0A\00")

  // Set by @commit_task once its surf_commit_scene returned.
  llvm.mlir.global internal @committed(0 : i64) {alignment = 8 : i64} : i64

  // The damage taken from scene s is exactly the tiles of (x, y, w, h).
  func.func private @damage_is(%s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%d, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_init(%e, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    %got = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @dirty_add(%e, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %want = layout.load %e, @dirty::@count : !llvm.ptr -> i64
    %k0 = arith.cmpi eq, %got, %want : i64
    %same = scf.for %r = %c0 to %c64 step %c1 iter_args(%ok = %k0) -> (i1) : i64 {
      %a = layout.load %d, @dirty::@bits[%r] : !llvm.ptr -> i64
      %b = layout.load %e, @dirty::@bits[%r] : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %ok2 = arith.andi %ok, %eq : i1
      scf.yield %ok2 : i1
    }
    return %same : i1
  }

  // The image command `id`'s image.
  func.func private @aux(%s: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    return %a : !llvm.ptr
  }

  // A producer whose commit has to wait for a free buffer: its result.
  func.func private @commit_task(%s: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %k = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @committed : !llvm.ptr
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %k : i64
  }

  func.func @test_surface_buffers() -> i64 attributes {test.cases = "base,splash"} {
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
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %red = arith.constant 0xFFC02020 : i64
    %blue = arith.constant 0xFF2020C0 : i64
    %green = arith.constant 0xFF20C020 : i64
    %black = arith.constant 0xFF000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // The producer's scene: red, a blue square at (8, 8).
    %ps = llvm.call @scene_new(%c200, %c150, %c4, %red) : (i64, i64, i64, i64) -> !llvm.ptr
    %sq = llvm.call @scene_add_rect(%ps, %c8, %c8, %c8, %c8, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %s = llvm.call @surf_new_scene(%ps, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %made = llvm.icmp "ne" %s, %z : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %ok1, ^run, ^out(%e1 : i64)
  ^run:
    %sc = llvm.call @scene_new(%c640, %c480, %c8, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %id = llvm.call @scene_add_image(%sc, %z, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Commit A, then (the square turns green) B, replacing the unlatched A.
    %k1 = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
    %g1 = llvm.call @scene_set_color(%ps, %sq, %green) : (!llvm.ptr, i64, i64) -> i64
    %k2 = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
    %k12 = arith.ori %k1, %k2 : i64
    %ok2 = arith.cmpi eq, %k12, %c0 : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // The first latch shows B and damages the whole placement, not
    // through scene_set_image.
    %drain = func.call @damage_is(%sc, %c0, %c0, %c640, %c480) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %l1 = llvm.call @surf_latch(%s, %sc, %id, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ib = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
    %hasb = llvm.icmp "ne" %ib, %z : !llvm.ptr
    %cmdimg = func.call @aux(%sc, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %incmd = llvm.icmp "eq" %cmdimg, %ib : !llvm.ptr
    %l1ok = arith.cmpi eq, %l1, %c1 : i64
    %d1 = func.call @damage_is(%sc, %c100, %c50, %c200, %c150) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %q0 = arith.andi %hasb, %incmd : i1
    %q1 = arith.andi %l1ok, %d1 : i1
    %q2 = arith.andi %q0, %q1 : i1
    %e3 = func.call @t_expect(%e2, %q2, %c3) : (i64, i1, i64) -> i64
    // Nothing pending: no latch.
    %l2 = llvm.call @surf_latch(%s, %sc, %id, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %l2ok = arith.cmpi eq, %l2, %c0 : i64
    %e4 = func.call @t_expect(%e3, %l2ok, %c4) : (i64, i1, i64) -> i64
    // Commit A again: a green square at (150, 100).
    %gq = llvm.call @scene_add_rect(%ps, %c150, %c100, %c4, %c4, %green) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %k3 = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
    %ok5 = arith.cmpi eq, %k3, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // A pending, B shown: the producer's next commit (the green square
    // turns blue) waits for the latch.
    %b1 = llvm.call @scene_set_color(%ps, %gq, %blue) : (!llvm.ptr, i64, i64) -> i64
    %g = llvm.mlir.addressof @committed : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %t = work.spawn @commit_task(%s) interactive
    %wait = arith.constant 50000000 : i64
    %sl = llvm.call @sleep_ns(%wait) : (i64) -> i1
    %early = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %blocked = arith.cmpi eq, %early, %c0 : i64
    %e6 = func.call @t_expect(%e5, %blocked, %c6) : (i64, i1, i64) -> i64
    // The latch shows A, damaging only the surface tile of the green
    // square, (128, 64) .. (192, 128) in the surface, at (100, 50) and
    // clipped to the placement; B goes to the waiting commit.
    %l3 = llvm.call @surf_latch(%s, %sc, %id, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ia = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
    %k4 = work.join %t
    %isa = llvm.icmp "ne" %ia, %ib : !llvm.ptr
    %l3ok = arith.cmpi eq, %l3, %c1 : i64
    %k4ok = arith.cmpi eq, %k4, %c0 : i64
    %c64 = arith.constant 64 : i64
    %c114 = arith.constant 114 : i64
    %c228 = arith.constant 228 : i64
    %d3 = func.call @damage_is(%sc, %c228, %c114, %c64, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %q3 = arith.andi %isa, %l3ok : i1
    %q4 = arith.andi %q3, %d3 : i1
    %q5 = arith.andi %q4, %k4ok : i1
    %e7 = func.call @t_expect(%e6, %q5, %c7) : (i64, i1, i64) -> i64
    // B's commit latched into a 2x placement shows B and damages the
    // mapped tile grown by one pixel: (128..192) * 2 - 1 .. + 1 at (0,
    // 0), clipped to 400 x 300.
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %l4 = llvm.call @surf_latch(%s, %sc, %id, %c0, %c0, %c400, %c300) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ib4 = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
    %isb4 = llvm.icmp "eq" %ib4, %ib : !llvm.ptr
    %l4ok = arith.cmpi eq, %l4, %c1 : i64
    %q6 = arith.andi %isb4, %l4ok : i1
    %e8 = func.call @t_expect(%e7, %q6, %c8) : (i64, i1, i64) -> i64
    %c255 = arith.constant 255 : i64
    %c127 = arith.constant 127 : i64
    %c130 = arith.constant 130 : i64
    %d4 = func.call @damage_is(%sc, %c255, %c127, %c130, %c130) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %e9 = func.call @t_expect(%e8, %d4, %c9) : (i64, i1, i64) -> i64
    // Detached, the shown buffer is latched again, whole, when shown.
    llvm.call @surf_detach(%s) : (!llvm.ptr) -> ()
    %noimg = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
    %gone = llvm.icmp "eq" %noimg, %z : !llvm.ptr
    %e10 = func.call @t_expect(%e9, %gone, %c10) : (i64, i1, i64) -> i64
    %drain2 = func.call @damage_is(%sc, %c0, %c0, %c640, %c480) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %l5 = llvm.call @surf_latch(%s, %sc, %id, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ib5 = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
    %same5 = llvm.icmp "eq" %ib5, %ib : !llvm.ptr
    %d5 = func.call @damage_is(%sc, %c100, %c50, %c200, %c150) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %l5ok = arith.cmpi eq, %l5, %c1 : i64
    %q7 = arith.andi %same5, %d5 : i1
    %q8 = arith.andi %q7, %l5ok : i1
    %e11 = func.call @t_expect(%e10, %q8, %c11) : (i64, i1, i64) -> i64
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%s) : (!llvm.ptr) -> ()
    cf.br ^out(%e11 : i64)
  ^out(%res: i64):
    llvm.call @scene_free(%ps) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // Scene sc (200 x 150) rendered whole with pool into buf (stride 800).
  func.func private @render_whole(%sc: !llvm.ptr, %buf: !llvm.ptr, %pool: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %c800 = arith.constant 800 : i64
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %buf, %c200, %c150, %c800) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %rect : i64, !llvm.ptr
    %p1 = llvm.getelementptr %rect[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rect[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %rect[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %c200, %p2 : i64, !llvm.ptr
    llvm.store %c150, %p3 : i64, !llvm.ptr
    %n = llvm.call @render_frame(%pool, %sc, %cv, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // Latches s into the display scene's command id, draws it on the CPU
  // and compares the shown buffer with a whole render of sc into ref:
  // 0, else base (latch), base + 1 (draw) or base + 2 (pixels).
  func.func private @scene_step(%s: !llvm.ptr, %disp: !llvm.ptr, %id: i64, %sc: !llvm.ptr, %ref: !llvm.ptr, %pool: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %bytes = arith.constant 120000 : i64
    %l = llvm.call @surf_latch(%s, %disp, %id, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %l, %c1 : i64
    %e0 = func.call @t_expect(%c0, %ok0, %base) : (i64, i1, i64) -> i64
    %rc = llvm.call @surf_render_cpu(%s, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %rc, %c0 : i64
    %b1 = arith.addi %base, %c1 : i64
    %e1 = func.call @t_expect(%e0, %ok1, %b1) : (i64, i1, i64) -> i64
    func.call @render_whole(%sc, %ref, %pool) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %img = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
    %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %d = llvm.call @memcmp(%px, %ref, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %b2 = arith.addi %base, %c2 : i64
    %e2 = func.call @t_expect(%e1, %same, %b2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }

  func.func @test_surface_scene() -> i64 attributes {test.cases = "base,splash"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c75 = arith.constant 75 : i64
    %c80 = arith.constant 80 : i64
    %c90 = arith.constant 90 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bytes = arith.constant 120000 : i64
    %panel = arith.constant 0xFF203040 : i64
    %red = arith.constant 0xFFC02020 : i64
    %blue = arith.constant 0xFF2020C0 : i64
    %green = arith.constant 0xFF20A040 : i64
    %black = arith.constant 0xFF000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %sc = llvm.call @scene_new(%c200, %c150, %c6, %panel) : (i64, i64, i64, i64) -> !llvm.ptr
    %r1 = llvm.call @scene_add_rect(%sc, %c10, %c10, %c60, %c40, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d1 = llvm.call @scene_add_circle(%sc, %c120, %c75, %c30, %blue) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %s = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %s, %z : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %has, %c1) : (i64, i1, i64) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %res = scf.if %ok1 -> (i64) {
      %disp = llvm.call @scene_new(%c640, %c480, %c6, %black) : (i64, i64, i64, i64) -> !llvm.ptr
      %id = llvm.call @scene_add_image(%disp, %z, %c100, %c50, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      // Commit A.
      %k1 = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
      %ok2 = arith.cmpi eq, %k1, %c0 : i64
      %e2 = func.call @t_expect(%c0, %ok2, %c2) : (i64, i1, i64) -> i64
      %e5 = func.call @scene_step(%s, %disp, %id, %sc, %ref, %pool, %c3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %imga = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
      // Commit B: the rect moves.
      %m1 = llvm.call @scene_set_rect(%sc, %r1, %c80, %c90, %c50, %c30) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %k2 = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
      %ok6 = arith.cmpi eq, %k2, %c0 : i64
      %e6 = func.call @t_expect(%c0, %ok6, %c6) : (i64, i1, i64) -> i64
      %c7 = arith.constant 7 : i64
      %e9 = func.call @scene_step(%s, %disp, %id, %sc, %ref, %pool, %c7) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %imgb = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
      %other = llvm.icmp "ne" %imgb, %imga : !llvm.ptr
      %e10 = func.call @t_expect(%c0, %other, %c10) : (i64, i1, i64) -> i64
      // Commit A again: the disc turns green.
      %m2 = llvm.call @scene_set_color(%sc, %d1, %green) : (!llvm.ptr, i64, i64) -> i64
      %k3 = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
      %ok11 = arith.cmpi eq, %k3, %c0 : i64
      %e11 = func.call @t_expect(%c0, %ok11, %c11) : (i64, i1, i64) -> i64
      %e14 = func.call @scene_step(%s, %disp, %id, %sc, %ref, %pool, %c12) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %imgc = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
      %back = llvm.icmp "eq" %imgc, %imga : !llvm.ptr
      %e15 = func.call @t_expect(%c0, %back, %c15) : (i64, i1, i64) -> i64
      llvm.call @scene_free(%disp) : (!llvm.ptr) -> ()
      // The first failure in step order.
      %f0 = arith.cmpi ne, %e2, %c0 : i64
      %v0 = arith.select %f0, %e2, %e5 : i64
      %f1 = arith.cmpi ne, %v0, %c0 : i64
      %v1 = arith.select %f1, %v0, %e6 : i64
      %f2 = arith.cmpi ne, %v1, %c0 : i64
      %v2 = arith.select %f2, %v1, %e9 : i64
      %f3 = arith.cmpi ne, %v2, %c0 : i64
      %v3 = arith.select %f3, %v2, %e10 : i64
      %f4 = arith.cmpi ne, %v3, %c0 : i64
      %v4 = arith.select %f4, %v3, %e11 : i64
      %f5 = arith.cmpi ne, %v4, %c0 : i64
      %v5 = arith.select %f5, %v4, %e14 : i64
      %f6 = arith.cmpi ne, %v5, %c0 : i64
      %v6 = arith.select %f6, %v5, %e15 : i64
      scf.yield %v6 : i64
    } else {
      scf.yield %e1 : i64
    }
    scf.if %ok1 {
      llvm.call @surf_release(%s) : (!llvm.ptr) -> ()
    }
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    return %res : i64
  }
  //===-- surf_render_cpu_all -------------------------------------------===//

  func.func private @slot_ptr(%a: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @slot_word(%a: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  // A whole w x h render of sc into buf (stride w * 4).
  func.func private @render_full(%sc: !llvm.ptr, %buf: !llvm.ptr, %w: i64, %h: i64, %pool: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %stride = arith.muli %w, %c4 : i64
    llvm.call @canvas_init(%cv, %buf, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %rect : i64, !llvm.ptr
    %p1 = llvm.getelementptr %rect[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rect[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %rect[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %w, %p2 : i64, !llvm.ptr
    llvm.store %h, %p3 : i64, !llvm.ptr
    %n = llvm.call @render_frame(%pool, %sc, %cv, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_surface_render_all() -> i64 attributes {test.cases = "base,splash"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c80 = arith.constant 80 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %c1000 = arith.constant 1000 : i64
    %bytes = arith.constant 1048576 : i64
    %big = arith.constant 9223372036854775807 : i64
    %black = arith.constant 0xFF000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %z32 = arith.constant 0 : i32
    %scs = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %surfs = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %pools = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %ids = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %bgs = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %disp = llvm.call @scene_new(%c1024, %c1024, %c8, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    // Scenes, surfaces, pools and placements (2 x 2 grid).
    %e1 = scf.for %k = %c0 to %c4 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %kc = arith.muli %k, %c40 : i64
      %bg = arith.addi %black, %kc : i64
      %sc = llvm.call @scene_new(%c512, %c512, %c32, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
      %r = llvm.call @scene_add_rect(%sc, %c0, %c0, %c512, %c512, %bg) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.for %d = %c0 to %c24 step %c1 : i64 {
        %dx0 = arith.muli %d, %c80 : i64
        %dk = arith.muli %k, %c24 : i64
        %dx1 = arith.addi %dx0, %dk : i64
        %dx = arith.remui %dx1, %c512 : i64
        %dy0 = arith.muli %d, %c24 : i64
        %dy = arith.remui %dy0, %c512 : i64
        %rad = arith.addi %d, %c32 : i64
        %col0 = arith.muli %d, %c1000 : i64
        %col = arith.ori %col0, %black : i64
        %cid = llvm.call @scene_add_circle(%sc, %dx, %dy, %rad, %col) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      %s = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
      %gx0 = arith.andi %k, %c1 : i64
      %gx = arith.muli %gx0, %c512 : i64
      %gy0 = arith.shrui %k, %c1 : i64
      %gy = arith.muli %gy0, %c512 : i64
      %id = llvm.call @scene_add_image(%disp, %z, %gx, %gy, %c512, %c512) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %p0 = llvm.getelementptr %scs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %sc, %p0 : !llvm.ptr, !llvm.ptr
      %p1 = llvm.getelementptr %surfs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %s, %p1 : !llvm.ptr, !llvm.ptr
      %p2 = llvm.getelementptr %pools[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %pool, %p2 : !llvm.ptr, !llvm.ptr
      %p3 = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %p3 : i64, !llvm.ptr
      %p4 = llvm.getelementptr %bgs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r, %p4 : i64, !llvm.ptr
      %hs = llvm.icmp "ne" %s, %z : !llvm.ptr
      %hp = llvm.icmp "ne" %pool, %z : !llvm.ptr
      %ok = arith.andi %hs, %hp : i1
      %e2 = func.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %res = scf.if %ok1 -> (i64) {
      // (fastest serial ns, fastest all ns, error)
      %t:3 = scf.for %round = %c0 to %c8 step %c1 iter_args(%bs = %big, %ba = %big, %e = %c0) -> (i64, i64, i64) : i64 {
        %el = scf.for %k = %c0 to %c4 step %c1 iter_args(%ee = %e) -> (i64) : i64 {
          %sc = func.call @slot_ptr(%scs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %s = func.call @slot_ptr(%surfs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %r = func.call @slot_word(%bgs, %k) : (!llvm.ptr, i64) -> i64
          %id = func.call @slot_word(%ids, %k) : (!llvm.ptr, i64) -> i64
          %rk = arith.muli %round, %c4 : i64
          %rk1 = arith.addi %rk, %k : i64
          %rc = arith.muli %rk1, %c1000 : i64
          %col = arith.ori %rc, %black : i64
          %sx = llvm.call @scene_set_color(%sc, %r, %col) : (!llvm.ptr, i64, i64) -> i64
          %cm = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
          %gx0 = arith.andi %k, %c1 : i64
          %gx = arith.muli %gx0, %c512 : i64
          %gy0 = arith.shrui %k, %c1 : i64
          %gy = arith.muli %gy0, %c512 : i64
          %l = llvm.call @surf_latch(%s, %disp, %id, %gx, %gy, %c512, %c512) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %cok = arith.cmpi eq, %cm, %c0 : i64
          %lok = arith.cmpi eq, %l, %c1 : i64
          %both = arith.andi %cok, %lok : i1
          %e3 = func.call @t_expect(%ee, %both, %c2) : (i64, i1, i64) -> i64
          scf.yield %e3 : i64
        }
        %odd = arith.andi %round, %c1 : i64
        %isall = arith.cmpi ne, %odd, %c0 : i64
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %rr = scf.if %isall -> (i64) {
          %x = llvm.call @surf_render_cpu_all(%surfs, %pools, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = scf.for %k = %c0 to %c4 step %c1 iter_args(%f = %c0) -> (i64) : i64 {
            %s = func.call @slot_ptr(%surfs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
            %pool = func.call @slot_ptr(%pools, %k) : (!llvm.ptr, i64) -> !llvm.ptr
            %y = llvm.call @surf_render_cpu(%s, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
            %first = arith.cmpi eq, %f, %c0 : i64
            %v = arith.select %first, %y, %f : i64
            scf.yield %v : i64
          }
          scf.yield %x : i64
        }
        %t1 = llvm.call @monotonic_ns() : () -> i64
        %dt = arith.subi %t1, %t0 : i64
        %rok = arith.cmpi eq, %rr, %c0 : i64
        %e4 = func.call @t_expect(%el, %rok, %c3) : (i64, i1, i64) -> i64
        %ms = arith.minui %bs, %dt : i64
        %ma = arith.minui %ba, %dt : i64
        %nbs = arith.select %isall, %bs, %ms : i64
        %nba = arith.select %isall, %ma, %ba : i64
        scf.yield %nbs, %nba, %e4 : i64, i64, i64
      }
      // Every shown buffer equals a whole render of its scene.
      %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %ep = scf.for %k = %c0 to %c4 step %c1 iter_args(%ee = %t#2) -> (i64) : i64 {
        %sc = func.call @slot_ptr(%scs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %s = func.call @slot_ptr(%surfs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %pool = func.call @slot_ptr(%pools, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @render_full(%sc, %ref, %c512, %c512, %pool) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
        %img = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
        %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
        %d = llvm.call @memcmp(%px, %ref, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %same = arith.cmpi eq, %d, %z32 : i32
        %e5 = func.call @t_expect(%ee, %same, %c4) : (i64, i1, i64) -> i64
        scf.yield %e5 : i64
      }
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %m0 = llvm.mlir.addressof @m_ra : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_rall : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_rnl : !llvm.ptr
      %su = arith.divui %t#0, %c1000 : i64
      %au = arith.divui %t#1, %c1000 : i64
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%su) : (i64) -> ()
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%au) : (i64) -> ()
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      scf.yield %ep : i64
    } else {
      scf.yield %e1 : i64
    }
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      %s = func.call @slot_ptr(%surfs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %hs = llvm.icmp "ne" %s, %z : !llvm.ptr
      scf.if %hs {
        llvm.call @surf_release(%s) : (!llvm.ptr) -> ()
      }
      %pool = func.call @slot_ptr(%pools, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %hp = llvm.icmp "ne" %pool, %z : !llvm.ptr
      scf.if %hp {
        llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
      }
      %sc = func.call @slot_ptr(%scs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    }
    llvm.call @scene_free(%disp) : (!llvm.ptr) -> ()
    return %res : i64
  }
}
