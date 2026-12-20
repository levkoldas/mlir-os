// System monitor (desktop/monitor.mlir): the card grid with per-CPU thin
// graphs, two columns on a wide view and one on a narrow one, none for one
// CPU, fewer cards (CPU, Memory first) on a short view and none on a view
// too short for one graph (test_monitor_layout); uptime texts
// (test_monitor_uptime); card focus moves in one- and two-column grids of
// four cards and among fewer (test_monitor_focus); and, in
// the desktop case with a fixed data source (history: 240 synthetic
// rows; snapshot: 4 CPUs, 1 GiB of memory, a 64 MiB store, 1 h 2 min 3 s
// up; a subscription that never delivers, so the frame stays still), the
// window opened by Super + M typed over QMP (tools/desktop_input.py),
// reported once settled ("monitor: presented ...", then "monitor: held"
// for the helper's screendump), Tab moving the card focus, the
// network text showing a live sample delivered through the held
// subscription and keeping it across a wake without new rows, the
// subscription dropped on another workspace and taken again (history
// reloaded) on the window's own, and the window closed
// (test_monitor_input).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @gpu_available() -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @desktop_boot() -> i64
  llvm.func @desk_window_close(i64) -> i64
  llvm.func @ui_key(i64, i64, i64) -> i64
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @monitor_start() -> i64
  llvm.func @monitor_source(!llvm.ptr) -> i64
  llvm.func @monitor_stat(i64) -> i64
  llvm.func @monitor_surface() -> !llvm.ptr
  llvm.func @monitor_layout(i64, i64, i64, i64, !llvm.ptr)
  llvm.func @monitor_uptime(i64, !llvm.ptr) -> i64
  llvm.func @monitor_focus_next(i64, i64, i64, i64) -> i64
  llvm.func @scene_text_layout(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  llvm.mlir.global internal constant @up1("up 1:02:03")
  llvm.mlir.global internal constant @up2("up 2d 0:00:01")
  llvm.mlir.global internal constant @up0("up 0:00:00")
  // monitor_focus_next cases {cur, dir, cols, want}.
  llvm.mlir.global internal constant @focus_cases(dense<[0, 1, 2, 1, 1, 1, 2, 1, 1, 0, 2, 0, 0, 3, 2, 2, 2, 2, 2, 0, 3, 3, 2, 3, 3, 4, 2, 0, 0, 5, 2, 3, 0, 3, 1, 1, 3, 3, 1, 3, 2, 2, 1, 1, 0, 1, 1, 0]> : tensor<48xi64>) : !llvm.array<48 x i64>
  llvm.mlir.global internal constant @msg_nogpu("monitor: no gpu, monitor test skipped\0A\00")
  llvm.mlir.global internal constant @msg_held("monitor: held\0A\00")
  llvm.mlir.global internal constant @msg_keys("DESKTOP KEYS super_m\0A\00")
  llvm.mlir.global internal constant @tag("monitor\00")
  llvm.mlir.global internal constant @n_super("Super_L")
  llvm.mlir.global internal constant @n_tab("Tab")
  llvm.mlir.global internal constant @n_m("m")
  llvm.mlir.global internal constant @n_1("1")
  llvm.mlir.global internal constant @n_2("2")
  llvm.mlir.global internal constant @s_rx("rx ")
  // Fixed source: subscriptions now held, history loads served, and the
  // newest subscription's callback and context.
  llvm.mlir.global internal @fx(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @src(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @add(%p: !llvm.ptr, %i: i64, %d: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %q, %d acq_rel : !llvm.ptr, i64
    return
  }

  //===-- pure ---------------------------------------------------------------===//

  func.func private @card_is(%gm: !llvm.ptr, %i: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %o1 = arith.addi %o, %c1 : i64
    %o2 = arith.addi %o, %c2 : i64
    %o3 = arith.addi %o, %c3 : i64
    %a = layout.load %gm, @mon_geom::@card[%o] : !llvm.ptr -> i64
    %b = layout.load %gm, @mon_geom::@card[%o1] : !llvm.ptr -> i64
    %c = layout.load %gm, @mon_geom::@card[%o2] : !llvm.ptr -> i64
    %d = layout.load %gm, @mon_geom::@card[%o3] : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %a, %x : i64
    %e1 = arith.cmpi eq, %b, %y : i64
    %e2 = arith.cmpi eq, %c, %w : i64
    %e3 = arith.cmpi eq, %d, %h : i64
    %e01 = arith.andi %e0, %e1 : i1
    %e23 = arith.andi %e2, %e3 : i1
    %r = arith.andi %e01, %e23 : i1
    return %r : i1
  }
  func.func private @graph_is(%gm: !llvm.ptr, %i: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %o1 = arith.addi %o, %c1 : i64
    %o2 = arith.addi %o, %c2 : i64
    %o3 = arith.addi %o, %c3 : i64
    %a = layout.load %gm, @mon_geom::@graph[%o] : !llvm.ptr -> i64
    %b = layout.load %gm, @mon_geom::@graph[%o1] : !llvm.ptr -> i64
    %c = layout.load %gm, @mon_geom::@graph[%o2] : !llvm.ptr -> i64
    %d = layout.load %gm, @mon_geom::@graph[%o3] : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %a, %x : i64
    %e1 = arith.cmpi eq, %b, %y : i64
    %e2 = arith.cmpi eq, %c, %w : i64
    %e3 = arith.cmpi eq, %d, %h : i64
    %e01 = arith.andi %e0, %e1 : i1
    %e23 = arith.andi %e2, %e3 : i1
    %r = arith.andi %e01, %e23 : i1
    return %r : i1
  }

  func.func @test_monitor_layout() -> i64 attributes {test.pure} {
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
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c44 = arith.constant 44 : i64
    %c52 = arith.constant 52 : i64
    %c72 = arith.constant 72 : i64
    %c113 = arith.constant 113 : i64
    %c244 = arith.constant 244 : i64
    %c258 = arith.constant 258 : i64
    %c280 = arith.constant 280 : i64
    %c316 = arith.constant 316 : i64
    %c320 = arith.constant 320 : i64
    %c368 = arith.constant 368 : i64
    %c464 = arith.constant 464 : i64
    %c480 = arith.constant 480 : i64
    %c504 = arith.constant 504 : i64
    %c600 = arith.constant 600 : i64
    %c700 = arith.constant 700 : i64
    %c1000 = arith.constant 1000 : i64
    %gsz = layout.size @mon_geom
    %gm = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // 1000 x 700 at scale 1, 4 CPUs: two columns of 480 x 316 cards from
    // (16, 44) with gap 8; graphs inset 8 below a 16 px title row; four
    // thin CPU graphs of 113 x 32 under a 244 px CPU graph.
    llvm.call @monitor_layout(%c1000, %c700, %c1, %c4, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %cols = layout.load %gm, @mon_geom::@cols : !llvm.ptr -> i64
    %e0 = func.call @t_expect_eq(%c0, %cols, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = func.call @card_is(%gm, %c0, %c16, %c44, %c480, %c316) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %k1 = func.call @card_is(%gm, %c1, %c504, %c44, %c480, %c316) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %k2 = func.call @card_is(%gm, %c2, %c16, %c368, %c480, %c316) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %k3 = func.call @card_is(%gm, %c3, %c504, %c368, %c480, %c316) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %k01 = arith.andi %k0, %k1 : i1
    %k23 = arith.andi %k2, %k3 : i1
    %ks = arith.andi %k01, %k23 : i1
    %e1 = func.call @t_expect(%e0, %ks, %c2) : (i64, i1, i64) -> i64
    %g0 = func.call @graph_is(%gm, %c0, %c24, %c72, %c464, %c244) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %c512 = arith.constant 512 : i64
    %c396 = arith.constant 396 : i64
    %g3 = func.call @graph_is(%gm, %c3, %c512, %c396, %c464, %c280) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %g03 = arith.andi %g0, %g3 : i1
    %e2 = func.call @t_expect(%e1, %g03, %c3) : (i64, i1, i64) -> i64
    %tx = layout.load %gm, @mon_geom::@title_x[%c0] : !llvm.ptr -> i64
    %ty = layout.load %gm, @mon_geom::@title_y[%c0] : !llvm.ptr -> i64
    %e3 = func.call @t_expect_eq(%e2, %tx, %c44, %c4) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %ty, %c52, %c5) : (i64, i64, i64, i64) -> i64
    %nt = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
    %tw = layout.load %gm, @mon_geom::@thin_w : !llvm.ptr -> i64
    %th = layout.load %gm, @mon_geom::@thin_h : !llvm.ptr -> i64
    %tyy = layout.load %gm, @mon_geom::@thin_y : !llvm.ptr -> i64
    %tx2 = layout.load %gm, @mon_geom::@thin_x[%c2] : !llvm.ptr -> i64
    %e5 = func.call @t_expect_eq(%e4, %nt, %c4, %c6) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %tw, %c113, %c7) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %th, %c32, %c8) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %tyy, %c320, %c9) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %tx2, %c258, %c10) : (i64, i64, i64, i64) -> i64
    // 600 wide: one column of four 568 x 154 cards.
    llvm.call @monitor_layout(%c600, %c700, %c1, %c4, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %cols2 = layout.load %gm, @mon_geom::@cols : !llvm.ptr -> i64
    %e10 = func.call @t_expect_eq(%e9, %cols2, %c1, %c11) : (i64, i64, i64, i64) -> i64
    %c568 = arith.constant 568 : i64
    %c154 = arith.constant 154 : i64
    %c530 = arith.constant 530 : i64
    %k4 = func.call @card_is(%gm, %c3, %c16, %c530, %c568, %c154) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %e11 = func.call @t_expect(%e10, %k4, %c12) : (i64, i1, i64) -> i64
    // One CPU: no thin graphs.  Scale 2 doubles every length.
    llvm.call @monitor_layout(%c1000, %c700, %c1, %c1, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %nt1 = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
    %c13 = arith.constant 13 : i64
    %e12 = func.call @t_expect_eq(%e11, %nt1, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %c2000 = arith.constant 2000 : i64
    %c1400 = arith.constant 1400 : i64
    llvm.call @monitor_layout(%c2000, %c1400, %c2, %c4, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %c88 = arith.constant 88 : i64
    %c960 = arith.constant 960 : i64
    %c632 = arith.constant 632 : i64
    %k5 = func.call @card_is(%gm, %c0, %c32, %c88, %c960, %c632) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %c14 = arith.constant 14 : i64
    %e13 = func.call @t_expect(%e12, %k5, %c14) : (i64, i1, i64) -> i64
    %n4 = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %c15 = arith.constant 15 : i64
    %e14 = func.call @t_expect_eq(%e13, %n4, %c4, %c15) : (i64, i64, i64, i64) -> i64
    // 600 x 300: four or three cards would leave graphs under 2 TH_SP_XL
    // (18, 38 px), two keep 80: CPU and Memory, 568 x 116, the rest zero.
    %c300 = arith.constant 300 : i64
    llvm.call @monitor_layout(%c600, %c300, %c1, %c4, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %n2 = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %c16b = arith.constant 16 : i64
    %e15 = func.call @t_expect_eq(%e14, %n2, %c2, %c16b) : (i64, i64, i64, i64) -> i64
    %c116 = arith.constant 116 : i64
    %c168 = arith.constant 168 : i64
    %c80 = arith.constant 80 : i64
    %c552 = arith.constant 552 : i64
    %m1c = func.call @card_is(%gm, %c1, %c16, %c168, %c568, %c116) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %m0g = func.call @graph_is(%gm, %c0, %c24, %c72, %c552, %c80) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %m2c = func.call @card_is(%gm, %c2, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %m01 = arith.andi %m1c, %m0g : i1
    %m012 = arith.andi %m01, %m2c : i1
    %c17 = arith.constant 17 : i64
    %e16 = func.call @t_expect(%e15, %m012, %c17) : (i64, i1, i64) -> i64
    // 600 x 150: not even the CPU graph fits; no cards, no thin graphs.
    %c150 = arith.constant 150 : i64
    llvm.call @monitor_layout(%c600, %c150, %c1, %c4, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %n0 = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %nt0 = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
    %z0 = arith.addi %n0, %nt0 : i64
    %c18 = arith.constant 18 : i64
    %e17 = func.call @t_expect_eq(%e16, %z0, %c0, %c18) : (i64, i64, i64, i64) -> i64
    return %e17 : i64
  }

  func.func @test_monitor_uptime() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c32 = arith.constant 32 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %t1 = arith.constant 3723000000000 : i64
    %n1 = llvm.call @monitor_uptime(%t1, %buf) : (i64, !llvm.ptr) -> i64
    %w1 = llvm.mlir.addressof @up1 : !llvm.ptr
    %m1 = func.call @t_memeq(%buf, %w1, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e0 = func.call @t_expect_eq(%c0, %n1, %c10, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @t_expect(%e0, %m1, %c1) : (i64, i1, i64) -> i64
    %t2 = arith.constant 172801999999999 : i64
    %n2 = llvm.call @monitor_uptime(%t2, %buf) : (i64, !llvm.ptr) -> i64
    %w2 = llvm.mlir.addressof @up2 : !llvm.ptr
    %m2 = func.call @t_memeq(%buf, %w2, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @t_expect_eq(%e1, %n2, %c13, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect(%e2, %m2, %c2) : (i64, i1, i64) -> i64
    %t3 = arith.constant -5 : i64
    %n3 = llvm.call @monitor_uptime(%t3, %buf) : (i64, !llvm.ptr) -> i64
    %w3 = llvm.mlir.addressof @up0 : !llvm.ptr
    %m3 = func.call @t_memeq(%buf, %w3, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e4 = func.call @t_expect_eq(%e3, %n3, %c10, %c3) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect(%e4, %m3, %c3) : (i64, i1, i64) -> i64
    return %e5 : i64
  }

  func.func @test_monitor_focus() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c100 = arith.constant 100 : i64
    %cases = llvm.mlir.addressof @focus_cases : !llvm.ptr
    %e = scf.for %i = %c0 to %c12 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c4 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %b3 = arith.addi %b, %c3 : i64
      %cur = func.call @ld(%cases, %b) : (!llvm.ptr, i64) -> i64
      %dir = func.call @ld(%cases, %b1) : (!llvm.ptr, i64) -> i64
      %cols = func.call @ld(%cases, %b2) : (!llvm.ptr, i64) -> i64
      %want = func.call @ld(%cases, %b3) : (!llvm.ptr, i64) -> i64
      %got = llvm.call @monitor_focus_next(%cur, %dir, %cols, %c4) : (i64, i64, i64, i64) -> i64
      %code = arith.addi %c100, %i : i64
      %a1 = func.call @t_expect_eq(%acc, %got, %want, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a1 : i64
    }
    // Fewer cards shown: next and previous wrap among them, down stops
    // at the last.
    %c5 = arith.constant 5 : i64
    %f1 = llvm.call @monitor_focus_next(%c1, %c4, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %f2 = llvm.call @monitor_focus_next(%c0, %c5, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %f3 = llvm.call @monitor_focus_next(%c1, %c3, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %f4 = llvm.call @monitor_focus_next(%c0, %c3, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 201 : i64
    %k2 = arith.constant 202 : i64
    %k3 = arith.constant 203 : i64
    %k4 = arith.constant 204 : i64
    %e1 = func.call @t_expect_eq(%e, %f1, %c0, %k1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %f2, %c1, %k2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %f3, %c1, %k3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %f4, %c2, %k4) : (i64, i64, i64, i64) -> i64
    return %e4 : i64
  }

  //===-- the fixed data source ----------------------------------------------===//

  // 240 rows: time, CPU permille, rx, tx bytes/s, memory used, each
  // column `max` long.
  func.func private @fx_history(%out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n0 = arith.constant 240 : i64
    %n = arith.minsi %n0, %max : i64
    %sec = arith.constant 1000000000 : i64
    %k37 = arith.constant 37 : i64
    %k400 = arith.constant 400 : i64
    %k300 = arith.constant 300 : i64
    %k1013 = arith.constant 1013 : i64
    %k50000 = arith.constant 50000 : i64
    %k211 = arith.constant 211 : i64
    %k9000 = arith.constant 9000 : i64
    %mb = arith.constant 1048576 : i64
    %base = arith.constant 419430400 : i64
    %c48 = arith.constant 48 : i64
    %fp = llvm.mlir.addressof @fx : !llvm.ptr
    func.call @add(%fp, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = arith.muli %i, %sec : i64
      %q0 = arith.muli %i, %k37 : i64
      %q1 = arith.remui %q0, %k400 : i64
      %cpu = arith.addi %q1, %k300 : i64
      %r0 = arith.muli %i, %k1013 : i64
      %rx = arith.remui %r0, %k50000 : i64
      %t0 = arith.muli %i, %k211 : i64
      %tx = arith.remui %t0, %k9000 : i64
      %mm0 = arith.remui %i, %c48 : i64
      %mm = arith.muli %mm0, %mb : i64
      %mem = arith.addi %base, %mm : i64
      %o1 = arith.muli %max, %c1 : i64
      %o2 = arith.muli %max, %c2 : i64
      %o3 = arith.muli %max, %c3 : i64
      %o4 = arith.muli %max, %c4 : i64
      %p0 = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %i1 = arith.addi %o1, %i : i64
      %i2 = arith.addi %o2, %i : i64
      %i3 = arith.addi %o3, %i : i64
      %i4 = arith.addi %o4, %i : i64
      %p1 = llvm.getelementptr %out[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %out[%i3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p4 = llvm.getelementptr %out[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %t, %p0 : i64, !llvm.ptr
      llvm.store %cpu, %p1 : i64, !llvm.ptr
      llvm.store %rx, %p2 : i64, !llvm.ptr
      llvm.store %tx, %p3 : i64, !llvm.ptr
      llvm.store %mem, %p4 : i64, !llvm.ptr
    }
    return %n : i64
  }

  func.func private @fx_snapshot(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %t = arith.constant 3723000000000 : i64
    %mt = arith.constant 1073741824 : i64
    %st = arith.constant 67108864 : i64
    %su = arith.constant 25165824 : i64
    layout.store %t, %out, @sysstat_snap::@t_ns : i64, !llvm.ptr
    layout.store %c4, %out, @sysstat_snap::@ncpu : i64, !llvm.ptr
    layout.store %mt, %out, @sysstat_snap::@mem_total : i64, !llvm.ptr
    layout.store %st, %out, @sysstat_snap::@store_total : i64, !llvm.ptr
    layout.store %su, %out, @sysstat_snap::@store_used : i64, !llvm.ptr
    layout.store %c1, %out, @sysstat_snap::@seq : i64, !llvm.ptr
    return %c0 : i64
  }
  func.func private @fx_subscribe(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp = llvm.mlir.addressof @fx : !llvm.ptr
    %pf = llvm.getelementptr %fp[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %pc = llvm.getelementptr %fp[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fn, %pf atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %ctx, %pc atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    func.call @add(%fp, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }
  // One live sample through the held subscription: rx and tx bytes/s.
  func.func private @fx_deliver(%rx: i64, %tx: i64) {
    %fp = llvm.mlir.addressof @fx : !llvm.ptr
    %pf = llvm.getelementptr %fp[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %pc = llvm.getelementptr %fp[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %fn = llvm.load %pf atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %ctx = llvm.load %pc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @sysstat_snap
    %snap = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %zi = arith.constant 0 : i8
    %ms = llvm.call @memset(%snap, %zi, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %r = func.call @fx_snapshot(%snap) : (!llvm.ptr) -> i64
    layout.store %rx, %snap, @sysstat_snap::@rx_bps : i64, !llvm.ptr
    layout.store %tx, %snap, @sysstat_snap::@tx_bps : i64, !llvm.ptr
    llvm.call %fn(%ctx, %snap) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  func.func private @fx_unsubscribe(%h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %fp = llvm.mlir.addressof @fx : !llvm.ptr
    func.call @add(%fp, %c0, %m1) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  //===-- the desktop case -----------------------------------------------------===//

  func.func private @code(%name: !llvm.ptr, %len: i64) -> i64 {
    %c = llvm.call @ui_key_lookup(%name, %len) : (!llvm.ptr, i64) -> i64
    return %c : i64
  }
  // Super + key (by code), as the seat's keyboard 0.
  func.func private @super_tap(%code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %ns = llvm.mlir.addressof @n_super : !llvm.ptr
    %sup = func.call @code(%ns, %c7) : (!llvm.ptr, i64) -> i64
    %a = llvm.call @ui_key(%c0, %sup, %c1) : (i64, i64, i64) -> i64
    %b = llvm.call @ui_key(%c0, %code, %c1) : (i64, i64, i64) -> i64
    %d = llvm.call @ui_key(%c0, %code, %c0) : (i64, i64, i64) -> i64
    %e = llvm.call @ui_key(%c0, %sup, %c0) : (i64, i64, i64) -> i64
    return
  }
  // monitor_stat(key) == v within 10 s (10 ms polls).
  func.func private @wait_stat(%key: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %s = llvm.call @monitor_stat(%key) : (i64) -> i64
      %ne = arith.cmpi ne, %s, %v : i64
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %ne, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // monitor_stat(key) > v within 10 s (10 ms polls).
  func.func private @wait_more(%key: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %s = llvm.call @monitor_stat(%key) : (i64) -> i64
      %le = arith.cmpi sle, %s, %v : i64
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %le, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // The newest view's network text ("rx ..."): its layout's text and
  // length, or (null, 0).
  func.func private @net_text() -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rxs = llvm.mlir.addressof @s_rx : !llvm.ptr
    %sf = llvm.call @monitor_surface() : () -> !llvm.ptr
    %sc = layout.load %sf, @surf::@scene : !llvm.ptr -> !llvm.ptr
    %n = layout.load %sc, @scene::@count : !llvm.ptr -> i64
    %r:2 = scf.for %id = %c0 to %n step %c1 iter_args(%p = %z, %l = %c0) -> (!llvm.ptr, i64) : i64 {
      %tl = llvm.call @scene_text_layout(%sc, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %is = llvm.icmp "ne" %tl, %z : !llvm.ptr
      %v:2 = scf.if %is -> (!llvm.ptr, i64) {
        %t = layout.load %tl, @text_layout::@text : !llvm.ptr -> !llvm.ptr
        %tn = layout.load %tl, @text_layout::@len : !llvm.ptr -> i64
        %long = arith.cmpi sge, %tn, %c3 : i64
        %m:2 = scf.if %long -> (!llvm.ptr, i64) {
          %eq = func.call @t_memeq(%t, %rxs, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %pp = arith.select %eq, %t, %p : !llvm.ptr
          %ll = arith.select %eq, %tn, %l : i64
          scf.yield %pp, %ll : !llvm.ptr, i64
        } else {
          scf.yield %p, %l : !llvm.ptr, i64
        }
        scf.yield %m#0, %m#1 : !llvm.ptr, i64
      } else {
        scf.yield %p, %l : !llvm.ptr, i64
      }
      scf.yield %v#0, %v#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // The monitor's window shown at full opacity without motion, its newest
  // view adopted and committed (within 10 s).
  func.func private @wait_settled() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %full = arith.constant 255 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %sf = llvm.call @monitor_surface() : () -> !llvm.ptr
      %has = llvm.icmp "ne" %sf, %z : !llvm.ptr
      %ok = scf.if %has -> (i1) {
        %r = llvm.call @compositor_layer_state(%sf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        %shown = arith.cmpi eq, %r, %c0 : i64
        %po = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
        %pa = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
        %op = llvm.load %po : !llvm.ptr -> i64
        %an = llvm.load %pa : !llvm.ptr -> i64
        %o1 = arith.cmpi eq, %op, %full : i64
        %o2 = arith.cmpi eq, %an, %c0 : i64
        %o12 = arith.andi %o1, %o2 : i1
        %r2 = arith.andi %shown, %o12 : i1
        scf.yield %r2 : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %t = arith.constant true
      %not = arith.xori %ok, %t : i1
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %not, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }

  func.func @test_monitor_input() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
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
    %m1 = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %hold = arith.constant 3000000000 : i64
    %settle = arith.constant 300000000 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^skip
  ^skip:
    %msg = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%msg) : (!llvm.ptr) -> i64
    return %sk : i64
  ^start:
    %r0 = llvm.call @compositor_start() : () -> i64
    %d0 = llvm.call @desktop_boot() : () -> i64
    %mr = llvm.call @monitor_start() : () -> i64
    %a0 = arith.cmpi eq, %r0, %c0 : i64
    %a1 = arith.cmpi eq, %r0, %ebusy : i64
    %b0 = arith.cmpi eq, %d0, %c0 : i64
    %b1 = arith.cmpi eq, %d0, %ebusy : i64
    %m0 = arith.cmpi eq, %mr, %c0 : i64
    %mb = arith.cmpi eq, %mr, %ebusy : i64
    %ka = arith.ori %a0, %a1 : i1
    %kb = arith.ori %b0, %b1 : i1
    %km = arith.ori %m0, %mb : i1
    %kab = arith.andi %ka, %kb : i1
    %up = arith.andi %kab, %km : i1
    %e0 = func.call @t_expect(%c0, %up, %c1) : (i64, i1, i64) -> i64
    // The fixed source.
    %src = llvm.mlir.addressof @src : !llvm.ptr
    %fh = work.fn_addr @fx_history
    %fs = work.fn_addr @fx_snapshot
    %fsub = work.fn_addr @fx_subscribe
    %fun = work.fn_addr @fx_unsubscribe
    layout.store %fh, %src, @mon_src::@history : !llvm.ptr, !llvm.ptr
    layout.store %fs, %src, @mon_src::@snapshot : !llvm.ptr, !llvm.ptr
    layout.store %fsub, %src, @mon_src::@subscribe : !llvm.ptr, !llvm.ptr
    layout.store %fun, %src, @mon_src::@unsubscribe : !llvm.ptr, !llvm.ptr
    %rs = llvm.call @monitor_source(%src) : (!llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%e0, %rs, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Super + M over QMP: the window opens, subscribed, settled.
    %keys = llvm.mlir.addressof @msg_keys : !llvm.ptr
    llvm.call @puts(%keys) : (!llvm.ptr) -> ()
    %kwin = layout.constant @MON_ST_WIN
    %kvis = layout.constant @MON_ST_VISIBLE
    %ksub = layout.constant @MON_ST_SUBSCRIBED
    %kfoc = layout.constant @MON_ST_FOCUS
    %w1 = func.call @wait_stat(%ksub, %c1) : (i64, i64) -> i1
    %e2 = func.call @t_expect(%e1, %w1, %c3) : (i64, i1, i64) -> i64
    %fp = llvm.mlir.addressof @fx : !llvm.ptr
    %subs = func.call @ld(%fp, %c0) : (!llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %subs, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %st1 = func.call @wait_settled() : () -> i1
    %e4 = func.call @t_expect(%e3, %st1, %c5) : (i64, i1, i64) -> i64
    %win = llvm.call @monitor_stat(%kwin) : (i64) -> i64
    %sl0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %tag = llvm.mlir.addressof @tag : !llvm.ptr
    %rr = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %rr, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %sl1 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %held = llvm.mlir.addressof @msg_held : !llvm.ptr
    llvm.call @puts(%held) : (!llvm.ptr) -> ()
    %sl2 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    // One live sample: the network text shows it (copied out: a later
    // scene_set_text frees the layout's bytes).
    %kcm = layout.constant @MON_ST_COMMITS
    %ksm = layout.constant @MON_ST_SAMPLES
    %c48 = arith.constant 48 : i64
    %seen = llvm.alloca %c48 x i8 : (i64) -> !llvm.ptr
    %cm0 = llvm.call @monitor_stat(%kcm) : (i64) -> i64
    %rx = arith.constant 7000000 : i64
    %tx = arith.constant 3000 : i64
    func.call @fx_deliver(%rx, %tx) : (i64, i64) -> ()
    %ws1 = func.call @wait_stat(%ksm, %c1) : (i64, i64) -> i1
    %wc1 = func.call @wait_more(%kcm, %cm0) : (i64, i64) -> i1
    %nt1:2 = func.call @net_text() : () -> (!llvm.ptr, i64)
    %nl1 = arith.minsi %nt1#1, %c48 : i64
    %cp = llvm.call @memcpy(%seen, %nt1#0, %nl1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %has1 = arith.cmpi sgt, %nt1#1, %c0 : i64
    %ok1a = arith.andi %ws1, %wc1 : i1
    %ok1 = arith.andi %ok1a, %has1 : i1
    %k13 = arith.constant 13 : i64
    %e5a = func.call @t_expect(%e5, %ok1, %k13) : (i64, i1, i64) -> i64
    // Tab: the next card.  The wake has no new live row: the network
    // text still shows the sample, not the newest history row.
    %cm1 = llvm.call @monitor_stat(%kcm) : (i64) -> i64
    %ntab = llvm.mlir.addressof @n_tab : !llvm.ptr
    %tab = func.call @code(%ntab, %c3) : (!llvm.ptr, i64) -> i64
    %t1 = llvm.call @ui_key(%c0, %tab, %c1) : (i64, i64, i64) -> i64
    %t2 = llvm.call @ui_key(%c0, %tab, %c0) : (i64, i64, i64) -> i64
    %w2 = func.call @wait_stat(%kfoc, %c1) : (i64, i64) -> i1
    %e6a = func.call @t_expect(%e5a, %w2, %c7) : (i64, i1, i64) -> i64
    %wc2 = func.call @wait_more(%kcm, %cm1) : (i64, i64) -> i1
    %nt2:2 = func.call @net_text() : () -> (!llvm.ptr, i64)
    %same_n = arith.cmpi eq, %nt2#1, %nt1#1 : i64
    %same = scf.if %same_n -> (i1) {
      %eq = func.call @t_memeq(%nt2#0, %seen, %nl1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %ok2 = arith.andi %wc2, %same : i1
    %k14 = arith.constant 14 : i64
    %e6 = func.call @t_expect(%e6a, %ok2, %k14) : (i64, i1, i64) -> i64
    // Super + 2: hidden, unsubscribed; Super + 1: shown, the history
    // loaded again, subscribed.
    %n2 = llvm.mlir.addressof @n_2 : !llvm.ptr
    %n1 = llvm.mlir.addressof @n_1 : !llvm.ptr
    %k2 = func.call @code(%n2, %c1) : (!llvm.ptr, i64) -> i64
    %k1 = func.call @code(%n1, %c1) : (!llvm.ptr, i64) -> i64
    %loads0 = func.call @ld(%fp, %c1) : (!llvm.ptr, i64) -> i64
    func.call @super_tap(%k2) : (i64) -> ()
    %w3 = func.call @wait_stat(%ksub, %c0) : (i64, i64) -> i1
    %v0 = llvm.call @monitor_stat(%kvis) : (i64) -> i64
    %h0 = arith.cmpi eq, %v0, %c0 : i64
    %w3h = arith.andi %w3, %h0 : i1
    %e7 = func.call @t_expect(%e6, %w3h, %c8) : (i64, i1, i64) -> i64
    func.call @super_tap(%k1) : (i64) -> ()
    %w4 = func.call @wait_stat(%ksub, %c1) : (i64, i64) -> i1
    %loads1 = func.call @ld(%fp, %c1) : (!llvm.ptr, i64) -> i64
    %more = arith.cmpi sgt, %loads1, %loads0 : i64
    %w4l = arith.andi %w4, %more : i1
    %e8 = func.call @t_expect(%e7, %w4l, %c9) : (i64, i1, i64) -> i64
    // Super + M again focuses the same window.
    %nm = llvm.mlir.addressof @n_m : !llvm.ptr
    %kmc = func.call @code(%nm, %c1) : (!llvm.ptr, i64) -> i64
    func.call @super_tap(%kmc) : (i64) -> ()
    %sl3 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %win2 = llvm.call @monitor_stat(%kwin) : (i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %win2, %win, %c10) : (i64, i64, i64, i64) -> i64
    // Closed: no window, no subscription.
    %cr = llvm.call @desk_window_close(%win) : (i64) -> i64
    %w5 = func.call @wait_stat(%kwin, %m1) : (i64, i64) -> i1
    %w6 = func.call @wait_stat(%ksub, %c0) : (i64, i64) -> i1
    %w56 = arith.andi %w5, %w6 : i1
    %e10 = func.call @t_expect(%e9, %w56, %c11) : (i64, i1, i64) -> i64
    %subs2 = func.call @ld(%fp, %c0) : (!llvm.ptr, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %subs2, %c0, %c12) : (i64, i64, i64, i64) -> i64
    return %e11 : i64
  }
}
