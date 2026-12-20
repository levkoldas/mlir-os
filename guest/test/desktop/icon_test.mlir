// SVG path data (desktop/icon.mlir svg_path_parse) against reference
// paths: every command absolute and relative, implicit repetition, the
// number and flag grammar, S / T reflection, the moveto after Z, the
// affine map, and arcs (quarter, large-arc with both sweeps, radii scaled
// up, zero and negative radii, x-axis rotation, flags without separators,
// identical endpoints) whose expected cubics come from an independent
// angle-based form of the SVG 2 implementation notes (atan2 centre
// angles, pieces of at most 90 degrees, k = 4/3 tan(theta / 4)); syntax
// errors keep the segments before them.  Then the icon set and cache
// (icon_path, icon_add): every embedded icon parses, hits return the
// cached path, size and stroke parity key separate entries (the half
// pixel hint), the least recently used entry is replaced, bad arguments.
module {
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @svg_path_parse(!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
  llvm.func @icon_path(!llvm.ptr, i64, i64, f64, !llvm.ptr) -> i64
  llvm.func @icon_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @d_lines("M10 20L30 40H50V60Z\00")
  llvm.mlir.global internal constant @w_lines(dense<[0.0, 10.0, 20.0, 1.0, 30.0, 40.0, 1.0, 50.0, 40.0, 1.0, 50.0, 60.0, 4.0]> : tensor<13xf32>) : !llvm.array<13 x f32>
  llvm.mlir.global internal constant @d_rel("m10 20 5 5h5v5zl1 1\00")
  llvm.mlir.global internal constant @w_rel(dense<[0.0, 10.0, 20.0, 1.0, 15.0, 25.0, 1.0, 20.0, 25.0, 1.0, 20.0, 30.0, 4.0, 0.0, 10.0, 20.0, 1.0, 11.0, 21.0]> : tensor<19xf32>) : !llvm.array<19 x f32>
  llvm.mlir.global internal constant @d_nums("M.5.5L1e1-2E0,3-4\00")
  llvm.mlir.global internal constant @w_nums(dense<[0.0, 0.5, 0.5, 1.0, 10.0, -2.0, 1.0, 3.0, -4.0]> : tensor<9xf32>) : !llvm.array<9 x f32>
  llvm.mlir.global internal constant @d_curves("M0 0C10 0 20 10 20 20S30 40 40 40Q50 40 50 50T60 60t10 0\00")
  llvm.mlir.global internal constant @w_curves(dense<[0.0, 0.0, 0.0, 3.0, 10.0, 0.0, 20.0, 10.0, 20.0, 20.0, 3.0, 20.0, 30.0, 30.0, 40.0, 40.0, 40.0, 2.0, 50.0, 40.0, 50.0, 50.0, 2.0, 50.0, 60.0, 60.0, 60.0, 2.0, 70.0, 60.0, 70.0, 60.0]> : tensor<32xf32>) : !llvm.array<32 x f32>
  llvm.mlir.global internal constant @d_s_plain("M0 0L10 0S20 10 30 0\00")
  llvm.mlir.global internal constant @w_s_plain(dense<[0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 3.0, 10.0, 0.0, 20.0, 10.0, 30.0, 0.0]> : tensor<13xf32>) : !llvm.array<13 x f32>
  llvm.mlir.global internal constant @d_t_plain("M0 0T10 10\00")
  llvm.mlir.global internal constant @w_t_plain(dense<[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 10.0, 10.0]> : tensor<8xf32>) : !llvm.array<8 x f32>
  llvm.mlir.global internal constant @d_scaled("M1 2L3 4\00")
  llvm.mlir.global internal constant @w_scaled(dense<[0.0, 2.5, 5.0, 1.0, 6.5, 9.0]> : tensor<6xf32>) : !llvm.array<6 x f32>
  llvm.mlir.global internal constant @d_wsp("  M 1 , 2  L 3 4  \00")
  llvm.mlir.global internal constant @w_wsp(dense<[0.0, 1.0, 2.0, 1.0, 3.0, 4.0]> : tensor<6xf32>) : !llvm.array<6 x f32>
  llvm.mlir.global internal constant @d_comma("M1 2,3 4\00")
  llvm.mlir.global internal constant @w_comma(dense<[0.0, 1.0, 2.0, 1.0, 3.0, 4.0]> : tensor<6xf32>) : !llvm.array<6 x f32>
  llvm.mlir.global internal constant @d_arc_quarter("M0 0A10 10 0 0 1 10 10\00")
  llvm.mlir.global internal constant @w_arc_quarter(dense<[0.0, 0.0, 0.0, 3.0, 5.522847, 0.0, 10.0, 4.477153, 10.0, 10.0]> : tensor<10xf32>) : !llvm.array<10 x f32>
  llvm.mlir.global internal constant @d_arc_large("M0 0A10 10 0 1 1 10 10\00")
  llvm.mlir.global internal constant @w_arc_large(dense<[0.0, 0.0, 0.0, 3.0, 0.0, -5.522847, 4.477153, -10.0, 10.0, -10.0, 3.0, 15.52285, -10.0, 20.0, -5.522847, 20.0, 0.0, 3.0, 20.0, 5.522847, 15.52285, 10.0, 10.0, 10.0]> : tensor<24xf32>) : !llvm.array<24 x f32>
  llvm.mlir.global internal constant @d_arc_large_ccw("M0 0A10 10 0 1 0 10 10\00")
  llvm.mlir.global internal constant @w_arc_large_ccw(dense<[0.0, 0.0, 0.0, 3.0, -5.522847, 0.0, -10.0, 4.477153, -10.0, 10.0, 3.0, -10.0, 15.52285, -5.522847, 20.0, 0.0, 20.0, 3.0, 5.522847, 20.0, 10.0, 15.52285, 10.0, 10.0]> : tensor<24xf32>) : !llvm.array<24 x f32>
  llvm.mlir.global internal constant @d_arc_small_r("M0 0A1 1 0 0 1 10 0\00")
  llvm.mlir.global internal constant @w_arc_small_r(dense<[0.0, 0.0, 0.0, 3.0, 0.0, -2.761424, 2.238576, -5.0, 5.0, -5.0, 3.0, 7.761424, -5.0, 10.0, -2.761424, 10.0, 0.0]> : tensor<17xf32>) : !llvm.array<17 x f32>
  llvm.mlir.global internal constant @d_arc_zero_r("M0 0A0 5 0 0 1 10 0\00")
  llvm.mlir.global internal constant @w_arc_zero_r(dense<[0.0, 0.0, 0.0, 1.0, 10.0, 0.0]> : tensor<6xf32>) : !llvm.array<6 x f32>
  llvm.mlir.global internal constant @d_arc_rotated("M0 0A20 10 30 0 1 15 15\00")
  llvm.mlir.global internal constant @w_arc_rotated(dense<[0.0, 0.0, 0.0, 3.0, 7.612329, 3.764137, 13.63906, 9.790864, 15.0, 15.0]> : tensor<10xf32>) : !llvm.array<10 x f32>
  llvm.mlir.global internal constant @d_arc_neg_r("M0 0a-10 -10 0 0 1 10 10\00")
  llvm.mlir.global internal constant @w_arc_neg_r(dense<[0.0, 0.0, 0.0, 3.0, 5.522847, 0.0, 10.0, 4.477153, 10.0, 10.0]> : tensor<10xf32>) : !llvm.array<10 x f32>
  llvm.mlir.global internal constant @d_arc_flags("M0 0a10 10 0 0010 10\00")
  llvm.mlir.global internal constant @w_arc_flags(dense<[0.0, 0.0, 0.0, 3.0, 0.0, 5.522847, 4.477153, 10.0, 10.0, 10.0]> : tensor<10xf32>) : !llvm.array<10 x f32>
  llvm.mlir.global internal constant @d_arc_same("M5 5A3 3 0 0 1 5 5\00")
  llvm.mlir.global internal constant @w_arc_same(dense<[0.0, 5.0, 5.0]> : tensor<3xf32>) : !llvm.array<3 x f32>

  llvm.mlir.global internal constant @e_no_move("L1 1\00")
  llvm.mlir.global internal constant @e_short("M1\00")
  llvm.mlir.global internal constant @e_letter("M1 2 X3\00")
  llvm.mlir.global internal constant @e_flag("M0 0A1 1 0 2 1 3 3\00")
  llvm.mlir.global internal constant @e_comma("M1,2,\00")
  llvm.mlir.global internal constant @e_exp("M1 2e\00")
  llvm.mlir.global internal constant @e_empty("\00")
  llvm.mlir.global internal constant @e_blank("  \00")

  // Every icon name of desktop/icon.mlir, NUL separated, "" last.
  llvm.mlir.global internal constant @names("activity\00alert\00arrow-down\00arrow-up\00bell\00bell-off\00check\00chevron-down\00chevron-left\00chevron-right\00chevron-up\00clock\00close\00cpu\00image\00info\00lock\00memory\00monitor\00moon\00network\00network-off\00plug\00power\00prompt\00search\00settings\00store\00sun\00unlock\00volume\00volume-1\00volume-2\00volume-mute\00workspaces\00\00")
  llvm.mlir.global internal constant @n_prompt("prompt")
  llvm.mlir.global internal constant @n_check("check")
  llvm.mlir.global internal constant @n_nope("prompts")
  llvm.mlir.global internal constant @n_cpu("cpu")
  llvm.mlir.global internal constant @n_memory("memory")
  llvm.mlir.global internal constant @n_network("network")

  // p's words equal want[0, n) within 1e-3.
  func.func private @words_eq(%p: !llvm.ptr, %want: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tol = arith.constant 1.0e-3 : f32
    %true = arith.constant true
    %pn = layout.load %p, @path::@n : !llvm.ptr -> i64
    %same = arith.cmpi eq, %pn, %n : i64
    %r = scf.if %same -> (i1) {
      %w = layout.load %p, @path::@words : !llvm.ptr -> !llvm.ptr
      %ok = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
        %gp = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %wp = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %g = llvm.load %gp : !llvm.ptr -> f32
        %x = llvm.load %wp : !llvm.ptr -> f32
        %d = arith.subf %g, %x : f32
        %ad = math.absf %d : f32
        %close = arith.cmpf ole, %ad, %tol : f32
        %a = arith.andi %acc, %close : i1
        scf.yield %a : i1
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func private @parse_case(%acc: i64, %d: !llvm.ptr, %want: !llvm.ptr, %n: i64, %s: f64, %ox: f64, %oy: f64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %len = llvm.call @strlen(%d) : (!llvm.ptr) -> i64
    %r = llvm.call @svg_path_parse(%p, %d, %len, %s, %ox, %oy) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %eq = func.call @words_eq(%p, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %both = arith.andi %ok, %eq : i1
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    %a = func.call @t_expect(%acc, %both, %code) : (i64, i1, i64) -> i64
    return %a : i64
  }

  // Parsing d returns want and leaves n words in the path.
  func.func private @err_case(%acc: i64, %d: !llvm.ptr, %want: i64, %n: i64, %code: i64) -> i64 {
    %f1 = arith.constant 1.0 : f64
    %f0 = arith.constant 0.0 : f64
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %len = llvm.call @strlen(%d) : (!llvm.ptr) -> i64
    %r = llvm.call @svg_path_parse(%p, %d, %len, %f1, %f0, %f0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    %pn = layout.load %p, @path::@n : !llvm.ptr -> i64
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    %a = func.call @t_expect_eq(%acc, %r, %want, %code) : (i64, i64, i64, i64) -> i64
    %b = func.call @t_expect_eq(%a, %pn, %n, %code) : (i64, i64, i64, i64) -> i64
    return %b : i64
  }

  func.func @test_icon_svg_commands() -> i64 attributes {test.pure} {
    %a0 = arith.constant 0 : i64
    %d0 = llvm.mlir.addressof @d_lines : !llvm.ptr
    %w0 = llvm.mlir.addressof @w_lines : !llvm.ptr
    %n0 = arith.constant 13 : i64
    %k0 = arith.constant 1 : i64
    %s0 = arith.constant 1.0 : f64
    %x0 = arith.constant 0.0 : f64
    %y0 = arith.constant 0.0 : f64
    %a1 = func.call @parse_case(%a0, %d0, %w0, %n0, %s0, %x0, %y0, %k0) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d1 = llvm.mlir.addressof @d_rel : !llvm.ptr
    %w1 = llvm.mlir.addressof @w_rel : !llvm.ptr
    %n1 = arith.constant 19 : i64
    %k1 = arith.constant 2 : i64
    %s1 = arith.constant 1.0 : f64
    %x1 = arith.constant 0.0 : f64
    %y1 = arith.constant 0.0 : f64
    %a2 = func.call @parse_case(%a1, %d1, %w1, %n1, %s1, %x1, %y1, %k1) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d2 = llvm.mlir.addressof @d_nums : !llvm.ptr
    %w2 = llvm.mlir.addressof @w_nums : !llvm.ptr
    %n2 = arith.constant 9 : i64
    %k2 = arith.constant 3 : i64
    %s2 = arith.constant 1.0 : f64
    %x2 = arith.constant 0.0 : f64
    %y2 = arith.constant 0.0 : f64
    %a3 = func.call @parse_case(%a2, %d2, %w2, %n2, %s2, %x2, %y2, %k2) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d3 = llvm.mlir.addressof @d_curves : !llvm.ptr
    %w3 = llvm.mlir.addressof @w_curves : !llvm.ptr
    %n3 = arith.constant 32 : i64
    %k3 = arith.constant 4 : i64
    %s3 = arith.constant 1.0 : f64
    %x3 = arith.constant 0.0 : f64
    %y3 = arith.constant 0.0 : f64
    %a4 = func.call @parse_case(%a3, %d3, %w3, %n3, %s3, %x3, %y3, %k3) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d4 = llvm.mlir.addressof @d_s_plain : !llvm.ptr
    %w4 = llvm.mlir.addressof @w_s_plain : !llvm.ptr
    %n4 = arith.constant 13 : i64
    %k4 = arith.constant 5 : i64
    %s4 = arith.constant 1.0 : f64
    %x4 = arith.constant 0.0 : f64
    %y4 = arith.constant 0.0 : f64
    %a5 = func.call @parse_case(%a4, %d4, %w4, %n4, %s4, %x4, %y4, %k4) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d5 = llvm.mlir.addressof @d_t_plain : !llvm.ptr
    %w5 = llvm.mlir.addressof @w_t_plain : !llvm.ptr
    %n5 = arith.constant 8 : i64
    %k5 = arith.constant 6 : i64
    %s5 = arith.constant 1.0 : f64
    %x5 = arith.constant 0.0 : f64
    %y5 = arith.constant 0.0 : f64
    %a6 = func.call @parse_case(%a5, %d5, %w5, %n5, %s5, %x5, %y5, %k5) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d6 = llvm.mlir.addressof @d_scaled : !llvm.ptr
    %w6 = llvm.mlir.addressof @w_scaled : !llvm.ptr
    %n6 = arith.constant 6 : i64
    %k6 = arith.constant 7 : i64
    %s6 = arith.constant 2.0 : f64
    %x6 = arith.constant 0.5 : f64
    %y6 = arith.constant 1.0 : f64
    %a7 = func.call @parse_case(%a6, %d6, %w6, %n6, %s6, %x6, %y6, %k6) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d7 = llvm.mlir.addressof @d_wsp : !llvm.ptr
    %w7 = llvm.mlir.addressof @w_wsp : !llvm.ptr
    %n7 = arith.constant 6 : i64
    %k7 = arith.constant 8 : i64
    %s7 = arith.constant 1.0 : f64
    %x7 = arith.constant 0.0 : f64
    %y7 = arith.constant 0.0 : f64
    %a8 = func.call @parse_case(%a7, %d7, %w7, %n7, %s7, %x7, %y7, %k7) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d8 = llvm.mlir.addressof @d_comma : !llvm.ptr
    %w8 = llvm.mlir.addressof @w_comma : !llvm.ptr
    %n8 = arith.constant 6 : i64
    %k8 = arith.constant 9 : i64
    %s8 = arith.constant 1.0 : f64
    %x8 = arith.constant 0.0 : f64
    %y8 = arith.constant 0.0 : f64
    %a9 = func.call @parse_case(%a8, %d8, %w8, %n8, %s8, %x8, %y8, %k8) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    return %a9 : i64
  }

  func.func @test_icon_svg_arcs() -> i64 attributes {test.pure} {
    %a0 = arith.constant 0 : i64
    %d0 = llvm.mlir.addressof @d_arc_quarter : !llvm.ptr
    %w0 = llvm.mlir.addressof @w_arc_quarter : !llvm.ptr
    %n0 = arith.constant 10 : i64
    %k0 = arith.constant 1 : i64
    %s0 = arith.constant 1.0 : f64
    %x0 = arith.constant 0.0 : f64
    %y0 = arith.constant 0.0 : f64
    %a1 = func.call @parse_case(%a0, %d0, %w0, %n0, %s0, %x0, %y0, %k0) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d1 = llvm.mlir.addressof @d_arc_large : !llvm.ptr
    %w1 = llvm.mlir.addressof @w_arc_large : !llvm.ptr
    %n1 = arith.constant 24 : i64
    %k1 = arith.constant 2 : i64
    %s1 = arith.constant 1.0 : f64
    %x1 = arith.constant 0.0 : f64
    %y1 = arith.constant 0.0 : f64
    %a2 = func.call @parse_case(%a1, %d1, %w1, %n1, %s1, %x1, %y1, %k1) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d2 = llvm.mlir.addressof @d_arc_large_ccw : !llvm.ptr
    %w2 = llvm.mlir.addressof @w_arc_large_ccw : !llvm.ptr
    %n2 = arith.constant 24 : i64
    %k2 = arith.constant 3 : i64
    %s2 = arith.constant 1.0 : f64
    %x2 = arith.constant 0.0 : f64
    %y2 = arith.constant 0.0 : f64
    %a3 = func.call @parse_case(%a2, %d2, %w2, %n2, %s2, %x2, %y2, %k2) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d3 = llvm.mlir.addressof @d_arc_small_r : !llvm.ptr
    %w3 = llvm.mlir.addressof @w_arc_small_r : !llvm.ptr
    %n3 = arith.constant 17 : i64
    %k3 = arith.constant 4 : i64
    %s3 = arith.constant 1.0 : f64
    %x3 = arith.constant 0.0 : f64
    %y3 = arith.constant 0.0 : f64
    %a4 = func.call @parse_case(%a3, %d3, %w3, %n3, %s3, %x3, %y3, %k3) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d4 = llvm.mlir.addressof @d_arc_zero_r : !llvm.ptr
    %w4 = llvm.mlir.addressof @w_arc_zero_r : !llvm.ptr
    %n4 = arith.constant 6 : i64
    %k4 = arith.constant 5 : i64
    %s4 = arith.constant 1.0 : f64
    %x4 = arith.constant 0.0 : f64
    %y4 = arith.constant 0.0 : f64
    %a5 = func.call @parse_case(%a4, %d4, %w4, %n4, %s4, %x4, %y4, %k4) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d5 = llvm.mlir.addressof @d_arc_rotated : !llvm.ptr
    %w5 = llvm.mlir.addressof @w_arc_rotated : !llvm.ptr
    %n5 = arith.constant 10 : i64
    %k5 = arith.constant 6 : i64
    %s5 = arith.constant 1.0 : f64
    %x5 = arith.constant 0.0 : f64
    %y5 = arith.constant 0.0 : f64
    %a6 = func.call @parse_case(%a5, %d5, %w5, %n5, %s5, %x5, %y5, %k5) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d6 = llvm.mlir.addressof @d_arc_neg_r : !llvm.ptr
    %w6 = llvm.mlir.addressof @w_arc_neg_r : !llvm.ptr
    %n6 = arith.constant 10 : i64
    %k6 = arith.constant 7 : i64
    %s6 = arith.constant 1.0 : f64
    %x6 = arith.constant 0.0 : f64
    %y6 = arith.constant 0.0 : f64
    %a7 = func.call @parse_case(%a6, %d6, %w6, %n6, %s6, %x6, %y6, %k6) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d7 = llvm.mlir.addressof @d_arc_flags : !llvm.ptr
    %w7 = llvm.mlir.addressof @w_arc_flags : !llvm.ptr
    %n7 = arith.constant 10 : i64
    %k7 = arith.constant 8 : i64
    %s7 = arith.constant 1.0 : f64
    %x7 = arith.constant 0.0 : f64
    %y7 = arith.constant 0.0 : f64
    %a8 = func.call @parse_case(%a7, %d7, %w7, %n7, %s7, %x7, %y7, %k7) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    %d8 = llvm.mlir.addressof @d_arc_same : !llvm.ptr
    %w8 = llvm.mlir.addressof @w_arc_same : !llvm.ptr
    %n8 = arith.constant 3 : i64
    %k8 = arith.constant 9 : i64
    %s8 = arith.constant 1.0 : f64
    %x8 = arith.constant 0.0 : f64
    %y8 = arith.constant 0.0 : f64
    %a9 = func.call @parse_case(%a8, %d8, %w8, %n8, %s8, %x8, %y8, %k8) : (i64, !llvm.ptr, !llvm.ptr, i64, f64, f64, f64, i64) -> i64
    return %a9 : i64
  }

  func.func @test_icon_svg_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %f1 = arith.constant 1.0 : f64
    %f0 = arith.constant 0.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %d1 = llvm.mlir.addressof @e_no_move : !llvm.ptr
    %d2 = llvm.mlir.addressof @e_short : !llvm.ptr
    %d3 = llvm.mlir.addressof @e_letter : !llvm.ptr
    %d4 = llvm.mlir.addressof @e_flag : !llvm.ptr
    %d5 = llvm.mlir.addressof @e_comma : !llvm.ptr
    %d6 = llvm.mlir.addressof @e_exp : !llvm.ptr
    %d7 = llvm.mlir.addressof @e_empty : !llvm.ptr
    %d8 = llvm.mlir.addressof @e_blank : !llvm.ptr
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %a1 = func.call @err_case(%c0, %d1, %einval, %c0, %k1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a2 = func.call @err_case(%a1, %d2, %einval, %c0, %k2) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a3 = func.call @err_case(%a2, %d3, %einval, %c3, %k3) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a4 = func.call @err_case(%a3, %d4, %einval, %c3, %k4) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a5 = func.call @err_case(%a4, %d5, %einval, %c3, %k5) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a6 = func.call @err_case(%a5, %d6, %einval, %c3, %k6) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a7 = func.call @err_case(%a6, %d7, %c0, %c0, %k7) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a8 = func.call @err_case(%a7, %d8, %c0, %c0, %k8) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // A null path, a negative length.
    %r9 = llvm.call @svg_path_parse(%null, %d1, %c3, %f1, %f0, %f0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %r9, %einval, %k9) : (i64, i64, i64, i64) -> i64
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %m1 = arith.constant -1 : i64
    %r10 = llvm.call @svg_path_parse(%p, %d1, %m1, %f1, %f0, %f0) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    %a10 = func.call @t_expect_eq(%a9, %r10, %einval, %k10) : (i64, i64, i64, i64) -> i64
    return %a10 : i64
  }

  // icon_path into a fresh slot: (result, path).
  func.func private @get(%name: !llvm.ptr, %len: i64, %px: i64, %sw: f64) -> (i64, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %slot : !llvm.ptr, !llvm.ptr
    %r = llvm.call @icon_path(%name, %len, %px, %sw, %slot) : (!llvm.ptr, i64, i64, f64, !llvm.ptr) -> i64
    %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    return %r, %p : i64, !llvm.ptr
  }

  // Word i of p's path.
  func.func private @word(%p: !llvm.ptr, %i: i64) -> f32 {
    %w = layout.load %p, @path::@words : !llvm.ptr -> !llvm.ptr
    %q = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %q : !llvm.ptr -> f32
    return %v : f32
  }

  func.func @test_icon_set_parses() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %two = arith.constant 2.0 : f64
    %names = llvm.mlir.addressof @names : !llvm.ptr
    // (offset, failures, icons)
    %r:3 = scf.while (%o = %c0, %bad = %c0, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %np = llvm.getelementptr %names[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %len = llvm.call @strlen(%np) : (!llvm.ptr) -> i64
      %more = arith.cmpi sgt, %len, %c0 : i64
      scf.condition(%more) %o, %bad, %k : i64, i64, i64
    } do {
    ^bb0(%o: i64, %bad: i64, %k: i64):
      %np = llvm.getelementptr %names[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %len = llvm.call @strlen(%np) : (!llvm.ptr) -> i64
      %g:2 = func.call @get(%np, %len, %c24, %two) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
      %ok = arith.cmpi eq, %g#0, %c0 : i64
      %b = scf.if %ok -> (i64) {
        %n = layout.load %g#1, @path::@n : !llvm.ptr -> i64
        llvm.call @path_release(%g#1) : (!llvm.ptr) -> ()
        %empty = arith.cmpi eq, %n, %c0 : i64
        %e = arith.extui %empty : i1 to i64
        scf.yield %e : i64
      } else {
        scf.yield %c1 : i64
      }
      %bad1 = arith.addi %bad, %b : i64
      %o0 = arith.addi %o, %len : i64
      %o1 = arith.addi %o0, %c1 : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %o1, %bad1, %k1 : i64, i64, i64
    }
    %k35 = arith.constant 35 : i64
    %code1 = arith.constant 1 : i64
    %code2 = arith.constant 2 : i64
    %a = func.call @t_expect_eq(%c0, %r#1, %c0, %code1) : (i64, i64, i64, i64) -> i64
    %b = func.call @t_expect_eq(%a, %r#2, %k35, %code2) : (i64, i64, i64, i64) -> i64
    return %b : i64
  }

  func.func @test_icon_cache() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %c100 = arith.constant 100 : i64
    %c101 = arith.constant 101 : i64
    %c165 = arith.constant 165 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %w1 = arith.constant 1.0 : f64
    %w2 = arith.constant 2.0 : f64
    %w4 = arith.constant 4.0 : f64
    %w30 = arith.constant 30.0 : f64
    %wz = arith.constant 0.0 : f64
    %prompt = llvm.mlir.addressof @n_prompt : !llvm.ptr
    %check = llvm.mlir.addressof @n_check : !llvm.ptr
    %nope = llvm.mlir.addressof @n_nope : !llvm.ptr
    // A hit is the same path.
    %g1:2 = func.call @get(%prompt, %c6, %c24, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %g2:2 = func.call @get(%prompt, %c6, %c24, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %a1 = func.call @t_expect_eq(%c0, %g1#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %same = llvm.icmp "eq" %g1#1, %g2#1 : !llvm.ptr
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect(%a1, %same, %k2) : (i64, i1, i64) -> i64
    // "M12 19h8..." at 24 px, stroke 2: (12, 19); stroke 1 (odd): the half
    // pixel hint, (12.5, 19.5); 48 px, stroke 4: (24, 38).
    %g3:2 = func.call @get(%prompt, %c6, %c24, %w1) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %g4:2 = func.call @get(%prompt, %c6, %c48, %w4) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %x1 = func.call @word(%g1#1, %c1) : (!llvm.ptr, i64) -> f32
    %y1 = func.call @word(%g1#1, %k2) : (!llvm.ptr, i64) -> f32
    %x3 = func.call @word(%g3#1, %c1) : (!llvm.ptr, i64) -> f32
    %y3 = func.call @word(%g3#1, %k2) : (!llvm.ptr, i64) -> f32
    %x4 = func.call @word(%g4#1, %c1) : (!llvm.ptr, i64) -> f32
    %y4 = func.call @word(%g4#1, %k2) : (!llvm.ptr, i64) -> f32
    %f12 = arith.constant 12.0 : f32
    %f19 = arith.constant 19.0 : f32
    %f125 = arith.constant 12.5 : f32
    %f195 = arith.constant 19.5 : f32
    %f24 = arith.constant 24.0 : f32
    %f38 = arith.constant 38.0 : f32
    %e1 = arith.cmpf oeq, %x1, %f12 : f32
    %e2 = arith.cmpf oeq, %y1, %f19 : f32
    %e3 = arith.cmpf oeq, %x3, %f125 : f32
    %e4 = arith.cmpf oeq, %y3, %f195 : f32
    %e5 = arith.cmpf oeq, %x4, %f24 : f32
    %e6 = arith.cmpf oeq, %y4, %f38 : f32
    %e12 = arith.andi %e1, %e2 : i1
    %e34 = arith.andi %e3, %e4 : i1
    %e56 = arith.andi %e5, %e6 : i1
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %a3 = func.call @t_expect(%a2, %e12, %k3) : (i64, i1, i64) -> i64
    %a4 = func.call @t_expect(%a3, %e34, %k4) : (i64, i1, i64) -> i64
    %a5 = func.call @t_expect(%a4, %e56, %c5) : (i64, i1, i64) -> i64
    llvm.call @path_release(%g1#1) : (!llvm.ptr) -> ()
    llvm.call @path_release(%g2#1) : (!llvm.ptr) -> ()
    llvm.call @path_release(%g3#1) : (!llvm.ptr) -> ()
    llvm.call @path_release(%g4#1) : (!llvm.ptr) -> ()
    // Errors.
    %b1:2 = func.call @get(%nope, %c7, %c24, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %b2:2 = func.call @get(%prompt, %c5, %c24, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %b3:2 = func.call @get(%prompt, %c6, %c0, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %b4:2 = func.call @get(%prompt, %c6, %c24, %wz) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %b5:2 = func.call @get(%prompt, %c6, %c24, %w30) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %a6 = func.call @t_expect_eq(%a5, %b1#0, %enoent, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %b2#0, %enoent, %c7) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %a8 = func.call @t_expect_eq(%a7, %b3#0, %einval, %k8) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %b4#0, %einval, %k9) : (i64, i64, i64, i64) -> i64
    %a10a = func.call @t_expect_eq(%a9, %b5#0, %einval, %k10) : (i64, i64, i64, i64) -> i64
    // A negative name length is -EINVAL (it was read as a huge memcmp).
    %mneg = arith.constant -6 : i64
    %b6:2 = func.call @get(%prompt, %mneg, %c24, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %a10 = func.call @t_expect_eq(%a10a, %b6#0, %einval, %k10) : (i64, i64, i64, i64) -> i64
    // LRU: "check" at 100 px, kept alive, then 64 other sizes; the cache
    // replaced it, so asking again builds a new path.
    %old:2 = func.call @get(%check, %c5, %c100, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    scf.for %px = %c101 to %c165 step %c1 : i64 {
      %g:2 = func.call @get(%check, %c5, %px, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
      llvm.call @path_release(%g#1) : (!llvm.ptr) -> ()
    }
    %new:2 = func.call @get(%check, %c5, %c100, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %again:2 = func.call @get(%check, %c5, %c100, %w2) : (!llvm.ptr, i64, i64, f64) -> (i64, !llvm.ptr)
    %differ = llvm.icmp "ne" %old#1, %new#1 : !llvm.ptr
    %cached = llvm.icmp "eq" %new#1, %again#1 : !llvm.ptr
    %k11 = arith.constant 11 : i64
    %k12 = arith.constant 12 : i64
    %a11 = func.call @t_expect(%a10, %differ, %k11) : (i64, i1, i64) -> i64
    %a12 = func.call @t_expect(%a11, %cached, %k12) : (i64, i1, i64) -> i64
    llvm.call @path_release(%old#1) : (!llvm.ptr) -> ()
    llvm.call @path_release(%new#1) : (!llvm.ptr) -> ()
    llvm.call @path_release(%again#1) : (!llvm.ptr) -> ()
    return %a12 : i64
  }

  func.func @test_icon_add() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c64 = arith.constant 64 : i64
    %enospc = arith.constant -28 : i64
    %enoent = arith.constant -2 : i64
    %w2 = arith.constant 2.0 : f64
    %ink = arith.constant 4294309367 : i64
    %bg = arith.constant 4280032800 : i64
    %prompt = llvm.mlir.addressof @n_prompt : !llvm.ptr
    %nope = llvm.mlir.addressof @n_nope : !llvm.ptr
    %s = llvm.call @scene_new(%c64, %c64, %c5, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %id = llvm.call @icon_add(%s, %prompt, %c6, %c10, %c20, %c24, %w2, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %id, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %a2 = func.call @t_expect_eq(%a1, %n, %c3, %c2) : (i64, i64, i64, i64) -> i64
    // Kinds: transform push, path, transform pop; the path's bounds lie
    // in the icon's box at (10, 20).
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @scene_cmd
    %p1 = llvm.getelementptr %cmds[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k0 = layout.load %cmds, @scene_cmd::@kind : !llvm.ptr -> i64
    %k1 = layout.load %p1, @scene_cmd::@kind : !llvm.ptr -> i64
    %x0 = layout.load %p1, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %p1, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %p1, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %p1, @scene_cmd::@y1 : !llvm.ptr -> i64
    %k12 = arith.constant 12 : i64
    %k11 = arith.constant 11 : i64
    %a3 = func.call @t_expect_eq(%a2, %k0, %k12, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %k1, %k11, %c4) : (i64, i64, i64, i64) -> i64
    %c34 = arith.constant 34 : i64
    %c44 = arith.constant 44 : i64
    %in0 = arith.cmpi sge, %x0, %c10 : i64
    %in1 = arith.cmpi sge, %y0, %c20 : i64
    %in2 = arith.cmpi sle, %x1, %c34 : i64
    %in3 = arith.cmpi sle, %y1, %c44 : i64
    %i01 = arith.andi %in0, %in1 : i1
    %i23 = arith.andi %in2, %in3 : i1
    %inside = arith.andi %i01, %i23 : i1
    %a5 = func.call @t_expect(%a4, %inside, %c5) : (i64, i1, i64) -> i64
    // Two commands left: no room for another icon; unknown names.
    %r6 = llvm.call @icon_add(%s, %prompt, %c6, %c0, %c0, %c24, %w2, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %enospc, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    %s2 = llvm.call @scene_new(%c64, %c64, %c5, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %c7 = arith.constant 7 : i64
    %r7 = llvm.call @icon_add(%s2, %nope, %c7, %c0, %c0, %c24, %w2, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    %n2 = layout.load %s2, @scene::@count : !llvm.ptr -> i64
    %a7 = func.call @t_expect_eq(%a6, %r7, %enoent, %c7) : (i64, i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %n2, %c0, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @scene_free(%s2) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  // A 128 x 128 scene over opaque black with the cpu, memory and network
  // icons at 32 device pixels and the monitor's stroke (32 / 12) placed
  // across the 64-pixel tile boundaries: cpu across both, memory across
  // the vertical one, network across the horizontal one.
  func.func private @tile_scene() -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c49 = arith.constant 49 : i64
    %c50 = arith.constant 50 : i64
    %c90 = arith.constant 90 : i64
    %c128 = arith.constant 128 : i64
    %black = arith.constant 4278190080 : i64
    %ink = arith.constant 4294309367 : i64
    %sw = arith.constant 2.6666666666666665 : f64
    %s = llvm.call @scene_new(%c128, %c128, %c16, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %cpu = llvm.mlir.addressof @n_cpu : !llvm.ptr
    %mem = llvm.mlir.addressof @n_memory : !llvm.ptr
    %net = llvm.mlir.addressof @n_network : !llvm.ptr
    %a = llvm.call @icon_add(%s, %cpu, %c3, %c40, %c49, %c32, %sw, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    %b = llvm.call @icon_add(%s, %mem, %c6, %c50, %c90, %c32, %sw, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    %c = llvm.call @icon_add(%s, %net, %c7, %c20, %c50, %c32, %sw, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    return %s : !llvm.ptr
  }

  func.func private @tile_target(%cv: !llvm.ptr) -> !llvm.ptr {
    %c128 = arith.constant 128 : i64
    %stride = arith.constant 512 : i64
    %size = arith.constant 65536 : i64
    %px = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c128, %c128, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return %px : !llvm.ptr
  }

  // Icons across tile boundaries: the frame's binned render (stored
  // tile segments and backdrops) equals the unbinned render of the same
  // scene, byte for byte, and the cpu icon at the monitor's scale-2 size
  // and stroke across both 64-pixel tile edges looks as it does inside
  // one tile (the horizontal sides of its pins, cut by a tile's left
  // edge, once went missing there and left the winding open).
  func.func @test_icon_tiles() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c128 = arith.constant 128 : i64
    %bytes = arith.constant 65536 : i64
    %csz = layout.size @canvas
    %ca = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pa = func.call @tile_target(%ca) : (!llvm.ptr) -> !llvm.ptr
    %pb = func.call @tile_target(%cb) : (!llvm.ptr) -> !llvm.ptr
    %sa = func.call @tile_scene() : () -> !llvm.ptr
    %sb = func.call @tile_scene() : () -> !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %r = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %r[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %r[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %r : i64, !llvm.ptr
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %c128, %p2 : i64, !llvm.ptr
    llvm.store %c128, %p3 : i64, !llvm.ptr
    %n = llvm.call @render_frame(%pool, %sa, %ca, %r, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    render.tile %sb, %cb, %c0, %c0 size 128
    %c4 = arith.constant 4 : i64
    %okn = arith.cmpi eq, %n, %c4 : i64
    %e1 = func.call @t_expect(%c0, %okn, %c1) : (i64, i1, i64) -> i64
    %same = func.call @t_memeq(%pa, %pb, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2a = func.call @t_expect(%e1, %same, %c2) : (i64, i1, i64) -> i64
    // The cpu icon across both tile edges matches the same icon drawn
    // inside one tile at (8, 8) (green within 2 levels): a stroke's
    // rectangles cut by a tile's left edge keep their winding closed.
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c49 = arith.constant 49 : i64
    %c255 = arith.constant 255 : i64
    %blk = arith.constant 4278190080 : i64
    %ink = arith.constant 4294309367 : i64
    %sw = arith.constant 2.6666666666666665 : f64
    %cc = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pc = func.call @tile_target(%cc) : (!llvm.ptr) -> !llvm.ptr
    %sc = llvm.call @scene_new(%c128, %c128, %c16, %blk) : (i64, i64, i64, i64) -> !llvm.ptr
    %cpu = llvm.mlir.addressof @n_cpu : !llvm.ptr
    %ic = llvm.call @icon_add(%sc, %cpu, %c3, %c8, %c8, %c32, %sw, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    render.tile %sc, %cc, %c0, %c0 size 128
    // The cpu icon alone across the tile edges (the network icon of the
    // scene above overlaps its box).
    %cd = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pd = func.call @tile_target(%cd) : (!llvm.ptr) -> !llvm.ptr
    %sd = llvm.call @scene_new(%c128, %c128, %c16, %blk) : (i64, i64, i64, i64) -> !llvm.ptr
    %id2 = llvm.call @icon_add(%sd, %cpu, %c3, %c40, %c49, %c32, %sw, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    render.tile %sd, %cd, %c0, %c0 size 128
    %t = arith.constant true
    %near = scf.for %j = %c0 to %c32 step %c1 iter_args(%ok = %t) -> (i1) : i64 {
      %okr = scf.for %i = %c0 to %c32 step %c1 iter_args(%ok2 = %ok) -> (i1) : i64 {
        %ya = arith.addi %j, %c49 : i64
        %xa = arith.addi %i, %c40 : i64
        %yb = arith.addi %j, %c8 : i64
        %xb = arith.addi %i, %c8 : i64
        %oa0 = arith.muli %ya, %c128 : i64
        %oa = arith.addi %oa0, %xa : i64
        %ob0 = arith.muli %yb, %c128 : i64
        %ob = arith.addi %ob0, %xb : i64
        %qa = llvm.getelementptr %pd[%oa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %qb = llvm.getelementptr %pc[%ob] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %va32 = llvm.load %qa : !llvm.ptr -> i32
        %vb32 = llvm.load %qb : !llvm.ptr -> i32
        %va = arith.extui %va32 : i32 to i64
        %vb = arith.extui %vb32 : i32 to i64
        %ga0 = arith.shrui %va, %c8 : i64
        %gb0 = arith.shrui %vb, %c8 : i64
        %ga = arith.andi %ga0, %c255 : i64
        %gb = arith.andi %gb0, %c255 : i64
        %dg = arith.subi %ga, %gb : i64
        %ndg = arith.subi %c0, %dg : i64
        %adg = arith.maxsi %dg, %ndg : i64
        %close = arith.cmpi sle, %adg, %c2 : i64
        %ok3 = arith.andi %ok2, %close : i1
        scf.yield %ok3 : i1
      }
      scf.yield %okr : i1
    }
    %e2 = func.call @t_expect(%e2a, %near, %c3) : (i64, i1, i64) -> i64
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%pc) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sd) : (!llvm.ptr) -> ()
    llvm.call @free(%pd) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sa) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sb) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
