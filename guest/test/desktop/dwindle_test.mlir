// Dwindle tiling (desktop/dwindle.mlir) on a 1920 x 1080 area: insertion
// order and split directions, exact layouts with gaps and borders, removal
// (sibling promotion, aspect-ratio re-split, preserve_split), geometric
// neighbours with overlap preference, resizing with clamping, move,
// toggle, errors, and a 400-step random sequence that checks
// after every step that the leaf boxes partition the area exactly.
// Expected rectangles are rows (win, x, y, w, h) in tree order.
module {
  func.func private @dw_init(!llvm.ptr, i64)
  func.func private @dw_count(!llvm.ptr) -> i64
  func.func private @dw_insert(!llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @dw_remove(!llvm.ptr, i64) -> i64
  func.func private @dw_move(!llvm.ptr, i64, i64) -> i64
  func.func private @dw_resize(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @dw_toggle_split(!llvm.ptr, i64) -> i64
  func.func private @dw_layout(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @dw_neighbor(!llvm.ptr, i64, i64) -> i64
  func.func private @dw_at(!llvm.ptr, i64, i64) -> i64
  func.func private @dw_first(!llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // Four windows: 1, 2 right of it, 3 below 2, 4 above 1 (hint in 1's top
  // half): tree order 4, 1, 2, 3.
  llvm.mlir.global internal constant @dwt_four(dense<[4, 0, 0, 960, 540, 1, 0, 540, 960, 540, 2, 960, 0, 960, 540, 3, 960, 540, 960, 540]> : tensor<20xi64>) : !llvm.array<20 x i64>
  // The same with gap_in 10, gap_out 20, border 2.
  llvm.mlir.global internal constant @dwt_four_gaps(dense<[4, 22, 22, 931, 511, 1, 22, 547, 931, 511, 2, 967, 22, 931, 511, 3, 967, 547, 931, 511]> : tensor<20xi64>) : !llvm.array<20 x i64>
  // gap_in 7 (3 on the left / top window, 4 on the other), gap_out 0,
  // border 0.
  llvm.mlir.global internal constant @dwt_four_odd(dense<[4, 0, 0, 957, 537, 1, 0, 544, 957, 536, 2, 964, 0, 956, 537, 3, 964, 544, 956, 536]> : tensor<20xi64>) : !llvm.array<20 x i64>
  // After removing 1: 4 takes the left column.
  llvm.mlir.global internal constant @dwt_rm1(dense<[4, 0, 0, 960, 1080, 2, 960, 0, 960, 540, 3, 960, 540, 960, 540]> : tensor<15xi64>) : !llvm.array<15 x i64>
  // 1 | (2 / 3), remove 1: the split follows the now wide box (2 | 3);
  // with DW_F_PRESERVE_SPLIT it stays top / bottom.
  llvm.mlir.global internal constant @dwt_resplit(dense<[2, 0, 0, 960, 1080, 3, 960, 0, 960, 1080]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @dwt_preserve(dense<[2, 0, 0, 1920, 540, 3, 0, 540, 1920, 540]> : tensor<10xi64>) : !llvm.array<10 x i64>
  // 1 | (2 / 3) with 1 moved right: 2 | (3 / 1).
  llvm.mlir.global internal constant @dwt_moved(dense<[2, 0, 0, 960, 1080, 3, 960, 0, 960, 540, 1, 960, 540, 960, 540]> : tensor<15xi64>) : !llvm.array<15 x i64>
  // Odd width 1001: first child floor(1001 / 2) = 500, second 501.
  llvm.mlir.global internal constant @dwt_odd(dense<[1, 0, 0, 500, 1000, 2, 500, 0, 501, 1000]> : tensor<10xi64>) : !llvm.array<10 x i64>

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Rect i of out as (win, x, y, w, h).
  func.func private @rect(%out: !llvm.ptr, %i: i64) -> (i64, i64, i64, i64, i64) {
    %sz = layout.size @dw_rect
    %o = arith.muli %i, %sz : i64
    %r = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = layout.load %r, @dw_rect::@win : !llvm.ptr -> i64
    %x = layout.load %r, @dw_rect::@x : !llvm.ptr -> i32
    %y = layout.load %r, @dw_rect::@y : !llvm.ptr -> i32
    %ww = layout.load %r, @dw_rect::@w : !llvm.ptr -> i32
    %h = layout.load %r, @dw_rect::@h : !llvm.ptr -> i32
    %x6 = arith.extsi %x : i32 to i64
    %y6 = arith.extsi %y : i32 to i64
    %w6 = arith.extsi %ww : i32 to i64
    %h6 = arith.extsi %h : i32 to i64
    return %w, %x6, %y6, %w6, %h6 : i64, i64, i64, i64, i64
  }

  // Lays t out over 1920 x 1080 with the gaps and compares with the n
  // rows of want; codes base (count), base + 1 + 5 i + field.
  func.func private @check(%acc: i64, %t: !llvm.ptr, %gi: i64, %go: i64, %bd: i64, %want: !llvm.ptr, %n: i64, %base: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %W = arith.constant 1920 : i64
    %H = arith.constant 1080 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %m = func.call @dw_layout(%t, %c0, %c0, %W, %H, %gi, %go, %bd, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%acc, %m, %n, %base) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %m, %n : i64
    %r = scf.if %ok -> (i64) {
      %a = scf.for %i = %c0 to %n step %c1 iter_args(%a1 = %a0) -> (i64) : i64 {
        %g:5 = func.call @rect(%out, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
        %row = arith.muli %i, %c5 : i64
        %wp = llvm.getelementptr %want[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %w0 = func.call @ld(%wp, %c0) : (!llvm.ptr, i64) -> i64
        %w1 = func.call @ld(%wp, %c1) : (!llvm.ptr, i64) -> i64
        %w2 = func.call @ld(%wp, %c2) : (!llvm.ptr, i64) -> i64
        %w3 = func.call @ld(%wp, %c3) : (!llvm.ptr, i64) -> i64
        %w4 = func.call @ld(%wp, %c4) : (!llvm.ptr, i64) -> i64
        %b0 = arith.addi %base, %row : i64
        %k0 = arith.addi %b0, %c1 : i64
        %k1 = arith.addi %k0, %c1 : i64
        %k2 = arith.addi %k1, %c1 : i64
        %k3 = arith.addi %k2, %c1 : i64
        %k4 = arith.addi %k3, %c1 : i64
        %e0 = func.call @t_expect_eq(%a1, %g#0, %w0, %k0) : (i64, i64, i64, i64) -> i64
        %e1 = func.call @t_expect_eq(%e0, %g#1, %w1, %k1) : (i64, i64, i64, i64) -> i64
        %e2 = func.call @t_expect_eq(%e1, %g#2, %w2, %k2) : (i64, i64, i64, i64) -> i64
        %e3 = func.call @t_expect_eq(%e2, %g#3, %w3, %k3) : (i64, i64, i64, i64) -> i64
        %e4 = func.call @t_expect_eq(%e3, %g#4, %w4, %k4) : (i64, i64, i64, i64) -> i64
        scf.yield %e4 : i64
      }
      scf.yield %a : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  // Builds the four-window tree in t (laid out over 1920 x 1080 first, so
  // insertion sees the boxes); returns the first error.
  func.func private @build_four(%t: !llvm.ptr) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %cm1 = arith.constant -1 : i64
    %W = arith.constant 1920 : i64
    %H = arith.constant 1080 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @dw_rect
    %c64 = arith.constant 64 : i64
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l = func.call @dw_layout(%t, %c0, %c0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %e1 = func.call @dw_insert(%t, %c1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e2 = func.call @dw_insert(%t, %c2, %c1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e3 = func.call @dw_insert(%t, %c3, %c2, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e4 = func.call @dw_insert(%t, %c4, %c1, %c100, %c100) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a = arith.ori %e1, %e2 : i64
    %b = arith.ori %a, %e3 : i64
    %c = arith.ori %b, %e4 : i64
    return %c : i64
  }

  func.func @test_dwindle_insert_layout() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
    %e = func.call @build_four(%t) : (!llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %e, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %n = func.call @dw_count(%t) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %n, %c4, %c2) : (i64, i64, i64, i64) -> i64
    %four = llvm.mlir.addressof @dwt_four : !llvm.ptr
    %gaps = llvm.mlir.addressof @dwt_four_gaps : !llvm.ptr
    %odd = llvm.mlir.addressof @dwt_four_odd : !llvm.ptr
    %a3 = func.call @check(%a2, %t, %c0, %c0, %c0, %four, %c4, %c100) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a4 = func.call @check(%a3, %t, %c10, %c20, %c2, %gaps, %c4, %c200) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a5 = func.call @check(%a4, %t, %c7, %c0, %c0, %odd, %c4, %c300) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a9 = func.call @odd_split(%a5) : (i64) -> i64
    return %a9 : i64
  }

  func.func @test_dwindle_remove() -> i64 attributes {test.pure} {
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
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
    %e = func.call @build_four(%t) : (!llvm.ptr) -> i64
    %r1 = func.call @dw_remove(%t, %c1) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%e, %r1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %rm1 = llvm.mlir.addressof @dwt_rm1 : !llvm.ptr
    %a2 = func.call @check(%a1, %t, %c0, %c0, %c0, %rm1, %c3, %c100) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r2 = func.call @dw_remove(%t, %c1) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r2, %enoent, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @dw_remove(%t, %c2) : (!llvm.ptr, i64) -> i64
    %r4 = func.call @dw_remove(%t, %c3) : (!llvm.ptr, i64) -> i64
    %r5 = func.call @dw_remove(%t, %c4) : (!llvm.ptr, i64) -> i64
    %r34 = arith.ori %r3, %r4 : i64
    %r345 = arith.ori %r34, %r5 : i64
    %a4 = func.call @t_expect_eq(%a3, %r345, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %n = func.call @dw_count(%t) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %n, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %f = func.call @dw_first(%t) : (!llvm.ptr) -> i64
    %a6 = func.call @t_expect_eq(%a5, %f, %enoent, %c5) : (i64, i64, i64, i64) -> i64
    // Reuse of the freed nodes: the four windows again.
    %e2 = func.call @build_four(%t) : (!llvm.ptr) -> i64
    %a7 = func.call @t_expect_eq(%a6, %e2, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %four = llvm.mlir.addressof @dwt_four : !llvm.ptr
    %a8 = func.call @check(%a7, %t, %c0, %c0, %c0, %four, %c4, %c200) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    // Re-split by aspect ratio, and preserve_split.
    %resplit = llvm.mlir.addressof @dwt_resplit : !llvm.ptr
    %preserve = llvm.mlir.addressof @dwt_preserve : !llvm.ptr
    %pflag = layout.constant @DW_F_PRESERVE_SPLIT
    %a9 = func.call @three_minus_one(%a8, %c0, %resplit, %c300) : (i64, i64, !llvm.ptr, i64) -> i64
    %c400 = arith.constant 400 : i64
    %a10 = func.call @three_minus_one(%a9, %pflag, %preserve, %c400) : (i64, i64, !llvm.ptr, i64) -> i64
    return %a10 : i64
  }

  // 1 | (2 / 3) in a tree with flags, then 1 removed; compares with want
  // (2 rows).
  func.func private @three_minus_one(%acc: i64, %flags: i64, %want: !llvm.ptr, %base: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %flags) : (!llvm.ptr, i64) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %e = func.call @build_three(%t) : (!llvm.ptr) -> i64
    %r = func.call @dw_remove(%t, %c1) : (!llvm.ptr, i64) -> i64
    %er = arith.ori %e, %r : i64
    %a1 = func.call @t_expect_eq(%acc, %er, %c0, %base) : (i64, i64, i64, i64) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %a2 = func.call @check(%a1, %t, %c0, %c0, %c0, %want, %c2, %b1) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %a2 : i64
  }

  // 1 | (2 / 3) over 1920 x 1080.
  func.func private @build_three(%t: !llvm.ptr) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %W = arith.constant 1920 : i64
    %H = arith.constant 1080 : i64
    %c64 = arith.constant 64 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l = func.call @dw_layout(%t, %c0, %c0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %e1 = func.call @dw_insert(%t, %c1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e2 = func.call @dw_insert(%t, %c2, %c1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e3 = func.call @dw_insert(%t, %c3, %c2, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a = arith.ori %e1, %e2 : i64
    %b = arith.ori %a, %e3 : i64
    return %b : i64
  }

  func.func @test_dwindle_neighbor() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %L = layout.constant @DW_LEFT
    %R = layout.constant @DW_RIGHT
    %U = layout.constant @DW_UP
    %D = layout.constant @DW_DOWN
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
    %e = func.call @build_four(%t) : (!llvm.ptr) -> i64
    // (window, dir, expected) triples, codes 10 + i.
    %n1 = func.call @dw_neighbor(%t, %c4, %R) : (!llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%e, %n1, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %n2 = func.call @dw_neighbor(%t, %c1, %R) : (!llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %n2, %c3, %c2) : (i64, i64, i64, i64) -> i64
    %n3 = func.call @dw_neighbor(%t, %c4, %D) : (!llvm.ptr, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %n3, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %n4 = func.call @dw_neighbor(%t, %c1, %U) : (!llvm.ptr, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %n4, %c4, %c4) : (i64, i64, i64, i64) -> i64
    %n5 = func.call @dw_neighbor(%t, %c2, %L) : (!llvm.ptr, i64, i64) -> i64
    %c5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %n5, %c4, %c5) : (i64, i64, i64, i64) -> i64
    %n6 = func.call @dw_neighbor(%t, %c3, %L) : (!llvm.ptr, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %n6, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %n7 = func.call @dw_neighbor(%t, %c4, %L) : (!llvm.ptr, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %n7, %enoent, %c7) : (i64, i64, i64, i64) -> i64
    %n8 = func.call @dw_neighbor(%t, %c3, %D) : (!llvm.ptr, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %n8, %enoent, %c8) : (i64, i64, i64, i64) -> i64
    %n9 = func.call @dw_neighbor(%t, %c3, %c4) : (!llvm.ptr, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %n9, %einval, %c9) : (i64, i64, i64, i64) -> i64
    %c99 = arith.constant 99 : i64
    %n10 = func.call @dw_neighbor(%t, %c99, %R) : (!llvm.ptr, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %n10, %enoent, %c10) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @neighbor_overlap(%a10) : (i64) -> i64
    return %a18 : i64
  }

  func.func @test_dwindle_resize() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %c100 = arith.constant 100 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %L = layout.constant @DW_LEFT
    %R = layout.constant @DW_RIGHT
    %U = layout.constant @DW_UP
    %D = layout.constant @DW_DOWN
    %W = arith.constant 1920 : i64
    %H = arith.constant 1080 : i64
    %c192 = arith.constant 192 : i64
    %c1000 = arith.constant 1000 : i64
    %c1060 = arith.constant 1060 : i64
    %c1727 = arith.constant 1727 : i64
    %c64 = arith.constant 64 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Before any layout the boxes are empty: no pixel geometry.
    %t0_sz = layout.size @dwindle
    %t0 = llvm.alloca %t0_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t0, %c0) : (!llvm.ptr, i64) -> ()
    %i1 = func.call @dw_insert(%t0, %c1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %i2 = func.call @dw_insert(%t0, %c2, %c1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r0 = func.call @dw_resize(%t0, %c1, %R, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    // Two side by side: 1's right edge +100 -> exactly 1060.
    %l = func.call @dw_layout(%t0, %c0, %c0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %r1 = func.call @dw_resize(%t0, %c1, %R, %c100) : (!llvm.ptr, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @first_w(%a1, %t0, %out, %c1060, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // 2's left edge 60 further left -> 1000.
    %r2 = func.call @dw_resize(%t0, %c2, %L, %c60) : (!llvm.ptr, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r2, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @first_w(%a3, %t0, %out, %c1000, %c5) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // No split has 1's left or top edge.
    %r3 = func.call @dw_resize(%t0, %c1, %L, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %r3, %enoent, %c6) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @dw_resize(%t0, %c1, %U, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %r4, %enoent, %c7) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @dw_resize(%t0, %c1, %c4, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %a7 = func.call @t_expect_eq(%a6, %r5, %einval, %c8) : (i64, i64, i64, i64) -> i64
    // Clamping at 0.9 and 0.1: floor(1920 * 58982 / 65536) = 1727,
    // floor(1920 * 6554 / 65536) = 192.
    %big = arith.constant 5000 : i64
    %nbig = arith.constant -5000 : i64
    %r6 = func.call @dw_resize(%t0, %c1, %R, %big) : (!llvm.ptr, i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %a8 = func.call @first_w(%a7, %t0, %out, %c1727, %c9) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r7 = func.call @dw_resize(%t0, %c1, %R, %nbig) : (!llvm.ptr, i64, i64, i64) -> i64
    %a9 = func.call @first_w(%a8, %t0, %out, %c192, %c10) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r67 = arith.ori %r6, %r7 : i64
    %c11 = arith.constant 11 : i64
    %a10 = func.call @t_expect_eq(%a9, %r67, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @resize_nested(%a10) : (i64) -> i64
    return %a12 : i64
  }
  // The four-window tree after 3 up 40, left 20: left column 940 wide,
  // 2 500 high.
  llvm.mlir.global internal constant @dwt_resized(dense<[4, 0, 0, 940, 540, 1, 0, 540, 940, 540, 2, 940, 0, 980, 500, 3, 940, 500, 980, 580]> : tensor<20xi64>) : !llvm.array<20 x i64>

  // Lays t out over 1920 x 1080 and compares the first rect's width.
  func.func private @first_w(%acc: i64, %t: !llvm.ptr, %out: !llvm.ptr, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %W = arith.constant 1920 : i64
    %H = arith.constant 1080 : i64
    %l = func.call @dw_layout(%t, %c0, %c0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %r:5 = func.call @rect(%out, %c0) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %a = func.call @t_expect_eq(%acc, %r#3, %want, %code) : (i64, i64, i64, i64) -> i64
    return %a : i64
  }

  func.func @test_dwindle_move_toggle() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c99 = arith.constant 99 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %L = layout.constant @DW_LEFT
    %R = layout.constant @DW_RIGHT
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
    %e = func.call @build_four(%t) : (!llvm.ptr) -> i64
    %four = llvm.mlir.addressof @dwt_four : !llvm.ptr
    %c100 = arith.constant 100 : i64
    %a4 = func.call @check(%e, %t, %c0, %c0, %c0, %four, %c4, %c100) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a18 = func.call @move_toggle(%a4) : (i64) -> i64
    return %a18 : i64
  }
  llvm.mlir.global internal constant @dwt_stacked(dense<[1, 0, 0, 1920, 540, 2, 0, 540, 1920, 540]> : tensor<10xi64>) : !llvm.array<10 x i64>

  func.func @test_dwindle_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c99 = arith.constant 99 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %einval = arith.constant -22 : i64
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
    %e1 = func.call @dw_insert(%t, %cm1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %e1, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @dw_insert(%t, %c0, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e3 = func.call @dw_insert(%t, %c0, %c0, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %e3, %eexist, %c2) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @dw_insert(%t, %c1, %c99, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %e4, %enoent, %c3) : (i64, i64, i64, i64) -> i64
    // Fill to 64 windows (each split of the previous one), then one more.
    %n = layout.constant @DW_MAX_WINDOWS
    %fill = scf.for %i = %c1 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %im1 = arith.subi %i, %c1 : i64
      %r = func.call @dw_insert(%t, %i, %im1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %o = arith.ori %acc, %r : i64
      scf.yield %o : i64
    }
    %a4 = func.call @t_expect_eq(%a3, %fill, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %full = func.call @dw_insert(%t, %n, %c0, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %full, %enospc, %c5) : (i64, i64, i64, i64) -> i64
    %cnt = func.call @dw_count(%t) : (!llvm.ptr) -> i64
    %a6 = func.call @t_expect_eq(%a5, %cnt, %n, %c6) : (i64, i64, i64, i64) -> i64
    // Area and gap bounds.
    %c64 = arith.constant 64 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ext = layout.constant @DW_MAX_EXTENT
    %ext1 = arith.addi %ext, %c1 : i64
    %l1 = func.call @dw_layout(%t, %c0, %c0, %ext1, %c99, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a7 = func.call @t_expect_eq(%a6, %l1, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %l2 = func.call @dw_layout(%t, %c0, %c0, %c99, %c99, %cm1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %c8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %l2, %einval, %c8) : (i64, i64, i64, i64) -> i64
    // Gaps larger than the boxes clamp at zero size.
    %l3 = func.call @dw_layout(%t, %c0, %c0, %c99, %c99, %c99, %c99, %c99, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %l3, %n, %c9) : (i64, i64, i64, i64) -> i64
    %r:5 = func.call @rect(%out, %c0) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %c10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %r#3, %c0, %c10) : (i64, i64, i64, i64) -> i64
    return %a10 : i64
  }

  // xorshift64 step.
  func.func private @rnd(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c9 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // After a layout without gaps over (x0, y0, W, H): n rects, every one
  // inside the area, areas summing to W * H, pairwise disjoint.
  func.func private @partition_ok(%out: !llvm.ptr, %n: i64, %x0: i64, %y0: i64, %W: i64, %H: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %xr = arith.addi %x0, %W : i64
    %yb = arith.addi %y0, %H : i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %true, %sum = %c0) -> (i1, i64) : i64 {
      %a:5 = func.call @rect(%out, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
      %ar = arith.addi %a#1, %a#3 : i64
      %ab = arith.addi %a#2, %a#4 : i64
      %i0 = arith.cmpi sge, %a#1, %x0 : i64
      %i1 = arith.cmpi sge, %a#2, %y0 : i64
      %i2 = arith.cmpi sle, %ar, %xr : i64
      %i3 = arith.cmpi sle, %ab, %yb : i64
      %in0 = arith.andi %i0, %i1 : i1
      %in1 = arith.andi %i2, %i3 : i1
      %in = arith.andi %in0, %in1 : i1
      %i1n = arith.addi %i, %c1 : i64
      %dis = scf.for %j = %i1n to %n step %c1 iter_args(%d = %true) -> (i1) : i64 {
        %b:5 = func.call @rect(%out, %j) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
        %br = arith.addi %b#1, %b#3 : i64
        %bb = arith.addi %b#2, %b#4 : i64
        // Disjoint: one lies entirely left / right / above / below.
        %s0 = arith.cmpi sle, %ar, %b#1 : i64
        %s1 = arith.cmpi sle, %br, %a#1 : i64
        %s2 = arith.cmpi sle, %ab, %b#2 : i64
        %s3 = arith.cmpi sle, %bb, %a#2 : i64
        %o0 = arith.ori %s0, %s1 : i1
        %o1 = arith.ori %s2, %s3 : i1
        %o = arith.ori %o0, %o1 : i1
        %d1 = arith.andi %d, %o : i1
        scf.yield %d1 : i1
      }
      %area = arith.muli %a#3, %a#4 : i64
      %s = arith.addi %sum, %area : i64
      %k0 = arith.andi %ok, %in : i1
      %k1 = arith.andi %k0, %dis : i1
      scf.yield %k1, %s : i1, i64
    }
    %full = arith.muli %W, %H : i64
    %sumok = arith.cmpi eq, %r#1, %full : i64
    %res = arith.andi %r#0, %sumok : i1
    return %res : i1
  }

  // 400 random steps (insert on a random window at a random hint, remove,
  // resize, toggle, move; ids 0..79) on an odd-sized area at an offset,
  // without and with preserve_split: after each step the layout must
  // partition the area and report dw_count windows, dw_first its first.  Returns 0 or 1 + the failing step.
  func.func private @random_run(%flags: i64, %seed: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c201 = arith.constant 201 : i64
    %c400 = arith.constant 400 : i64
    %cm1 = arith.constant -1 : i64
    %x0 = arith.constant 37 : i64
    %y0 = arith.constant -11 : i64
    %W = arith.constant 1277 : i64
    %H = arith.constant 719 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %flags) : (!llvm.ptr, i64) -> ()
    %l0 = func.call @dw_layout(%t, %x0, %y0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %res:2 = scf.for %step = %c0 to %c400 step %c1 iter_args(%s = %seed, %fail = %c0) -> (i64, i64) : i64 {
      %s1 = func.call @rnd(%s) : (i64) -> i64
      %op = arith.remui %s1, %c8 : i64
      %w0 = arith.shrui %s1, %c8 : i64
      %win = arith.remui %w0, %c80 : i64
      %v0 = arith.shrui %s1, %c16 : i64
      %other = arith.remui %v0, %c80 : i64
      %hx0 = arith.shrui %s1, %c24 : i64
      %hx1 = arith.remui %hx0, %W : i64
      %hx = arith.addi %hx1, %x0 : i64
      %hy0 = arith.shrui %s1, %c40 : i64
      %hy1 = arith.remui %hy0, %H : i64
      %hy = arith.addi %hy1, %y0 : i64
      %dir = arith.remui %v0, %c4 : i64
      %d0 = arith.remui %hx0, %c201 : i64
      %c100 = arith.constant 100 : i64
      %delta = arith.subi %d0, %c100 : i64
      // Insert on the window under the hint (any window when empty).
      %under = func.call @dw_at(%t, %hx, %hy) : (!llvm.ptr, i64, i64) -> i64
      %c3 = arith.constant 3 : i64
      %ins = arith.cmpi ult, %op, %c3 : i64
      scf.if %ins {
        %r = func.call @dw_insert(%t, %win, %under, %hx, %hy) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      %c3i = arith.constant 3 : i64
      %is3 = arith.cmpi eq, %op, %c3i : i64
      scf.if %is3 {
        %r = func.call @dw_remove(%t, %win) : (!llvm.ptr, i64) -> i64
      }
      %c4i = arith.constant 4 : i64
      %is4 = arith.cmpi eq, %op, %c4i : i64
      scf.if %is4 {
        %r = func.call @dw_resize(%t, %win, %dir, %delta) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      %c5i = arith.constant 5 : i64
      %is5 = arith.cmpi eq, %op, %c5i : i64
      scf.if %is5 {
        %r = func.call @dw_toggle_split(%t, %win) : (!llvm.ptr, i64) -> i64
      }
      %c6i = arith.constant 6 : i64
      %is6 = arith.cmpi eq, %op, %c6i : i64
      scf.if %is6 {
        %r = func.call @dw_remove(%t, %other) : (!llvm.ptr, i64) -> i64
      }
      %c7i = arith.constant 7 : i64
      %is7 = arith.cmpi eq, %op, %c7i : i64
      scf.if %is7 {
        %r = func.call @dw_move(%t, %win, %dir) : (!llvm.ptr, i64, i64) -> i64
      }
      %n = func.call @dw_layout(%t, %x0, %y0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %cnt = func.call @dw_count(%t) : (!llvm.ptr) -> i64
      %same = arith.cmpi eq, %n, %cnt : i64
      %empty = arith.cmpi eq, %cnt, %c0 : i64
      %part0 = func.call @partition_ok(%out, %n, %x0, %y0, %W, %H) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
      %part = arith.ori %part0, %empty : i1
      // dw_first is the layout's first window.
      %f = func.call @dw_first(%t) : (!llvm.ptr) -> i64
      %r0:5 = func.call @rect(%out, %c0) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
      %enoent = arith.constant -2 : i64
      %f0 = arith.select %empty, %enoent, %r0#0 : i64
      %fok = arith.cmpi eq, %f, %f0 : i64
      %good0 = arith.andi %same, %part : i1
      %good = arith.andi %good0, %fok : i1
      %first = arith.cmpi eq, %fail, %c0 : i64
      %st1 = arith.addi %step, %c1 : i64
      %true = arith.constant true
      %notgood = arith.xori %good, %true : i1
      %rec = arith.andi %first, %notgood : i1
      %nf = arith.select %rec, %st1, %fail : i64
      scf.yield %s1, %nf : i64, i64
    }
    return %res#1 : i64
  }

  func.func @test_dwindle_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s1 = arith.constant 88172645463325252 : i64
    %s2 = arith.constant 1442695040888963407 : i64
    %pflag = layout.constant @DW_F_PRESERVE_SPLIT
    %r1 = func.call @random_run(%c0, %s1) : (i64, i64) -> i64
    %r2 = func.call @random_run(%pflag, %s2) : (i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    return %a2 : i64
  }

  // Odd widths split floor / rest: 1001 = 500 + 501.
  func.func private @odd_split(%acc: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %a5 = arith.addi %acc, %c0 : i64
    %t2_sz = layout.size @dwindle
    %t2 = llvm.alloca %t2_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t2, %c0) : (!llvm.ptr, i64) -> ()
    %cm1 = arith.constant -1 : i64
    %c1000 = arith.constant 1000 : i64
    %c1001 = arith.constant 1001 : i64
    %c64 = arith.constant 64 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l0 = func.call @dw_layout(%t2, %c0, %c0, %c1001, %c1000, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %i1 = func.call @dw_insert(%t2, %c1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %i2 = func.call @dw_insert(%t2, %c2, %c1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %l1 = func.call @dw_layout(%t2, %c0, %c0, %c1001, %c1000, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a6 = func.call @t_expect_eq(%a5, %l1, %c2, %c4) : (i64, i64, i64, i64) -> i64
    %r0:5 = func.call @rect(%out, %c0) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %r1:5 = func.call @rect(%out, %c1) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %c500 = arith.constant 500 : i64
    %c501 = arith.constant 501 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %a7 = func.call @t_expect_eq(%a6, %r0#3, %c500, %c5) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %r1#3, %c501, %c6) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %r1#1, %c500, %c7) : (i64, i64, i64, i64) -> i64
    return %a9 : i64
  }

  func.func private @neighbor_overlap(%acc: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %R = layout.constant @DW_RIGHT
    %D = layout.constant @DW_DOWN
    %a10 = arith.addi %acc, %c0 : i64
    // Overlap preference: 1 | (2 / 3) with 2 shrunk to 300 px: 3 shares
    // the longer edge with 1; at equal overlap the upper one wins.
    %t2_sz = layout.size @dwindle
    %t2 = llvm.alloca %t2_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t2, %c0) : (!llvm.ptr, i64) -> ()
    %e2 = func.call @build_three(%t2) : (!llvm.ptr) -> i64
    %c11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %e2, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %n12 = func.call @dw_neighbor(%t2, %c1, %R) : (!llvm.ptr, i64, i64) -> i64
    %c12 = arith.constant 12 : i64
    %a12 = func.call @t_expect_eq(%a11, %n12, %c2, %c12) : (i64, i64, i64, i64) -> i64
    %c240 = arith.constant 240 : i64
    %rs = func.call @dw_resize(%t2, %c2, %D, %c240) : (!llvm.ptr, i64, i64, i64) -> i64
    %rsn = arith.subi %c0, %c240 : i64
    %rs2 = func.call @dw_resize(%t2, %c2, %D, %rsn) : (!llvm.ptr, i64, i64, i64) -> i64
    %rs3 = func.call @dw_resize(%t2, %c2, %D, %rsn) : (!llvm.ptr, i64, i64, i64) -> i64
    %rr = arith.ori %rs, %rs2 : i64
    %rr2 = arith.ori %rr, %rs3 : i64
    %c13 = arith.constant 13 : i64
    %a13 = func.call @t_expect_eq(%a12, %rr2, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %n14 = func.call @dw_neighbor(%t2, %c1, %R) : (!llvm.ptr, i64, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a14 = func.call @t_expect_eq(%a13, %n14, %c3, %c14) : (i64, i64, i64, i64) -> i64
    // dw_at: the window under a point; outside the area none.
    %c500 = arith.constant 500 : i64
    %c1500 = arith.constant 1500 : i64
    %c299 = arith.constant 299 : i64
    %c300 = arith.constant 300 : i64
    %p1 = func.call @dw_at(%t2, %c500, %c500) : (!llvm.ptr, i64, i64) -> i64
    %c15 = arith.constant 15 : i64
    %a15 = func.call @t_expect_eq(%a14, %p1, %c1, %c15) : (i64, i64, i64, i64) -> i64
    %p2 = func.call @dw_at(%t2, %c1500, %c299) : (!llvm.ptr, i64, i64) -> i64
    %c16 = arith.constant 16 : i64
    %a16 = func.call @t_expect_eq(%a15, %p2, %c2, %c16) : (i64, i64, i64, i64) -> i64
    %p3 = func.call @dw_at(%t2, %c1500, %c300) : (!llvm.ptr, i64, i64) -> i64
    %c17 = arith.constant 17 : i64
    %a17 = func.call @t_expect_eq(%a16, %p3, %c3, %c17) : (i64, i64, i64, i64) -> i64
    %p4 = func.call @dw_at(%t2, %cm1, %c300) : (!llvm.ptr, i64, i64) -> i64
    %c18 = arith.constant 18 : i64
    %a18 = func.call @t_expect_eq(%a17, %p4, %enoent, %c18) : (i64, i64, i64, i64) -> i64
    return %a18 : i64
  }

  func.func private @resize_nested(%acc: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %L = layout.constant @DW_LEFT
    %U = layout.constant @DW_UP
    %a10 = arith.addi %acc, %c0 : i64
    // Nested: in the four-window tree 3's top edge up 40 (the 2 / 3
    // split) and its left edge left 20 (the root split).
    %t_sz = layout.size @dwindle
    %t = llvm.alloca %t_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
    %e = func.call @build_four(%t) : (!llvm.ptr) -> i64
    %r8 = func.call @dw_resize(%t, %c3, %U, %c40) : (!llvm.ptr, i64, i64, i64) -> i64
    %r9 = func.call @dw_resize(%t, %c3, %L, %c20) : (!llvm.ptr, i64, i64, i64) -> i64
    %e1 = arith.ori %e, %r8 : i64
    %e2 = arith.ori %e1, %r9 : i64
    %c12 = arith.constant 12 : i64
    %a11 = func.call @t_expect_eq(%a10, %e2, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @dwt_resized : !llvm.ptr
    %c200 = arith.constant 200 : i64
    %a12 = func.call @check(%a11, %t, %c0, %c0, %c0, %want, %c4, %c200) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %a12 : i64
  }

  // Moves in 1 | (2 / 3), then the two-window moves and toggles.
  func.func private @move_toggle(%acc: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %R = layout.constant @DW_RIGHT
    %enoent = arith.constant -2 : i64
    %a8 = arith.addi %acc, %c0 : i64
    // Move: 1 | (2 / 3), 1 right -> 2 | (3 / 1); then 1 has nothing to
    // its right.
    %t2_sz = layout.size @dwindle
    %t2 = llvm.alloca %t2_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t2, %c0) : (!llvm.ptr, i64) -> ()
    %e2 = func.call @build_three(%t2) : (!llvm.ptr) -> i64
    %m1 = func.call @dw_move(%t2, %c1, %R) : (!llvm.ptr, i64, i64) -> i64
    %em = arith.ori %e2, %m1 : i64
    %c9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %em, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %moved = llvm.mlir.addressof @dwt_moved : !llvm.ptr
    %c200 = arith.constant 200 : i64
    %a10 = func.call @check(%a9, %t2, %c0, %c0, %c0, %moved, %c3, %c200) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %m2 = func.call @dw_move(%t2, %c1, %R) : (!llvm.ptr, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %a11 = func.call @t_expect_eq(%a10, %m2, %enoent, %c10) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @move_two(%a11) : (i64) -> i64
    return %a18 : i64
  }

  func.func private @move_two(%acc: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c99 = arith.constant 99 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %L = layout.constant @DW_LEFT
    %R = layout.constant @DW_RIGHT
    %a11 = arith.addi %acc, %c0 : i64
    // Two windows: 1 | 2, move 1 right -> 2 | 1, back left -> 1 | 2.
    %t3_sz = layout.size @dwindle
    %t3 = llvm.alloca %t3_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t3, %c0) : (!llvm.ptr, i64) -> ()
    %W = arith.constant 1920 : i64
    %H = arith.constant 1080 : i64
    %c64 = arith.constant 64 : i64
    %sz = layout.size @dw_rect
    %bytes = arith.muli %sz, %c64 : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l = func.call @dw_layout(%t3, %c0, %c0, %W, %H, %c0, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %j1 = func.call @dw_insert(%t3, %c1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %j2 = func.call @dw_insert(%t3, %c2, %c1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %m3 = func.call @dw_move(%t3, %c1, %R) : (!llvm.ptr, i64, i64) -> i64
    %f3 = func.call @dw_first(%t3) : (!llvm.ptr) -> i64
    %c11 = arith.constant 11 : i64
    %a12 = func.call @t_expect_eq(%a11, %f3, %c2, %c11) : (i64, i64, i64, i64) -> i64
    %m4 = func.call @dw_move(%t3, %c1, %L) : (!llvm.ptr, i64, i64) -> i64
    %f4 = func.call @dw_first(%t3) : (!llvm.ptr) -> i64
    %c12 = arith.constant 12 : i64
    %a13 = func.call @t_expect_eq(%a12, %f4, %c1, %c12) : (i64, i64, i64, i64) -> i64
    %m34 = arith.ori %m3, %m4 : i64
    %c13 = arith.constant 13 : i64
    %a14 = func.call @t_expect_eq(%a13, %m34, %c0, %c13) : (i64, i64, i64, i64) -> i64
    // Toggle: 1 | 2 becomes 1 / 2 and stays so (pinned) at the next
    // layout; a lone window and an unknown one.
    %g1 = func.call @dw_toggle_split(%t3, %c2) : (!llvm.ptr, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a15 = func.call @t_expect_eq(%a14, %g1, %c0, %c14) : (i64, i64, i64, i64) -> i64
    %stack = llvm.mlir.addressof @dwt_stacked : !llvm.ptr
    %c300 = arith.constant 300 : i64
    %a16 = func.call @check(%a15, %t3, %c0, %c0, %c0, %stack, %c2, %c300) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %g2 = func.call @dw_toggle_split(%t3, %c99) : (!llvm.ptr, i64) -> i64
    %c15 = arith.constant 15 : i64
    %a17 = func.call @t_expect_eq(%a16, %g2, %enoent, %c15) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @toggle_lone(%a17) : (i64) -> i64
    return %a18 : i64
  }

  func.func private @toggle_lone(%acc: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %a17 = arith.addi %acc, %c0 : i64
    %t4_sz = layout.size @dwindle
    %t4 = llvm.alloca %t4_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dw_init(%t4, %c0) : (!llvm.ptr, i64) -> ()
    %k1 = func.call @dw_insert(%t4, %c1, %cm1, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %g3 = func.call @dw_toggle_split(%t4, %c1) : (!llvm.ptr, i64) -> i64
    %c16 = arith.constant 16 : i64
    %a18 = func.call @t_expect_eq(%a17, %g3, %c0, %c16) : (i64, i64, i64, i64) -> i64
    return %a18 : i64
  }
}
