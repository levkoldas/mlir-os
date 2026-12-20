// Time-series graph (desktop/graph.mlir): a push damages only tiles of
// the graph's box (series, value, threshold state change), with the axis
// and labels of a fixed 0..100 % axis (test_graph_damage); streaming LTTB
// with buckets of 3 equals batch lttb on the same 26 samples, and without
// downsampling every sample in the window is drawn plus the one entering
// from the left; resizes to B = 1 and back re-pick from the kept samples
// (test_graph_points); an automatic bytes-per-second axis
// with nice MB/s labels and the value label (test_graph_axis); value
// formatting for every unit with rounding across a power and buffer
// errors (test_graph_format); argument errors (test_graph_errors);
// batches and clearing (test_graph_rows).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @graph_new(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @graph_free(!llvm.ptr)
  llvm.func @graph_push(!llvm.ptr, i64) -> i64
  llvm.func @graph_push_row(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @graph_push_rows(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @graph_clear(!llvm.ptr) -> i64
  llvm.func @graph_resize(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @graph_points(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @graph_label(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @graph_axis(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @graph_format(i64, i64, !llvm.ptr, i64) -> i64

  llvm.mlir.global internal constant @gt_ys(dense<[0, 37, 74, 10, 47, 84, 20, 57, 94, 30, 67, 53, 90, 127, 63, 50, 87, 23, 60, 97, 33, 70, 6, 43, 80, 16]> : tensor<26xi64>) : !llvm.array<26 x i64>
  // lttb(ys, 26, 10) (Steinarsson's reference algorithm).
  llvm.mlir.global internal constant @gt_lttb(dense<[0, 2, 6, 8, 11, 13, 17, 19, 22, 25]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @gt_s90("90.0%")
  llvm.mlir.global internal constant @gt_s50("50%")
  llvm.mlir.global internal constant @gt_s100("100%")
  llvm.mlir.global internal constant @gt_mb05("0.5 MB/s")
  llvm.mlir.global internal constant @gt_mb10("1.0 MB/s")
  llvm.mlir.global internal constant @gt_mb15("1.5 MB/s")
  llvm.mlir.global internal constant @gt_mb150("1.50 MB/s")
  // graph_format cases {unit, value, expected length} and the texts.
  llvm.mlir.global internal constant @gt_fmt(dense<[0, 1234, 4, 1, 425, 5, 1, 1000, 6, 2, 0, 3, 2, 512, 5, 2, 1536, 8, 2, 1048575, 8, 3, 999, 7, 3, 999600, 9, 3, 12345678, 9]> : tensor<30xi64>) : !llvm.array<30 x i64>
  llvm.mlir.global internal constant @gt_fmt_text("1234\0042.5%\00100.0%\000 B\00512 B\001.50 KiB\001.00 MiB\00999 B/s\001.00 MB/s\0012.3 MB/s\00")

  // A style: scale 1, unit, window, nseries, roles accent / ink2 / ink3,
  // state warning, threshold, ymax, floor, flags.
  func.func private @style(%st: !llvm.ptr, %unit: i64, %win: i64, %ns: i64, %thr: i64, %ymax: i64, %flo: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %f = arith.constant 7 : i64
    %acc = layout.constant @TH_ACCENT
    %i2 = layout.constant @TH_INK2
    %i3 = layout.constant @TH_INK3
    %wr = layout.constant @TH_WARNING
    layout.store %c1, %st, @graph_style::@scale : i64, !llvm.ptr
    layout.store %unit, %st, @graph_style::@unit : i64, !llvm.ptr
    layout.store %win, %st, @graph_style::@window : i64, !llvm.ptr
    layout.store %ns, %st, @graph_style::@nseries : i64, !llvm.ptr
    layout.store %acc, %st, @graph_style::@role[%c0] : i64, !llvm.ptr
    layout.store %i2, %st, @graph_style::@role[%c1] : i64, !llvm.ptr
    layout.store %i3, %st, @graph_style::@role[%c2] : i64, !llvm.ptr
    layout.store %wr, %st, @graph_style::@state_role : i64, !llvm.ptr
    layout.store %thr, %st, @graph_style::@threshold : i64, !llvm.ptr
    layout.store %ymax, %st, @graph_style::@ymax : i64, !llvm.ptr
    layout.store %flo, %st, @graph_style::@floor : i64, !llvm.ptr
    layout.store %f, %st, @graph_style::@flags : i64, !llvm.ptr
    return
  }

  // Damage taken from s lies in tile rows r0..r1 and columns of mask,
  // and is not empty.
  func.func private @damage_within(%s: !llvm.ptr, %r0: i64, %r1: i64, %mask: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%d, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    %n = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %all1 = arith.constant -1 : i64
    %out = arith.xori %mask, %all1 : i64
    %ok = scf.for %r = %c0 to %c64 step %c1 iter_args(%a = %some) -> (i1) : i64 {
      %bits = layout.load %d, @dirty::@bits[%r] : !llvm.ptr -> i64
      %ge = arith.cmpi sge, %r, %r0 : i64
      %le = arith.cmpi sle, %r, %r1 : i64
      %in = arith.andi %ge, %le : i1
      %allowed = arith.select %in, %out, %all1 : i64
      %bad = arith.andi %bits, %allowed : i64
      %clean = arith.cmpi eq, %bad, %c0 : i64
      %a1 = arith.andi %a, %clean : i1
      scf.yield %a1 : i1
    }
    return %ok : i1
  }

  // Label `which` of g equals the n bytes at want.
  func.func private @label_is(%g: !llvm.ptr, %which: i64, %want: !llvm.ptr, %n: i64) -> i1 {
    %c32 = arith.constant 32 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %l = llvm.call @graph_label(%g, %which, %buf, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %len = arith.cmpi eq, %l, %n : i64
    %r = scf.if %len -> (i1) {
      %e = func.call @t_memeq(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_graph_damage() -> i64 attributes {test.pure} {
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
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c320 = arith.constant 320 : i64
    %c512 = arith.constant 512 : i64
    %c1000 = arith.constant 1000 : i64
    %black = arith.constant 0xFF000000 : i64
    %upm = layout.constant @GRAPH_UNIT_PERMILLE
    %thr = arith.constant 800 : i64
    %s = llvm.call @scene_new(%c512, %c320, %c64, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    // A new scene starts damaged everywhere: take that first.
    %all = arith.constant -1 : i64
    %c0r = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %d00 = func.call @damage_within(%s, %c0r, %c63, %all) : (!llvm.ptr, i64, i64, i64) -> i1
    %ssz = layout.size @graph_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st, %upm, %c60, %c1, %thr, %c1000, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %g = llvm.call @graph_new(%s, %c64, %c64, %c256, %c128, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %made = llvm.icmp "ne" %g, %z : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^run, ^done(%e0 : i64)
  ^run:
    // The box (64, 64) - (320, 192): tile rows 1..2, columns 1..4.
    %mask = arith.constant 30 : i64
    %d0 = func.call @damage_within(%s, %c1, %c2, %mask) : (!llvm.ptr, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%e0, %d0, %c2) : (i64, i1, i64) -> i64
    %v500 = arith.constant 500 : i64
    %p1 = llvm.call @graph_push(%g, %v500) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %p1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %d1 = func.call @damage_within(%s, %c1, %c2, %mask) : (!llvm.ptr, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %d1, %c4) : (i64, i1, i64) -> i64
    // Past the threshold: state colours and the onset marker, still in
    // the box.
    %v900 = arith.constant 900 : i64
    %p2 = llvm.call @graph_push(%g, %v900) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %p2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %d2 = func.call @damage_within(%s, %c1, %c2, %mask) : (!llvm.ptr, i64, i64, i64) -> i1
    %e5 = func.call @t_expect(%e4, %d2, %c6) : (i64, i1, i64) -> i64
    %s90 = llvm.mlir.addressof @gt_s90 : !llvm.ptr
    %l0 = func.call @label_is(%g, %c0, %s90, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e6 = func.call @t_expect(%e5, %l0, %c7) : (i64, i1, i64) -> i64
    // A fixed 0..1000 permille axis, 3 labels: 0, 50 %, 100 %.
    %ax = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @graph_axis(%g, %ax) : (!llvm.ptr, !llvm.ptr) -> i64
    %p1a = llvm.getelementptr %ax[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %top = llvm.load %p1a : !llvm.ptr -> i64
    %e7 = func.call @t_expect_eq(%e6, %k, %c3, %c8) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %top, %c1000, %c9) : (i64, i64, i64, i64) -> i64
    %s50 = llvm.mlir.addressof @gt_s50 : !llvm.ptr
    %s100 = llvm.mlir.addressof @gt_s100 : !llvm.ptr
    %l1 = func.call @label_is(%g, %c1, %s50, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %l2 = func.call @label_is(%g, %c2, %s100, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %l12 = arith.andi %l1, %l2 : i1
    %e9 = func.call @t_expect(%e8, %l12, %c10) : (i64, i1, i64) -> i64
    // Back below: the state ends, damage stays in the box.
    %v300 = arith.constant 300 : i64
    %p3 = llvm.call @graph_push(%g, %v300) : (!llvm.ptr, i64) -> i64
    %d3 = func.call @damage_within(%s, %c1, %c2, %mask) : (!llvm.ptr, i64, i64, i64) -> i1
    %ok3 = arith.cmpi eq, %p3, %c0 : i64
    %d3k = arith.andi %d3, %ok3 : i1
    %e10 = func.call @t_expect(%e9, %d3k, %c11) : (i64, i1, i64) -> i64
    llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^done(%e10 : i64)
  ^done(%r: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_graph_points() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %c30 = arith.constant 30 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c256 = arith.constant 256 : i64
    %black = arith.constant 0xFF000000 : i64
    %uc = layout.constant @GRAPH_UNIT_COUNT
    %none = layout.constant @GRAPH_NO_THRESHOLD
    %s = llvm.call @scene_new(%c256, %c256, %c64, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %ssz = layout.size @graph_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // 20 px at 2 px per point: 10 points for a window of 30, B = 3.
    func.call @style(%st, %uc, %c30, %c1, %none, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %g = llvm.call @graph_new(%s, %c0, %c0, %c20, %c64, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    // 200 px for a window of 8: B = 1.
    func.call @style(%st, %uc, %c8, %c1, %none, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %h = llvm.call @graph_new(%s, %c0, %c100, %c200, %c64, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %mg = llvm.icmp "ne" %g, %z : !llvm.ptr
    %mh = llvm.icmp "ne" %h, %z : !llvm.ptr
    %made = arith.andi %mg, %mh : i1
    %e0 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^run, ^done(%e0 : i64)
  ^run:
    %ys = llvm.mlir.addressof @gt_ys : !llvm.ptr
    %pe = scf.for %i = %c0 to %c26 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %ys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %r = llvm.call @graph_push(%g, %v) : (!llvm.ptr, i64) -> i64
      %e1 = arith.minsi %e, %r : i64
      scf.yield %e1 : i64
    }
    %e1 = func.call @t_expect_eq(%e0, %pe, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @graph_points(%g, %c0, %out, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %n, %c10, %c3) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @gt_lttb : !llvm.ptr
    %e3 = scf.for %i = %c0 to %c10 step %c1 iter_args(%e = %e2) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %b = llvm.load %q : !llvm.ptr -> i64
      %code = arith.addi %c100, %i : i64
      %e4 = func.call @t_expect_eq(%e, %a, %b, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %e4 : i64
    }
    // Window 8 after 12 samples: 3 (entering) .. 11.
    %pe2 = scf.for %i = %c0 to %c12 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %r = llvm.call @graph_push(%h, %i) : (!llvm.ptr, i64) -> i64
      %e5 = arith.minsi %e, %r : i64
      scf.yield %e5 : i64
    }
    %e4 = func.call @t_expect_eq(%e3, %pe2, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %n2 = llvm.call @graph_points(%h, %c0, %out, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %n2, %c9, %c8) : (i64, i64, i64, i64) -> i64
    %e6 = scf.for %i = %c0 to %c9 step %c1 iter_args(%e = %e5) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %w = arith.addi %i, %c3 : i64
      %code = arith.addi %c200, %i : i64
      %e7 = func.call @t_expect_eq(%e, %a, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %e7 : i64
    }
    // Wider (60 px, 30 points: B = 1): every sample; back to 20 px: the
    // picks made again from the kept samples are batch LTTB's again.
    %c60 = arith.constant 60 : i64
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %rz = llvm.call @graph_resize(%g, %c0, %c0, %c60, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %rz, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %n3 = llvm.call @graph_points(%g, %c0, %out, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %n3, %c26, %c10) : (i64, i64, i64, i64) -> i64
    %e9 = scf.for %i = %c0 to %c26 step %c1 iter_args(%e = %e8) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %code = arith.addi %c300, %i : i64
      %e10 = func.call @t_expect_eq(%e, %a, %i, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %e10 : i64
    }
    %rz2 = llvm.call @graph_resize(%g, %c0, %c0, %c20, %c64) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %e10 = func.call @t_expect_eq(%e9, %rz2, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %n4 = llvm.call @graph_points(%g, %c0, %out, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %n4, %c10, %c13) : (i64, i64, i64, i64) -> i64
    %e12 = scf.for %i = %c0 to %c10 step %c1 iter_args(%e = %e11) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %b = llvm.load %q : !llvm.ptr -> i64
      %code = arith.addi %c400, %i : i64
      %e13 = func.call @t_expect_eq(%e, %a, %b, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %e13 : i64
    }
    llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
    llvm.call @graph_free(%h) : (!llvm.ptr) -> ()
    cf.br ^done(%e12 : i64)
  ^done(%r: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_graph_axis() -> i64 attributes {test.pure} {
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
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c1000 = arith.constant 1000 : i64
    %black = arith.constant 0xFF000000 : i64
    %ubs = layout.constant @GRAPH_UNIT_BYTES_S
    %none = layout.constant @GRAPH_NO_THRESHOLD
    %s = llvm.call @scene_new(%c256, %c256, %c64, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %ssz = layout.size @graph_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st, %ubs, %c60, %c1, %none, %c0, %c1000) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %g = llvm.call @graph_new(%s, %c0, %c0, %c256, %c128, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %made = llvm.icmp "ne" %g, %z : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^run, ^done(%e0 : i64)
  ^run:
    // 1.5 MB/s, 3 labels wanted: 0, 0.5, 1.0, 1.5 MB/s (k = 4).
    %v = arith.constant 1500000 : i64
    %p = llvm.call @graph_push(%g, %v) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%e0, %p, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %ax = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @graph_axis(%g, %ax) : (!llvm.ptr, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %ax[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %ax[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %top = llvm.load %p1 : !llvm.ptr -> i64
    %dec = llvm.load %p2 : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %k, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %top, %v, %c4) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %dec, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %a = llvm.mlir.addressof @gt_mb05 : !llvm.ptr
    %b = llvm.mlir.addressof @gt_mb10 : !llvm.ptr
    %c = llvm.mlir.addressof @gt_mb15 : !llvm.ptr
    %d = llvm.mlir.addressof @gt_mb150 : !llvm.ptr
    %l1 = func.call @label_is(%g, %c1, %a, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %l2 = func.call @label_is(%g, %c2, %b, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %l3 = func.call @label_is(%g, %c3, %c, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %l0 = func.call @label_is(%g, %c0, %d, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %l1, %c6) : (i64, i1, i64) -> i64
    %e6 = func.call @t_expect(%e5, %l2, %c7) : (i64, i1, i64) -> i64
    %e7 = func.call @t_expect(%e6, %l3, %c8) : (i64, i1, i64) -> i64
    %e8 = func.call @t_expect(%e7, %l0, %c9) : (i64, i1, i64) -> i64
    // A resize keeps the axis and moves the labels.
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %rs = llvm.call @graph_resize(%g, %c32, %c32, %c128, %c128) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %rs, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %l4 = func.call @label_is(%g, %c3, %c, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e10 = func.call @t_expect(%e9, %l4, %c11) : (i64, i1, i64) -> i64
    llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^done(%e10 : i64)
  ^done(%r: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_graph_format() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %cases = llvm.mlir.addressof @gt_fmt : !llvm.ptr
    %text = llvm.mlir.addressof @gt_fmt_text : !llvm.ptr
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c10 step %c1 iter_args(%e = %c0, %at = %c0) -> (i64, i64) : i64 {
      %b = arith.muli %i, %c3 : i64
      %b1 = arith.addi %b, %c1 : i64
      %b2 = arith.addi %b, %c2 : i64
      %pu = llvm.getelementptr %cases[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pv = llvm.getelementptr %cases[%b1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pl = llvm.getelementptr %cases[%b2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %u = llvm.load %pu : !llvm.ptr -> i64
      %v = llvm.load %pv : !llvm.ptr -> i64
      %l = llvm.load %pl : !llvm.ptr -> i64
      %n = llvm.call @graph_format(%u, %v, %buf, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
      %want = llvm.getelementptr %text[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %code = arith.addi %c100, %i : i64
      %e1 = func.call @t_expect_eq(%e, %n, %l, %code) : (i64, i64, i64, i64) -> i64
      %eqn = arith.cmpi eq, %n, %l : i64
      %same = scf.if %eqn -> (i1) {
        %m = func.call @t_memeq(%buf, %want, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %e2 = func.call @t_expect(%e1, %same, %code) : (i64, i1, i64) -> i64
      %at1 = arith.addi %at, %l : i64
      %at2 = arith.addi %at1, %c1 : i64
      scf.yield %e2, %at2 : i64, i64
    }
    %upm = layout.constant @GRAPH_UNIT_PERMILLE
    %m1 = arith.constant -1 : i64
    %v425 = arith.constant 425 : i64
    %f0 = llvm.call @graph_format(%upm, %m1, %buf, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%r#0, %f0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %f1 = llvm.call @graph_format(%c5, %v425, %buf, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %f1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %f2 = llvm.call @graph_format(%upm, %v425, %buf, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %f2, %enospc, %c3) : (i64, i64, i64, i64) -> i64
    return %e3 : i64
  }

  func.func @test_graph_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %black = arith.constant 0xFF000000 : i64
    %einval = arith.constant -22 : i64
    %uc = layout.constant @GRAPH_UNIT_COUNT
    %none = layout.constant @GRAPH_NO_THRESHOLD
    %z = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @scene_new(%c256, %c256, %c64, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %small = llvm.call @scene_new(%c256, %c256, %c10, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %ssz = layout.size @graph_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // A window of 1 is invalid.
    func.call @style(%st, %uc, %c1, %c2, %none, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %g0 = llvm.call @graph_new(%s, %c0, %c0, %c64, %c64, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %g0, %z : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %n0, %c1) : (i64, i1, i64) -> i64
    // No room for GRAPH_CMDS commands.
    func.call @style(%st, %uc, %c64, %c2, %none, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %g1 = llvm.call @graph_new(%small, %c0, %c0, %c64, %c64, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %g1, %z : !llvm.ptr
    %e1 = func.call @t_expect(%e0, %n1, %c2) : (i64, i1, i64) -> i64
    %cnt = layout.load %small, @scene::@count : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %cnt, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // Two series: graph_push refuses, rows must be non-negative.
    %g = llvm.call @graph_new(%s, %c0, %c0, %c64, %c64, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %made = llvm.icmp "ne" %g, %z : !llvm.ptr
    %e3 = func.call @t_expect(%e2, %made, %c4) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^run, ^done(%e3 : i64)
  ^run:
    %p = llvm.call @graph_push(%g, %c1) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %p, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %row = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %m1 = arith.constant -1 : i64
    llvm.store %c1, %row : i64, !llvm.ptr
    %r1 = llvm.getelementptr %row[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %m1, %r1 : i64, !llvm.ptr
    %q = llvm.call @graph_push_row(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %q, %einval, %c6) : (i64, i64, i64, i64) -> i64
    llvm.store %c4, %r1 : i64, !llvm.ptr
    %q2 = llvm.call @graph_push_row(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i64
    %c7 = arith.constant 7 : i64
    %e6 = func.call @t_expect_eq(%e5, %q2, %c0, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^done(%e6 : i64)
  ^done(%r: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%small) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // graph_push_rows: the 26 samples in one call give the same points as
  // 26 pushes (batch LTTB's), a negative value refuses the whole batch,
  // and graph_clear empties the graph.
  func.func @test_graph_rows() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %c30 = arith.constant 30 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c256 = arith.constant 256 : i64
    %black = arith.constant 0xFF000000 : i64
    %einval = arith.constant -22 : i64
    %uc = layout.constant @GRAPH_UNIT_COUNT
    %none = layout.constant @GRAPH_NO_THRESHOLD
    %z = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @scene_new(%c256, %c256, %c64, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %ssz = layout.size @graph_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st, %uc, %c30, %c1, %none, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %g = llvm.call @graph_new(%s, %c0, %c0, %c20, %c64, %st) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %made = llvm.icmp "ne" %g, %z : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^run, ^done(%e0 : i64)
  ^run:
    %ys = llvm.mlir.addressof @gt_ys : !llvm.ptr
    %bad = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %m1 = arith.constant -1 : i64
    llvm.store %c5, %bad : i64, !llvm.ptr
    %b1 = llvm.getelementptr %bad[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %m1, %b1 : i64, !llvm.ptr
    %rb = llvm.call @graph_push_rows(%g, %bad, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%e0, %rb, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %r = llvm.call @graph_push_rows(%g, %ys, %c26) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %r, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @graph_points(%g, %c0, %out, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %n, %c10, %c4) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @gt_lttb : !llvm.ptr
    %e4 = scf.for %i = %c0 to %c10 step %c1 iter_args(%e = %e3) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %b = llvm.load %q : !llvm.ptr -> i64
      %code = arith.addi %c100, %i : i64
      %e5 = func.call @t_expect_eq(%e, %a, %b, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %e5 : i64
    }
    %rc = llvm.call @graph_clear(%g) : (!llvm.ptr) -> i64
    %n0 = llvm.call @graph_points(%g, %c0, %out, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %e5 = func.call @t_expect_eq(%e4, %rc, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %n0, %c0, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^done(%e6 : i64)
  ^done(%res: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %res : i64
  }
}
