// The desktop chrome (desktop/chrome.mlir: bar, dock, notification cards,
// OSD).  Pure: the bar's value formats (percent, byte rates in four
// characters with unit carry, the network pair), the CPU warning's
// consecutive-sample count and the store's colour thresholds, the dock's
// hit test (tiles and the gaps between them at scales 1 and 2), the OSD's
// volume step (clamped) and the cards' stacking.
// test_ui_chrome (case desktop, after the hub's tests in table order: the
// hub's own tests need the boot's first desktop_boot) starts the chrome
// over the hub those tests left and drives it through
// tools/desktop_input.py: the bar is reported ("chrome: presented ...",
// the wall clock frozen by desktop.time=) and held for the screendump
// check ("DESKTOP HOLD chrome"); a tablet click on workspace pip 3
// switches to workspace 3; a click on the display's bottom edge reveals
// the dock, the tablet jumping to the display's centre ("DESKTOP MOVE":
// it leaves the edge without ever entering the dock) hides it, back on
// the edge it rises again, and a click on the test app's tile launches
// it; an EV_NOTICE
// (what the shell's `notify` command posts) shows a card and a click on
// it dismisses it; the volume-up key raises the master volume by OSD_STEP
// and shows the OSD, which hides after its hold.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @bar_fmt_pct(!llvm.ptr, i64, i64) -> i64
  llvm.func @bar_fmt_rate(!llvm.ptr, i64, i64) -> i64
  llvm.func @bar_fmt_net(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bar_cpu_hot(i64, i64) -> i64
  llvm.func @bar_store_role(i64, i64) -> i64
  llvm.func @bar_title_fit(i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bar_title_x(i64, i64, i64, i64) -> i64
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @dock_hit(i64, i64, i64) -> i64
  llvm.func @osd_step(i64, i64) -> i64
  llvm.func @cards_stack(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_available() -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @desktop_boot() -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @desk_workspaces(!llvm.ptr) -> i64
  llvm.func @desk_apps(!llvm.ptr, i64) -> i64
  llvm.func @desk_app_register(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @notify_start() -> i64
  llvm.func @notify_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @audio_volume() -> i64
  llvm.func @audio_set_volume(i64) -> i64
  llvm.func @chrome_start() -> i64
  llvm.func @bar_shown() -> i1
  llvm.func @dock_shown() -> i1
  llvm.func @cards_shown() -> i64
  llvm.func @osd_shown() -> i1

  llvm.mlir.global internal constant @r0b("0B")
  llvm.mlir.global internal constant @r999b("999B")
  llvm.mlir.global internal constant @r1k("1.0K")
  llvm.mlir.global internal constant @r12k("1.2K")
  llvm.mlir.global internal constant @r99k("9.9K")
  llvm.mlir.global internal constant @r10k("10K")
  llvm.mlir.global internal constant @r999k("999K")
  llvm.mlir.global internal constant @r1m("1.0M")
  llvm.mlir.global internal constant @r25g("2.5G")
  llvm.mlir.global internal constant @p100("100%")
  llvm.mlir.global internal constant @net("\E2\86\931.2K \E2\86\910B")
  llvm.mlir.global internal constant @t_monitor("Monitor")
  llvm.mlir.global internal constant @t_mon("Mon\E2\80\A6")
  llvm.mlir.global internal constant @t_mo("Mo\E2\80\A6")
  llvm.mlir.global internal constant @heights(dense<[100, 60, 80]> : tensor<3xi64>) : !llvm.array<3 x i64>

  llvm.mlir.global internal constant @msg_nogpu("chrome: no gpu, chrome test skipped\0A\00")
  llvm.mlir.global internal constant @msg_keys("DESKTOP KEYS \00")
  llvm.mlir.global internal constant @msg_click("DESKTOP CLICK \00")
  llvm.mlir.global internal constant @msg_move("DESKTOP MOVE \00")
  llvm.mlir.global internal constant @msg_hold("DESKTOP HOLD chrome\0A\00")
  llvm.mlir.global internal constant @msg_sp(" \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @tag("chrome\00")
  llvm.mlir.global internal constant @combo_vol("volume_up\00")
  llvm.mlir.global internal constant @app_id("chrometest\00")
  llvm.mlir.global internal constant @app_name("Chrome test\00")
  llvm.mlir.global internal constant @app_icon("image\00")
  llvm.mlir.global internal constant @notice("HelloWorld")
  llvm.mlir.global internal @launches(0 : i64) {alignment = 8 : i64} : i64

  //===-- pure --------------------------------------------------------------===//

  // fmt(v) into a buffer equals want (n bytes): kind 0 rate, 1 percent.
  func.func private @fmt_is(%acc: i64, %kind: i64, %v: i64, %want: !llvm.ptr, %n: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i32
    %false = arith.constant false
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %isr = arith.cmpi eq, %kind, %c0 : i64
    %k = scf.if %isr -> (i64) {
      %r = llvm.call @bar_fmt_rate(%buf, %c16, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %r : i64
    } else {
      %r = llvm.call @bar_fmt_pct(%buf, %c16, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %r : i64
    }
    %same = arith.cmpi eq, %k, %n : i64
    %ok = scf.if %same -> (i1) {
      %c = llvm.call @memcmp(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z : i32
      scf.yield %e : i1
    } else {
      scf.yield %false : i1
    }
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_chrome_bar_format() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %r0b = llvm.mlir.addressof @r0b : !llvm.ptr
    %r999b = llvm.mlir.addressof @r999b : !llvm.ptr
    %r1k = llvm.mlir.addressof @r1k : !llvm.ptr
    %r12k = llvm.mlir.addressof @r12k : !llvm.ptr
    %r99k = llvm.mlir.addressof @r99k : !llvm.ptr
    %r10k = llvm.mlir.addressof @r10k : !llvm.ptr
    %r999k = llvm.mlir.addressof @r999k : !llvm.ptr
    %r1m = llvm.mlir.addressof @r1m : !llvm.ptr
    %r25g = llvm.mlir.addressof @r25g : !llvm.ptr
    %p100 = llvm.mlir.addressof @p100 : !llvm.ptr
    %v999 = arith.constant 999 : i64
    %v1000 = arith.constant 1000 : i64
    %v1234 = arith.constant 1234 : i64
    %v9949 = arith.constant 9949 : i64
    %v9950 = arith.constant 9950 : i64
    %v999499 = arith.constant 999499 : i64
    %v999500 = arith.constant 999500 : i64
    %v25g = arith.constant 2500000000 : i64
    %v100 = arith.constant 100 : i64
    %a1 = func.call @fmt_is(%c0, %c0, %c0, %r0b, %c2, %c1) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a2 = func.call @fmt_is(%a1, %c0, %v999, %r999b, %c4, %c2) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a3 = func.call @fmt_is(%a2, %c0, %v1000, %r1k, %c4, %c3) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a4 = func.call @fmt_is(%a3, %c0, %v1234, %r12k, %c4, %c4) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %k11 = arith.constant 11 : i64
    %a5 = func.call @fmt_is(%a4, %c0, %v9949, %r99k, %c4, %k5) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a6 = func.call @fmt_is(%a5, %c0, %v9950, %r10k, %c3, %k6) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a7 = func.call @fmt_is(%a6, %c0, %v999499, %r999k, %c4, %k7) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a8 = func.call @fmt_is(%a7, %c0, %v999500, %r1m, %c4, %k8) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a9 = func.call @fmt_is(%a8, %c0, %v25g, %r25g, %c4, %k9) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a10 = func.call @fmt_is(%a9, %c1, %v100, %p100, %c4, %k10) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    // The network pair.
    %c32 = arith.constant 32 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @bar_fmt_net(%buf, %c32, %v1234, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @net : !llvm.ptr
    %wl = arith.constant 13 : i64
    %ln = arith.cmpi eq, %n, %wl : i64
    %cm = llvm.call @memcmp(%buf, %want, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %eq = arith.cmpi eq, %cm, %z : i32
    %ok = arith.andi %ln, %eq : i1
    %a11 = func.call @t_expect(%a10, %ok, %k11) : (i64, i1, i64) -> i64
    return %a11 : i64
  }

  func.func @test_chrome_bar_state() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %busy = arith.constant 950 : i64
    %idle = arith.constant 899 : i64
    %ink1 = layout.constant @TH_INK1
    %warn = layout.constant @TH_WARNING
    %crit = layout.constant @TH_CRITICAL
    // Five busy samples in a row warn; one quiet sample clears it.
    %h = scf.for %i = %c0 to %c4 step %c1 iter_args(%x = %c0) -> (i64) : i64 {
      %y = llvm.call @bar_cpu_hot(%x, %busy) : (i64, i64) -> i64
      scf.yield %y : i64
    }
    %a1 = func.call @t_expect_eq(%c0, %h, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %h5 = llvm.call @bar_cpu_hot(%h, %busy) : (i64, i64) -> i64
    %h6 = llvm.call @bar_cpu_hot(%h5, %busy) : (i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %h6, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %h7 = llvm.call @bar_cpu_hot(%h6, %idle) : (i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %h7, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // Store thresholds; no store; a 4 TiB store.
    %t1000 = arith.constant 1000 : i64
    %u899 = arith.constant 899 : i64
    %u900 = arith.constant 900 : i64
    %u980 = arith.constant 980 : i64
    %r0 = llvm.call @bar_store_role(%c0, %c0) : (i64, i64) -> i64
    %r1 = llvm.call @bar_store_role(%u899, %t1000) : (i64, i64) -> i64
    %r2 = llvm.call @bar_store_role(%u900, %t1000) : (i64, i64) -> i64
    %r3 = llvm.call @bar_store_role(%u980, %t1000) : (i64, i64) -> i64
    %big = arith.constant 4398046511104 : i64
    %bigu = arith.constant 4389249003520 : i64
    %r4 = llvm.call @bar_store_role(%bigu, %big) : (i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r0, %ink1, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %r1, %ink1, %c5) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %a6 = func.call @t_expect_eq(%a5, %r2, %warn, %k6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %r3, %crit, %k7) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %r4, %crit, %k8) : (i64, i64, i64, i64) -> i64
    return %a8 : i64
  }

  // Advance width of str[0, n) in Title at px (FACE_SANS_SEMIBOLD).
  func.func private @title_w(%px: i64, %str: !llvm.ptr, %n: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %face = layout.constant @FACE_SANS_SEMIBOLD
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @text_measure(%face, %px, %str, %n, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %w = llvm.load %out : !llvm.ptr -> i64
    return %w : i64
  }

  // The bar's title at scale 2 (Title 15 px x 2): whole when it fits, cut
  // with an ellipsis to the span, hidden below BAR_TITLE_MIN code points
  // before the ellipsis; placed centred, else inside the free span.
  func.func @test_chrome_bar_title() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c30 = arith.constant 30 : i64
    %c64 = arith.constant 64 : i64
    %wide = arith.constant 10000 : i64
    %z = arith.constant 0 : i32
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %mon = llvm.mlir.addressof @t_monitor : !llvm.ptr
    %n1 = llvm.call @bar_title_fit(%c30, %mon, %c7, %wide, %buf, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c7, %c1) : (i64, i64, i64, i64) -> i64
    // Exactly "Mon…" wide: three code points before the ellipsis show.
    %t3 = llvm.mlir.addressof @t_mon : !llvm.ptr
    %w3 = func.call @title_w(%c30, %t3, %c6) : (i64, !llvm.ptr, i64) -> i64
    %n2 = llvm.call @bar_title_fit(%c30, %mon, %c7, %w3, %buf, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %n2, %c6, %c2) : (i64, i64, i64, i64) -> i64
    %cm = llvm.call @memcmp(%buf, %t3, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %cm, %z : i32
    %a3 = func.call @t_expect(%a2, %same, %c3) : (i64, i1, i64) -> i64
    // Exactly "Mo…" wide: two would show, so nothing does.
    %t2 = llvm.mlir.addressof @t_mo : !llvm.ptr
    %w2 = func.call @title_w(%c30, %t2, %c5) : (i64, !llvm.ptr, i64) -> i64
    %n3 = llvm.call @bar_title_fit(%c30, %mon, %c7, %w2, %buf, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %n3, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // A title of two code points that fits whole shows; no span, nothing.
    %n4 = llvm.call @bar_title_fit(%c30, %mon, %c2, %wide, %buf, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %n4, %c2, %c5) : (i64, i64, i64, i64) -> i64
    %m5 = arith.constant -5 : i64
    %n5 = llvm.call @bar_title_fit(%c30, %mon, %c7, %m5, %buf, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %n5, %c0, %c6) : (i64, i64, i64, i64) -> i64
    // 1920 wide, a 200 px title: centred (860) when [100, 1800) holds it,
    // left of the status group at r = 1000 (800), right of the pips at
    // l = 900 (900).
    %dw = arith.constant 1920 : i64
    %tw = arith.constant 200 : i64
    %l100 = arith.constant 100 : i64
    %l400 = arith.constant 400 : i64
    %l900 = arith.constant 900 : i64
    %r1000 = arith.constant 1000 : i64
    %r1800 = arith.constant 1800 : i64
    %x1 = llvm.call @bar_title_x(%dw, %tw, %l100, %r1800) : (i64, i64, i64, i64) -> i64
    %x2 = llvm.call @bar_title_x(%dw, %tw, %l400, %r1000) : (i64, i64, i64, i64) -> i64
    %x3 = llvm.call @bar_title_x(%dw, %tw, %l900, %r1800) : (i64, i64, i64, i64) -> i64
    %v860 = arith.constant 860 : i64
    %v800 = arith.constant 800 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %a7 = func.call @t_expect_eq(%a6, %x1, %v860, %c7) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %x2, %v800, %k8) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %x3, %l900, %k9) : (i64, i64, i64, i64) -> i64
    return %a9 : i64
  }

  func.func @test_chrome_geometry() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %x7 = arith.constant 7 : i64
    %x8 = arith.constant 8 : i64
    %x55 = arith.constant 55 : i64
    %x56 = arith.constant 56 : i64
    %x64 = arith.constant 64 : i64
    %x120 = arith.constant 120 : i64
    %x16 = arith.constant 16 : i64
    %x130 = arith.constant 130 : i64
    // Scale 1: tiles at [8, 56), [64, 112), ...
    %h1 = llvm.call @dock_hit(%x8, %c2, %c1) : (i64, i64, i64) -> i64
    %h2 = llvm.call @dock_hit(%x55, %c2, %c1) : (i64, i64, i64) -> i64
    %h3 = llvm.call @dock_hit(%x56, %c2, %c1) : (i64, i64, i64) -> i64
    %h4 = llvm.call @dock_hit(%x64, %c2, %c1) : (i64, i64, i64) -> i64
    %h5 = llvm.call @dock_hit(%x7, %c2, %c1) : (i64, i64, i64) -> i64
    %h6 = llvm.call @dock_hit(%x120, %c2, %c1) : (i64, i64, i64) -> i64
    // Scale 2: tiles at [16, 112), [128, 224).
    %h7 = llvm.call @dock_hit(%x16, %c2, %c2) : (i64, i64, i64) -> i64
    %h8 = llvm.call @dock_hit(%x130, %c2, %c2) : (i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %h1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %h2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %h3, %m1, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %h4, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %h5, %m1, %c5) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %a6 = func.call @t_expect_eq(%a5, %h6, %m1, %k6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %h7, %c0, %k7) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %h8, %c1, %k8) : (i64, i64, i64, i64) -> i64
    // OSD steps, clamped.
    %v50 = arith.constant 50 : i64
    %v55 = arith.constant 55 : i64
    %v98 = arith.constant 98 : i64
    %v100 = arith.constant 100 : i64
    %s1 = llvm.call @osd_step(%v50, %c1) : (i64, i64) -> i64
    %s2 = llvm.call @osd_step(%v98, %c1) : (i64, i64) -> i64
    %s3 = llvm.call @osd_step(%c3, %m1) : (i64, i64) -> i64
    %s4 = llvm.call @osd_step(%v100, %c1) : (i64, i64) -> i64
    %k9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %s1, %v55, %k9) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %s2, %v100, %k9) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %s3, %c0, %k9) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %s4, %v100, %k9) : (i64, i64, i64, i64) -> i64
    // Cards stack from the top, gap apart.
    %hs = llvm.mlir.addressof @heights : !llvm.ptr
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %top = arith.constant 40 : i64
    %end = llvm.call @cards_stack(%hs, %c3, %top, %x8, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %y1p = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %y2p = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %y0 = llvm.load %out : !llvm.ptr -> i64
    %y1 = llvm.load %y1p : !llvm.ptr -> i64
    %y2 = llvm.load %y2p : !llvm.ptr -> i64
    %w148 = arith.constant 148 : i64
    %w216 = arith.constant 216 : i64
    %w304 = arith.constant 304 : i64
    %k10 = arith.constant 10 : i64
    %a13 = func.call @t_expect_eq(%a12, %y0, %top, %k10) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %y1, %w148, %k10) : (i64, i64, i64, i64) -> i64
    %a15 = func.call @t_expect_eq(%a14, %y2, %w216, %k10) : (i64, i64, i64, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %end, %w304, %k10) : (i64, i64, i64, i64) -> i64
    return %a16 : i64
  }

  //===-- the chrome on the hub (case desktop) ------------------------------===//

  func.func private @launch(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @launches : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    return %c0 : i64
  }

  func.func private @ask_keys(%combo: !llvm.ptr) {
    %m = llvm.mlir.addressof @msg_keys : !llvm.ptr
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%combo) : (!llvm.ptr) -> ()
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // "DESKTOP CLICK x y w h" (w x h the display).
  func.func private @ask_click(%x: i64, %y: i64, %w: i64, %h: i64) {
    %m = llvm.mlir.addressof @msg_click : !llvm.ptr
    %sp = llvm.mlir.addressof @msg_sp : !llvm.ptr
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%x) : (i64) -> ()
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%y) : (i64) -> ()
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w) : (i64) -> ()
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%h) : (i64) -> ()
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // "DESKTOP MOVE x y w h": the tablet jumps there, no click.
  func.func private @ask_move(%x: i64, %y: i64, %w: i64, %h: i64) {
    %m = llvm.mlir.addressof @msg_move : !llvm.ptr
    %sp = llvm.mlir.addressof @msg_sp : !llvm.ptr
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%x) : (i64) -> ()
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%y) : (i64) -> ()
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w) : (i64) -> ()
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%h) : (i64) -> ()
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Condition kind now: 0 bar shown, 1 current workspace == v, 2 dock
  // shown == v, 3 launches == v, 4 cards shown == v, 5 OSD shown == v, 6
  // volume == v.
  func.func private @holds(%kind: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %ki = arith.index_cast %kind : i64 to index
    %r = scf.index_switch %ki -> i1
    case 0 {
      %b = llvm.call @bar_shown() : () -> i1
      scf.yield %b : i1
    }
    case 1 {
      %ws = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %e = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
      %cur = llvm.load %ws : !llvm.ptr -> i64
      %b = arith.cmpi eq, %cur, %v : i64
      scf.yield %b : i1
    }
    case 2 {
      %sh = llvm.call @dock_shown() : () -> i1
      %n = arith.extui %sh : i1 to i64
      %b = arith.cmpi eq, %n, %v : i64
      scf.yield %b : i1
    }
    case 3 {
      %g = llvm.mlir.addressof @launches : !llvm.ptr
      %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %b = arith.cmpi eq, %n, %v : i64
      scf.yield %b : i1
    }
    case 4 {
      %n = llvm.call @cards_shown() : () -> i64
      %b = arith.cmpi eq, %n, %v : i64
      scf.yield %b : i1
    }
    case 5 {
      %s = llvm.call @osd_shown() : () -> i1
      %n = arith.extui %s : i1 to i64
      %b = arith.cmpi eq, %n, %v : i64
      scf.yield %b : i1
    }
    default {
      %n = llvm.call @audio_volume() : () -> i64
      %b = arith.cmpi eq, %n, %v : i64
      scf.yield %b : i1
    }
    return %r : i1
  }

  // Waits up to 10 s (the host answers over QMP) for the condition.
  func.func private @until(%kind: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 500 : i64
    %tick = arith.constant 20000000 : i64
    %false = arith.constant false
    %r:2 = scf.while (%i = %c0, %ok = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %i, %n : i64
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %go = arith.andi %more, %nok : i1
      scf.condition(%go) %i, %ok : i64, i1
    } do {
    ^bb0(%i: i64, %ok: i1):
      %h = func.call @holds(%kind, %v) : (i64, i64) -> i1
      %t2 = arith.constant true
      %wait = arith.xori %h, %t2 : i1
      scf.if %wait {
        %s = llvm.call @sleep_ns(%tick) : (i64) -> i1
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %h : i64, i1
    }
    return %r#1 : i1
  }

  func.func private @pause(%ms: i64) {
    %mega = arith.constant 1000000 : i64
    %ns = arith.muli %ms, %mega : i64
    %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
    return
  }

  // The test app's index among desk_apps (-1: absent) and the app count.
  func.func private @app_index() -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = arith.constant 0 : i32
    %nmax = layout.constant @DESK_APPS
    %sz = layout.size @desk_app
    %bytes = arith.muli %sz, %nmax : i64
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %n = llvm.call @desk_apps(%buf, %nmax) : (!llvm.ptr, i64) -> i64
    %id = llvm.mlir.addressof @app_id : !llvm.ptr
    %idl = llvm.call @strlen(%id) : (!llvm.ptr) -> i64
    %idl1 = arith.addi %idl, %c1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %o = arith.muli %i, %sz : i64
      %a = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %aid = layout.addr %a, @desk_app::@id : !llvm.ptr
      %c = llvm.call @memcmp(%aid, %id, %idl1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z : i32
      %v = arith.select %eq, %i, %f : i64
      scf.yield %v : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r, %n : i64, i64
  }

  func.func @test_ui_chrome() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %ebusy = arith.constant -16 : i64
    %eexist = arith.constant -17 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^skip
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^start:
    %r0 = llvm.call @compositor_start() : () -> i64
    %r1 = llvm.call @desktop_boot() : () -> i64
    %r2 = llvm.call @notify_start() : () -> i64
    %ok0 = arith.cmpi sle, %r0, %c0 : i64
    %b0 = arith.cmpi eq, %r0, %c0 : i64
    %b0b = arith.cmpi eq, %r0, %ebusy : i64
    %b1 = arith.cmpi eq, %r1, %c0 : i64
    %b1b = arith.cmpi eq, %r1, %ebusy : i64
    %b2 = arith.cmpi eq, %r2, %c0 : i64
    %b2b = arith.cmpi eq, %r2, %ebusy : i64
    %u0 = arith.ori %b0, %b0b : i1
    %u1 = arith.ori %b1, %b1b : i1
    %u2 = arith.ori %b2, %b2b : i1
    %u01 = arith.andi %u0, %u1 : i1
    %up = arith.andi %u01, %u2 : i1
    %e1 = func.call @t_expect(%c0, %up, %c1) : (i64, i1, i64) -> i64
    %id = llvm.mlir.addressof @app_id : !llvm.ptr
    %name = llvm.mlir.addressof @app_name : !llvm.ptr
    %icon = llvm.mlir.addressof @app_icon : !llvm.ptr
    %lfn = work.fn_addr @launch
    %ar = llvm.call @desk_app_register(%id, %name, %icon, %lfn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %cs = llvm.call @chrome_start() : () -> i64
    %e2 = func.call @t_expect_eq(%e1, %cs, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // The bar, reported with the frozen clock and held for the host.
    %bar = func.call @until(%c0, %c0) : (i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %bar, %c3) : (i64, i1, i64) -> i64
    %settle = arith.constant 300 : i64
    func.call @pause(%settle) : (i64) -> ()
    %tag = llvm.mlir.addressof @tag : !llvm.ptr
    %rr = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %e4 = func.call @t_expect_eq(%e3, %rr, %c0, %c4) : (i64, i64, i64, i64) -> i64
    func.call @pause(%settle) : (i64) -> ()
    %hold = llvm.mlir.addressof @msg_hold : !llvm.ptr
    llvm.call @puts(%hold) : (!llvm.ptr) -> ()
    %holdms = arith.constant 3000 : i64
    func.call @pause(%holdms) : (i64) -> ()
    // Workspace pip 3 (index 2): TH_BAR_PAD + 2 TH_SP_LG + half a pip.
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %de = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %dw = llvm.load %d : !llvm.ptr -> i64
    %dhp = llvm.getelementptr %d[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %dh = llvm.load %dhp : !llvm.ptr -> i64
    %s = llvm.call @compositor_scale() : () -> i64
    %pad = layout.constant @TH_BAR_PAD
    %splg = layout.constant @TH_SP_LG
    %spmd = layout.constant @TH_SP_MD
    %barh = layout.constant @TH_BAR_H
    %px0 = arith.muli %splg, %c2 : i64
    %px1 = arith.addi %pad, %px0 : i64
    %hp = arith.divsi %spmd, %c2 : i64
    %px2 = arith.addi %px1, %hp : i64
    %px = arith.muli %px2, %s : i64
    %bh = arith.muli %barh, %s : i64
    %py = arith.divsi %bh, %c2 : i64
    func.call @ask_click(%px, %py, %dw, %dh) : (i64, i64, i64, i64) -> ()
    %ws = func.call @until(%c1, %c2) : (i64, i64) -> i1
    %e5 = func.call @t_expect(%e4, %ws, %c5) : (i64, i1, i64) -> i64
    // The dock: the bottom edge reveals it, a click on the tile launches.
    %hw = arith.divsi %dw, %c2 : i64
    %edge = arith.subi %dh, %c1 : i64
    func.call @ask_click(%hw, %edge, %dw, %dh) : (i64, i64, i64, i64) -> ()
    %dk = func.call @until(%c2, %c1) : (i64, i64) -> i1
    %e6a = func.call @t_expect(%e5, %dk, %c6) : (i64, i1, i64) -> i64
    %rise = arith.constant 500 : i64
    func.call @pause(%rise) : (i64) -> ()
    // The pointer jumps from the edge to the display's centre without
    // crossing the dock (it only left the edge): the dock hides; back on
    // the edge it rises again.
    %hh = arith.divsi %dh, %c2 : i64
    func.call @ask_move(%hw, %hh, %dw, %dh) : (i64, i64, i64, i64) -> ()
    %dgone = func.call @until(%c2, %c0) : (i64, i64) -> i1
    %k13 = arith.constant 13 : i64
    %e6b = func.call @t_expect(%e6a, %dgone, %k13) : (i64, i1, i64) -> i64
    func.call @ask_move(%hw, %edge, %dw, %dh) : (i64, i64, i64, i64) -> ()
    %dback = func.call @until(%c2, %c1) : (i64, i64) -> i1
    %k14 = arith.constant 14 : i64
    %e6 = func.call @t_expect(%e6b, %dback, %k14) : (i64, i1, i64) -> i64
    func.call @pause(%rise) : (i64) -> ()
    %ai, %an = func.call @app_index() : () -> (i64, i64)
    %icon0 = layout.constant @TH_DOCK_ICON
    %dpad0 = layout.constant @TH_DOCK_PAD
    %sm0 = layout.constant @TH_SP_SM
    %dh0 = layout.constant @TH_DOCK_H
    %out0 = layout.constant @TH_GAP_OUT
    %icn = arith.muli %icon0, %s : i64
    %dpad = arith.muli %dpad0, %s : i64
    %gap = arith.muli %sm0, %s : i64
    %stride = arith.addi %icn, %gap : i64
    %tiles = arith.muli %an, %stride : i64
    %t1 = arith.subi %tiles, %gap : i64
    %p2 = arith.muli %dpad, %c2 : i64
    %dwk = arith.addi %t1, %p2 : i64
    %fx = arith.subi %dw, %dwk : i64
    %dx = arith.divsi %fx, %c2 : i64
    %ax0 = arith.muli %ai, %stride : i64
    %ax1 = arith.addi %dx, %dpad : i64
    %ax2 = arith.addi %ax1, %ax0 : i64
    %hi = arith.divsi %icn, %c2 : i64
    %ax = arith.addi %ax2, %hi : i64
    %dhk = arith.muli %dh0, %s : i64
    %out = arith.muli %out0, %s : i64
    %dy0 = arith.subi %dh, %dhk : i64
    %dy = arith.subi %dy0, %out : i64
    %ay0 = arith.addi %dy, %dpad : i64
    %ay = arith.addi %ay0, %hi : i64
    %found = arith.cmpi sge, %ai, %c0 : i64
    %k7 = arith.constant 7 : i64
    %e7 = func.call @t_expect(%e6, %found, %k7) : (i64, i1, i64) -> i64
    func.call @ask_click(%ax, %ay, %dw, %dh) : (i64, i64, i64, i64) -> ()
    %c3l = arith.constant 3 : i64
    %ln = func.call @until(%c3l, %c1) : (i64, i64) -> i1
    %k8 = arith.constant 8 : i64
    %e8 = func.call @t_expect(%e7, %ln, %k8) : (i64, i1, i64) -> i64
    // A notification card (critical: it waits for the click), dismissed
    // by a click on it.
    %kn = layout.constant @EV_NOTICE
    %crit = layout.constant @NOTICE_CRITICAL
    %txt = llvm.mlir.addressof @notice : !llvm.ptr
    %c10 = arith.constant 10 : i64
    %seq = llvm.call @evbus_post(%kn, %crit, %c5, %txt, %c10) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %k4 = arith.constant 4 : i64
    %card = func.call @until(%k4, %c1) : (i64, i64) -> i1
    %k9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %card, %k9) : (i64, i1, i64) -> i64
    func.call @pause(%settle) : (i64) -> ()
    %nw0 = layout.constant @TH_NOTIF_W
    %nhalf = arith.divsi %nw0, %c2 : i64
    %nr0 = arith.addi %out0, %nhalf : i64
    %nr = arith.muli %nr0, %s : i64
    %cx = arith.subi %dw, %nr : i64
    %cy0 = arith.addi %barh, %out0 : i64
    %cy1 = arith.addi %cy0, %spmd : i64
    %cy = arith.muli %cy1, %s : i64
    func.call @ask_click(%cx, %cy, %dw, %dh) : (i64, i64, i64, i64) -> ()
    %gone = func.call @until(%k4, %c0) : (i64, i64) -> i1
    %nmax = layout.constant @NOTIFY_MAX
    %rsz = layout.size @notification
    %sb = arith.muli %rsz, %nmax : i64
    %snap = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    %left = llvm.call @notify_snapshot(%snap, %nmax) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%snap) : (!llvm.ptr) -> ()
    %none = arith.cmpi eq, %left, %c0 : i64
    %dis = arith.andi %gone, %none : i1
    %k10 = arith.constant 10 : i64
    %e10 = func.call @t_expect(%e9, %dis, %k10) : (i64, i1, i64) -> i64
    // The volume key: one step up, the OSD shows, then fades.
    %v0 = llvm.call @audio_volume() : () -> i64
    %c95 = arith.constant 95 : i64
    %c50 = arith.constant 50 : i64
    %high = arith.cmpi sgt, %v0, %c95 : i64
    scf.if %high {
      %e = llvm.call @audio_set_volume(%c50) : (i64) -> i64
    }
    %v1 = llvm.call @audio_volume() : () -> i64
    %combo = llvm.mlir.addressof @combo_vol : !llvm.ptr
    func.call @ask_keys(%combo) : (!llvm.ptr) -> ()
    %k5 = arith.constant 5 : i64
    %osd = func.call @until(%k5, %c1) : (i64, i64) -> i1
    %want = arith.addi %v1, %c5 : i64
    %vol = func.call @until(%c6, %want) : (i64, i64) -> i1
    %ov = arith.andi %osd, %vol : i1
    %k11 = arith.constant 11 : i64
    %e11 = func.call @t_expect(%e10, %ov, %k11) : (i64, i1, i64) -> i64
    %fade = func.call @until(%k5, %c0) : (i64, i64) -> i1
    %k12 = arith.constant 12 : i64
    %e12 = func.call @t_expect(%e11, %fade, %k12) : (i64, i1, i64) -> i64
    cf.br ^out(%e12 : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
