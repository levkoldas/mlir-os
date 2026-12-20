// System monitor window (docs/DESIGN.md Components, System monitor; docs/SPEC.md
// §17.6): the app "monitor" (name "Monitor", icon "activity"), opened or
// focused by Super + M and by desk_app_launch (dock, launcher).
//
// Look: a tiled window (desk_window_open) whose content is a retained
// scene on TH_WINDOW: a header row with "System" (Title: Geist SemiBold
// TH_PX_TITLE, TH_INK1) and the uptime ("up 1:02:03", "up 3d 4:05:06";
// Geist Mono, TH_INK2, right-aligned), then four cards (TH_RAISED, corners
// TH_R_CONTROL) in one column, or two once the content is at least two
// cards of 10 TH_SP_XL wide: CPU, Memory, Network, Store.  A view too
// short for every card's graph to keep 2 TH_SP_XL of height shows fewer
// cards, dropping them from the end of that order (Store first), so a
// small tile shows CPU alone rather than four empty cards; too short for
// even that, only the header.  A card has its
// Lucide icon (desktop/icon.mlir: cpu, memory, network, store) and title
// (Label: Geist SemiBold TH_PX_LABEL, TH_INK2) above a time-series graph
// (desktop/graph.mlir) of MON_WINDOW one-second samples:
//   CPU      busy permille of all CPUs, axis 0..100 %, TH_WARNING past
//            90 %; below it one thin graph per CPU (no axis, no value)
//            when the card holds them at 2 TH_SP_XL wide and TH_SP_XL
//            tall each with the main graph still 2 TH_SP_XL tall
//   Memory   used bytes, axis 0..total, TH_WARNING past 90 % ("low
//            resources", docs/DESIGN.md State)
//   Network  rx (System Blue, area) and tx (TH_INK2) bytes per second, an
//            automatic axis; the values in the card's title row in Geist
//            Mono ("rx 1.20 MB/s  tx 30.0 kB/s", TH_INK2, right-aligned)
//   Store    used bytes of the default store, axis 0..its size, TH_WARNING
//            past 90 %
// Current values are the graphs' Geist Mono labels.  With the keyboard in
// the window, the focused card wears a 1-device-pixel TH_ACCENT ring
// (a rounded rect one pixel larger behind the card): arrows move the
// focus through the grid, Tab / Shift+Tab to the next / previous card;
// moving it recolours two rings (the Constant Border Rule).  Every length
// is a theme token times the window's scale.
//
// Data.  The window's data source (monitor_source; desktop/sysstat.mlir
// by default) gives the history (sysstat_history: metrics rows, so a
// window never opens empty; store and per-CPU graphs start with the live
// samples), a snapshot (totals, CPU count, uptime) and the 1 Hz
// subscription.  The monitor subscribes only while its window is visible:
// open, on the current workspace and the desktop unlocked (desk_listen:
// each change compares desk_window_workspace of the window with the
// current workspace); hiding unsubscribes, and showing again loads the
// history again (the gap filled from the metrics rows) before
// subscribing.  The kept samples are a history block and a ring of
// MON_WINDOW live rows under one spin lock; a load starts a new epoch.
//
// Tasks.  Scenes are never shared between tasks.  size (hub task) builds
// a new view, a scene of the window's size with its graphs filled from
// the kept samples (graph_push_rows: one draw per graph) and a new
// surface, commits it once (a fresh surface has free buffers: the commit
// cannot wait) and returns it; the scene of a surface has the surface's
// size, so a new size is a new view, built once per landed reflow.  The
// view goes to the monitor task (MON_R_VIEW), which owns it from then on:
// a stackful task blocked on a wait object, woken with request bits by
// the hub callbacks (focus, key, scheme, close, visibility) and by the
// sampler (MON_R_SAMPLE: the sysstat callback only appends the row, under
// the lock).  For each wake it frees a closed window's view, adopts a new
// view (freeing the old: the compositor keeps its own reference while it
// shows it), subscribes or unsubscribes, then brings the view up to date:
// new live rows pushed (or every graph cleared and refilled after a
// load), the uptime and network texts, the rings, the colours when the
// scheme or a total changed; and commits only when the scene has damage.
// An idle or hidden monitor costs nothing.  The first view after an open
// is reported (compositor_report "monitor": "monitor: presented WxH
// sha256 ..." once it is on screen without motion).
//
// API:
//   monitor_start() -> 0 | -EBUSY (started) | -ENODEV (no desktop) |
//       -ENOMEM | hub error: registers the app, Super + M and the listener,
//       starts the task (kmain, after desktop_boot)
//   monitor_source(src) -> 0 | -EBUSY (window open) | -ENODEV: a new data
//       source (@mon_src, guest/layout/monitor.mlir, copied)
//   monitor_stat(key) -> value | -EINVAL | -ENODEV   (MON_ST_*)
//   monitor_surface() -> the newest view's surface | null
//   monitor_layout(w, h, scale, ncpu, geom)   the @mon_geom of a w x h
//       view: the cards shown, columns, card and graph rects (pure)
//   monitor_uptime(ns, buf) -> bytes (at least 24 bytes of buf; pure)
//   monitor_focus_next(cur, dir, cols, n) -> card: dir 0 left, 1 right,
//       2 up, 3 down, 4 next, 5 previous among n cards (at least 1) in a
//       grid of cols columns (pure)
// Costs: a view build O(cards x MON_WINDOW + text); a sample O(graph
// points + text edits) per graph; a focus move two colour edits.
// State: @monitor (guest/layout/monitor.mlir), allocated by monitor_start.
module {
  llvm.mlir.global internal @mon_state() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global external @cpu_count() : i64

  llvm.mlir.global internal constant @s_app("monitor\00")
  llvm.mlir.global internal constant @s_name("Monitor\00")
  llvm.mlir.global internal constant @s_icon("activity\00")
  llvm.mlir.global internal constant @s_system("System")
  llvm.mlir.global internal constant @s_titles("CPUMemoryNetworkStore")
  llvm.mlir.global internal constant @s_icons("cpumemorynetworkstore")
  llvm.mlir.global internal constant @t_off(dense<[0, 3, 9, 16, 21]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @i_off(dense<[0, 3, 9, 16, 21]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @s_rx("rx ")
  llvm.mlir.global internal constant @s_tx("  tx ")
  llvm.mlir.global internal constant @s_up("up ")
  llvm.mlir.global internal constant @s_tag("monitor\00")
  llvm.mlir.global internal constant @k_left("Left")
  llvm.mlir.global internal constant @k_right("Right")
  llvm.mlir.global internal constant @k_up("Up")
  llvm.mlir.global internal constant @k_down("Down")
  llvm.mlir.global internal constant @k_tab("Tab")
  llvm.mlir.global internal constant @k_m("m")
  llvm.mlir.global internal constant @msg_sub("monitor: subscribe failed, error -\00")

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  func.func private @theme_color(i64) -> i64
  func.func private @theme_scheme() -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_background(!llvm.ptr, i64)
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @icon_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @graph_new(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @graph_free(!llvm.ptr)
  llvm.func @graph_push_rows(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @graph_clear(!llvm.ptr) -> i64
  llvm.func @graph_restyle(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @graph_format(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @sysstat_history(!llvm.ptr, i64) -> i64
  llvm.func @sysstat_snapshot(!llvm.ptr) -> i64
  llvm.func @sysstat_subscribe(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sysstat_unsubscribe(i64) -> i64
  llvm.func @sysstat_read(!llvm.ptr)
  llvm.func @sysstat_derive(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @desk_app_register(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_bind(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_window_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @desk_window_focus(i64) -> i64
  llvm.func @desk_workspaces(!llvm.ptr) -> i64
  llvm.func @desk_window_workspace(i64) -> i64
  llvm.func @desk_locked() -> i1
  llvm.func @desk_hub_state() -> !llvm.ptr

  func.func private @state() -> !llvm.ptr {
    %g = llvm.mlir.addressof @mon_state : !llvm.ptr
    %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @lock(%m: !llvm.ptr) -> i64 {
    %l = layout.addr %m, @monitor::@dlock : !llvm.ptr
    %f = llvm.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %f : i64
  }
  func.func private @unlock(%m: !llvm.ptr, %f: i64) {
    %l = layout.addr %m, @monitor::@dlock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%l, %f) : (!llvm.ptr, i64) -> ()
    return
  }
  // Request bits for the monitor task, then its wake-up.
  func.func private @ask(%m: !llvm.ptr, %bits: i64) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %m, @monitor::@req : !llvm.ptr
    %o = llvm.atomicrmw _or %rp, %bits acq_rel : !llvm.ptr, i64
    %wake = layout.addr %m, @monitor::@wake : !llvm.ptr
    work.wake %wake, %c1
    return
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  //===-- pure helpers -------------------------------------------------------===//

  // Decimal digits of v >= 0 at buf + at (at least two when pad2).
  func.func private @put_num(%buf: !llvm.ptr, %at: i64, %v: i64, %pad2: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %r:2 = scf.while (%t = %v, %k = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi uge, %t, %c10 : i64
      scf.condition(%more) %t, %k : i64, i64
    } do {
    ^bb0(%t2: i64, %k2: i64):
      %t3 = arith.divui %t2, %c10 : i64
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %t3, %k3 : i64, i64
    }
    %kmin = arith.select %pad2, %c2, %c1 : i64
    %nd = arith.maxsi %r#1, %kmin : i64
    %end = arith.addi %at, %nd : i64
    %x = scf.for %i = %c0 to %nd step %c1 iter_args(%x = %v) -> (i64) : i64 {
      %e1 = arith.subi %end, %c1 : i64
      %pos = arith.subi %e1, %i : i64
      %d = arith.remui %x, %c10 : i64
      %ch = arith.addi %d, %c48 : i64
      %c8 = arith.trunci %ch : i64 to i8
      %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %c8, %p : i8, !llvm.ptr
      %x1 = arith.divui %x, %c10 : i64
      scf.yield %x1 : i64
    }
    return %end : i64
  }
  func.func private @put_bytes(%buf: !llvm.ptr, %at: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %d = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %at, %n : i64
    return %r : i64
  }
  func.func private @put_ch(%buf: !llvm.ptr, %at: i64, %ch: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %ch, %p : i8, !llvm.ptr
    %r = arith.addi %at, %c1 : i64
    return %r : i64
  }

  func.func @monitor_uptime(%ns: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %c60 = arith.constant 60 : i64
    %c3600 = arith.constant 3600 : i64
    %c86400 = arith.constant 86400 : i64
    %sec = arith.constant 1000000000 : i64
    %false = arith.constant false
    %true = arith.constant true
    %colon = arith.constant 58 : i8
    %dch = arith.constant 100 : i8
    %sp = arith.constant 32 : i8
    %n = arith.maxsi %ns, %c0 : i64
    %s = arith.divui %n, %sec : i64
    %d = arith.divui %s, %c86400 : i64
    %h0 = arith.divui %s, %c3600 : i64
    %h = arith.remui %h0, %c24 : i64
    %mi0 = arith.divui %s, %c60 : i64
    %mi = arith.remui %mi0, %c60 : i64
    %se = arith.remui %s, %c60 : i64
    %up = llvm.mlir.addressof @s_up : !llvm.ptr
    %a0 = func.call @put_bytes(%buf, %c0, %up, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %days = arith.cmpi ugt, %d, %c0 : i64
    %a1 = scf.if %days -> (i64) {
      %x = func.call @put_num(%buf, %a0, %d, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      %y = func.call @put_ch(%buf, %x, %dch) : (!llvm.ptr, i64, i8) -> i64
      %z = func.call @put_ch(%buf, %y, %sp) : (!llvm.ptr, i64, i8) -> i64
      scf.yield %z : i64
    } else {
      scf.yield %a0 : i64
    }
    %a2 = func.call @put_num(%buf, %a1, %h, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %a3 = func.call @put_ch(%buf, %a2, %colon) : (!llvm.ptr, i64, i8) -> i64
    %a4 = func.call @put_num(%buf, %a3, %mi, %true) : (!llvm.ptr, i64, i64, i1) -> i64
    %a5 = func.call @put_ch(%buf, %a4, %colon) : (!llvm.ptr, i64, i8) -> i64
    %a6 = func.call @put_num(%buf, %a5, %se, %true) : (!llvm.ptr, i64, i64, i1) -> i64
    return %a6 : i64
  }

  func.func @monitor_focus_next(%cur: i64, %dir: i64, %cols: i64, %cards: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.maxsi %cards, %c1 : i64
    %cl = arith.maxsi %cols, %c1 : i64
    %col = arith.remsi %cur, %cl : i64
    %last = arith.subi %cl, %c1 : i64
    %hasl = arith.cmpi sgt, %col, %c0 : i64
    %im1 = arith.subi %cur, %c1 : i64
    %left = arith.select %hasl, %im1, %cur : i64
    %ip1 = arith.addi %cur, %c1 : i64
    %notlast = arith.cmpi slt, %col, %last : i64
    %inr = arith.cmpi slt, %ip1, %n : i64
    %hasr = arith.andi %notlast, %inr : i1
    %right = arith.select %hasr, %ip1, %cur : i64
    %iu = arith.subi %cur, %cl : i64
    %hasu = arith.cmpi sge, %iu, %c0 : i64
    %upv = arith.select %hasu, %iu, %cur : i64
    %id = arith.addi %cur, %cl : i64
    %hasd = arith.cmpi slt, %id, %n : i64
    %down = arith.select %hasd, %id, %cur : i64
    %nx = arith.remsi %ip1, %n : i64
    %pv0 = arith.addi %cur, %n : i64
    %pv1 = arith.subi %pv0, %c1 : i64
    %prev = arith.remsi %pv1, %n : i64
    %d0 = arith.cmpi eq, %dir, %c0 : i64
    %d1 = arith.cmpi eq, %dir, %c1 : i64
    %d2 = arith.cmpi eq, %dir, %c2 : i64
    %d3 = arith.cmpi eq, %dir, %c3 : i64
    %d4 = arith.cmpi eq, %dir, %c4 : i64
    %d5 = arith.cmpi eq, %dir, %c5 : i64
    %r5 = arith.select %d5, %prev, %cur : i64
    %r4 = arith.select %d4, %nx, %r5 : i64
    %r3 = arith.select %d3, %down, %r4 : i64
    %r2 = arith.select %d2, %upv, %r3 : i64
    %r1 = arith.select %d1, %right, %r2 : i64
    %r0 = arith.select %d0, %left, %r1 : i64
    return %r0 : i64
  }

  // Field f of card i: 0..3 the card's {x, y, w, h}, 4..7 its graph's.
  func.func private @gset(%gm: !llvm.ptr, %f: i64, %i: i64, %v: i64) {
    %c4 = arith.constant 4 : i64
    %o0 = arith.muli %i, %c4 : i64
    %isg = arith.cmpi sge, %f, %c4 : i64
    %fo = arith.subi %f, %c4 : i64
    %ff = arith.select %isg, %fo, %f : i64
    %o = arith.addi %o0, %ff : i64
    scf.if %isg {
      layout.store %v, %gm, @mon_geom::@graph[%o] : i64, !llvm.ptr
    } else {
      layout.store %v, %gm, @mon_geom::@card[%o] : i64, !llvm.ptr
    }
    return
  }

  func.func @monitor_layout(%w: i64, %h: i64, %s: i64, %ncpu: i64, %gm: !llvm.ptr) {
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
    %ncards = layout.constant @MON_CARDS
    %tmd = layout.constant @TH_SP_MD
    %tsm = layout.constant @TH_SP_SM
    %txs = layout.constant @TH_SP_XS
    %txl = layout.constant @TH_SP_XL
    %tlt = layout.constant @TH_LH_TITLE
    %tll = layout.constant @TH_LH_LABEL
    %pad = arith.muli %tmd, %s : i64
    %gap = arith.muli %tsm, %s : i64
    %ip = arith.muli %tsm, %s : i64
    %xs = arith.muli %txs, %s : i64
    %xl = arith.muli %txl, %s : i64
    %lht = arith.muli %tlt, %s : i64
    %lhl = arith.muli %tll, %s : i64
    layout.store %pad, %gm, @mon_geom::@pad : i64, !llvm.ptr
    layout.store %pad, %gm, @mon_geom::@head_y : i64, !llvm.ptr
    %t0 = arith.addi %pad, %lht : i64
    %top = arith.addi %t0, %gap : i64
    %p2 = arith.muli %pad, %c2 : i64
    %aw0 = arith.subi %w, %p2 : i64
    %aw = arith.maxsi %aw0, %c2 : i64
    %ah0 = arith.subi %h, %top : i64
    %ah1 = arith.subi %ah0, %pad : i64
    %ah = arith.maxsi %ah1, %c2 : i64
    %minw = arith.muli %xl, %c10 : i64
    %two = arith.muli %minw, %c2 : i64
    %need = arith.addi %two, %gap : i64
    %wide = arith.cmpi sge, %aw, %need : i64
    %head = arith.addi %ip, %lhl : i64
    %headx = arith.addi %head, %xs : i64
    // Cards shown: the most of 4, 3, 2, 1 (CPU, memory, network, store
    // in that priority) whose graphs keep 2 TH_SP_XL of height (the CPU
    // graph's least beside the thin graphs), else none.
    %gmin = arith.muli %xl, %c2 : i64
    %cmax = arith.minsi %c2, %ncards : i64
    %shown = scf.for %k = %c0 to %ncards step %c1 iter_args(%best = %c0) -> (i64) : i64 {
      %n = arith.subi %ncards, %k : i64
      %cn0 = arith.minsi %cmax, %n : i64
      %cn = arith.select %wide, %cn0, %c1 : i64
      %rn0 = arith.addi %n, %cn : i64
      %rn1 = arith.subi %rn0, %c1 : i64
      %rn = arith.divsi %rn1, %cn : i64
      %rg0 = arith.subi %rn, %c1 : i64
      %rg = arith.muli %rg0, %gap : i64
      %chn0 = arith.subi %ah, %rg : i64
      %chn = arith.divsi %chn0, %rn : i64
      %ghn0 = arith.subi %chn, %headx : i64
      %ghn = arith.subi %ghn0, %ip : i64
      %fits = arith.cmpi sge, %ghn, %gmin : i64
      %none = arith.cmpi eq, %best, %c0 : i64
      %take = arith.andi %fits, %none : i1
      %b = arith.select %take, %n, %best : i64
      scf.yield %b : i64
    }
    layout.store %shown, %gm, @mon_geom::@ncards : i64, !llvm.ptr
    %n1 = arith.maxsi %shown, %c1 : i64
    %colsw = arith.minsi %cmax, %n1 : i64
    %cols = arith.select %wide, %colsw, %c1 : i64
    %rows0 = arith.addi %n1, %cols : i64
    %rows1 = arith.subi %rows0, %c1 : i64
    %rows = arith.divsi %rows1, %cols : i64
    layout.store %cols, %gm, @mon_geom::@cols : i64, !llvm.ptr
    %cm1 = arith.subi %cols, %c1 : i64
    %rm1 = arith.subi %rows, %c1 : i64
    %gx0 = arith.muli %cm1, %gap : i64
    %gy0 = arith.muli %rm1, %gap : i64
    %cwa = arith.subi %aw, %gx0 : i64
    %cha = arith.subi %ah, %gy0 : i64
    %cw0 = arith.divsi %cwa, %cols : i64
    %ch0 = arith.divsi %cha, %rows : i64
    %cw = arith.maxsi %cw0, %c2 : i64
    %ch = arith.maxsi %ch0, %c2 : i64
    %ip2 = arith.muli %ip, %c2 : i64
    %gw0 = arith.subi %cw, %ip2 : i64
    %gw = arith.maxsi %gw0, %c2 : i64
    %gh0 = arith.subi %ch, %headx : i64
    %gh1 = arith.subi %gh0, %ip : i64
    %gh = arith.maxsi %gh1, %c2 : i64
    scf.for %i = %shown to %ncards step %c1 : i64 {
      scf.for %f = %c0 to %c8 step %c1 : i64 {
        func.call @gset(%gm, %f, %i, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      layout.store %c0, %gm, @mon_geom::@title_x[%i] : i64, !llvm.ptr
      layout.store %c0, %gm, @mon_geom::@title_y[%i] : i64, !llvm.ptr
    }
    scf.for %i = %c0 to %shown step %c1 : i64 {
      %col = arith.remsi %i, %cols : i64
      %row = arith.divsi %i, %cols : i64
      %sx = arith.addi %cw, %gap : i64
      %sy = arith.addi %ch, %gap : i64
      %ox = arith.muli %col, %sx : i64
      %oy = arith.muli %row, %sy : i64
      %x = arith.addi %pad, %ox : i64
      %y = arith.addi %top, %oy : i64
      func.call @gset(%gm, %c0, %i, %x) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @gset(%gm, %c1, %i, %y) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @gset(%gm, %c2, %i, %cw) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @gset(%gm, %c3, %i, %ch) : (!llvm.ptr, i64, i64, i64) -> ()
      %gx = arith.addi %x, %ip : i64
      %gy = arith.addi %y, %headx : i64
      func.call @gset(%gm, %c4, %i, %gx) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @gset(%gm, %c5, %i, %gy) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @gset(%gm, %c6, %i, %gw) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @gset(%gm, %c7, %i, %gh) : (!llvm.ptr, i64, i64, i64) -> ()
      %tx0 = arith.addi %gx, %lhl : i64
      %tx = arith.addi %tx0, %xs : i64
      %ty = arith.addi %y, %ip : i64
      layout.store %tx, %gm, @mon_geom::@title_x[%i] : i64, !llvm.ptr
      layout.store %ty, %gm, @mon_geom::@title_y[%i] : i64, !llvm.ptr
    }
    // Thin per-CPU graphs under the CPU graph.
    %maxc = layout.constant @MON_CPUS
    %n = arith.minsi %ncpu, %maxc : i64
    %nm1 = arith.subi %n, %c1 : i64
    %gaps = arith.muli %nm1, %xs : i64
    %minthin = arith.muli %xl, %c2 : i64
    %wneed0 = arith.muli %n, %minthin : i64
    %wneed = arith.addi %wneed0, %gaps : i64
    %hneed0 = arith.addi %xl, %xs : i64
    %hneed = arith.addi %hneed0, %minthin : i64
    %k0 = arith.cmpi sge, %n, %c2 : i64
    %k1 = arith.cmpi sge, %gw, %wneed : i64
    %k2 = arith.cmpi sge, %gh, %hneed : i64
    %k01 = arith.andi %k0, %k1 : i1
    %k3 = arith.cmpi sgt, %shown, %c0 : i64
    %k23 = arith.andi %k2, %k3 : i1
    %fit = arith.andi %k01, %k23 : i1
    %nthin = arith.select %fit, %n, %c0 : i64
    layout.store %nthin, %gm, @mon_geom::@nthin : i64, !llvm.ptr
    scf.if %fit {
      %cpu = layout.constant @MON_CARD_CPU
      %mainh = arith.subi %gh, %hneed0 : i64
      func.call @gset(%gm, %c7, %cpu, %mainh) : (!llvm.ptr, i64, i64, i64) -> ()
      %gx = arith.addi %ip, %pad : i64
      %gyb = arith.addi %top, %headx : i64
      %ty0 = arith.addi %gyb, %mainh : i64
      %ty = arith.addi %ty0, %xs : i64
      %tw0 = arith.subi %gw, %gaps : i64
      %tw = arith.divsi %tw0, %n : i64
      layout.store %ty, %gm, @mon_geom::@thin_y : i64, !llvm.ptr
      layout.store %tw, %gm, @mon_geom::@thin_w : i64, !llvm.ptr
      layout.store %xl, %gm, @mon_geom::@thin_h : i64, !llvm.ptr
      scf.for %k = %c0 to %n step %c1 : i64 {
        %st = arith.addi %tw, %xs : i64
        %o = arith.muli %k, %st : i64
        %x = arith.addi %gx, %o : i64
        layout.store %x, %gm, @mon_geom::@thin_x[%k] : i64, !llvm.ptr
      }
    }
    return
  }

  //===-- data ---------------------------------------------------------------===//

  // The current samples copied out under the lock: {epoch, nhist, nlive,
  // ncpu, mem_total, store_total, t_ns, rows}, then nhist history rows,
  // then `rows` live rows oldest first (the newest min(nlive, MON_WINDOW)
  // from live index `from`).  `from` >= 0 copies only rows from there.
  func.func private @copy_data(%m: !llvm.ptr, %from: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %win = layout.constant @MON_WINDOW
    %hc = layout.constant @MON_HCOLS
    %lc = layout.constant @MON_LCOLS
    %hw = arith.muli %win, %hc : i64
    %lw = arith.muli %win, %lc : i64
    %w0 = arith.addi %c8, %hw : i64
    %words = arith.addi %w0, %lw : i64
    %bytes = arith.muli %words, %c8 : i64
    %d = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %d, %z : !llvm.ptr
    scf.if %ok {
      %f = func.call @lock(%m) : (!llvm.ptr) -> i64
      %ep = layout.load %m, @monitor::@epoch : !llvm.ptr -> i64
      %nh = layout.load %m, @monitor::@nhist : !llvm.ptr -> i64
      %nl = layout.load %m, @monitor::@nlive : !llvm.ptr -> i64
      %nc = layout.load %m, @monitor::@ncpu : !llvm.ptr -> i64
      %mt = layout.load %m, @monitor::@mem_total : !llvm.ptr -> i64
      %stt = layout.load %m, @monitor::@store_total : !llvm.ptr -> i64
      %tn = layout.load %m, @monitor::@t_ns : !llvm.ptr -> i64
      func.call @st(%d, %c0, %ep) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%d, %c1, %nh) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%d, %c2, %nl) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%d, %c3, %nc) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%d, %c4, %mt) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%d, %c5, %stt) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%d, %c6, %tn) : (!llvm.ptr, i64, i64) -> ()
      %hist = layout.load %m, @monitor::@hist : !llvm.ptr -> !llvm.ptr
      %hdst = llvm.getelementptr %d[8] : (!llvm.ptr) -> !llvm.ptr, i64
      %hn = arith.muli %nh, %hc : i64
      %hb = arith.muli %hn, %c8 : i64
      %x = llvm.call @memcpy(%hdst, %hist, %hb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %oldest0 = arith.subi %nl, %win : i64
      %oldest = arith.maxsi %oldest0, %c0 : i64
      %start = arith.maxsi %oldest, %from : i64
      %rows0 = arith.subi %nl, %start : i64
      %rows = arith.maxsi %rows0, %c0 : i64
      func.call @st(%d, %c7, %rows) : (!llvm.ptr, i64, i64) -> ()
      %live = layout.load %m, @monitor::@live : !llvm.ptr -> !llvm.ptr
      %lo = arith.addi %c8, %hw : i64
      %ldst = llvm.getelementptr %d[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rb = arith.muli %lc, %c8 : i64
      scf.for %r = %c0 to %rows step %c1 : i64 {
        %idx = arith.addi %start, %r : i64
        %slot = arith.remui %idx, %win : i64
        %so = arith.muli %slot, %lc : i64
        %src = llvm.getelementptr %live[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dof = arith.muli %r, %lc : i64
        %dst = llvm.getelementptr %ldst[%dof] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %y = llvm.call @memcpy(%dst, %src, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    }
    return %d : !llvm.ptr
  }

  // Rows of graph `which` (card 0..3, or 4 + k: CPU k) from a data copy
  // into rows (row-major, the graph's series); returns the row count.
  // History rows only for CPU, memory and network, and only when `full`.
  func.func private @graph_rows(%d: !llvm.ptr, %which: i64, %full: i1, %rows: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %win = layout.constant @MON_WINDOW
    %hc = layout.constant @MON_HCOLS
    %lc = layout.constant @MON_LCOLS
    %lbase = layout.constant @MON_LBASE
    %nh = func.call @ld(%d, %c1) : (!llvm.ptr, i64) -> i64
    %nl = func.call @ld(%d, %c2) : (!llvm.ptr, i64) -> i64
    %nr = func.call @ld(%d, %c7) : (!llvm.ptr, i64) -> i64
    %isnet = arith.cmpi eq, %which, %c2 : i64
    %ns = arith.select %isnet, %c2, %c1 : i64
    %thin = arith.cmpi sge, %which, %c4 : i64
    %k = arith.subi %which, %c4 : i64
    %tcol = arith.addi %lbase, %k : i64
    %ccol = arith.select %thin, %tcol, %which : i64
    // Column of the store in a live row: 4; cards 0..2 share columns
    // 0..3 with the history (network: 2 and 3).
    %iss = arith.cmpi eq, %which, %c3 : i64
    %col0 = arith.select %iss, %c4, %ccol : i64
    %col = arith.select %isnet, %c2, %col0 : i64
    %hashist0 = arith.cmpi slt, %which, %c3 : i64
    %hashist = arith.andi %hashist0, %full : i1
    %room0 = arith.subi %win, %nl : i64
    %room = arith.maxsi %room0, %c0 : i64
    %hn0 = arith.minsi %nh, %room : i64
    %hn = arith.select %hashist, %hn0, %c0 : i64
    %hfirst = arith.subi %nh, %hn : i64
    %hist = llvm.getelementptr %d[8] : (!llvm.ptr) -> !llvm.ptr, i64
    scf.for %r = %c0 to %hn step %c1 : i64 {
      %hr = arith.addi %hfirst, %r : i64
      %ho = arith.muli %hr, %hc : i64
      %orow = arith.muli %r, %ns : i64
      scf.for %s = %c0 to %ns step %c1 : i64 {
        %hcl = arith.addi %col, %s : i64
        %hi = arith.addi %ho, %hcl : i64
        %v = func.call @ld(%hist, %hi) : (!llvm.ptr, i64) -> i64
        %oi = arith.addi %orow, %s : i64
        func.call @st(%rows, %oi, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %hw = arith.muli %win, %hc : i64
    %lo = arith.addi %c8, %hw : i64
    %live = llvm.getelementptr %d[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    scf.for %r = %c0 to %nr step %c1 : i64 {
      %lr = arith.muli %r, %lc : i64
      %o = arith.addi %hn, %r : i64
      %orow = arith.muli %o, %ns : i64
      scf.for %s = %c0 to %ns step %c1 : i64 {
        %lcl = arith.addi %col, %s : i64
        %li = arith.addi %lr, %lcl : i64
        %v = func.call @ld(%live, %li) : (!llvm.ptr, i64) -> i64
        %oi = arith.addi %orow, %s : i64
        func.call @st(%rows, %oi, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %n = arith.addi %hn, %nr : i64
    return %n : i64
  }

  // Loads the history and a snapshot from the source: a new epoch.
  func.func private @load(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %win = layout.constant @MON_WINDOW
    %hcs = layout.constant @SYSSTAT_HCOLS
    %hc = layout.constant @MON_HCOLS
    %w0 = arith.muli %win, %hcs : i64
    %b0 = arith.muli %w0, %c8 : i64
    %hb = llvm.call @alloc_zeroed(%b0) : (i64) -> !llvm.ptr
    %ssz = layout.size @sysstat_snap
    %snap = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %src = layout.addr %m, @monitor::@src : !llvm.ptr
    %hfn = layout.load %src, @mon_src::@history : !llvm.ptr -> !llvm.ptr
    %sfn = layout.load %src, @mon_src::@snapshot : !llvm.ptr -> !llvm.ptr
    %hok = llvm.icmp "ne" %hb, %z : !llvm.ptr
    // History is optional (no metrics sampler, no memory: none).
    %n = scf.if %hok -> (i64) {
      %r = llvm.call %hfn(%hb, %win) : !llvm.ptr, (!llvm.ptr, i64) -> i64
      %rn = arith.maxsi %r, %c0 : i64
      %rw = arith.minsi %rn, %win : i64
      scf.yield %rw : i64
    } else {
      scf.yield %c0 : i64
    }
    %sok = llvm.icmp "ne" %snap, %z : !llvm.ptr
    %sr = scf.if %sok -> (i64) {
      %r = llvm.call %sfn(%snap) : !llvm.ptr, (!llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %enomem = arith.constant -12 : i64
      scf.yield %enomem : i64
    }
    %have = arith.cmpi eq, %sr, %c0 : i64
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %ep = layout.load %m, @monitor::@epoch : !llvm.ptr -> i64
    %ep1 = arith.addi %ep, %c1 : i64
    layout.store %ep1, %m, @monitor::@epoch : i64, !llvm.ptr
    layout.store %n, %m, @monitor::@nhist : i64, !llvm.ptr
    layout.store %c0, %m, @monitor::@nlive : i64, !llvm.ptr
    %hist = layout.load %m, @monitor::@hist : !llvm.ptr -> !llvm.ptr
    // sysstat_history columns: time, CPU, rx, tx, memory used (each max
    // long); kept as CPU, memory, rx, tx.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ro = arith.muli %i, %hc : i64
      %a1 = arith.muli %win, %c1 : i64
      %a2 = arith.muli %win, %c2 : i64
      %a3 = arith.muli %win, %c3 : i64
      %a4 = arith.muli %win, %c4 : i64
      %i1 = arith.addi %a1, %i : i64
      %i2 = arith.addi %a2, %i : i64
      %i3 = arith.addi %a3, %i : i64
      %i4 = arith.addi %a4, %i : i64
      %cpu = func.call @ld(%hb, %i1) : (!llvm.ptr, i64) -> i64
      %rx = func.call @ld(%hb, %i2) : (!llvm.ptr, i64) -> i64
      %tx = func.call @ld(%hb, %i3) : (!llvm.ptr, i64) -> i64
      %mem = func.call @ld(%hb, %i4) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %ro, %c1 : i64
      %o2 = arith.addi %ro, %c2 : i64
      %o3 = arith.addi %ro, %c3 : i64
      func.call @st(%hist, %ro, %cpu) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%hist, %o1, %mem) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%hist, %o2, %rx) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%hist, %o3, %tx) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %have {
      func.call @take_totals(%m, %snap) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    llvm.call @free(%snap) : (!llvm.ptr) -> ()
    return
  }

  // Totals and time of snap (lock held).
  func.func private @take_totals(%m: !llvm.ptr, %snap: !llvm.ptr) {
    %nc = layout.load %snap, @sysstat_snap::@ncpu : !llvm.ptr -> i64
    %mt = layout.load %snap, @sysstat_snap::@mem_total : !llvm.ptr -> i64
    %stt = layout.load %snap, @sysstat_snap::@store_total : !llvm.ptr -> i64
    %t = layout.load %snap, @sysstat_snap::@t_ns : !llvm.ptr -> i64
    layout.store %nc, %m, @monitor::@ncpu : i64, !llvm.ptr
    layout.store %mt, %m, @monitor::@mem_total : i64, !llvm.ptr
    layout.store %stt, %m, @monitor::@store_total : i64, !llvm.ptr
    layout.store %t, %m, @monitor::@t_ns : i64, !llvm.ptr
    return
  }

  // The sampler's callback: one live row, then a wake-up.
  func.func private @on_sample(%m: !llvm.ptr, %snap: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %win = layout.constant @MON_WINDOW
    %lc = layout.constant @MON_LCOLS
    %lbase = layout.constant @MON_LBASE
    %maxc = layout.constant @MON_CPUS
    %cpu = layout.load %snap, @sysstat_snap::@cpu_pm : !llvm.ptr -> i64
    %mem = layout.load %snap, @sysstat_snap::@mem_used : !llvm.ptr -> i64
    %rx = layout.load %snap, @sysstat_snap::@rx_bps : !llvm.ptr -> i64
    %tx = layout.load %snap, @sysstat_snap::@tx_bps : !llvm.ptr -> i64
    %su = layout.load %snap, @sysstat_snap::@store_used : !llvm.ptr -> i64
    %nc0 = layout.load %snap, @sysstat_snap::@ncpu : !llvm.ptr -> i64
    %nc = arith.minsi %nc0, %maxc : i64
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %nl = layout.load %m, @monitor::@nlive : !llvm.ptr -> i64
    %slot = arith.remui %nl, %win : i64
    %so = arith.muli %slot, %lc : i64
    %live = layout.load %m, @monitor::@live : !llvm.ptr -> !llvm.ptr
    %row = llvm.getelementptr %live[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    func.call @st(%row, %c0, %cpu) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%row, %c1, %mem) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%row, %c2, %rx) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%row, %c3, %tx) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%row, %c4, %su) : (!llvm.ptr, i64, i64) -> ()
    scf.for %k = %c0 to %maxc step %c1 : i64 {
      %in = arith.cmpi slt, %k, %nc : i64
      %v0 = layout.load %snap, @sysstat_snap::@cpu_each[%k] : !llvm.ptr -> i64
      %v = arith.select %in, %v0, %c0 : i64
      %ci = arith.addi %lbase, %k : i64
      func.call @st(%row, %ci, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    %nl1 = arith.addi %nl, %c1 : i64
    layout.store %nl1, %m, @monitor::@nlive : i64, !llvm.ptr
    func.call @take_totals(%m, %snap) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    %bit = layout.constant @MON_R_SAMPLE
    func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    return
  }

  // Default source: sysstat, with a snapshot read now (totals and time;
  // rates over an empty interval) when no sample was taken yet.
  func.func private @src_snapshot(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = llvm.call @sysstat_snapshot(%out) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^done(%c0 : i64), ^read
  ^read:
    %rsz = layout.size @sysstat_raw
    %raw = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %raw, %z : !llvm.ptr
    cf.cond_br %none, ^done(%enomem : i64), ^fill
  ^fill:
    llvm.call @sysstat_read(%raw) : (!llvm.ptr) -> ()
    llvm.call @sysstat_derive(%raw, %raw, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%raw) : (!llvm.ptr) -> ()
    cf.br ^done(%c0 : i64)
  ^done(%res: i64):
    return %res : i64
  }

  //===-- views --------------------------------------------------------------===//

  func.func private @dev(%v: i64, %s: i64) -> i64 {
    %r = arith.muli %v, %s : i64
    return %r : i64
  }
  func.func private @gfield(%gm: !llvm.ptr, %which: i64, %i: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %o0 = arith.muli %i, %c4 : i64
    %isg = arith.cmpi sge, %which, %c4 : i64
    %fo = arith.subi %which, %c4 : i64
    %f = arith.select %isg, %fo, %which : i64
    %o = arith.addi %o0, %f : i64
    %r = scf.if %isg -> (i64) {
      %v = layout.load %gm, @mon_geom::@graph[%o] : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      %v = layout.load %gm, @mon_geom::@card[%o] : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The style of graph `which` (card 0..3, 4: a CPU's thin graph).
  func.func private @style(%v: !llvm.ptr, %which: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c900 = arith.constant 900 : i64
    %c1000 = arith.constant 1000 : i64
    %s = layout.load %v, @mon_view::@scale : !llvm.ptr -> i64
    %win = layout.constant @MON_WINDOW
    %acc = layout.constant @TH_ACCENT
    %ink2 = layout.constant @TH_INK2
    %ink3 = layout.constant @TH_INK3
    %warn = layout.constant @TH_WARNING
    %none = layout.constant @GRAPH_NO_THRESHOLD
    %upm = layout.constant @GRAPH_UNIT_PERMILLE
    %ub = layout.constant @GRAPH_UNIT_BYTES
    %ubs = layout.constant @GRAPH_UNIT_BYTES_S
    %fa = layout.constant @GRAPH_F_AREA
    %ft = layout.constant @GRAPH_F_TICKS
    %fv = layout.constant @GRAPH_F_VALUE
    %fat = arith.ori %fa, %ft : i64
    %fall = arith.ori %fat, %fv : i64
    %mt = layout.load %v, @mon_view::@mem_total : !llvm.ptr -> i64
    %stt = layout.load %v, @mon_view::@store_total : !llvm.ptr -> i64
    %iscpu = arith.cmpi eq, %which, %c0 : i64
    %ismem = arith.cmpi eq, %which, %c1 : i64
    %isnet = arith.cmpi eq, %which, %c2 : i64
    %isthin = arith.cmpi eq, %which, %c4 : i64
    %pm = arith.ori %iscpu, %isthin : i1
    // Bytes graphs (memory, store) span 0..total, warning past 90 %.
    %tot = arith.select %ismem, %mt, %stt : i64
    %hastot = arith.cmpi sgt, %tot, %c0 : i64
    %t9 = arith.muli %tot, %c9 : i64
    %t90 = arith.divsi %t9, %c10 : i64
    %bthr = arith.select %hastot, %t90, %none : i64
    %bymax = arith.select %hastot, %tot, %c0 : i64
    %unit0 = arith.select %isnet, %ubs, %ub : i64
    %unit = arith.select %pm, %upm, %unit0 : i64
    %thr0 = arith.select %isnet, %none, %bthr : i64
    %thr1 = arith.select %iscpu, %c900, %thr0 : i64
    %thr = arith.select %isthin, %none, %thr1 : i64
    %ymax0 = arith.select %isnet, %c0, %bymax : i64
    %ymax = arith.select %pm, %c1000, %ymax0 : i64
    %ns = arith.select %isnet, %c2, %c1 : i64
    %fl0 = arith.select %isnet, %fat, %fall : i64
    %fl = arith.select %isthin, %fa, %fl0 : i64
    %floor = arith.constant 1000 : i64
    %flo = arith.select %isnet, %floor, %c1 : i64
    layout.store %s, %out, @graph_style::@scale : i64, !llvm.ptr
    layout.store %unit, %out, @graph_style::@unit : i64, !llvm.ptr
    layout.store %win, %out, @graph_style::@window : i64, !llvm.ptr
    layout.store %ns, %out, @graph_style::@nseries : i64, !llvm.ptr
    layout.store %acc, %out, @graph_style::@role[%c0] : i64, !llvm.ptr
    layout.store %ink2, %out, @graph_style::@role[%c1] : i64, !llvm.ptr
    layout.store %ink3, %out, @graph_style::@role[%c2] : i64, !llvm.ptr
    layout.store %warn, %out, @graph_style::@state_role : i64, !llvm.ptr
    layout.store %thr, %out, @graph_style::@threshold : i64, !llvm.ptr
    layout.store %ymax, %out, @graph_style::@ymax : i64, !llvm.ptr
    layout.store %flo, %out, @graph_style::@floor : i64, !llvm.ptr
    layout.store %fl, %out, @graph_style::@flags : i64, !llvm.ptr
    return
  }

  func.func private @view_free(%v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sf = layout.load %v, @mon_view::@surf : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %sf, %z : !llvm.ptr
    scf.if %hs {
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    %nc = layout.constant @MON_CARDS
    scf.for %i = %c0 to %nc step %c1 : i64 {
      %g = layout.load %v, @mon_view::@g[%i] : !llvm.ptr -> !llvm.ptr
      %hg = llvm.icmp "ne" %g, %z : !llvm.ptr
      scf.if %hg {
        llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
      }
    }
    %mc = layout.constant @MON_CPUS
    scf.for %i = %c0 to %mc step %c1 : i64 {
      %g = layout.load %v, @mon_view::@thin[%i] : !llvm.ptr -> !llvm.ptr
      %hg = llvm.icmp "ne" %g, %z : !llvm.ptr
      scf.if %hg {
        llvm.call @graph_free(%g) : (!llvm.ptr) -> ()
      }
    }
    %sc = layout.load %v, @mon_view::@scene : !llvm.ptr -> !llvm.ptr
    %hc = llvm.icmp "ne" %sc, %z : !llvm.ptr
    scf.if %hc {
      llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    return
  }

  // Sets text id to buf[0..n) right-aligned at x_right (top y) when it
  // differs from the cached copy (cache, *lenp).
  func.func private @set_right(%v: !llvm.ptr, %id: i64, %buf: !llvm.ptr, %n: i64, %cache: !llvm.ptr, %lenp: !llvm.ptr, %xr: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %z32 = arith.constant 0 : i32
    %sc = layout.load %v, @mon_view::@scene : !llvm.ptr -> !llvm.ptr
    %s = layout.load %v, @mon_view::@scale : !llvm.ptr -> i64
    %ol = llvm.load %lenp : !llvm.ptr -> i64
    %samel = arith.cmpi eq, %ol, %n : i64
    %same = scf.if %samel -> (i1) {
      %d = llvm.call @memcmp(%cache, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %d, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    cf.cond_br %same, ^done(%c0 : i64), ^edit
  ^edit:
    %mono = layout.constant @FACE_MONO
    %pxt = layout.constant @TH_PX_MONO
    %px = func.call @dev(%pxt, %s) : (i64, i64) -> i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %has = arith.cmpi sgt, %n, %c0 : i64
    %wr = scf.if %has -> (i64) {
      %r = llvm.call @text_measure(%mono, %px, %buf, %n, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sge, %r, %c0 : i64
      %w0 = llvm.load %out : !llvm.ptr -> i64
      %w = arith.select %ok, %w0, %r : i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %bad = arith.cmpi slt, %wr, %c0 : i64
    cf.cond_br %bad, ^done(%wr : i64), ^set
  ^set:
    %r1 = llvm.call @scene_set_text(%sc, %id, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x = arith.subi %xr, %wr : i64
    %r2 = llvm.call @scene_set_origin(%sc, %id, %x, %y) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.minsi %r1, %r2 : i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    scf.if %ok {
      %x2 = llvm.call @memcpy(%cache, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.store %n, %lenp : i64, !llvm.ptr
    }
    cf.br ^done(%r : i64)
  ^done(%res: i64):
    return %res : i64
  }

  // The uptime and network texts from a data copy.
  func.func private @texts(%v: !llvm.ptr, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c48 = arith.constant 48 : i64
    %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
    %w = layout.load %v, @mon_view::@w : !llvm.ptr -> i64
    %pad = layout.load %gm, @mon_geom::@pad : !llvm.ptr -> i64
    %hy = layout.load %gm, @mon_geom::@head_y : !llvm.ptr -> i64
    %buf = llvm.alloca %c48 x i8 : (i64) -> !llvm.ptr
    %t = func.call @ld(%d, %c6) : (!llvm.ptr, i64) -> i64
    %ul = func.call @monitor_uptime(%t, %buf) : (i64, !llvm.ptr) -> i64
    %idu = layout.load %v, @mon_view::@id_up : !llvm.ptr -> i64
    %ucache = layout.addr %v, @mon_view::@up_buf : !llvm.ptr
    %ulen = layout.addr %v, @mon_view::@up_len : !llvm.ptr
    %xr = arith.subi %w, %pad : i64
    %s0 = layout.load %v, @mon_view::@scale : !llvm.ptr -> i64
    %tlt = layout.constant @TH_LH_TITLE
    %tlm = layout.constant @TH_LH_MONO
    %dl0 = arith.subi %tlt, %tlm : i64
    %dl1 = arith.muli %dl0, %s0 : i64
    %dl = arith.divsi %dl1, %c2 : i64
    %uy = arith.addi %hy, %dl : i64
    %r1 = func.call @set_right(%v, %idu, %buf, %ul, %ucache, %ulen, %xr, %uy) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Network: the newest live row, else the newest history row.
    %win = layout.constant @MON_WINDOW
    %hc = layout.constant @MON_HCOLS
    %lc = layout.constant @MON_LCOLS
    %c1 = arith.constant 1 : i64
    %nh = func.call @ld(%d, %c1) : (!llvm.ptr, i64) -> i64
    %nr = func.call @ld(%d, %c7) : (!llvm.ptr, i64) -> i64
    %haslive = arith.cmpi sgt, %nr, %c0 : i64
    %hashist = arith.cmpi sgt, %nh, %c0 : i64
    %hw = arith.muli %win, %hc : i64
    %lo = arith.addi %c8, %hw : i64
    %lr0 = arith.subi %nr, %c1 : i64
    %lr1 = arith.muli %lr0, %lc : i64
    %lr = arith.addi %lo, %lr1 : i64
    %hr0 = arith.subi %nh, %c1 : i64
    %hr1 = arith.muli %hr0, %hc : i64
    %hr = arith.addi %c8, %hr1 : i64
    %base0 = arith.select %hashist, %hr, %c0 : i64
    %base = arith.select %haslive, %lr, %base0 : i64
    %rows = arith.ori %haslive, %hashist : i1
    // Only while the network card is shown.
    %net = layout.constant @MON_CARD_NET
    %ncs = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %netshown = arith.cmpi sgt, %ncs, %net : i64
    %any = arith.andi %rows, %netshown : i1
    // A copy without new live rows (a focus or scheme wake) while live
    // rows exist: the text already shows the newest of them; the newest
    // history row would put an old rate back until the next sample.
    %nlv = func.call @ld(%d, %c2) : (!llvm.ptr, i64) -> i64
    %anylive = arith.cmpi sgt, %nlv, %c0 : i64
    %t1 = arith.constant true
    %nolive = arith.xori %haslive, %t1 : i1
    %keep0 = arith.andi %nolive, %anylive : i1
    %keep = arith.andi %keep0, %netshown : i1
    cf.cond_br %keep, ^kept, ^net
  ^kept:
    return %r1 : i64
  ^net:
    %n = scf.if %any -> (i64) {
      %ri = arith.addi %base, %c2 : i64
      %ti = arith.addi %base, %c3 : i64
      %rx = func.call @ld(%d, %ri) : (!llvm.ptr, i64) -> i64
      %tx = func.call @ld(%d, %ti) : (!llvm.ptr, i64) -> i64
      %ubs = layout.constant @GRAPH_UNIT_BYTES_S
      %srx = llvm.mlir.addressof @s_rx : !llvm.ptr
      %stx = llvm.mlir.addressof @s_tx : !llvm.ptr
      %a0 = func.call @put_bytes(%buf, %c0, %srx, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p1 = llvm.getelementptr %buf[%a0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c16 = arith.constant 16 : i64
      %l1 = llvm.call @graph_format(%ubs, %rx, %p1, %c16) : (i64, i64, !llvm.ptr, i64) -> i64
      %l1p = arith.maxsi %l1, %c0 : i64
      %a1 = arith.addi %a0, %l1p : i64
      %a2 = func.call @put_bytes(%buf, %a1, %stx, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p2 = llvm.getelementptr %buf[%a2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l2 = llvm.call @graph_format(%ubs, %tx, %p2, %c16) : (i64, i64, !llvm.ptr, i64) -> i64
      %l2p = arith.maxsi %l2, %c0 : i64
      %a3 = arith.addi %a2, %l2p : i64
      scf.yield %a3 : i64
    } else {
      scf.yield %c0 : i64
    }
    %cx = func.call @gfield(%gm, %c0, %net) : (!llvm.ptr, i64, i64) -> i64
    %cw = func.call @gfield(%gm, %c2, %net) : (!llvm.ptr, i64, i64) -> i64
    %ty = layout.load %gm, @mon_geom::@title_y[%net] : !llvm.ptr -> i64
    %s = layout.load %v, @mon_view::@scale : !llvm.ptr -> i64
    %tsm = layout.constant @TH_SP_SM
    %ip = func.call @dev(%tsm, %s) : (i64, i64) -> i64
    %r0 = arith.addi %cx, %cw : i64
    %nxr = arith.subi %r0, %ip : i64
    %idt = layout.load %v, @mon_view::@id_tx : !llvm.ptr -> i64
    %tcache = layout.addr %v, @mon_view::@tx_buf : !llvm.ptr
    %tlen = layout.addr %v, @mon_view::@tx_len : !llvm.ptr
    %r2 = func.call @set_right(%v, %idt, %buf, %n, %tcache, %tlen, %nxr, %ty) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r = arith.minsi %r1, %r2 : i64
    return %r : i64
  }

  // Ring colours: TH_ACCENT on the focused card while the window has the
  // keyboard, else none.
  func.func private @rings(%m: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sc = layout.load %v, @mon_view::@scene : !llvm.ptr -> !llvm.ptr
    %foc = layout.load %m, @monitor::@focus atomic acquire : !llvm.ptr -> i64
    %wf = layout.load %m, @monitor::@winfocus atomic acquire : !llvm.ptr -> i64
    %on = arith.cmpi ne, %wf, %c0 : i64
    %tacc = layout.constant @TH_ACCENT
    %acc = func.call @theme_color(%tacc) : (i64) -> i64
    %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
    %nc = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %nc step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %is = arith.cmpi eq, %i, %foc : i64
      %lit = arith.andi %is, %on : i1
      %col = arith.select %lit, %acc, %c0 : i64
      %id = layout.load %v, @mon_view::@id_ring[%i] : !llvm.ptr -> i64
      %x = llvm.call @scene_set_color(%sc, %id, %col) : (!llvm.ptr, i64, i64) -> i64
      %e1 = arith.minsi %e, %x : i64
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  // Colours of the view's own commands and every graph's style (scheme
  // and totals).
  func.func private @restyle(%v: !llvm.ptr, %graphs: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sc = layout.load %v, @mon_view::@scene : !llvm.ptr -> !llvm.ptr
    %tw = layout.constant @TH_WINDOW
    %tr = layout.constant @TH_RAISED
    %t1 = layout.constant @TH_INK1
    %t2 = layout.constant @TH_INK2
    %bg = func.call @theme_color(%tw) : (i64) -> i64
    %raised = func.call @theme_color(%tr) : (i64) -> i64
    %ink1 = func.call @theme_color(%t1) : (i64) -> i64
    %ink2 = func.call @theme_color(%t2) : (i64) -> i64
    llvm.call @scene_set_background(%sc, %bg) : (!llvm.ptr, i64) -> ()
    %idh = layout.load %v, @mon_view::@id_head : !llvm.ptr -> i64
    %idu = layout.load %v, @mon_view::@id_up : !llvm.ptr -> i64
    %idt = layout.load %v, @mon_view::@id_tx : !llvm.ptr -> i64
    %a = llvm.call @scene_set_color(%sc, %idh, %ink1) : (!llvm.ptr, i64, i64) -> i64
    %b = llvm.call @scene_set_color(%sc, %idu, %ink2) : (!llvm.ptr, i64, i64) -> i64
    %cc = llvm.call @scene_set_color(%sc, %idt, %ink2) : (!llvm.ptr, i64, i64) -> i64
    %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
    %nc = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %ssz = layout.size @graph_style
    %stl = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r1 = scf.for %i = %c0 to %nc step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %idc = layout.load %v, @mon_view::@id_card[%i] : !llvm.ptr -> i64
      %idti = layout.load %v, @mon_view::@id_title[%i] : !llvm.ptr -> i64
      %idi = layout.load %v, @mon_view::@id_icon[%i] : !llvm.ptr -> i64
      %idp = arith.addi %idi, %c1 : i64
      %x1 = llvm.call @scene_set_color(%sc, %idc, %raised) : (!llvm.ptr, i64, i64) -> i64
      %x2 = llvm.call @scene_set_color(%sc, %idti, %ink2) : (!llvm.ptr, i64, i64) -> i64
      %x3 = llvm.call @scene_set_color(%sc, %idp, %ink2) : (!llvm.ptr, i64, i64) -> i64
      %x4 = scf.if %graphs -> (i64) {
        func.call @style(%v, %i, %stl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        %g = layout.load %v, @mon_view::@g[%i] : !llvm.ptr -> !llvm.ptr
        %x = llvm.call @graph_restyle(%g, %stl) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %m12 = arith.minsi %x1, %x2 : i64
      %m34 = arith.minsi %x3, %x4 : i64
      %m = arith.minsi %m12, %m34 : i64
      %e1 = arith.minsi %e, %m : i64
      scf.yield %e1 : i64
    }
    %nt0 = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
    %nt = arith.select %graphs, %nt0, %c0 : i64
    func.call @style(%v, %c4, %stl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %r2 = scf.for %k = %c0 to %nt step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %g = layout.load %v, @mon_view::@thin[%k] : !llvm.ptr -> !llvm.ptr
      %x = llvm.call @graph_restyle(%g, %stl) : (!llvm.ptr, !llvm.ptr) -> i64
      %e1 = arith.minsi %e, %x : i64
      scf.yield %e1 : i64
    }
    %s = func.call @theme_scheme() : () -> i64
    layout.store %s, %v, @mon_view::@scheme : i64, !llvm.ptr
    %ab = arith.minsi %a, %b : i64
    %abc = arith.minsi %ab, %cc : i64
    %r12 = arith.minsi %r1, %r2 : i64
    %r = arith.minsi %abc, %r12 : i64
    return %r : i64
  }

  // Pushes a data copy's rows into every graph (full: history too).
  func.func private @fill(%v: !llvm.ptr, %d: !llvm.ptr, %full: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %win = layout.constant @MON_WINDOW
    %w2 = arith.muli %win, %c2 : i64
    %w4 = arith.muli %w2, %c2 : i64
    %bytes = arith.muli %w4, %c8 : i64
    %rows = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %rows, %z : !llvm.ptr
    cf.cond_br %oom, ^done(%enomem : i64), ^push
  ^push:
    %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
    %nc = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %r1 = scf.for %i = %c0 to %nc step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %n = func.call @graph_rows(%d, %i, %full, %rows) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
      %g = layout.load %v, @mon_view::@g[%i] : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @graph_push_rows(%g, %rows, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e1 = arith.minsi %e, %r : i64
      scf.yield %e1 : i64
    }
    %nt = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
    %r2 = scf.for %k = %c0 to %nt step %c1 iter_args(%e = %r1) -> (i64) : i64 {
      %which = arith.addi %k, %c4 : i64
      %n = func.call @graph_rows(%d, %which, %full, %rows) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
      %g = layout.load %v, @mon_view::@thin[%k] : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @graph_push_rows(%g, %rows, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e1 = arith.minsi %e, %r : i64
      scf.yield %e1 : i64
    }
    llvm.call @free(%rows) : (!llvm.ptr) -> ()
    cf.br ^done(%r2 : i64)
  ^done(%res: i64):
    return %res : i64
  }

  // Builds a view of w x h at scale from the kept samples, committed
  // once; null when memory or the scene runs out.
  func.func private @view_build(%m: !llvm.ptr, %w: i64, %h: i64, %s: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %vsz = layout.size @mon_view
    %v = llvm.call @alloc_zeroed(%vsz) : (i64) -> !llvm.ptr
    %nov = llvm.icmp "eq" %v, %z : !llvm.ptr
    cf.cond_br %nov, ^none, ^data
  ^none:
    return %z : !llvm.ptr
  ^data:
    %d = func.call @copy_data(%m, %m1) : (!llvm.ptr, i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %z : !llvm.ptr
    cf.cond_br %nod, ^nodata, ^scene
  ^nodata:
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  ^scene:
    layout.store %w, %v, @mon_view::@w : i64, !llvm.ptr
    layout.store %h, %v, @mon_view::@h : i64, !llvm.ptr
    layout.store %s, %v, @mon_view::@scale : i64, !llvm.ptr
    %ep = func.call @ld(%d, %c0) : (!llvm.ptr, i64) -> i64
    %nl = func.call @ld(%d, %c2) : (!llvm.ptr, i64) -> i64
    %ncpu = func.call @ld(%d, %c3) : (!llvm.ptr, i64) -> i64
    %mt = func.call @ld(%d, %c4) : (!llvm.ptr, i64) -> i64
    %stt = func.call @ld(%d, %c5) : (!llvm.ptr, i64) -> i64
    layout.store %ep, %v, @mon_view::@epoch : i64, !llvm.ptr
    layout.store %nl, %v, @mon_view::@seen : i64, !llvm.ptr
    layout.store %mt, %v, @mon_view::@mem_total : i64, !llvm.ptr
    layout.store %stt, %v, @mon_view::@store_total : i64, !llvm.ptr
    %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
    func.call @monitor_layout(%w, %h, %s, %ncpu, %gm) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %nt = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
    %base = layout.constant @MON_CMDS_BASE
    %gc = layout.constant @GRAPH_CMDS
    %ng = arith.addi %nt, %c4 : i64
    %gcs = arith.muli %ng, %gc : i64
    %cap = arith.addi %base, %gcs : i64
    %tw = layout.constant @TH_WINDOW
    %bg = func.call @theme_color(%tw) : (i64) -> i64
    %sc = llvm.call @scene_new(%w, %h, %cap, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    layout.store %sc, %v, @mon_view::@scene : !llvm.ptr, !llvm.ptr
    %nosc = llvm.icmp "eq" %sc, %z : !llvm.ptr
    cf.cond_br %nosc, ^fail, ^cmds
  ^cmds:
    // Header: "System" and the uptime (set by @texts).
    %pad = layout.load %gm, @mon_geom::@pad : !llvm.ptr -> i64
    %hy = layout.load %gm, @mon_geom::@head_y : !llvm.ptr -> i64
    %semi = layout.constant @FACE_SANS_SEMIBOLD
    %mono = layout.constant @FACE_MONO
    %tpt = layout.constant @TH_PX_TITLE
    %tlt = layout.constant @TH_LH_TITLE
    %tpl = layout.constant @TH_PX_LABEL
    %tll = layout.constant @TH_LH_LABEL
    %tpm = layout.constant @TH_PX_MONO
    %tlm = layout.constant @TH_LH_MONO
    %pxt = func.call @dev(%tpt, %s) : (i64, i64) -> i64
    %lht = func.call @dev(%tlt, %s) : (i64, i64) -> i64
    %pxl = func.call @dev(%tpl, %s) : (i64, i64) -> i64
    %lhl = func.call @dev(%tll, %s) : (i64, i64) -> i64
    %pxm = func.call @dev(%tpm, %s) : (i64, i64) -> i64
    %lhm = func.call @dev(%tlm, %s) : (i64, i64) -> i64
    %sys = llvm.mlir.addressof @s_system : !llvm.ptr
    %idh = llvm.call @scene_add_text(%sc, %pad, %hy, %sys, %c6, %semi, %pxt, %lht, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %idh, %v, @mon_view::@id_head : i64, !llvm.ptr
    %empty = layout.addr %v, @mon_view::@up_buf : !llvm.ptr
    %idu = llvm.call @scene_add_text(%sc, %pad, %hy, %empty, %c0, %mono, %pxm, %lhm, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %idu, %v, @mon_view::@id_up : i64, !llvm.ptr
    // Cards: ring, ground, icon, title.
    %tctl = layout.constant @TH_R_CONTROL
    %rad = func.call @dev(%tctl, %s) : (i64, i64) -> i64
    %rad1 = arith.addi %rad, %c1 : i64
    %titles = llvm.mlir.addressof @s_titles : !llvm.ptr
    %icons = llvm.mlir.addressof @s_icons : !llvm.ptr
    %toff = llvm.mlir.addressof @t_off : !llvm.ptr
    %nc = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %tsm = layout.constant @TH_SP_SM
    %ip = func.call @dev(%tsm, %s) : (i64, i64) -> i64
    %twelve = arith.constant 12.0 : f64
    %lhlf = arith.sitofp %lhl : i64 to f64
    %stroke = arith.divf %lhlf, %twelve : f64
    %e1 = scf.for %i = %c0 to %nc step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = func.call @gfield(%gm, %c0, %i) : (!llvm.ptr, i64, i64) -> i64
      %y = func.call @gfield(%gm, %c1, %i) : (!llvm.ptr, i64, i64) -> i64
      %cw = func.call @gfield(%gm, %c2, %i) : (!llvm.ptr, i64, i64) -> i64
      %ch = func.call @gfield(%gm, %c3, %i) : (!llvm.ptr, i64, i64) -> i64
      %rx = arith.subi %x, %c1 : i64
      %ry = arith.subi %y, %c1 : i64
      %rw = arith.addi %cw, %c2 : i64
      %rh = arith.addi %ch, %c2 : i64
      %idr = llvm.call @scene_add_round_rect(%sc, %rx, %ry, %rw, %rh, %rad1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %idc = llvm.call @scene_add_round_rect(%sc, %x, %y, %cw, %ch, %rad, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %po = llvm.getelementptr %toff[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pe = llvm.getelementptr %toff[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %po : !llvm.ptr -> i64
      %oe = llvm.load %pe : !llvm.ptr -> i64
      %len = arith.subi %oe, %o : i64
      %tp = llvm.getelementptr %titles[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ip2 = llvm.getelementptr %icons[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ix = arith.addi %x, %ip : i64
      %iy = arith.addi %y, %ip : i64
      %idi = llvm.call @icon_add(%sc, %ip2, %len, %ix, %iy, %lhl, %stroke, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
      %tx = layout.load %gm, @mon_geom::@title_x[%i] : !llvm.ptr -> i64
      %ty = layout.load %gm, @mon_geom::@title_y[%i] : !llvm.ptr -> i64
      %idt = llvm.call @scene_add_text(%sc, %tx, %ty, %tp, %len, %semi, %pxl, %lhl, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      layout.store %idr, %v, @mon_view::@id_ring[%i] : i64, !llvm.ptr
      layout.store %idc, %v, @mon_view::@id_card[%i] : i64, !llvm.ptr
      layout.store %idi, %v, @mon_view::@id_icon[%i] : i64, !llvm.ptr
      layout.store %idt, %v, @mon_view::@id_title[%i] : i64, !llvm.ptr
      %a = arith.minsi %idr, %idc : i64
      %b = arith.minsi %idi, %idt : i64
      %ab = arith.minsi %a, %b : i64
      %e2 = arith.minsi %e, %ab : i64
      scf.yield %e2 : i64
    }
    %idx = llvm.call @scene_add_text(%sc, %pad, %hy, %empty, %c0, %mono, %pxm, %lhm, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %idx, %v, @mon_view::@id_tx : i64, !llvm.ptr
    %ok1a = arith.cmpi sge, %e1, %c0 : i64
    %ok1b = arith.cmpi sge, %idh, %c0 : i64
    %ok1c = arith.cmpi sge, %idu, %c0 : i64
    %ok1d = arith.cmpi sge, %idx, %c0 : i64
    %ok1ab = arith.andi %ok1a, %ok1b : i1
    %ok1cd = arith.andi %ok1c, %ok1d : i1
    %ok1 = arith.andi %ok1ab, %ok1cd : i1
    cf.cond_br %ok1, ^graphs, ^fail
  ^graphs:
    %ssz = layout.size @graph_style
    %stl = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %okg = scf.for %i = %c0 to %nc step %c1 iter_args(%a = %true) -> (i1) : i64 {
      func.call @style(%v, %i, %stl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %gx = func.call @gfield(%gm, %c4, %i) : (!llvm.ptr, i64, i64) -> i64
      %gy = func.call @gfield(%gm, %c5, %i) : (!llvm.ptr, i64, i64) -> i64
      %gw = func.call @gfield(%gm, %c6, %i) : (!llvm.ptr, i64, i64) -> i64
      %gh = func.call @gfield(%gm, %c7, %i) : (!llvm.ptr, i64, i64) -> i64
      %g = llvm.call @graph_new(%sc, %gx, %gy, %gw, %gh, %stl) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
      layout.store %g, %v, @mon_view::@g[%i] : !llvm.ptr, !llvm.ptr
      %hg = llvm.icmp "ne" %g, %z : !llvm.ptr
      %a1 = arith.andi %a, %hg : i1
      scf.yield %a1 : i1
    }
    func.call @style(%v, %c4, %stl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ty = layout.load %gm, @mon_geom::@thin_y : !llvm.ptr -> i64
    %tw2 = layout.load %gm, @mon_geom::@thin_w : !llvm.ptr -> i64
    %th = layout.load %gm, @mon_geom::@thin_h : !llvm.ptr -> i64
    %okt = scf.for %k = %c0 to %nt step %c1 iter_args(%a = %okg) -> (i1) : i64 {
      %tx = layout.load %gm, @mon_geom::@thin_x[%k] : !llvm.ptr -> i64
      %g = llvm.call @graph_new(%sc, %tx, %ty, %tw2, %th, %stl) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
      layout.store %g, %v, @mon_view::@thin[%k] : !llvm.ptr, !llvm.ptr
      %hg = llvm.icmp "ne" %g, %z : !llvm.ptr
      %a1 = arith.andi %a, %hg : i1
      scf.yield %a1 : i1
    }
    cf.cond_br %okt, ^content, ^fail
  ^content:
    %t = arith.constant true
    %rf = func.call @fill(%v, %d, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
    %rt = func.call @texts(%v, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %ff = arith.constant false
    %rs = func.call @restyle(%v, %ff) : (!llvm.ptr, i1) -> i64
    %rr = func.call @rings(%m, %v) : (!llvm.ptr, !llvm.ptr) -> i64
    %q1 = arith.minsi %rf, %rt : i64
    %q2 = arith.minsi %rs, %rr : i64
    %q = arith.minsi %q1, %q2 : i64
    %okc = arith.cmpi sge, %q, %c0 : i64
    cf.cond_br %okc, ^surf, ^fail
  ^surf:
    %sf = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %sf, %v, @mon_view::@surf : !llvm.ptr, !llvm.ptr
    %nosf = llvm.icmp "eq" %sf, %z : !llvm.ptr
    cf.cond_br %nosf, ^fail, ^commit
  ^commit:
    // A fresh surface has a free buffer: the commit does not wait.
    %cr = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return %v : !llvm.ptr
  ^fail:
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    func.call @view_free(%v) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  }

  // Scene damage pending (a commit is due).
  func.func private @dirty(%v: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %sc = layout.load %v, @mon_view::@scene : !llvm.ptr -> !llvm.ptr
    %dm = layout.addr %sc, @scene::@damage : !llvm.ptr
    %n = layout.load %dm, @dirty::@count : !llvm.ptr -> i64
    %r = arith.cmpi ne, %n, %c0 : i64
    return %r : i1
  }

  // The view brought up to date with the kept samples, the focus and the
  // scheme; committed when the scene changed.
  func.func private @sync(%m: !llvm.ptr, %v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ep = layout.load %v, @mon_view::@epoch : !llvm.ptr -> i64
    %seen = layout.load %v, @mon_view::@seen : !llvm.ptr -> i64
    %cur = layout.load %m, @monitor::@epoch atomic acquire : !llvm.ptr -> i64
    %same = arith.cmpi eq, %ep, %cur : i64
    %from = arith.select %same, %seen, %m1 : i64
    %d = func.call @copy_data(%m, %from) : (!llvm.ptr, i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %z : !llvm.ptr
    scf.if %nod {
    } else {
      %dep = func.call @ld(%d, %c0) : (!llvm.ptr, i64) -> i64
      %dnl = func.call @ld(%d, %c2) : (!llvm.ptr, i64) -> i64
      %epok = arith.cmpi eq, %dep, %ep : i64
      // A new epoch (or rows lost from the ring): everything again.
      %win = layout.constant @MON_WINDOW
      %lost0 = arith.subi %dnl, %seen : i64
      %lost = arith.cmpi sgt, %lost0, %win : i64
      %t = arith.constant true
      %stale0 = arith.xori %epok, %t : i1
      %stale = arith.ori %stale0, %lost : i1
      scf.if %stale {
        %d2 = func.call @copy_data(%m, %m1) : (!llvm.ptr, i64) -> !llvm.ptr
        %ok2 = llvm.icmp "ne" %d2, %z : !llvm.ptr
        scf.if %ok2 {
          %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
          %nc = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
          scf.for %i = %c0 to %nc step %c1 : i64 {
            %g = layout.load %v, @mon_view::@g[%i] : !llvm.ptr -> !llvm.ptr
            %x = llvm.call @graph_clear(%g) : (!llvm.ptr) -> i64
          }
          %nt = layout.load %gm, @mon_geom::@nthin : !llvm.ptr -> i64
          scf.for %k = %c0 to %nt step %c1 : i64 {
            %g = layout.load %v, @mon_view::@thin[%k] : !llvm.ptr -> !llvm.ptr
            %x = llvm.call @graph_clear(%g) : (!llvm.ptr) -> i64
          }
          %r = func.call @fill(%v, %d2, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
          %ep2 = func.call @ld(%d2, %c0) : (!llvm.ptr, i64) -> i64
          %nl2 = func.call @ld(%d2, %c2) : (!llvm.ptr, i64) -> i64
          layout.store %ep2, %v, @mon_view::@epoch : i64, !llvm.ptr
          layout.store %nl2, %v, @mon_view::@seen : i64, !llvm.ptr
          %rt = func.call @texts(%v, %d2) : (!llvm.ptr, !llvm.ptr) -> i64
          llvm.call @free(%d2) : (!llvm.ptr) -> ()
        }
      } else {
        %f = arith.constant false
        %r = func.call @fill(%v, %d, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i64
        layout.store %dnl, %v, @mon_view::@seen : i64, !llvm.ptr
        %rt = func.call @texts(%v, %d) : (!llvm.ptr, !llvm.ptr) -> i64
      }
      // Scheme or totals changed: restyle.
      %c3 = arith.constant 3 : i64
      %mt = func.call @ld(%d, %c4) : (!llvm.ptr, i64) -> i64
      %stt = func.call @ld(%d, %c5) : (!llvm.ptr, i64) -> i64
      %vmt = layout.load %v, @mon_view::@mem_total : !llvm.ptr -> i64
      %vst = layout.load %v, @mon_view::@store_total : !llvm.ptr -> i64
      %vs = layout.load %v, @mon_view::@scheme : !llvm.ptr -> i64
      %s = func.call @theme_scheme() : () -> i64
      %a = arith.cmpi ne, %mt, %vmt : i64
      %b = arith.cmpi ne, %stt, %vst : i64
      %cc = arith.cmpi ne, %s, %vs : i64
      %ab = arith.ori %a, %b : i1
      %abc = arith.ori %ab, %cc : i1
      scf.if %abc {
        layout.store %mt, %v, @mon_view::@mem_total : i64, !llvm.ptr
        layout.store %stt, %v, @mon_view::@store_total : i64, !llvm.ptr
        %tg = arith.constant true
        %r = func.call @restyle(%v, %tg) : (!llvm.ptr, i1) -> i64
      }
      llvm.call @free(%d) : (!llvm.ptr) -> ()
    }
    %rr = func.call @rings(%m, %v) : (!llvm.ptr, !llvm.ptr) -> i64
    %due = func.call @dirty(%v) : (!llvm.ptr) -> i1
    scf.if %due {
      %sf = layout.load %v, @mon_view::@surf : !llvm.ptr -> !llvm.ptr
      %cr = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
      %n = layout.load %m, @monitor::@commits : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %m, @monitor::@commits atomic release : i64, !llvm.ptr
    }
    return
  }

  //===-- the monitor task ---------------------------------------------------===//

  func.func private @subscribe(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %src = layout.addr %m, @monitor::@src : !llvm.ptr
    %sfn = layout.load %src, @mon_src::@subscribe : !llvm.ptr -> !llvm.ptr
    %cb = work.fn_addr @on_sample
    %h = llvm.call %sfn(%cb, %m) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %h, %c0 : i64
    scf.if %bad {
      %msg = llvm.mlir.addressof @msg_sub : !llvm.ptr
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      %e = arith.subi %c0, %h : i64
      llvm.call @putu64(%e) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %m1 = arith.constant -1 : i64
    %hv = arith.select %bad, %m1, %h : i64
    layout.store %hv, %m, @monitor::@sub atomic release : i64, !llvm.ptr
    return
  }
  func.func private @unsubscribe(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %h = layout.load %m, @monitor::@sub : !llvm.ptr -> i64
    %has = arith.cmpi sge, %h, %c0 : i64
    scf.if %has {
      %src = layout.addr %m, @monitor::@src : !llvm.ptr
      %ufn = layout.load %src, @mon_src::@unsubscribe : !llvm.ptr -> !llvm.ptr
      %r = llvm.call %ufn(%h) : !llvm.ptr, (i64) -> i64
      layout.store %m1, %m, @monitor::@sub atomic release : i64, !llvm.ptr
      layout.store %c1, %m, @monitor::@stale : i64, !llvm.ptr
    }
    return
  }

  func.func private @handle(%m: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bclose = layout.constant @MON_R_CLOSE
    %bview = layout.constant @MON_R_VIEW
    %bvis = layout.constant @MON_R_VIS
    %xc = arith.andi %bits, %bclose : i64
    %close = arith.cmpi ne, %xc, %c0 : i64
    scf.if %close {
      %v = layout.load %m, @monitor::@view : !llvm.ptr -> !llvm.ptr
      layout.store %z, %m, @monitor::@view : !llvm.ptr, !llvm.ptr
      %hv = llvm.icmp "ne" %v, %z : !llvm.ptr
      scf.if %hv {
        func.call @view_free(%v) : (!llvm.ptr) -> ()
      }
    }
    %xv = arith.andi %bits, %bview : i64
    %adopt = arith.cmpi ne, %xv, %c0 : i64
    scf.if %adopt {
      %f = func.call @lock(%m) : (!llvm.ptr) -> i64
      %nv = layout.load %m, @monitor::@next : !llvm.ptr -> !llvm.ptr
      layout.store %z, %m, @monitor::@next : !llvm.ptr, !llvm.ptr
      %hn = llvm.icmp "ne" %nv, %z : !llvm.ptr
      %old = layout.load %m, @monitor::@view : !llvm.ptr -> !llvm.ptr
      scf.if %hn {
        layout.store %nv, %m, @monitor::@view : !llvm.ptr, !llvm.ptr
      }
      func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
      %ho = llvm.icmp "ne" %old, %z : !llvm.ptr
      %free = arith.andi %hn, %ho : i1
      scf.if %free {
        func.call @view_free(%old) : (!llvm.ptr) -> ()
      }
    }
    // Subscription follows visibility.
    %vis0 = layout.load %m, @monitor::@visible atomic acquire : !llvm.ptr -> i64
    %vis = arith.cmpi ne, %vis0, %c0 : i64
    %sub = layout.load %m, @monitor::@sub atomic acquire : !llvm.ptr -> i64
    %subd = arith.cmpi sge, %sub, %c0 : i64
    %t = arith.constant true
    %nsubd = arith.xori %subd, %t : i1
    %start = arith.andi %vis, %nsubd : i1
    %nvis = arith.xori %vis, %t : i1
    %stop = arith.andi %nvis, %subd : i1
    scf.if %start {
      %stale = layout.load %m, @monitor::@stale : !llvm.ptr -> i64
      %ss = arith.cmpi ne, %stale, %c0 : i64
      scf.if %ss {
        func.call @load(%m) : (!llvm.ptr) -> ()
        layout.store %c0, %m, @monitor::@stale : i64, !llvm.ptr
      }
      func.call @subscribe(%m) : (!llvm.ptr) -> ()
    }
    scf.if %stop {
      func.call @unsubscribe(%m) : (!llvm.ptr) -> ()
    }
    %v = layout.load %m, @monitor::@view : !llvm.ptr -> !llvm.ptr
    %hv = llvm.icmp "ne" %v, %z : !llvm.ptr
    scf.if %hv {
      func.call @sync(%m, %v) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @run(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %wake = layout.addr %m, @monitor::@wake : !llvm.ptr
    %rp = layout.addr %m, @monitor::@req : !llvm.ptr
    cf.br ^loop
  ^loop:
    llvm.call @wait_reset(%wake) : (!llvm.ptr) -> ()
    %bits = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    %none = arith.cmpi eq, %bits, %c0 : i64
    cf.cond_br %none, ^sleep, ^work(%bits : i64)
  ^sleep:
    %v = work.wait %wake
    cf.br ^loop
  ^work(%b: i64):
    func.call @handle(%m, %b) : (!llvm.ptr, i64) -> ()
    cf.br ^loop
  }

  //===-- client (hub task) --------------------------------------------------===//

  func.func private @c_size(%m: !llvm.ptr, %w: i64, %h: i64, %s: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %v = func.call @view_build(%m, %w, %h, %s) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %v, %z : !llvm.ptr
    cf.cond_br %none, ^fail, ^post
  ^fail:
    return %z : !llvm.ptr
  ^post:
    %gm = layout.addr %v, @mon_view::@geom : !llvm.ptr
    %cols = layout.load %gm, @mon_geom::@cols : !llvm.ptr -> i64
    %ncards = layout.load %gm, @mon_geom::@ncards : !llvm.ptr -> i64
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %old = layout.load %m, @monitor::@next : !llvm.ptr -> !llvm.ptr
    layout.store %v, %m, @monitor::@next : !llvm.ptr, !llvm.ptr
    layout.store %cols, %m, @monitor::@cols atomic release : i64, !llvm.ptr
    layout.store %ncards, %m, @monitor::@ncards atomic release : i64, !llvm.ptr
    // The focus stays on a shown card (the last one when its own went).
    %foc = layout.load %m, @monitor::@focus atomic acquire : !llvm.ptr -> i64
    %lastc0 = arith.subi %ncards, %c1 : i64
    %lastc = arith.maxsi %lastc0, %c0 : i64
    %foc1 = arith.minsi %foc, %lastc : i64
    layout.store %foc1, %m, @monitor::@focus atomic release : i64, !llvm.ptr
    %n = layout.load %m, @monitor::@sizes : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %m, @monitor::@sizes : i64, !llvm.ptr
    %rep = layout.load %m, @monitor::@report : !llvm.ptr -> i64
    layout.store %c0, %m, @monitor::@report : i64, !llvm.ptr
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    // A view the task never adopted belongs to no one else.
    %ho = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %ho {
      func.call @view_free(%old) : (!llvm.ptr) -> ()
    }
    %bit = layout.constant @MON_R_VIEW
    func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    %doit = arith.cmpi ne, %rep, %c0 : i64
    scf.if %doit {
      %tag = llvm.mlir.addressof @s_tag : !llvm.ptr
      %r = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    }
    %sf = layout.load %v, @mon_view::@surf : !llvm.ptr -> !llvm.ptr
    return %sf : !llvm.ptr
  }

  func.func private @c_key(%m: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %ty8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %ty = arith.extui %ty8 : i8 to i64
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %val = arith.extsi %v32 : i32 to i64
    %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extsi %c32 : i32 to i64
    %md16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %mods = arith.extui %md16 : i16 to i64
    %kev = layout.constant @UI_EV_KEY
    %iskey = arith.cmpi eq, %ty, %kev : i64
    %down = arith.cmpi sge, %val, %c1 : i64
    %press = arith.andi %iskey, %down : i1
    %kl = layout.load %m, @monitor::@k_left : !llvm.ptr -> i64
    %kr = layout.load %m, @monitor::@k_right : !llvm.ptr -> i64
    %ku = layout.load %m, @monitor::@k_up : !llvm.ptr -> i64
    %kd = layout.load %m, @monitor::@k_down : !llvm.ptr -> i64
    %kt = layout.load %m, @monitor::@k_tab : !llvm.ptr -> i64
    %shm = layout.constant @UI_MOD_SHIFT
    %sh0 = arith.andi %mods, %shm : i64
    %shift = arith.cmpi ne, %sh0, %c0 : i64
    %tabdir = arith.select %shift, %c5, %c4 : i64
    %el = arith.cmpi eq, %code, %kl : i64
    %er = arith.cmpi eq, %code, %kr : i64
    %eu = arith.cmpi eq, %code, %ku : i64
    %ed = arith.cmpi eq, %code, %kd : i64
    %et = arith.cmpi eq, %code, %kt : i64
    %d4 = arith.select %et, %tabdir, %m1 : i64
    %d3 = arith.select %ed, %c3, %d4 : i64
    %d2 = arith.select %eu, %c2, %d3 : i64
    %d1 = arith.select %er, %c1, %d2 : i64
    %dir = arith.select %el, %c0, %d1 : i64
    %known = arith.cmpi sge, %dir, %c0 : i64
    %act = arith.andi %press, %known : i1
    cf.cond_br %act, ^move, ^pass
  ^pass:
    return %c0 : i64
  ^move:
    %cur = layout.load %m, @monitor::@focus atomic acquire : !llvm.ptr -> i64
    %cols = layout.load %m, @monitor::@cols atomic acquire : !llvm.ptr -> i64
    %ncards = layout.load %m, @monitor::@ncards atomic acquire : !llvm.ptr -> i64
    %nf = func.call @monitor_focus_next(%cur, %dir, %cols, %ncards) : (i64, i64, i64, i64) -> i64
    layout.store %nf, %m, @monitor::@focus atomic release : i64, !llvm.ptr
    %ch = arith.cmpi ne, %nf, %cur : i64
    scf.if %ch {
      %bit = layout.constant @MON_R_FOCUS
      func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }

  func.func private @c_focus(%m: !llvm.ptr, %on: i64) {
    layout.store %on, %m, @monitor::@winfocus atomic release : i64, !llvm.ptr
    %bit = layout.constant @MON_R_FOCUS
    func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_scheme(%m: !llvm.ptr, %scheme: i64) {
    %bit = layout.constant @MON_R_SCHEME
    func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_close(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    layout.store %m1, %m, @monitor::@win : i64, !llvm.ptr
    layout.store %c0, %m, @monitor::@visible : i64, !llvm.ptr
    layout.store %c0, %m, @monitor::@winfocus : i64, !llvm.ptr
    %nx = layout.load %m, @monitor::@next : !llvm.ptr -> !llvm.ptr
    layout.store %z, %m, @monitor::@next : !llvm.ptr, !llvm.ptr
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    %hn = llvm.icmp "ne" %nx, %z : !llvm.ptr
    scf.if %hn {
      func.call @view_free(%nx) : (!llvm.ptr) -> ()
    }
    %bc = layout.constant @MON_R_CLOSE
    %bv = layout.constant @MON_R_VIS
    %bits = arith.ori %bc, %bv : i64
    func.call @ask(%m, %bits) : (!llvm.ptr, i64) -> ()
    return
  }

  // Desktop changes: the window's workspace and visibility.
  func.func private @on_desk(%m: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %win = layout.load %m, @monitor::@win atomic acquire : !llvm.ptr -> i64
    %open = arith.cmpi sge, %win, %c0 : i64
    cf.cond_br %open, ^check, ^out
  ^check:
    %ws = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %cur = llvm.load %ws : !llvm.ptr -> i64
    // -ENOENT: the window is closing (its close callback follows).
    %k = llvm.call @desk_window_workspace(%win) : (i64) -> i64
    %lk = llvm.call @desk_locked() : () -> i1
    %here = arith.cmpi eq, %k, %cur : i64
    %t = arith.constant true
    %unl = arith.xori %lk, %t : i1
    %vis = arith.andi %here, %unl : i1
    %vis64 = arith.extui %vis : i1 to i64
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %was = layout.load %m, @monitor::@visible : !llvm.ptr -> i64
    layout.store %vis64, %m, @monitor::@visible atomic release : i64, !llvm.ptr
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    %ch = arith.cmpi ne, %was, %vis64 : i64
    scf.if %ch {
      %bit = layout.constant @MON_R_VIS
      func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^out
  ^out:
    return
  }

  func.func private @open_or_focus(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %win = layout.load %m, @monitor::@win atomic acquire : !llvm.ptr -> i64
    %open = arith.cmpi sge, %win, %c0 : i64
    cf.cond_br %open, ^focus, ^claim
  ^focus:
    %r = llvm.call @desk_window_focus(%win) : (i64) -> i64
    return %r : i64
  ^claim:
    %op = layout.addr %m, @monitor::@opening : !llvm.ptr
    %pair = llvm.cmpxchg %op, %c0, %c1 acq_rel acquire : !llvm.ptr, i64
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^open, ^busy
  ^busy:
    return %c0 : i64
  ^open:
    // Samples first, so the first view is complete.
    func.call @load(%m) : (!llvm.ptr) -> ()
    layout.store %c0, %m, @monitor::@stale : i64, !llvm.ptr
    layout.store %c1, %m, @monitor::@report : i64, !llvm.ptr
    %cl = layout.addr %m, @monitor::@client : !llvm.ptr
    %app = llvm.mlir.addressof @s_app : !llvm.ptr
    %name = llvm.mlir.addressof @s_name : !llvm.ptr
    %w = llvm.call @desk_window_open(%cl, %m, %app, %name, %c7, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %bad = arith.cmpi slt, %w, %c0 : i64
    cf.cond_br %bad, ^failed, ^opened
  ^failed:
    layout.store %c0, %m, @monitor::@report : i64, !llvm.ptr
    llvm.store %c0, %op atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %w : i64
  ^opened:
    %lk = llvm.call @desk_locked() : () -> i1
    %t = arith.constant true
    %unl = arith.xori %lk, %t : i1
    %vis = arith.extui %unl : i1 to i64
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    layout.store %w, %m, @monitor::@win atomic release : i64, !llvm.ptr
    layout.store %vis, %m, @monitor::@visible atomic release : i64, !llvm.ptr
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    llvm.store %c0, %op atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %bit = layout.constant @MON_R_VIS
    func.call @ask(%m, %bit) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  func.func private @b_open(%m: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @open_or_focus(%m) : (!llvm.ptr) -> i64
    return %c1 : i64
  }
  func.func private @launch(%m: !llvm.ptr) -> i64 {
    %r = func.call @open_or_focus(%m) : (!llvm.ptr) -> i64
    return %r : i64
  }

  //===-- API ----------------------------------------------------------------===//

  func.func @monitor_source(%src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %none, ^nodev, ^set
  ^nodev:
    return %enodev : i64
  ^set:
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %win = layout.load %m, @monitor::@win : !llvm.ptr -> i64
    %op = layout.load %m, @monitor::@opening : !llvm.ptr -> i64
    %open = arith.cmpi sge, %win, %c0 : i64
    %opening = arith.cmpi ne, %op, %c0 : i64
    %busy = arith.ori %open, %opening : i1
    scf.if %busy {
    } else {
      %dst = layout.addr %m, @monitor::@src : !llvm.ptr
      %sz = layout.size @mon_src
      %x = llvm.call @memcpy(%dst, %src, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    %r = arith.select %busy, %ebusy, %c0 : i64
    return %r : i64
  }

  func.func @monitor_stat(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %none, ^nodev, ^key
  ^nodev:
    return %enodev : i64
  ^key:
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %win = layout.load %m, @monitor::@win : !llvm.ptr -> i64
    %vis = layout.load %m, @monitor::@visible : !llvm.ptr -> i64
    %sub = layout.load %m, @monitor::@sub : !llvm.ptr -> i64
    %sz = layout.load %m, @monitor::@sizes : !llvm.ptr -> i64
    %foc = layout.load %m, @monitor::@focus : !llvm.ptr -> i64
    %nl = layout.load %m, @monitor::@nlive : !llvm.ptr -> i64
    %cm = layout.load %m, @monitor::@commits : !llvm.ptr -> i64
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    %subd0 = arith.cmpi sge, %sub, %c0 : i64
    %subd = arith.extui %subd0 : i1 to i64
    %k0 = layout.constant @MON_ST_WIN
    %k1 = layout.constant @MON_ST_VISIBLE
    %k2 = layout.constant @MON_ST_SUBSCRIBED
    %k3 = layout.constant @MON_ST_SIZES
    %k4 = layout.constant @MON_ST_FOCUS
    %k5 = layout.constant @MON_ST_SAMPLES
    %k6 = layout.constant @MON_ST_COMMITS
    %i0 = arith.cmpi eq, %key, %k0 : i64
    %i1 = arith.cmpi eq, %key, %k1 : i64
    %i2 = arith.cmpi eq, %key, %k2 : i64
    %i3 = arith.cmpi eq, %key, %k3 : i64
    %i4 = arith.cmpi eq, %key, %k4 : i64
    %i5 = arith.cmpi eq, %key, %k5 : i64
    %i6 = arith.cmpi eq, %key, %k6 : i64
    %r6 = arith.select %i6, %cm, %einval : i64
    %r5 = arith.select %i5, %nl, %r6 : i64
    %r4 = arith.select %i4, %foc, %r5 : i64
    %r3 = arith.select %i3, %sz, %r4 : i64
    %r2 = arith.select %i2, %subd, %r3 : i64
    %r1 = arith.select %i1, %vis, %r2 : i64
    %r0 = arith.select %i0, %win, %r1 : i64
    return %r0 : i64
  }

  func.func @monitor_surface() -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %z : !llvm.ptr
    cf.cond_br %none, ^out(%z : !llvm.ptr), ^get
  ^get:
    %f = func.call @lock(%m) : (!llvm.ptr) -> i64
    %nx = layout.load %m, @monitor::@next : !llvm.ptr -> !llvm.ptr
    %v0 = layout.load %m, @monitor::@view : !llvm.ptr -> !llvm.ptr
    %hn = llvm.icmp "ne" %nx, %z : !llvm.ptr
    %v = arith.select %hn, %nx, %v0 : !llvm.ptr
    %hv = llvm.icmp "ne" %v, %z : !llvm.ptr
    %sf = scf.if %hv -> (!llvm.ptr) {
      %s = layout.load %v, @mon_view::@surf : !llvm.ptr -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    func.call @unlock(%m, %f) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%sf : !llvm.ptr)
  ^out(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @code(%name: !llvm.ptr, %len: i64) -> i64 {
    %c = llvm.call @ui_key_lookup(%name, %len) : (!llvm.ptr, i64) -> i64
    return %c : i64
  }

  func.func @monitor_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @mon_state : !llvm.ptr
    %hub = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nohub = llvm.icmp "eq" %hub, %z : !llvm.ptr
    cf.cond_br %nohub, ^out(%enodev : i64), ^alloc
  ^alloc:
    %cur = func.call @state() : () -> !llvm.ptr
    %started = llvm.icmp "ne" %cur, %z : !llvm.ptr
    cf.cond_br %started, ^out(%ebusy : i64), ^mem
  ^mem:
    %sz = layout.size @monitor
    %m = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %win = layout.constant @MON_WINDOW
    %hc = layout.constant @MON_HCOLS
    %lc = layout.constant @MON_LCOLS
    %hw = arith.muli %win, %hc : i64
    %hb = arith.muli %hw, %c8 : i64
    %lw = arith.muli %win, %lc : i64
    %lb = arith.muli %lw, %c8 : i64
    %hist = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %live = llvm.call @alloc_zeroed(%lb) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %m, %z : !llvm.ptr
    %n1 = llvm.icmp "eq" %hist, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %live, %z : !llvm.ptr
    %n01 = arith.ori %n0, %n1 : i1
    %oom = arith.ori %n01, %n2 : i1
    cf.cond_br %oom, ^undo(%enomem : i64), ^init
  ^init:
    layout.store %hist, %m, @monitor::@hist : !llvm.ptr, !llvm.ptr
    layout.store %live, %m, @monitor::@live : !llvm.ptr, !llvm.ptr
    layout.store %m1, %m, @monitor::@win : i64, !llvm.ptr
    layout.store %m1, %m, @monitor::@sub : i64, !llvm.ptr
    %wake = layout.addr %m, @monitor::@wake : !llvm.ptr
    llvm.call @wait_init(%wake) : (!llvm.ptr) -> ()
    %src = layout.addr %m, @monitor::@src : !llvm.ptr
    %fh = work.fn_addr @sysstat_history
    %fs = work.fn_addr @src_snapshot
    %fsub = work.fn_addr @sysstat_subscribe
    %fun = work.fn_addr @sysstat_unsubscribe
    layout.store %fh, %src, @mon_src::@history : !llvm.ptr, !llvm.ptr
    layout.store %fs, %src, @mon_src::@snapshot : !llvm.ptr, !llvm.ptr
    layout.store %fsub, %src, @mon_src::@subscribe : !llvm.ptr, !llvm.ptr
    layout.store %fun, %src, @mon_src::@unsubscribe : !llvm.ptr, !llvm.ptr
    %cl = layout.addr %m, @monitor::@client : !llvm.ptr
    %fsz = work.fn_addr @c_size
    %fk = work.fn_addr @c_key
    %ff = work.fn_addr @c_focus
    %fsc = work.fn_addr @c_scheme
    %fc = work.fn_addr @c_close
    layout.store %fsz, %cl, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %fk, %cl, @desk_client::@key : !llvm.ptr, !llvm.ptr
    layout.store %ff, %cl, @desk_client::@focus : !llvm.ptr, !llvm.ptr
    layout.store %fsc, %cl, @desk_client::@scheme : !llvm.ptr, !llvm.ptr
    layout.store %fc, %cl, @desk_client::@close : !llvm.ptr, !llvm.ptr
    %kl = llvm.mlir.addressof @k_left : !llvm.ptr
    %kr = llvm.mlir.addressof @k_right : !llvm.ptr
    %ku = llvm.mlir.addressof @k_up : !llvm.ptr
    %kd = llvm.mlir.addressof @k_down : !llvm.ptr
    %kt = llvm.mlir.addressof @k_tab : !llvm.ptr
    %km = llvm.mlir.addressof @k_m : !llvm.ptr
    %ckl = func.call @code(%kl, %c4) : (!llvm.ptr, i64) -> i64
    %ckr = func.call @code(%kr, %c5) : (!llvm.ptr, i64) -> i64
    %cku = func.call @code(%ku, %c2) : (!llvm.ptr, i64) -> i64
    %ckd = func.call @code(%kd, %c4) : (!llvm.ptr, i64) -> i64
    %ckt = func.call @code(%kt, %c3) : (!llvm.ptr, i64) -> i64
    %ckm = func.call @code(%km, %c1) : (!llvm.ptr, i64) -> i64
    layout.store %ckl, %m, @monitor::@k_left : i64, !llvm.ptr
    layout.store %ckr, %m, @monitor::@k_right : i64, !llvm.ptr
    layout.store %cku, %m, @monitor::@k_up : i64, !llvm.ptr
    layout.store %ckd, %m, @monitor::@k_down : i64, !llvm.ptr
    layout.store %ckt, %m, @monitor::@k_tab : i64, !llvm.ptr
    // One start wins; the task and the hub find the state published.
    %pair = llvm.cmpxchg %g, %z, %m acq_rel acquire : !llvm.ptr, !llvm.ptr
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^spawn, ^undo(%ebusy : i64)
  ^spawn:
    %t = work.spawn @run(%m) interactive
    %not = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %not, ^unpublish, ^hub
  ^unpublish:
    llvm.store %z, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    cf.br ^undo(%enomem : i64)
  ^hub:
    // The monitor lives as long as the desktop: nobody joins its task.
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    layout.store %t, %m, @monitor::@task : !llvm.ptr, !llvm.ptr
    %app = llvm.mlir.addressof @s_app : !llvm.ptr
    %name = llvm.mlir.addressof @s_name : !llvm.ptr
    %icon = llvm.mlir.addressof @s_icon : !llvm.ptr
    %fl = work.fn_addr @launch
    %ra = llvm.call @desk_app_register(%app, %name, %icon, %fl, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %meta = layout.constant @UI_MOD_META
    %fb = work.fn_addr @b_open
    %rb = llvm.call @desk_bind(%meta, %ckm, %fb, %m) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %fli = work.fn_addr @on_desk
    %rl = llvm.call @desk_listen(%fli, %m) : (!llvm.ptr, !llvm.ptr) -> i64
    %e0 = arith.minsi %ra, %rb : i64
    %e = arith.minsi %e0, %rl : i64
    %e1 = arith.minsi %e, %c0 : i64
    cf.br ^out(%e1 : i64)
  ^undo(%err: i64):
    llvm.call @free(%hist) : (!llvm.ptr) -> ()
    llvm.call @free(%live) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    cf.br ^out(%err : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
