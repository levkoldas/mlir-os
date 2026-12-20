// The top bar (docs/DESIGN.md Components "Top bar", Layout "Top bar"): a
// frosted layer at DESK_Z_BAR, TH_BAR_H tall, flush with the top edge, a
// hairline (one physical pixel, TH_HAIRLINE) on its bottom edge.
//   - Left: the nine workspace pips, the number in Label (Geist 600,
//     12/16) in TH_ACCENT for the current workspace (over a TH_R_XS
//     TH_SELECTION mark), TH_INK2 for an occupied one, TH_INK3 for an
//     empty one; a click on a pip switches to its workspace
//     (desk_workspace_switch).
//   - Centre: the focused window's title in Title (Geist 600, 15/20),
//     TH_INK1, ellipsized (text_ellipsize) to 40 % of the width and to
//     the free span between the pips and the status items, TH_SP_MD clear
//     of each; centred on the display, or moved into that span when it
//     would overlap either group; hidden when fewer than
//     BAR_TITLE_MIN code points would fit before the ellipsis.
//   - Right, right to left: the clock ("%a %-d %b  %H:%M", desk_time_s
//     in the zone of settings_tz, nothing without a wall clock), volume
//     (icon by level: volume / volume-1 / volume-2 / volume-mute, then the
//     level), store use (when a store is mounted), network (network or
//     network-off, then "↓rx ↑tx" per second) and CPU busy.  Every value
//     is set in Geist Mono 12/18 (the Fixed Advance Rule) and right
//     aligned in a box reserved for its widest form, so an update edits
//     one text command in place and moves nothing else; icons are
//     TH_SP_MD Lucide icons (desktop/icon.mlir) in TH_INK2.
// State colours only while the condition holds (docs/DESIGN.md State Is Rare):
// CPU at least BAR_CPU_WARN_PM busy over BAR_CPU_WARN_SAMPLES consecutive
// samples TH_WARNING; store use from BAR_STORE_WARN_PM TH_WARNING, from
// BAR_STORE_CRIT_PM TH_CRITICAL; a link that was up and went down shows
// network-off in TH_CRITICAL (one never up, no NIC: TH_INK3).
//
// Updates (Still Water): values come from a sysstat subscription (1 Hz,
// desktop/sysstat.mlir) held only while the desktop is unlocked (the
// lock screen covers the bar), EV_VOLUME / EV_NTP_SYNC from the event bus
// (notify_bus_listen), bar_kick (the OSD's volume keys) and the hub's
// listener (workspaces, focus and title, display, scheme, lock).  Each
// wakes the chrome task (desktop/chrome.mlir), which recomputes every
// item and edits only the commands whose text or colour changed (a text
// and its origin, a colour), committing only when something did: a
// sample whose rounded values match the shown ones costs no frame.  A
// change of the items present (the first sample, a store mounted), of
// the display or of the scheme builds the scene again and swaps the
// layer's surface (compositor_layer_swap).  The clock wakes the task at
// the next minute boundary of desk_time_ns only (exact to the
// nanosecond, so the minute shows when it begins), never while locked
// (the greeter covers the bar) or with the clock frozen (desktop.time=).
//
// API:
//   bar_start() -> 0 | -ENOMEM | -ENODEV (no hub) | a registration error
//       (chrome_client, desk_listen, desk_region_add); chrome_start's
//   bar_kick()   the volume changed (desktop/osd.mlir's keys)
//   bar_shown() -> i1: the bar's layer is up (tests)
//   Pure formatting (unit tests):
//   bar_fmt_pct(buf, cap, v) -> n: "<v>%"
//   bar_fmt_rate(buf, cap, bps) -> n: bytes per second in at most four
//       characters, decimal units B K M G T (10^3 steps): "999B", "1.2K",
//       "12K", "999K", "1.0M"; values below 10 of a unit keep one decimal,
//       rounded half up; a value that rounds to 1000 takes the next unit
//   bar_fmt_net(buf, cap, rx, tx) -> n: "↓<rx> ↑<tx>"
//   bar_cpu_hot(hot, pm) -> hot': consecutive samples at or above
//       BAR_CPU_WARN_PM (0 after one below)
//   bar_store_role(used, total) -> TH_INK1 | TH_WARNING | TH_CRITICAL
//   bar_title_fit(px, str, n, max_w, out, cap) -> bytes in out: str[0, n)
//       in Title (FACE_SANS_SEMIBOLD at px) ellipsized to max_w; 0 when n
//       or max_w is not positive, when the text cannot be ellipsized, or
//       when fewer than BAR_TITLE_MIN code points precede the ellipsis
//   bar_title_x(dw, w, l, r) -> x: a w wide title centred in dw, moved
//       right to l or left to r - w (l wins) to stay inside [l, r)
// Costs: a wake O(items + pips) plus the edited commands' layout; a
// rebuild O(commands).
// State: @bar (guest/layout/bar.mlir), allocated by bar_start.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @theme_color(i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @text_ellipsize(i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @icon_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
  llvm.func @chrome_client(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @chrome_kick(i64)
  llvm.func @chrome_style(!llvm.ptr, i64, i64, i64)
  llvm.func @chrome_time(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @chrome_measure(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_region_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @desk_region_move(i64, i64, i64, i64, i64) -> i64
  llvm.func @desk_workspaces(!llvm.ptr) -> i64
  llvm.func @desk_workspace_switch(i64) -> i64
  llvm.func @desk_focused_title(!llvm.ptr, i64) -> i64
  llvm.func @desk_time_s() -> i64
  llvm.func @desk_time_ns() -> i64
  llvm.func @desk_time_frozen() -> i1
  llvm.func @desk_locked() -> i1
  llvm.func @audio_volume() -> i64
  llvm.func @audio_muted() -> i1
  llvm.func @sysstat_subscribe(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sysstat_unsubscribe(i64) -> i64
  llvm.func @notify_bus_listen(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal @g(0 : i64) {alignment = 8 : i64} : i64
  // @desk_client of the bar's region: pointer only.
  llvm.mlir.global internal @ops(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>

  llvm.mlir.global internal constant @digits("123456789")
  llvm.mlir.global internal constant @clock_fmt("%a %-d %b  %H:%M\00")
  llvm.mlir.global internal constant @t_pct("100%\00")
  llvm.mlir.global internal constant @t_net("\E2\86\93999K \E2\86\91999K\00")
  llvm.mlir.global internal constant @t_clock("Wed 28 Sep  23:59\00")
  llvm.mlir.global internal constant @s_down("\E2\86\93\00")
  llvm.mlir.global internal constant @s_up(" \E2\86\91\00")
  llvm.mlir.global internal constant @units("BKMGT")
  llvm.mlir.global internal constant @i_cpu("cpu\00")
  llvm.mlir.global internal constant @i_net("network\00")
  llvm.mlir.global internal constant @i_netoff("network-off\00")
  llvm.mlir.global internal constant @i_store("store\00")
  llvm.mlir.global internal constant @i_vol0("volume\00")
  llvm.mlir.global internal constant @i_vol1("volume-1\00")
  llvm.mlir.global internal constant @i_vol2("volume-2\00")
  llvm.mlir.global internal constant @i_volm("volume-mute\00")

  func.func private @b() -> !llvm.ptr {
    %g = llvm.mlir.addressof @g : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @tc(%role: i64) -> i64 {
    %c = llvm.call @theme_color(%role) : (i64) -> i64
    return %c : i64
  }

  func.func private @lock(%b: !llvm.ptr) -> i64 {
    %l = layout.addr %b, @bar::@lock : !llvm.ptr
    %f = llvm.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %f : i64
  }

  func.func private @unlock(%b: !llvm.ptr, %f: i64) {
    %l = layout.addr %b, @bar::@lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%l, %f) : (!llvm.ptr, i64) -> ()
    return
  }

  // Ors bits into @req and wakes the chrome task.
  func.func private @request(%b: !llvm.ptr, %bits: i64) {
    %rp = layout.addr %b, @bar::@req : !llvm.ptr
    %o = llvm.atomicrmw _or %rp, %bits acq_rel : !llvm.ptr, i64
    %slot = layout.load %b, @bar::@slot atomic acquire : !llvm.ptr -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    return
  }

  //===-- formatting --------------------------------------------------------===//

  // Appends src[0, n) to buf at pos when it fits; returns the new pos.
  func.func private @put(%buf: !llvm.ptr, %cap: i64, %pos: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %end = arith.addi %pos, %n : i64
    %fits = arith.cmpi sle, %end, %cap : i64
    %r = scf.if %fits -> (i64) {
      %d = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%d, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %end : i64
    } else {
      scf.yield %pos : i64
    }
    return %r : i64
  }

  func.func private @putc(%buf: !llvm.ptr, %cap: i64, %pos: i64, %c: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %t = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    llvm.store %c, %t : i8, !llvm.ptr
    %r = func.call @put(%buf, %cap, %pos, %t, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @putu(%buf: !llvm.ptr, %cap: i64, %pos: i64, %v: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %t = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @fmt_u64(%t, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @put(%buf, %cap, %pos, %t, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @puts(%buf: !llvm.ptr, %cap: i64, %pos: i64, %s: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = func.call @put(%buf, %cap, %pos, %s, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @bar_fmt_pct(%buf: !llvm.ptr, %cap: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %pc = arith.constant 37 : i8
    %n = func.call @putu(%buf, %cap, %c0, %v) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @putc(%buf, %cap, %n, %pc) : (!llvm.ptr, i64, i64, i8) -> i64
    return %r : i64
  }

  func.func @bar_fmt_rate(%buf: !llvm.ptr, %cap: i64, %bps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %dot = arith.constant 46 : i8
    %v = arith.maxsi %bps, %c0 : i64
    // The unit u (0..4) and the value in tenths of it, rounded half up:
    // the smallest u whose whole value rounds below 1000.
    %r:3 = scf.while (%u = %c0, %div = %c1) : (i64, i64) -> (i64, i64, i64) {
      %h = arith.divui %div, %c2 : i64
      %vh = arith.addi %v, %h : i64
      %whole = arith.divui %vh, %div : i64
      %big = arith.cmpi sge, %whole, %c1000 : i64
      %last = arith.cmpi sge, %u, %c4 : i64
      %t = arith.constant true
      %nl = arith.xori %last, %t : i1
      %more = arith.andi %big, %nl : i1
      scf.condition(%more) %u, %div, %whole : i64, i64, i64
    } do {
    ^bb0(%u: i64, %div: i64, %w: i64):
      %u1 = arith.addi %u, %c1 : i64
      %d1 = arith.muli %div, %c1000 : i64
      scf.yield %u1, %d1 : i64, i64
    }
    %units = llvm.mlir.addressof @units : !llvm.ptr
    %up = llvm.getelementptr %units[%r#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %uc = llvm.load %up : !llvm.ptr -> i8
    // Tenths for a value below 10 of a unit above bytes.
    %tdiv = arith.divui %r#1, %c10 : i64
    %th = arith.divui %tdiv, %c2 : i64
    %tv = arith.addi %v, %th : i64
    %tsafe = arith.maxui %tdiv, %c1 : i64
    %tenths = arith.divui %tv, %tsafe : i64
    %unit = arith.cmpi sgt, %r#0, %c0 : i64
    %small = arith.cmpi slt, %tenths, %c100 : i64
    %dec = arith.andi %unit, %small : i1
    %n = scf.if %dec -> (i64) {
      %ip = arith.divui %tenths, %c10 : i64
      %fp = arith.remui %tenths, %c10 : i64
      %n0 = func.call @putu(%buf, %cap, %c0, %ip) : (!llvm.ptr, i64, i64, i64) -> i64
      %n1 = func.call @putc(%buf, %cap, %n0, %dot) : (!llvm.ptr, i64, i64, i8) -> i64
      %n2 = func.call @putu(%buf, %cap, %n1, %fp) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %n2 : i64
    } else {
      %n0 = func.call @putu(%buf, %cap, %c0, %r#2) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %n0 : i64
    }
    %res = func.call @putc(%buf, %cap, %n, %uc) : (!llvm.ptr, i64, i64, i8) -> i64
    return %res : i64
  }

  func.func @bar_fmt_net(%buf: !llvm.ptr, %cap: i64, %rx: i64, %tx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %t = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %down = llvm.mlir.addressof @s_down : !llvm.ptr
    %up = llvm.mlir.addressof @s_up : !llvm.ptr
    %n0 = func.call @puts(%buf, %cap, %c0, %down) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k1 = func.call @bar_fmt_rate(%t, %c8, %rx) : (!llvm.ptr, i64, i64) -> i64
    %n1 = func.call @put(%buf, %cap, %n0, %t, %k1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %n2 = func.call @puts(%buf, %cap, %n1, %up) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k2 = func.call @bar_fmt_rate(%t, %c8, %tx) : (!llvm.ptr, i64, i64) -> i64
    %n3 = func.call @put(%buf, %cap, %n2, %t, %k2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %n3 : i64
  }

  func.func @bar_cpu_hot(%hot: i64, %pm: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %warn = layout.constant @BAR_CPU_WARN_PM
    %n = layout.constant @BAR_CPU_WARN_SAMPLES
    %busy = arith.cmpi sge, %pm, %warn : i64
    %h1 = arith.addi %hot, %c1 : i64
    %hc = arith.minsi %h1, %n : i64
    %r = arith.select %busy, %hc, %c0 : i64
    return %r : i64
  }

  // Store use in permille (0 without a store).
  func.func private @store_pm(%used: i64, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %some = arith.cmpi sgt, %total, %c0 : i64
    %t = arith.maxsi %total, %c1 : i64
    %t1000 = arith.divsi %t, %c1000 : i64
    %ts = arith.maxsi %t1000, %c1 : i64
    // used / (total / 1000): no overflow for any store size.
    %pm0 = arith.divsi %used, %ts : i64
    %pm1 = arith.minsi %pm0, %c1000 : i64
    %r = arith.select %some, %pm1, %c0 : i64
    return %r : i64
  }

  func.func @bar_store_role(%used: i64, %total: i64) -> i64 {
    %warn = layout.constant @BAR_STORE_WARN_PM
    %crit = layout.constant @BAR_STORE_CRIT_PM
    %ink = layout.constant @TH_INK1
    %w = layout.constant @TH_WARNING
    %c = layout.constant @TH_CRITICAL
    %pm = func.call @store_pm(%used, %total) : (i64, i64) -> i64
    %isw = arith.cmpi sge, %pm, %warn : i64
    %isc = arith.cmpi sge, %pm, %crit : i64
    %r0 = arith.select %isw, %w, %ink : i64
    %r = arith.select %isc, %c, %r0 : i64
    return %r : i64
  }

  //===-- the model ---------------------------------------------------------===//

  // Icon variants of item k: count, and name v.
  func.func private @nvar(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %net = layout.constant @BAR_NET
    %vol = layout.constant @BAR_VOL
    %clock = layout.constant @BAR_CLOCK
    %isn = arith.cmpi eq, %k, %net : i64
    %isv = arith.cmpi eq, %k, %vol : i64
    %isc = arith.cmpi eq, %k, %clock : i64
    %a = arith.select %isn, %c2, %c1 : i64
    %b = arith.select %isv, %c4, %a : i64
    %r = arith.select %isc, %c0, %b : i64
    return %r : i64
  }

  func.func private @icon_name(%k: i64, %v: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %k4 = arith.muli %k, %c4 : i64
    %i = arith.addi %k4, %v : i64
    %ii = arith.index_cast %i : i64 to index
    %r = scf.index_switch %ii -> !llvm.ptr
    case 4 { %p = llvm.mlir.addressof @i_net : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 5 { %p = llvm.mlir.addressof @i_netoff : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 8 { %p = llvm.mlir.addressof @i_store : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 12 { %p = llvm.mlir.addressof @i_vol0 : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 13 { %p = llvm.mlir.addressof @i_vol1 : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 14 { %p = llvm.mlir.addressof @i_vol2 : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 15 { %p = llvm.mlir.addressof @i_volm : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    default { %p = llvm.mlir.addressof @i_cpu : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    return %r : !llvm.ptr
  }

  // The widest text item k shows (its reserved box).
  func.func private @template(%k: i64) -> !llvm.ptr {
    %net = layout.constant @BAR_NET
    %clock = layout.constant @BAR_CLOCK
    %pct = llvm.mlir.addressof @t_pct : !llvm.ptr
    %tn = llvm.mlir.addressof @t_net : !llvm.ptr
    %tc = llvm.mlir.addressof @t_clock : !llvm.ptr
    %isn = arith.cmpi eq, %k, %net : i64
    %isc = arith.cmpi eq, %k, %clock : i64
    %a = arith.select %isn, %tn, %pct : !llvm.ptr
    %r = arith.select %isc, %tc, %a : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Item k now: text into buf (BAR_STR), its length, icon variant, text
  // and icon colour roles, and whether it is shown.
  func.func private @item(%b: !llvm.ptr, %k: i64, %buf: !llvm.ptr) -> (i64, i64, i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c50 = arith.constant 50 : i64
    %true = arith.constant true
    %cap = layout.constant @BAR_STR
    %ink1 = layout.constant @TH_INK1
    %ink2 = layout.constant @TH_INK2
    %ink3 = layout.constant @TH_INK3
    %warn = layout.constant @TH_WARNING
    %crit = layout.constant @TH_CRITICAL
    %nhot = layout.constant @BAR_CPU_WARN_SAMPLES
    %fl = func.call @lock(%b) : (!llvm.ptr) -> i64
    %have = layout.load %b, @bar::@have : !llvm.ptr -> i64
    %pm = layout.load %b, @bar::@cpu_pm : !llvm.ptr -> i64
    %rx = layout.load %b, @bar::@rx_bps : !llvm.ptr -> i64
    %tx = layout.load %b, @bar::@tx_bps : !llvm.ptr -> i64
    %link = layout.load %b, @bar::@link : !llvm.ptr -> i64
    %stot = layout.load %b, @bar::@store_total : !llvm.ptr -> i64
    %sused = layout.load %b, @bar::@store_used : !llvm.ptr -> i64
    %hot = layout.load %b, @bar::@cpu_hot : !llvm.ptr -> i64
    func.call @unlock(%b, %fl) : (!llvm.ptr, i64) -> ()
    %has = arith.cmpi ne, %have, %c0 : i64
    %ki = arith.index_cast %k : i64 to index
    %r:5 = scf.index_switch %ki -> i64, i64, i64, i64, i1
    case 0 {
      %p5 = arith.addi %pm, %c5 : i64
      %pct = arith.divsi %p5, %c10 : i64
      %n = func.call @bar_fmt_pct(%buf, %cap, %pct) : (!llvm.ptr, i64, i64) -> i64
      %isw = arith.cmpi sge, %hot, %nhot : i64
      %tr = arith.select %isw, %warn, %ink1 : i64
      %ir = arith.select %isw, %warn, %ink2 : i64
      scf.yield %n, %c0, %tr, %ir, %has : i64, i64, i64, i64, i1
    }
    case 1 {
      %n = func.call @bar_fmt_net(%buf, %cap, %rx, %tx) : (!llvm.ptr, i64, i64, i64) -> i64
      %up = arith.cmpi ne, %link, %c0 : i64
      %seen = layout.load %b, @bar::@link_seen : !llvm.ptr -> i64
      %was = arith.cmpi ne, %seen, %c0 : i64
      %down = arith.select %was, %crit, %ink3 : i64
      %ir = arith.select %up, %ink2, %down : i64
      %v = arith.select %up, %c0, %c1 : i64
      scf.yield %n, %v, %ink1, %ir, %has : i64, i64, i64, i64, i1
    }
    case 2 {
      %spm = func.call @store_pm(%sused, %stot) : (i64, i64) -> i64
      %p5 = arith.addi %spm, %c5 : i64
      %pct = arith.divsi %p5, %c10 : i64
      %n = func.call @bar_fmt_pct(%buf, %cap, %pct) : (!llvm.ptr, i64, i64) -> i64
      %role = func.call @bar_store_role(%sused, %stot) : (i64, i64) -> i64
      %normal = arith.cmpi eq, %role, %ink1 : i64
      %ir = arith.select %normal, %ink2, %role : i64
      %mounted = arith.cmpi sgt, %stot, %c0 : i64
      %vis = arith.andi %has, %mounted : i1
      scf.yield %n, %c0, %role, %ir, %vis : i64, i64, i64, i64, i1
    }
    case 3 {
      %vol = llvm.call @audio_volume() : () -> i64
      %mu = llvm.call @audio_muted() : () -> i1
      %n = func.call @bar_fmt_pct(%buf, %cap, %vol) : (!llvm.ptr, i64, i64) -> i64
      %zero = arith.cmpi eq, %vol, %c0 : i64
      %low = arith.cmpi slt, %vol, %c50 : i64
      %v0 = arith.select %low, %c1, %c2 : i64
      %v1 = arith.select %zero, %c0, %v0 : i64
      %v = arith.select %mu, %c3, %v1 : i64
      scf.yield %n, %v, %ink1, %ink2, %true : i64, i64, i64, i64, i1
    }
    default {
      %t = llvm.call @desk_time_s() : () -> i64
      %known = arith.cmpi sge, %t, %c0 : i64
      %n = scf.if %known -> (i64) {
        %f = llvm.mlir.addressof @clock_fmt : !llvm.ptr
        %m = llvm.call @chrome_time(%buf, %cap, %f, %t) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sge, %m, %c0 : i64
        %m1 = arith.select %ok, %m, %c0 : i64
        scf.yield %m1 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %n, %c0, %ink1, %ink2, %true : i64, i64, i64, i64, i1
    }
    return %r#0, %r#1, %r#2, %r#3, %r#4 : i64, i64, i64, i64, i1
  }

  // The visible items now (bit k).
  func.func private @vis_now(%b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @BAR_ITEMS
    %cap = layout.constant @BAR_STR
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %m = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %it:5 = func.call @item(%b, %k, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64, i64, i1)
      %bit = arith.shli %c1, %k : i64
      %v = arith.select %it#4, %bit, %c0 : i64
      %a = arith.ori %acc, %v : i64
      scf.yield %a : i64
    }
    return %m : i64
  }

  //===-- scene -------------------------------------------------------------===//

  // Pip colours for workspace k: (mark, number).
  func.func private @pip_colors(%k: i64, %cur: i64, %occ: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %acc = layout.constant @TH_ACCENT
    %sel = layout.constant @TH_SELECTION
    %ink2 = layout.constant @TH_INK2
    %ink3 = layout.constant @TH_INK3
    %isc = arith.cmpi eq, %k, %cur : i64
    %bit0 = arith.shrui %occ, %k : i64
    %bit = arith.andi %bit0, %c1 : i64
    %iso = arith.cmpi ne, %bit, %c0 : i64
    %r0 = arith.select %iso, %ink2, %ink3 : i64
    %tr = arith.select %isc, %acc, %r0 : i64
    %t = func.call @tc(%tr) : (i64) -> i64
    %ms = func.call @tc(%sel) : (i64) -> i64
    %m = arith.select %isc, %ms, %c0 : i64
    return %m, %t : i64, i64
  }

  func.func @bar_title_fit(%px: i64, %str: !llvm.ptr, %n: i64, %maxw: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %z32 = arith.constant 0 : i32
    %cont = arith.constant 192 : i8
    %tail = arith.constant 128 : i8
    %face = layout.constant @FACE_SANS_SEMIBOLD
    %min = layout.constant @BAR_TITLE_MIN
    %some = arith.cmpi sgt, %n, %c0 : i64
    %room = arith.cmpi sgt, %maxw, %c0 : i64
    %go = arith.andi %some, %room : i1
    %r = scf.if %go -> (i64) {
      %e0 = llvm.call @text_ellipsize(%face, %px, %str, %n, %maxw, %out, %cap) : (i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e = arith.maxsi %e0, %c0 : i64
      // Whole (the title itself), or cut: a prefix and U+2026 (3 bytes).
      %samel = arith.cmpi eq, %e, %n : i64
      %whole = scf.if %samel -> (i1) {
        %c = llvm.call @memcmp(%out, %str, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %c, %z32 : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %kept0 = arith.subi %e, %c3 : i64
      %kept = arith.maxsi %kept0, %c0 : i64
      %cps = scf.for %i = %c0 to %kept step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %p : !llvm.ptr -> i8
        %hi = arith.andi %ch, %cont : i8
        %lead = arith.cmpi ne, %hi, %tail : i8
        %one = arith.extui %lead : i1 to i64
        %k1 = arith.addi %k, %one : i64
        scf.yield %k1 : i64
      }
      %enough = arith.cmpi sge, %cps, %min : i64
      %show = arith.ori %whole, %enough : i1
      %v = arith.select %show, %e, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @bar_title_x(%dw: i64, %w: i64, %l: i64, %r: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %free = arith.subi %dw, %w : i64
    %cx = arith.divsi %free, %c2 : i64
    %hi = arith.subi %r, %w : i64
    %x0 = arith.minsi %cx, %hi : i64
    %x = arith.maxsi %x0, %l : i64
    return %x : i64
  }

  // The title ellipsized into @title: its length.  Within 40 % of the
  // display and the free span between the pips and the status items.
  func.func private @title_now(%b: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %dt = layout.constant @DESK_TITLE
    %cap = layout.constant @BAR_TITLE
    %px0 = layout.constant @TH_PX_TITLE
    %raw = llvm.alloca %dt x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @desk_focused_title(%raw, %dt) : (!llvm.ptr, i64) -> i64
    %s = layout.load %b, @bar::@scale : !llvm.ptr -> i64
    %dw = layout.load %b, @bar::@dw : !llvm.ptr -> i64
    %l = layout.load %b, @bar::@title_l : !llvm.ptr -> i64
    %rt = layout.load %b, @bar::@title_r : !llvm.ptr -> i64
    %px = arith.muli %px0, %s : i64
    %w0 = arith.muli %dw, %c40 : i64
    %w40 = arith.divsi %w0, %c100 : i64
    %span = arith.subi %rt, %l : i64
    %maxw = arith.minsi %w40, %span : i64
    %r = func.call @bar_title_fit(%px, %raw, %n, %maxw, %out, %cap) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Top-left x of the title str[0, n): bar_title_x in the free span.
  func.func private @title_x(%b: !llvm.ptr, %px: i64, %str: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %face = layout.constant @FACE_SANS_SEMIBOLD
    %w0 = llvm.call @chrome_measure(%face, %px, %str, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    %w = arith.maxsi %w0, %c0 : i64
    %dw = layout.load %b, @bar::@dw : !llvm.ptr -> i64
    %l = layout.load %b, @bar::@title_l : !llvm.ptr -> i64
    %r = layout.load %b, @bar::@title_r : !llvm.ptr -> i64
    %x = func.call @bar_title_x(%dw, %w, %l, %r) : (i64, i64, i64, i64) -> i64
    return %x : i64
  }

  // Top-left x of a text of str[0, n) right aligned at right.
  func.func private @text_x(%face: i64, %px: i64, %str: !llvm.ptr, %n: i64, %right: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %w0 = llvm.call @chrome_measure(%face, %px, %str, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    %w = arith.maxsi %w0, %c0 : i64
    %r = arith.subi %right, %w : i64
    return %r : i64
  }

  // Builds the whole scene from the current state; shows it (a first
  // build) or swaps it in.  0 | -ENOMEM | a compositor error.
  func.func private @build(%b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %cap = arith.constant 192 : i64
    %full = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nws = layout.constant @DESK_WORKSPACES
    %nitems = layout.constant @BAR_ITEMS
    %strcap = layout.constant @BAR_STR
    %nvarmax = layout.constant @BAR_VARIANTS
    %barh = layout.constant @TH_BAR_H
    %pad = layout.constant @TH_BAR_PAD
    %splg = layout.constant @TH_SP_LG
    %spmd = layout.constant @TH_SP_MD
    %spxs = layout.constant @TH_SP_XS
    %rxs = layout.constant @TH_R_XS
    %hair = layout.constant @TH_HAIRLINE
    %ink1r = layout.constant @TH_INK1
    %fsemi = layout.constant @FACE_SANS_SEMIBOLD
    %fmono = layout.constant @FACE_MONO
    %pxl = layout.constant @TH_PX_LABEL
    %lhl = layout.constant @TH_LH_LABEL
    %pxt = layout.constant @TH_PX_TITLE
    %lht = layout.constant @TH_LH_TITLE
    %pxm = layout.constant @TH_PX_MONO
    %lhm = layout.constant @TH_LH_MONO
    %zbar = layout.constant @DESK_Z_BAR
    %frost = layout.constant @MATERIAL_FROST
    %noshadow = layout.constant @SHADOW_NONE
    %s = layout.load %b, @bar::@scale : !llvm.ptr -> i64
    %dw = layout.load %b, @bar::@dw : !llvm.ptr -> i64
    %bh = arith.muli %barh, %s : i64
    %scene = llvm.call @scene_new(%dw, %bh, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %noscene = llvm.icmp "eq" %scene, %null : !llvm.ptr
    cf.cond_br %noscene, ^ret(%enomem : i64), ^draw
  ^draw:
    // The hairline: one physical pixel on the bottom edge.
    %hy = arith.subi %bh, %c1 : i64
    %hc = func.call @tc(%hair) : (i64) -> i64
    %h0 = llvm.call @scene_add_rect(%scene, %c0, %hy, %dw, %c1, %hc) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Pips.
    %ws = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %wr = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %cur = llvm.load %ws : !llvm.ptr -> i64
    %occp = llvm.getelementptr %ws[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %occ = llvm.load %occp : !llvm.ptr -> i64
    layout.store %cur, %b, @bar::@ws_cur : i64, !llvm.ptr
    layout.store %occ, %b, @bar::@ws_occ : i64, !llvm.ptr
    %x0 = arith.muli %pad, %s : i64
    %stride = arith.muli %splg, %s : i64
    %boxw0 = arith.subi %splg, %spxs : i64
    %boxw = arith.muli %boxw0, %s : i64
    %boxh0 = arith.addi %spmd, %spxs : i64
    %boxh = arith.muli %boxh0, %s : i64
    %by0 = arith.subi %bh, %boxh : i64
    %by = arith.divsi %by0, %c2 : i64
    %rad = arith.muli %rxs, %s : i64
    %lpx = arith.muli %pxl, %s : i64
    %llh = arith.muli %lhl, %s : i64
    %ty0 = arith.subi %boxh, %llh : i64
    %ty1 = arith.divsi %ty0, %c2 : i64
    %ty = arith.addi %by, %ty1 : i64
    %digits = llvm.mlir.addressof @digits : !llvm.ptr
    scf.for %k = %c0 to %nws step %c1 : i64 {
      %off = arith.muli %k, %stride : i64
      %x = arith.addi %x0, %off : i64
      %cols:2 = func.call @pip_colors(%k, %cur, %occ) : (i64, i64, i64) -> (i64, i64)
      %mid = llvm.call @scene_add_round_rect(%scene, %x, %by, %boxw, %boxh, %rad, %cols#0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %dp = llvm.getelementptr %digits[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tw0 = llvm.call @chrome_measure(%fsemi, %lpx, %dp, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      %tw = arith.maxsi %tw0, %c0 : i64
      %fr = arith.subi %boxw, %tw : i64
      %hf = arith.divsi %fr, %c2 : i64
      %tx = arith.addi %x, %hf : i64
      %tid = llvm.call @scene_add_text(%scene, %tx, %ty, %dp, %c1, %fsemi, %lpx, %llh, %c0, %cols#1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      layout.store %mid, %b, @bar::@pip_mark[%k] : i64, !llvm.ptr
      layout.store %tid, %b, @bar::@pip_text[%k] : i64, !llvm.ptr
    }
    // Status items from the right: the clock, then volume .. CPU.
    %mpx = arith.muli %pxm, %s : i64
    %mlh = arith.muli %lhm, %s : i64
    %my0 = arith.subi %bh, %mlh : i64
    %my = arith.divsi %my0, %c2 : i64
    %ipx = arith.muli %spmd, %s : i64
    %iy0 = arith.subi %bh, %ipx : i64
    %iy = arith.divsi %iy0, %c2 : i64
    %gap = arith.muli %spmd, %s : i64
    %igap = arith.muli %spxs, %s : i64
    %sf = arith.sitofp %s : i64 to f64
    %w15 = arith.constant 1.5 : f64
    %sw = arith.mulf %w15, %sf : f64
    %right0 = arith.subi %dw, %x0 : i64
    %vis = func.call @vis_now(%b) : (!llvm.ptr) -> i64
    layout.store %vis, %b, @bar::@vis : i64, !llvm.ptr
    %buf = llvm.alloca %strcap x i8 : (i64) -> !llvm.ptr
    %nslots = layout.constant @BAR_ICON_SLOTS
    scf.for %j = %c0 to %nslots step %c1 : i64 {
      layout.store %m1, %b, @bar::@item_icon[%j] : i64, !llvm.ptr
    }
    %rend = scf.for %jj = %c0 to %nitems step %c1 iter_args(%right = %right0) -> (i64) : i64 {
      // jj = 0 is the clock (k = 4), then k = 3 .. 0.
      %k = arith.subi %nitems, %jj : i64
      %km = arith.subi %k, %c1 : i64
      %bit0 = arith.shrui %vis, %km : i64
      %bit = arith.andi %bit0, %c1 : i64
      %shown = arith.cmpi ne, %bit, %c0 : i64
      %nr = scf.if %shown -> (i64) {
        %it:5 = func.call @item(%b, %km, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64, i64, i1)
        %tpl = func.call @template(%km) : (i64) -> !llvm.ptr
        %tpll = llvm.call @strlen(%tpl) : (!llvm.ptr) -> i64
        %resw0 = llvm.call @chrome_measure(%fmono, %mpx, %tpl, %tpll) : (i64, i64, !llvm.ptr, i64) -> i64
        %resw = arith.maxsi %resw0, %c0 : i64
        %tx = func.call @text_x(%fmono, %mpx, %buf, %it#0, %right) : (i64, i64, !llvm.ptr, i64, i64) -> i64
        %tcol = func.call @tc(%it#2) : (i64) -> i64
        %tid2 = llvm.call @scene_add_text(%scene, %tx, %my, %buf, %it#0, %fmono, %mpx, %mlh, %c0, %tcol) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        layout.store %tid2, %b, @bar::@item_text[%km] : i64, !llvm.ptr
        layout.store %right, %b, @bar::@item_right[%km] : i64, !llvm.ptr
        layout.store %it#0, %b, @bar::@item_len[%km] : i64, !llvm.ptr
        layout.store %it#1, %b, @bar::@item_var[%km] : i64, !llvm.ptr
        layout.store %it#2, %b, @bar::@item_trole[%km] : i64, !llvm.ptr
        layout.store %it#3, %b, @bar::@item_irole[%km] : i64, !llvm.ptr
        %so = arith.muli %km, %strcap : i64
        %sp = layout.addr %b, @bar::@item_str[%so] : !llvm.ptr
        %x = llvm.call @memcpy(%sp, %buf, %it#0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %boxl = arith.subi %right, %resw : i64
        %nv = func.call @nvar(%km) : (i64) -> i64
        %hasicon = arith.cmpi sgt, %nv, %c0 : i64
        %left = scf.if %hasicon -> (i64) {
          %ix0 = arith.subi %boxl, %igap : i64
          %ix = arith.subi %ix0, %ipx : i64
          %icol = func.call @tc(%it#3) : (i64) -> i64
          scf.for %v = %c0 to %nv step %c1 : i64 {
            %nm = func.call @icon_name(%km, %v) : (i64, i64) -> !llvm.ptr
            %nl = llvm.call @strlen(%nm) : (!llvm.ptr) -> i64
            %on = arith.cmpi eq, %v, %it#1 : i64
            %col = arith.select %on, %icol, %c0 : i64
            %iid = llvm.call @icon_add(%scene, %nm, %nl, %ix, %iy, %ipx, %sw, %col) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
            %slot0 = arith.muli %km, %nvarmax : i64
            %slot = arith.addi %slot0, %v : i64
            layout.store %iid, %b, @bar::@item_icon[%slot] : i64, !llvm.ptr
          }
          scf.yield %ix : i64
        } else {
          scf.yield %boxl : i64
        }
        %r1 = arith.subi %left, %gap : i64
        scf.yield %r1 : i64
      } else {
        scf.yield %right : i64
      }
      scf.yield %nr : i64
    }
    // The title: centred, kept between the pips and the status items
    // with TH_SP_MD clear of each (rend: the items' left edge less that).
    %lastp0 = arith.subi %nws, %c1 : i64
    %lastp = arith.muli %lastp0, %stride : i64
    %pend0 = arith.addi %x0, %lastp : i64
    %pend = arith.addi %pend0, %boxw : i64
    %tleft = arith.addi %pend, %gap : i64
    layout.store %tleft, %b, @bar::@title_l : i64, !llvm.ptr
    layout.store %rend, %b, @bar::@title_r : i64, !llvm.ptr
    %tbuf = layout.addr %b, @bar::@title : !llvm.ptr
    %tl = func.call @title_now(%b, %tbuf) : (!llvm.ptr, !llvm.ptr) -> i64
    layout.store %tl, %b, @bar::@title_len : i64, !llvm.ptr
    %tpx = arith.muli %pxt, %s : i64
    %tlh = arith.muli %lht, %s : i64
    %tty0 = arith.subi %bh, %tlh : i64
    %tty = arith.divsi %tty0, %c2 : i64
    %ttx = func.call @title_x(%b, %tpx, %tbuf, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ink1 = func.call @tc(%ink1r) : (i64) -> i64
    %tid = llvm.call @scene_add_text(%scene, %ttx, %tty, %tbuf, %tl, %fsemi, %tpx, %tlh, %c0, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %tid, %b, @bar::@title_id : i64, !llvm.ptr
    %surf = llvm.call @surf_new_scene(%scene, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosurf = llvm.icmp "eq" %surf, %null : !llvm.ptr
    cf.cond_br %nosurf, ^nosurf, ^commit
  ^nosurf:
    llvm.call @scene_free(%scene) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^commit:
    %cm = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
    %ssz = layout.size @comp_style
    %style = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @chrome_style(%style, %c0, %frost, %noshadow) : (!llvm.ptr, i64, i64, i64) -> ()
    %old = layout.load %b, @bar::@surf : !llvm.ptr -> !llvm.ptr
    %oldscene = layout.load %b, @bar::@scene : !llvm.ptr -> !llvm.ptr
    %had = llvm.icmp "ne" %old, %null : !llvm.ptr
    scf.if %had {
      %sw2 = llvm.call @compositor_layer_swap(%old, %surf) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    %e = llvm.call @compositor_layer_show(%surf, %c0, %c0, %dw, %bh, %zbar, %full, %style) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    layout.store %scene, %b, @bar::@scene : !llvm.ptr, !llvm.ptr
    layout.store %surf, %b, @bar::@surf : !llvm.ptr, !llvm.ptr
    scf.if %had {
      llvm.call @surf_release(%old) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%oldscene) : (!llvm.ptr) -> ()
    }
    %ce = arith.cmpi slt, %cm, %c0 : i64
    %r = arith.select %ce, %cm, %e : i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Edits the scene to the current state; 1 when something changed.
  func.func private @update(%b: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %true = arith.constant true
    %nws = layout.constant @DESK_WORKSPACES
    %nitems = layout.constant @BAR_ITEMS
    %strcap = layout.constant @BAR_STR
    %nvarmax = layout.constant @BAR_VARIANTS
    %fsemi = layout.constant @FACE_SANS_SEMIBOLD
    %fmono = layout.constant @FACE_MONO
    %pxt = layout.constant @TH_PX_TITLE
    %lht = layout.constant @TH_LH_TITLE
    %pxm = layout.constant @TH_PX_MONO
    %lhm = layout.constant @TH_LH_MONO
    %barh = layout.constant @TH_BAR_H
    %m1 = arith.constant -1 : i64
    %c2 = arith.constant 2 : i64
    %scene = layout.load %b, @bar::@scene : !llvm.ptr -> !llvm.ptr
    %s = layout.load %b, @bar::@scale : !llvm.ptr -> i64
    %bh = arith.muli %barh, %s : i64
    // Pips.
    %ws = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %wr = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %cur = llvm.load %ws : !llvm.ptr -> i64
    %occp = llvm.getelementptr %ws[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %occ = llvm.load %occp : !llvm.ptr -> i64
    %ocur = layout.load %b, @bar::@ws_cur : !llvm.ptr -> i64
    %oocc = layout.load %b, @bar::@ws_occ : !llvm.ptr -> i64
    %d1 = arith.cmpi ne, %cur, %ocur : i64
    %d2 = arith.cmpi ne, %occ, %oocc : i64
    %wsch = arith.ori %d1, %d2 : i1
    scf.if %wsch {
      layout.store %cur, %b, @bar::@ws_cur : i64, !llvm.ptr
      layout.store %occ, %b, @bar::@ws_occ : i64, !llvm.ptr
      scf.for %k = %c0 to %nws step %c1 : i64 {
        %cols:2 = func.call @pip_colors(%k, %cur, %occ) : (i64, i64, i64) -> (i64, i64)
        %mid = layout.load %b, @bar::@pip_mark[%k] : !llvm.ptr -> i64
        %tid = layout.load %b, @bar::@pip_text[%k] : !llvm.ptr -> i64
        %e1 = llvm.call @scene_set_color(%scene, %mid, %cols#0) : (!llvm.ptr, i64, i64) -> i64
        %e2 = llvm.call @scene_set_color(%scene, %tid, %cols#1) : (!llvm.ptr, i64, i64) -> i64
      }
    }
    // Title.
    %tcap = layout.constant @BAR_TITLE
    %tb = llvm.alloca %tcap x i8 : (i64) -> !llvm.ptr
    %tl = func.call @title_now(%b, %tb) : (!llvm.ptr, !llvm.ptr) -> i64
    %otl = layout.load %b, @bar::@title_len : !llvm.ptr -> i64
    %oldt = layout.addr %b, @bar::@title : !llvm.ptr
    %samel = arith.cmpi eq, %tl, %otl : i64
    %samet = scf.if %samel -> (i1) {
      %c = llvm.call @memcmp(%tb, %oldt, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z32 : i32
      scf.yield %e : i1
    } else {
      scf.yield %false : i1
    }
    %tch = arith.xori %samet, %true : i1
    scf.if %tch {
      %x = llvm.call @memcpy(%oldt, %tb, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %tl, %b, @bar::@title_len : i64, !llvm.ptr
      %tid = layout.load %b, @bar::@title_id : !llvm.ptr -> i64
      %tpx = arith.muli %pxt, %s : i64
      %tlh = arith.muli %lht, %s : i64
      %tty0 = arith.subi %bh, %tlh : i64
      %tty = arith.divsi %tty0, %c2 : i64
      %e = llvm.call @scene_set_text(%scene, %tid, %tb, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ttx = func.call @title_x(%b, %tpx, %tb, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @scene_set_origin(%scene, %tid, %ttx, %tty) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    // Items.
    %mpx = arith.muli %pxm, %s : i64
    %mlh = arith.muli %lhm, %s : i64
    %my0 = arith.subi %bh, %mlh : i64
    %my = arith.divsi %my0, %c2 : i64
    %buf = llvm.alloca %strcap x i8 : (i64) -> !llvm.ptr
    %vis = layout.load %b, @bar::@vis : !llvm.ptr -> i64
    %ich = scf.for %k = %c0 to %nitems step %c1 iter_args(%any = %false) -> (i1) : i64 {
      %bit0 = arith.shrui %vis, %k : i64
      %bit = arith.andi %bit0, %c1 : i64
      %shown = arith.cmpi ne, %bit, %c0 : i64
      %chg = scf.if %shown -> (i1) {
        %it:5 = func.call @item(%b, %k, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64, i64, i1)
        %tid = layout.load %b, @bar::@item_text[%k] : !llvm.ptr -> i64
        %olen = layout.load %b, @bar::@item_len[%k] : !llvm.ptr -> i64
        %so = arith.muli %k, %strcap : i64
        %sp = layout.addr %b, @bar::@item_str[%so] : !llvm.ptr
        %sl = arith.cmpi eq, %olen, %it#0 : i64
        %same = scf.if %sl -> (i1) {
          %c = llvm.call @memcmp(%sp, %buf, %it#0) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %e = arith.cmpi eq, %c, %z32 : i32
          scf.yield %e : i1
        } else {
          scf.yield %false : i1
        }
        %tdiff = arith.xori %same, %true : i1
        scf.if %tdiff {
          %x = llvm.call @memcpy(%sp, %buf, %it#0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          layout.store %it#0, %b, @bar::@item_len[%k] : i64, !llvm.ptr
          %e = llvm.call @scene_set_text(%scene, %tid, %buf, %it#0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %right = layout.load %b, @bar::@item_right[%k] : !llvm.ptr -> i64
          %tx = func.call @text_x(%fmono, %mpx, %buf, %it#0, %right) : (i64, i64, !llvm.ptr, i64, i64) -> i64
          %e2 = llvm.call @scene_set_origin(%scene, %tid, %tx, %my) : (!llvm.ptr, i64, i64, i64) -> i64
        }
        %otr = layout.load %b, @bar::@item_trole[%k] : !llvm.ptr -> i64
        %trd = arith.cmpi ne, %otr, %it#2 : i64
        scf.if %trd {
          layout.store %it#2, %b, @bar::@item_trole[%k] : i64, !llvm.ptr
          %col = func.call @tc(%it#2) : (i64) -> i64
          %e = llvm.call @scene_set_color(%scene, %tid, %col) : (!llvm.ptr, i64, i64) -> i64
        }
        %ovar = layout.load %b, @bar::@item_var[%k] : !llvm.ptr -> i64
        %oir = layout.load %b, @bar::@item_irole[%k] : !llvm.ptr -> i64
        %vd = arith.cmpi ne, %ovar, %it#1 : i64
        %ird = arith.cmpi ne, %oir, %it#3 : i64
        %icd = arith.ori %vd, %ird : i1
        scf.if %icd {
          layout.store %it#1, %b, @bar::@item_var[%k] : i64, !llvm.ptr
          layout.store %it#3, %b, @bar::@item_irole[%k] : i64, !llvm.ptr
          %icol = func.call @tc(%it#3) : (i64) -> i64
          %nv = func.call @nvar(%k) : (i64) -> i64
          scf.for %v = %c0 to %nv step %c1 : i64 {
            %slot0 = arith.muli %k, %nvarmax : i64
            %slot = arith.addi %slot0, %v : i64
            %iid = layout.load %b, @bar::@item_icon[%slot] : !llvm.ptr -> i64
            %valid = arith.cmpi sge, %iid, %c0 : i64
            scf.if %valid {
              %on = arith.cmpi eq, %v, %it#1 : i64
              %col = arith.select %on, %icol, %c0 : i64
              %pid = arith.addi %iid, %c1 : i64
              %e = llvm.call @scene_set_color(%scene, %pid, %col) : (!llvm.ptr, i64, i64) -> i64
            }
          }
        }
        %a = arith.ori %tdiff, %trd : i1
        %bb = arith.ori %a, %icd : i1
        scf.yield %bb : i1
      } else {
        scf.yield %false : i1
      }
      %a2 = arith.ori %any, %chg : i1
      scf.yield %a2 : i1
    }
    %c01 = arith.ori %wsch, %tch : i1
    %r = arith.ori %c01, %ich : i1
    return %r : i1
  }

  //===-- the chrome task's work --------------------------------------------===//

  // The next minute boundary of the wall clock as a monotonic deadline (0
  // without a wall clock, with a frozen one, and while the desktop is
  // locked: the greeter covers the bar; unlocking runs a round, DESK_EV_LOCK).
  func.func private @next_minute(%now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c60 = arith.constant 60 : i64
    %giga = arith.constant 1000000000 : i64
    %t = llvm.call @desk_time_ns() : () -> i64
    %known0 = arith.cmpi sge, %t, %c0 : i64
    %fz = llvm.call @desk_time_frozen() : () -> i1
    %lk = llvm.call @desk_locked() : () -> i1
    %still = arith.ori %fz, %lk : i1
    %t1 = arith.constant true
    %live = arith.xori %still, %t1 : i1
    %known = arith.andi %known0, %live : i1
    %minns = arith.muli %c60, %giga : i64
    %into = arith.remsi %t, %minns : i64
    %ns = arith.subi %minns, %into : i64
    %dl = arith.addi %now, %ns : i64
    %r = arith.select %known, %dl, %c0 : i64
    return %r : i64
  }

  func.func private @sampled(%b: !llvm.ptr, %snap: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @lock(%b) : (!llvm.ptr) -> i64
    %pm = layout.load %snap, @sysstat_snap::@cpu_pm : !llvm.ptr -> i64
    %rx = layout.load %snap, @sysstat_snap::@rx_bps : !llvm.ptr -> i64
    %tx = layout.load %snap, @sysstat_snap::@tx_bps : !llvm.ptr -> i64
    %ln = layout.load %snap, @sysstat_snap::@link : !llvm.ptr -> i64
    %st = layout.load %snap, @sysstat_snap::@store_total : !llvm.ptr -> i64
    %su = layout.load %snap, @sysstat_snap::@store_used : !llvm.ptr -> i64
    %hot = layout.load %b, @bar::@cpu_hot : !llvm.ptr -> i64
    %hot1 = func.call @bar_cpu_hot(%hot, %pm) : (i64, i64) -> i64
    layout.store %c1, %b, @bar::@have : i64, !llvm.ptr
    layout.store %pm, %b, @bar::@cpu_pm : i64, !llvm.ptr
    layout.store %rx, %b, @bar::@rx_bps : i64, !llvm.ptr
    layout.store %tx, %b, @bar::@tx_bps : i64, !llvm.ptr
    layout.store %ln, %b, @bar::@link : i64, !llvm.ptr
    layout.store %st, %b, @bar::@store_total : i64, !llvm.ptr
    layout.store %su, %b, @bar::@store_used : i64, !llvm.ptr
    layout.store %hot1, %b, @bar::@cpu_hot : i64, !llvm.ptr
    func.call @unlock(%b, %fl) : (!llvm.ptr, i64) -> ()
    %slot = layout.load %b, @bar::@slot atomic acquire : !llvm.ptr -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    return
  }

  // Holds the sysstat subscription while unlocked, drops it while locked.
  func.func private @follow_lock(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %locked = llvm.call @desk_locked() : () -> i1
    %sub = layout.load %b, @bar::@sub : !llvm.ptr -> i64
    %has = arith.cmpi sge, %sub, %c0 : i64
    %true = arith.constant true
    %unlocked = arith.xori %locked, %true : i1
    %drop = arith.andi %locked, %has : i1
    %none = arith.xori %has, %true : i1
    %take = arith.andi %unlocked, %none : i1
    scf.if %drop {
      %e = llvm.call @sysstat_unsubscribe(%sub) : (i64) -> i64
      layout.store %m1, %b, @bar::@sub : i64, !llvm.ptr
    }
    scf.if %take {
      %fn = work.fn_addr @sampled
      %h = llvm.call @sysstat_subscribe(%fn, %b) : (!llvm.ptr, !llvm.ptr) -> i64
      // -ENODEV (no sampler): the CPU, network and store items stay away.
      %ok = arith.cmpi sge, %h, %c0 : i64
      %v = arith.select %ok, %h, %m1 : i64
      layout.store %v, %b, @bar::@sub : i64, !llvm.ptr
    }
    return
  }

  // Region pointer callback (hub task): a left press records its x.
  func.func private @pointer(%b: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %one = arith.constant 1 : i32
    %btn = layout.constant @UI_EV_BUTTON
    %left = layout.constant @BTN_MOUSE
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extui %code32 : i32 to i64
    %val = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %isb = arith.cmpi eq, %t, %btn : i64
    %isl = arith.cmpi eq, %code, %left : i64
    %down = arith.cmpi eq, %val, %one : i32
    %bl = arith.andi %isb, %isl : i1
    %press = arith.andi %bl, %down : i1
    scf.if %press {
      %fl = func.call @lock(%b) : (!llvm.ptr) -> i64
      layout.store %x, %b, @bar::@click_x : i64, !llvm.ptr
      func.call @unlock(%b, %fl) : (!llvm.ptr, i64) -> ()
      %slot = layout.load %b, @bar::@slot atomic acquire : !llvm.ptr -> i64
      llvm.call @chrome_kick(%slot) : (i64) -> ()
    }
    return
  }

  // Hub listener (hub task).
  func.func private @desk_changed(%b: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %evd = layout.constant @DESK_EV_DISPLAY
    %evs = layout.constant @DESK_EV_SCHEME
    %evl = layout.constant @DESK_EV_LOCK
    %rr = layout.constant @BAR_R_REBUILD
    %rl = layout.constant @BAR_R_LOCK
    %ds = arith.ori %evd, %evs : i64
    %rb = arith.andi %bits, %ds : i64
    %isrb = arith.cmpi ne, %rb, %c0 : i64
    %lb = arith.andi %bits, %evl : i64
    %islb = arith.cmpi ne, %lb, %c0 : i64
    %r1 = arith.select %isrb, %rr, %c0 : i64
    %r2 = arith.select %islb, %rl, %c0 : i64
    %req = arith.ori %r1, %r2 : i64
    func.call @request(%b, %req) : (!llvm.ptr, i64) -> ()
    return
  }

  // Event bus listener (notify's subscriber task).
  func.func private @bus_event(%b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %kv = layout.constant @EV_VOLUME
    %kn = layout.constant @EV_NTP_SYNC
    %k = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
    %v = arith.cmpi eq, %k, %kv : i64
    %n = arith.cmpi eq, %k, %kn : i64
    %go = arith.ori %v, %n : i1
    scf.if %go {
      func.call @request(%b, %c0) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Reads the display into @dw / @dh / @scale and places the region.
  func.func private @display(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %barh = layout.constant @TH_BAR_H
    %zbar = layout.constant @DESK_Z_BAR
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %w = llvm.load %d : !llvm.ptr -> i64
    %hp = llvm.getelementptr %d[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %d[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    layout.store %w, %b, @bar::@dw : i64, !llvm.ptr
    layout.store %h, %b, @bar::@dh : i64, !llvm.ptr
    layout.store %s, %b, @bar::@scale : i64, !llvm.ptr
    %bh = arith.muli %barh, %s : i64
    %rg = layout.load %b, @bar::@region : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rg, %c0 : i64
    scf.if %has {
      %m = llvm.call @desk_region_move(%rg, %c0, %c0, %w, %bh) : (i64, i64, i64, i64, i64) -> i64
    } else {
      %ops = llvm.mlir.addressof @ops : !llvm.ptr
      %r = llvm.call @desk_region_add(%ops, %b, %c0, %c0, %w, %bh, %zbar) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      layout.store %r, %b, @bar::@region : i64, !llvm.ptr
    }
    return
  }

  func.func private @work(%b: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rr = layout.constant @BAR_R_REBUILD
    %rl = layout.constant @BAR_R_LOCK
    %pad = layout.constant @TH_BAR_PAD
    %splg = layout.constant @TH_SP_LG
    %nws = layout.constant @DESK_WORKSPACES
    %rp = layout.addr %b, @bar::@req : !llvm.ptr
    %req = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    %lb = arith.andi %req, %rl : i64
    %lk = arith.cmpi ne, %lb, %c0 : i64
    scf.if %lk {
      func.call @follow_lock(%b) : (!llvm.ptr) -> ()
    }
    // A link once up makes a later link-down critical.
    %fl = func.call @lock(%b) : (!llvm.ptr) -> i64
    %link = layout.load %b, @bar::@link : !llvm.ptr -> i64
    %cx = layout.load %b, @bar::@click_x : !llvm.ptr -> i64
    layout.store %m1, %b, @bar::@click_x : i64, !llvm.ptr
    func.call @unlock(%b, %fl) : (!llvm.ptr, i64) -> ()
    %up = arith.cmpi ne, %link, %c0 : i64
    scf.if %up {
      layout.store %c1, %b, @bar::@link_seen : i64, !llvm.ptr
    }
    %scene = layout.load %b, @bar::@scene : !llvm.ptr -> !llvm.ptr
    %first = llvm.icmp "eq" %scene, %null : !llvm.ptr
    %rb = arith.andi %req, %rr : i64
    %rebuild0 = arith.cmpi ne, %rb, %c0 : i64
    %rebuild1 = arith.ori %first, %rebuild0 : i1
    %vis = func.call @vis_now(%b) : (!llvm.ptr) -> i64
    %ovis = layout.load %b, @bar::@vis : !llvm.ptr -> i64
    %vch = arith.cmpi ne, %vis, %ovis : i64
    %rebuild = arith.ori %rebuild1, %vch : i1
    scf.if %rebuild {
      func.call @display(%b) : (!llvm.ptr) -> ()
      %e = func.call @build(%b) : (!llvm.ptr) -> i64
    } else {
      %ch = func.call @update(%b) : (!llvm.ptr) -> i1
      scf.if %ch {
        %surf = layout.load %b, @bar::@surf : !llvm.ptr -> !llvm.ptr
        %e = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
      }
    }
    // A pip click (the scene, and so the scale, exist now).
    %s = layout.load %b, @bar::@scale : !llvm.ptr -> i64
    %x0 = arith.muli %pad, %s : i64
    %stride0 = arith.muli %splg, %s : i64
    %stride = arith.maxsi %stride0, %c1 : i64
    %rel = arith.subi %cx, %x0 : i64
    %k = arith.divsi %rel, %stride : i64
    %c1a = arith.cmpi sge, %cx, %c0 : i64
    %c2a = arith.cmpi sge, %rel, %c0 : i64
    %c3a = arith.cmpi slt, %k, %nws : i64
    %a12 = arith.andi %c1a, %c2a : i1
    %hit = arith.andi %a12, %c3a : i1
    scf.if %hit {
      %e = llvm.call @desk_workspace_switch(%k) : (i64) -> i64
    }
    %dl = func.call @next_minute(%now) : (i64) -> i64
    return %dl : i64
  }

  func.func @bar_kick() {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = func.call @b() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %null : !llvm.ptr
    scf.if %has {
      func.call @request(%b, %c0) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @bar_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rl = layout.constant @BAR_R_LOCK
    %sz = layout.size @bar
    %b = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %b, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^init
  ^init:
    layout.store %m1, %b, @bar::@click_x : i64, !llvm.ptr
    layout.store %m1, %b, @bar::@sub : i64, !llvm.ptr
    layout.store %m1, %b, @bar::@vis : i64, !llvm.ptr
    layout.store %rl, %b, @bar::@req : i64, !llvm.ptr
    %ops = llvm.mlir.addressof @ops : !llvm.ptr
    %pfn = work.fn_addr @pointer
    layout.store %pfn, %ops, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    %wfn = work.fn_addr @work
    %slot = llvm.call @chrome_client(%wfn, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    %sbad = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %sbad, ^noslot, ^listen
  ^noslot:
    // Nothing registered: no bar (bar_kick and bar_shown see none).
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    cf.br ^ret(%slot : i64)
  ^listen:
    // Published with its slot: a kick before this would wake chrome
    // slot 0, another client.
    layout.store %slot, %b, @bar::@slot atomic release : i64, !llvm.ptr
    %g = llvm.mlir.addressof @g : !llvm.ptr
    %bv = llvm.ptrtoint %b : !llvm.ptr to i64
    llvm.store %bv, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %lfn = work.fn_addr @desk_changed
    %l = llvm.call @desk_listen(%lfn, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    %lbad = arith.cmpi slt, %l, %c0 : i64
    cf.cond_br %lbad, ^ret(%l : i64), ^bus
  ^bus:
    %bfn = work.fn_addr @bus_event
    %bl = llvm.call @notify_bus_listen(%bfn, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    cf.br ^ret(%bl : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @bar_shown() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %b = func.call @b() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %surf = layout.load %b, @bar::@surf : !llvm.ptr -> !llvm.ptr
      %on = llvm.icmp "ne" %surf, %null : !llvm.ptr
      scf.yield %on : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

}
