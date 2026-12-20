// Window manager of the desktop (docs/DESIGN.md Layout, Elevation, Motion;
// docs/SPEC.md §17.6): windows of producer surfaces on 9 workspaces,
// each a dwindle tree (guest/desktop/dwindle.mlir, Hyprland's dwindle),
// floating windows above the tiled ones in raise order, one fullscreen
// window per workspace; the hub (guest/desktop/desktop.mlir) routes input
// to it.  Shares the hub's @desktop record and lock.
//
// Windows: a window is a client (@desk_client ops, ctx) whose size(ctx,
// w, h, scale) callback returns the producer surface (render/surface.mlir)
// the WM shows as a compositor layer at the window's rect: device
// pixels, the border (TH_BORDER x scale, inside the edge, over the
// surface's outer pixels) drawn by the compositor, corners TH_R_WINDOW x
// scale, MATERIAL_NONE, SHADOW_NONE tiled and SHADOW_FLOATING floating,
// border colour TH_ACCENT for its workspace's focused window and
// TH_CONTROL for the others (compositor_layer_border only: the Constant
// Border Rule).  A fullscreen window covers the whole display, the bar
// too (Hyprland's fullscreen mode 0), without corners or border, at
// DESK_Z_FULLSCREEN; floating windows sit at DESK_Z_FLOAT + their raise
// rank (focus raises), tiled ones at DESK_Z_TILED.  The work area is the
// display minus the bar (TH_BAR_H x scale at the top); the tiled rects
// are dw_layout's over it with gaps TH_GAP_IN and TH_GAP_OUT x scale.
// The hub keeps no surface reference: a client keeps its surfaces alive
// until close (the compositor holds its own while it shows one) and
// releases a replaced one after size returned the new.
// Content layers (a Wayland subsurface placed with its parent; macOS
// AVPlayerLayer inside a window): a window may own one more compositor
// layer (desk_window_content: typically an image layer whose image the
// client swaps per video frame, render/compositor.mlir
// compositor_image_layer_set, so its surface is never rendered again)
// drawn above the window's layer, at its z, inside the rect less the
// border at the content's size cw x ch, or at the largest size of its
// aspect when that does not fit, centred (CSS object-fit: scale-down),
// corners the inner radius (TH_R_WINDOW less the border).  Every show, motion (the same duration, curve and flags, so
// it hides with the window) and hide of the window's layer applies to
// it too, and its first show follows the window's, so at equal z it
// arrives above it.  A window opened with DESK_WIN_CONTENT opens (size,
// then the open motion) only once its content is attached, so the
// content takes part in the open motion; content attached to an open
// window shows at once where the window is drawn and joins its next
// motion.  The client keeps the layer alive until close.
//
// Motion (docs/DESIGN.md Motion; the compositor animates cached layers on its
// 60 Hz grid, render/anim.mlir, and honours reduced motion):
//   - open: the layer appears at TH_PM_OPEN_SCALE of its rect, centred,
//     opacity 0, and moves to its rect at opacity 255 over
//     TH_MS_WINDOW_OPEN, ease-out-quint;
//   - close: to TH_PM_CLOSE_SCALE, opacity 0, over TH_MS_WINDOW_CLOSE with
//     COMP_ANIM_HIDE; when it lands (or the layer is gone) the client's
//     close is called;
//   - reflow (a window opened, closed, moved, resized, toggled): every
//     window whose rect changed animates to it over TH_MS_REFLOW,
//     ease-out-quint, its cached content scaled; when it lands the
//     client's size is called once at the new size and a new surface
//     replaces the old in the layer (compositor_layer_swap), so content
//     is rendered once per change, never per frame;
//   - workspace switch: the old workspace's layers slide out and the new
//     one's slide in horizontally by the display width over
//     TH_MS_WORKSPACE, ease-in-out-cubic; the old ones hide when they
//     land (COMP_ANIM_HIDE);
//   - drags and display changes place layers at once.
// A completion (compositor loop task) names the window by its slot and
// the animation's sequence number, so a superseded animation's
// completion is ignored; it leaves the size or close call to the hub
// task.  A size that returns null leaves the window with its previous
// surface and is logged once per window ("desktop: size failed for
// <app>"); one at open closes the window ("desktop: window not opened:
// <app>").
//
// Focus (Hyprland): a new window is focused and splits the focused tiled
// window (dw_insert, Hyprland's default side); click focuses; focus is
// per workspace.  When the focused window closes, a tiled one hands the
// focus to the window now under its rect's middle, else the tree's first
// (Hyprland CDwindleAlgorithm::getNextCandidate), a floating one to the
// most recently focused window of its workspace (CAlgorithm::
// getNextCandidate's history).  Directional focus picks, among the
// workspace's windows whose centre lies beyond the focused window's edge
// and which overlap it along that edge, the nearest, then the longest
// overlap, then the lower coordinate (i3 / sway / Hyprland geometric
// focus; dw_neighbor's rule over every window, floating ones included).
//
// Default bindings (Super = UI_MOD_META; keys by xkb name, io/
// uikeymap.mlir ui_key_lookup): Return launches the app "shell"
// (desk_app_launch), Q closes the focused window, F toggles fullscreen,
// V toggles floating (the window keeps its rect), T toggles the split
// (dw_toggle_split), arrows focus, Shift + arrows move (dw_move; a
// floating window by TH_SP_XL x scale), Ctrl + arrows resize by TH_SP_XL
// x scale (dw_resize; a floating window's edge), 1..9 switch workspace,
// Shift + 1..9 move the focused window there and follow it (Hyprland's
// movetoworkspace), Tab focuses the next window of the workspace.
// One-shot bindings act on key down only (repeats are consumed).
//
// API (window handles are slot + DESK_WINDOWS * generation; -ENODEV
// before desktop_boot):
//   desk_window_open(client, ctx, app_id, title, tlen, flags, pref_w,
//       pref_h) -> win | -EINVAL (client or its size null, app_id null,
//       empty or not below DESK_APP_ID bytes, tlen < 0) | -ENOSPC
//       (DESK_WINDOWS, or 64 tiled windows on the workspace): a window on
//       the current workspace, focused; DESK_WIN_CONTENT defers its
//       opening to desk_window_content; DESK_WIN_FLOAT makes it floating
//       at pref_w x pref_h (device px, clamped to the work area; <= 0:
//       half of it) centred in the work area.  The title is copied (at
//       most DESK_TITLE bytes).  The hub task calls size and shows it
//       (open motion); a layer the compositor refuses closes it.
//   desk_window_content(win, layer, cw, ch) -> 0 | -ENOENT (not opening
//       or open) | -EINVAL (layer set and cw or ch <= 0) | the
//       compositor's error: layer (a surface or an image layer's handle;
//       null: none) becomes the window's content layer of size cw x ch
//       (a replaced one is hidden); releases a DESK_WIN_CONTENT window's
//       opening
//   desk_window_title(win, str, len) -> 0 | -ENOENT | -EINVAL (len < 0)
//   desk_window_close(win) -> 0 | -ENOENT (not open or already closing)
//   desk_window_focus(win) -> 0 | -ENOENT: focuses it, switching to its
//       workspace
//   desk_window_urgent(win, on) -> 0 | -ENOENT (focus clears it)
//   desk_window_workspace(win) -> its workspace (0..8) | -ENOENT (not
//       open) | -ENODEV (no hub): O(1) under the hub lock
//   desk_workspace_switch(k) -> 0 | -EINVAL (k not below DESK_WORKSPACES):
//       shows workspace k (the switch motion; the bar's pips)
//   desk_app_focus(app_id, len) -> 0 | -ENOENT (no open window of the
//       app): focuses the app's window focused last, switching to its
//       workspace (the dock)
//   desk_work_area(out) -> 0: {x, y, w, h}
//   desk_workspaces(out) -> 0: {current (0..8), occupied mask, urgent
//       mask} (bit k: workspace k)
//   desk_focused_title(buf, cap) -> n, desk_focused_app(buf, cap) -> n:
//       the focused window's title / app id, n <= cap bytes (0: none)
//   for the hub (lock held unless noted): wm_init, wm_bind_defaults
//       (before the start), wm_drain (hub task, lock not held),
//       wm_display, wm_scheme, wm_window_at, wm_win_ops, wm_focused,
//       wm_click, wm_drag_begin / _motion / _end, wm_app_counts
// Costs: an operation O(DESK_WINDOWS) (slot scans, dw_layout O(n)) plus
// one compositor layer edit per window it moves (O(COMP_LAYERS) each);
// wm_drain O(DESK_WINDOWS) per callback.
module {
  llvm.mlir.global internal constant @app_shell("shell")
  llvm.mlir.global internal constant @k_return("Return")
  llvm.mlir.global internal constant @k_q("q")
  llvm.mlir.global internal constant @k_f("f")
  llvm.mlir.global internal constant @k_v("v")
  llvm.mlir.global internal constant @k_t("t")
  llvm.mlir.global internal constant @k_tab("Tab")
  llvm.mlir.global internal constant @k_left("Left")
  llvm.mlir.global internal constant @k_right("Right")
  llvm.mlir.global internal constant @k_up("Up")
  llvm.mlir.global internal constant @k_down("Down")
  llvm.mlir.global internal constant @k_digits("123456789")
  llvm.mlir.global internal constant @msg_open("desktop: window not opened: \00")
  llvm.mlir.global internal constant @msg_size("desktop: size failed for \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_border(!llvm.ptr, i64) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @theme_scheme() -> i64
  llvm.func @dw_init(!llvm.ptr, i64)
  llvm.func @dw_count(!llvm.ptr) -> i64
  llvm.func @dw_insert(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @dw_remove(!llvm.ptr, i64) -> i64
  llvm.func @dw_move(!llvm.ptr, i64, i64) -> i64
  llvm.func @dw_resize(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @dw_toggle_split(!llvm.ptr, i64) -> i64
  llvm.func @dw_layout(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @dw_at(!llvm.ptr, i64, i64) -> i64
  llvm.func @dw_first(!llvm.ptr) -> i64
  func.func private @desk_hub_state() -> !llvm.ptr
  func.func private @desk_hub_post(!llvm.ptr)
  func.func private @desk_hub_bind(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @desk_hub_cstr_len(!llvm.ptr, i64) -> i64
  func.func private @desk_app_launch(!llvm.ptr, i64) -> i64

  //===-- record access -----------------------------------------------------===//

  func.func private @lock(%st: !llvm.ptr) {
    %l = layout.addr %st, @desktop::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }

  func.func private @unlock(%st: !llvm.ptr) {
    %l = layout.addr %st, @desktop::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  func.func private @win(%st: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %p = layout.addr %st, @desktop::@wins[%slot] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @wsr(%st: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = layout.addr %st, @desktop::@ws[%k] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @tree(%st: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %w = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = layout.addr %w, @desk_ws::@tree : !llvm.ptr
    return %t : !llvm.ptr
  }

  func.func private @state_of(%st: !llvm.ptr, %slot: i64) -> i64 {
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %s = layout.load %w, @desk_win::@state : !llvm.ptr -> i64
    return %s : i64
  }

  func.func private @has_flag(%st: !llvm.ptr, %slot: i64, %f: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %fl = layout.load %w, @desk_win::@flags : !llvm.ptr -> i64
    %b = arith.andi %fl, %f : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  func.func private @set_flag(%st: !llvm.ptr, %slot: i64, %f: i64, %on: i1) {
    %cm1 = arith.constant -1 : i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %fl = layout.load %w, @desk_win::@flags : !llvm.ptr -> i64
    %set = arith.ori %fl, %f : i64
    %nf = arith.xori %f, %cm1 : i64
    %clr = arith.andi %fl, %nf : i64
    %v = arith.select %on, %set, %clr : i64
    layout.store %v, %w, @desk_win::@flags : i64, !llvm.ptr
    return
  }

  func.func private @add_need(%st: !llvm.ptr, %slot: i64, %bits: i64) {
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = layout.load %w, @desk_win::@need : !llvm.ptr -> i64
    %m = arith.ori %n, %bits : i64
    layout.store %m, %w, @desk_win::@need : i64, !llvm.ptr
    return
  }

  func.func private @notify(%st: !llvm.ptr, %bits: i64) {
    %n = layout.load %st, @desktop::@notify : !llvm.ptr -> i64
    %m = arith.ori %n, %bits : i64
    layout.store %m, %st, @desktop::@notify : i64, !llvm.ptr
    return
  }

  // Window rect (x, y, w, h).
  func.func private @rect(%st: !llvm.ptr, %slot: i64) -> (i64, i64, i64, i64) {
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = layout.load %w, @desk_win::@x : !llvm.ptr -> i64
    %y = layout.load %w, @desk_win::@y : !llvm.ptr -> i64
    %ww = layout.load %w, @desk_win::@w : !llvm.ptr -> i64
    %h = layout.load %w, @desk_win::@h : !llvm.ptr -> i64
    return %x, %y, %ww, %h : i64, i64, i64, i64
  }

  func.func private @frect(%st: !llvm.ptr, %slot: i64) -> (i64, i64, i64, i64) {
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = layout.load %w, @desk_win::@fx : !llvm.ptr -> i64
    %y = layout.load %w, @desk_win::@fy : !llvm.ptr -> i64
    %ww = layout.load %w, @desk_win::@fw : !llvm.ptr -> i64
    %h = layout.load %w, @desk_win::@fh : !llvm.ptr -> i64
    return %x, %y, %ww, %h : i64, i64, i64, i64
  }

  func.func private @set_frect(%st: !llvm.ptr, %slot: i64, %x: i64, %y: i64, %ww: i64, %h: i64) {
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %x, %w, @desk_win::@fx : i64, !llvm.ptr
    layout.store %y, %w, @desk_win::@fy : i64, !llvm.ptr
    layout.store %ww, %w, @desk_win::@fw : i64, !llvm.ptr
    layout.store %h, %w, @desk_win::@fh : i64, !llvm.ptr
    return
  }

  // Slot of window handle id when the window exists (not free), else -1.
  func.func private @slot_of(%st: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_WINDOWS
    %free = layout.constant @DESK_W_FREE
    %pos = arith.cmpi sge, %id, %c0 : i64
    %r = scf.if %pos -> (i64) {
      %slot = arith.remsi %id, %n : i64
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %wid = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
      %s = layout.load %w, @desk_win::@state : !llvm.ptr -> i64
      %same = arith.cmpi eq, %wid, %id : i64
      %used = arith.cmpi ne, %s, %free : i64
      %ok = arith.andi %same, %used : i1
      %v = arith.select %ok, %slot, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // The window is open or opening (counts as a window of its workspace).
  func.func private @live(%st: !llvm.ptr, %slot: i64) -> i1 {
    %pend = layout.constant @DESK_W_PENDING
    %open = layout.constant @DESK_W_OPEN
    %s = func.call @state_of(%st, %slot) : (!llvm.ptr, i64) -> i64
    %a = arith.cmpi eq, %s, %pend : i64
    %b = arith.cmpi eq, %s, %open : i64
    %r = arith.ori %a, %b : i1
    return %r : i1
  }

  func.func private @is_open(%st: !llvm.ptr, %slot: i64) -> i1 {
    %open = layout.constant @DESK_W_OPEN
    %s = func.call @state_of(%st, %slot) : (!llvm.ptr, i64) -> i64
    %r = arith.cmpi eq, %s, %open : i64
    return %r : i1
  }

  // On the current workspace.
  func.func private @visible(%st: !llvm.ptr, %slot: i64) -> i1 {
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
    %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %r = arith.cmpi eq, %k, %cur : i64
    return %r : i1
  }

  // The work area: the display below the bar.
  func.func private @area(%st: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %barh = layout.constant @TH_BAR_H
    %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
    %dw = layout.load %st, @desktop::@dw : !llvm.ptr -> i64
    %dh = layout.load %st, @desktop::@dh : !llvm.ptr -> i64
    %bar = arith.muli %barh, %s : i64
    %h0 = arith.subi %dh, %bar : i64
    %h = arith.maxsi %h0, %c0 : i64
    return %c0, %bar, %dw, %h : i64, i64, i64, i64
  }

  //===-- layers ------------------------------------------------------------===//

  func.func private @z_of(%st: !llvm.ptr, %slot: i64) -> i64 {
    %ff = layout.constant @DESK_WF_FULL
    %fl = layout.constant @DESK_WF_FLOAT
    %zt = layout.constant @DESK_Z_TILED
    %zf = layout.constant @DESK_Z_FLOAT
    %zs = layout.constant @DESK_Z_FULLSCREEN
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %rank = layout.load %w, @desk_win::@rank : !llvm.ptr -> i64
    %full = func.call @has_flag(%st, %slot, %ff) : (!llvm.ptr, i64, i64) -> i1
    %flt = func.call @has_flag(%st, %slot, %fl) : (!llvm.ptr, i64, i64) -> i1
    %zr = arith.addi %zf, %rank : i64
    %z0 = arith.select %flt, %zr, %zt : i64
    %z = arith.select %full, %zs, %z0 : i64
    return %z : i64
  }

  // The window's @comp_style into out.
  func.func private @style(%st: !llvm.ptr, %slot: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ff = layout.constant @DESK_WF_FULL
    %fl = layout.constant @DESK_WF_FLOAT
    %rad = layout.constant @TH_R_WINDOW
    %bord = layout.constant @TH_BORDER
    %mnone = layout.constant @MATERIAL_NONE
    %snone = layout.constant @SHADOW_NONE
    %sfloat = layout.constant @SHADOW_FLOATING
    %accent = layout.constant @TH_ACCENT
    %control = layout.constant @TH_CONTROL
    %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
    %wsp = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %foc = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
    %focused = arith.cmpi eq, %foc, %slot : i64
    %full = func.call @has_flag(%st, %slot, %ff) : (!llvm.ptr, i64, i64) -> i1
    %flt = func.call @has_flag(%st, %slot, %fl) : (!llvm.ptr, i64, i64) -> i1
    %r0 = arith.muli %rad, %s : i64
    %b0 = arith.muli %bord, %s : i64
    %r = arith.select %full, %c0, %r0 : i64
    %b = arith.select %full, %c0, %b0 : i64
    %sh0 = arith.select %flt, %sfloat, %snone : i64
    %sh = arith.select %full, %snone, %sh0 : i64
    %col = arith.select %focused, %accent, %control : i64
    layout.store %r, %out, @comp_style::@radius : i64, !llvm.ptr
    layout.store %mnone, %out, @comp_style::@material : i64, !llvm.ptr
    layout.store %sh, %out, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %b, %out, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %col, %out, @comp_style::@border_color : i64, !llvm.ptr
    %sflags1 = arith.constant 0 : i64
    layout.store %sflags1, %out, @comp_style::@flags : i64, !llvm.ptr
    return
  }

  // Shows (or updates at once) the window's layer at a rect and opacity.
  func.func private @show(%st: !llvm.ptr, %slot: i64, %x: i64, %y: i64, %ww: i64, %h: i64, %op: i64) -> i64 {
    %sz = layout.size @comp_style
    %sty = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st, %slot, %sty) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %z = func.call @z_of(%st, %slot) : (!llvm.ptr, i64) -> i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %surf = layout.load %w, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @compositor_layer_show(%surf, %x, %y, %ww, %h, %z, %op, %sty) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = arith.cmpi eq, %r, %c0 : i64
    %content = layout.load %w, @desk_win::@content : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %content, %null : !llvm.ptr
    %both = arith.andi %ok, %has : i1
    %rc = scf.if %both -> (i64) {
      %x2 = func.call @content_show(%st, %slot, %x, %y, %ww, %h, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %x2 : i64
    } else {
      scf.yield %r : i64
    }
    return %rc : i64
  }

  // The content layer's rect for window rect (x, y, w, h): @cw x @ch when
  // it fits the rect less the border, else the largest rect of that
  // aspect inside it (CSS object-fit: scale-down), centred, at least
  // 1 x 1.  Scaled to the window's drawn rect, so it moves and scales
  // with the window's motion.
  func.func private @content_rect(%st: !llvm.ptr, %slot: i64, %x: i64, %y: i64, %ww: i64, %h: i64) -> (i64, i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sz = layout.size @comp_style
    %sty = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st, %slot, %sty) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bw = layout.load %sty, @comp_style::@border_w : !llvm.ptr -> i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %cw = layout.load %w, @desk_win::@cw : !llvm.ptr -> i64
    %ch = layout.load %w, @desk_win::@ch : !llvm.ptr -> i64
    %b2 = arith.muli %bw, %c2 : i64
    %bx = arith.addi %x, %bw : i64
    %by = arith.addi %y, %bw : i64
    %bww0 = arith.subi %ww, %b2 : i64
    %bh0 = arith.subi %h, %b2 : i64
    %bww = arith.maxsi %bww0, %c1 : i64
    %bh = arith.maxsi %bh0, %c1 : i64
    // Width-bound when bww / bh <= cw / ch.
    %l = arith.muli %bww, %ch : i64
    %rr = arith.muli %bh, %cw : i64
    %wide = arith.cmpi sle, %l, %rr : i64
    %fh0 = arith.divsi %l, %cw : i64
    %fw0 = arith.divsi %rr, %ch : i64
    %fh1 = arith.maxsi %fh0, %c1 : i64
    %fw1 = arith.maxsi %fw0, %c1 : i64
    %fwc = arith.select %wide, %bww, %fw1 : i64
    %fhc = arith.select %wide, %fh1, %bh : i64
    // Never enlarged: the content's own size when it fits.
    %cfw = arith.cmpi sle, %cw, %bww : i64
    %cfh = arith.cmpi sle, %ch, %bh : i64
    %fits = arith.andi %cfw, %cfh : i1
    %fw = arith.select %fits, %cw, %fwc : i64
    %fh = arith.select %fits, %ch, %fhc : i64
    %dx = arith.subi %bww, %fw : i64
    %dy = arith.subi %bh, %fh : i64
    %hx = arith.divsi %dx, %c2 : i64
    %hy = arith.divsi %dy, %c2 : i64
    %fx = arith.addi %bx, %hx : i64
    %fy = arith.addi %by, %hy : i64
    return %fx, %fy, %fw, %fh : i64, i64, i64, i64
  }

  // Shows (or updates at once) the window's content layer for window rect
  // (x, y, w, h) at the window's z and opacity, its corners the window's
  // inner radius (the radius less the border: CSS Backgrounds 3 §5.2).
  func.func private @content_show(%st: !llvm.ptr, %slot: i64, %x: i64, %y: i64, %ww: i64, %h: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %sz = layout.size @comp_style
    %sty = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st, %slot, %sty) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rad = layout.load %sty, @comp_style::@radius : !llvm.ptr -> i64
    %bw = layout.load %sty, @comp_style::@border_w : !llvm.ptr -> i64
    %ir0 = arith.subi %rad, %bw : i64
    %ir = arith.maxsi %ir0, %c0 : i64
    %mnone = layout.constant @MATERIAL_NONE
    %snone = layout.constant @SHADOW_NONE
    layout.store %ir, %sty, @comp_style::@radius : i64, !llvm.ptr
    layout.store %mnone, %sty, @comp_style::@material : i64, !llvm.ptr
    layout.store %snone, %sty, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %sty, @comp_style::@border_w : i64, !llvm.ptr
    %z = func.call @z_of(%st, %slot) : (!llvm.ptr, i64) -> i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %content = layout.load %w, @desk_win::@content : !llvm.ptr -> !llvm.ptr
    %fx, %fy, %fw, %fh = func.call @content_rect(%st, %slot, %x, %y, %ww, %h) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %r = llvm.call @compositor_layer_show(%content, %fx, %fy, %fw, %fh, %z, %op, %sty) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Hides the window's layer and its content layer at once.
  func.func private @hide_layers(%st: !llvm.ptr, %slot: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %surf = layout.load %w, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
    %hr = llvm.call @compositor_layer_hide(%surf) : (!llvm.ptr) -> i64
    %content = layout.load %w, @desk_win::@content : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %content, %null : !llvm.ptr
    scf.if %has {
      %hc = llvm.call @compositor_layer_hide(%content) : (!llvm.ptr) -> i64
    }
    return
  }

  // Animates the window's layer; its completion acts per kind (DESK_A_*).
  func.func private @animate(%st: !llvm.ptr, %slot: i64, %x: i64, %y: i64, %ww: i64, %h: i64, %op: i64, %ms: i64, %curve: i64, %flags: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @DESK_WINDOWS
    %anone = layout.constant @DESK_A_NONE
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %surf = layout.load %w, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
    %seq = layout.load %w, @desk_win::@aseq : !llvm.ptr -> i64
    %seq1 = arith.addi %seq, %c1 : i64
    layout.store %seq1, %w, @desk_win::@aseq : i64, !llvm.ptr
    layout.store %kind, %w, @desk_win::@anim : i64, !llvm.ptr
    %hi = arith.muli %seq1, %n : i64
    %cv = arith.addi %hi, %slot : i64
    %ctx = llvm.inttoptr %cv : i64 to !llvm.ptr
    %fn = work.fn_addr @anim_done
    %r0 = llvm.call @compositor_layer_animate(%surf, %x, %y, %ww, %h, %op, %ms, %curve, %flags, %fn, %ctx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    // The content layer runs the same motion (no completion of its own).
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = arith.cmpi eq, %r0, %c0 : i64
    %content = layout.load %w, @desk_win::@content : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %content, %null : !llvm.ptr
    %both = arith.andi %ok, %has : i1
    %r = scf.if %both -> (i64) {
      %fx, %fy, %fw, %fh = func.call @content_rect(%st, %slot, %x, %y, %ww, %h) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %rc = llvm.call @compositor_layer_animate(%content, %fx, %fy, %fw, %fh, %op, %ms, %curve, %flags, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %rc : i64
    } else {
      scf.yield %r0 : i64
    }
    %bad = arith.cmpi slt, %r0, %c0 : i64
    scf.if %bad {
      layout.store %anone, %w, @desk_win::@anim : i64, !llvm.ptr
    }
    return %r : i64
  }

  // Animation completions (the compositor's loop task).
  func.func private @anim_done(%ctx: !llvm.ptr, %surf: !llvm.ptr, %completed: i64) {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @DESK_WINDOWS
    %aclose = layout.constant @DESK_A_CLOSE
    %anone = layout.constant @DESK_A_NONE
    %closing = layout.constant @DESK_W_CLOSING
    %dead = layout.constant @DESK_W_DEAD
    %nsize = layout.constant @DESK_N_SIZE
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %null : !llvm.ptr
    scf.if %has {
      %v = llvm.ptrtoint %ctx : !llvm.ptr to i64
      %slot = arith.remui %v, %n : i64
      %seq = arith.divui %v, %n : i64
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %ws = layout.load %w, @desk_win::@aseq : !llvm.ptr -> i64
      %wsurf = layout.load %w, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
      %kind = layout.load %w, @desk_win::@anim : !llvm.ptr -> i64
      %s = layout.load %w, @desk_win::@state : !llvm.ptr -> i64
      %m1 = arith.cmpi eq, %ws, %seq : i64
      %m2 = llvm.icmp "eq" %wsurf, %surf : !llvm.ptr
      %match = arith.andi %m1, %m2 : i1
      scf.if %match {
        layout.store %anone, %w, @desk_win::@anim : i64, !llvm.ptr
        %isclose = arith.cmpi eq, %kind, %aclose : i64
        scf.if %isclose {
          %was = arith.cmpi eq, %s, %closing : i64
          scf.if %was {
            layout.store %dead, %w, @desk_win::@state : i64, !llvm.ptr
          }
        } else {
          %landed = arith.cmpi ne, %completed, %c0 : i64
          scf.if %landed {
            func.call @add_need(%st, %slot, %nsize) : (!llvm.ptr, i64, i64) -> ()
          }
        }
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %match {
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // The window's layer as drawn now into out[6] {x, y, w, h, opacity,
  // animating}: whether it is shown.
  func.func private @drawn(%st: !llvm.ptr, %slot: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %surf = layout.load %w, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @compositor_layer_state(%surf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    return %ok : i1
  }

  func.func private @out_at(%out: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // A shown window of the current workspace takes its z and style again
  // where it is drawn now, then moves to its rect (z, style or rank
  // changed).
  func.func private @restyle(%st: !llvm.ptr, %slot: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %full = arith.constant 255 : i64
    %ms = layout.constant @TH_MS_REFLOW
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    %areflow = layout.constant @DESK_A_REFLOW
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %open = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
    %vis = func.call @visible(%st, %slot) : (!llvm.ptr, i64) -> i1
    %go = arith.andi %open, %vis : i1
    scf.if %go {
      %shown = func.call @drawn(%st, %slot, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.if %shown {
        %x = func.call @out_at(%out, %c0) : (!llvm.ptr, i64) -> i64
        %y = func.call @out_at(%out, %c1) : (!llvm.ptr, i64) -> i64
        %ww = func.call @out_at(%out, %c2) : (!llvm.ptr, i64) -> i64
        %h = func.call @out_at(%out, %c3) : (!llvm.ptr, i64) -> i64
        %op = func.call @out_at(%out, %c4) : (!llvm.ptr, i64) -> i64
        %r = func.call @show(%st, %slot, %x, %y, %ww, %h, %op) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        %tx, %ty, %tw, %th = func.call @rect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %e1 = arith.cmpi eq, %x, %tx : i64
        %e2 = arith.cmpi eq, %y, %ty : i64
        %e3 = arith.cmpi eq, %ww, %tw : i64
        %e4 = arith.cmpi eq, %h, %th : i64
        %e5 = arith.cmpi eq, %op, %full : i64
        %a1 = arith.andi %e1, %e2 : i1
        %a2 = arith.andi %e3, %e4 : i1
        %a3 = arith.andi %a1, %a2 : i1
        %there = arith.andi %a3, %e5 : i1
        scf.if %there {
        } else {
          %ar = func.call @animate(%st, %slot, %tx, %ty, %tw, %th, %full, %ms, %quint, %c0, %areflow) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
        }
      }
    }
    return
  }

  // Sets the window's rect; an open window of the current workspace moves
  // there (animated: reflow motion, else at once); its size is called
  // when it lands (at once when it is not shown).
  func.func private @set_target(%st: !llvm.ptr, %slot: i64, %x: i64, %y: i64, %ww: i64, %h: i64, %anim: i1) {
    %c0 = arith.constant 0 : i64
    %full = arith.constant 255 : i64
    %ms = layout.constant @TH_MS_REFLOW
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    %areflow = layout.constant @DESK_A_REFLOW
    %nsize = layout.constant @DESK_N_SIZE
    %tx, %ty, %tw, %th = func.call @rect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %e1 = arith.cmpi eq, %x, %tx : i64
    %e2 = arith.cmpi eq, %y, %ty : i64
    %e3 = arith.cmpi eq, %ww, %tw : i64
    %e4 = arith.cmpi eq, %h, %th : i64
    %a1 = arith.andi %e1, %e2 : i1
    %a2 = arith.andi %e3, %e4 : i1
    %same = arith.andi %a1, %a2 : i1
    scf.if %same {
    } else {
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %x, %w, @desk_win::@x : i64, !llvm.ptr
      layout.store %y, %w, @desk_win::@y : i64, !llvm.ptr
      layout.store %ww, %w, @desk_win::@w : i64, !llvm.ptr
      layout.store %h, %w, @desk_win::@h : i64, !llvm.ptr
      %open = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
      scf.if %open {
        %vis = func.call @visible(%st, %slot) : (!llvm.ptr, i64) -> i1
        %va = arith.andi %vis, %anim : i1
        scf.if %va {
          %r = func.call @animate(%st, %slot, %x, %y, %ww, %h, %full, %ms, %quint, %c0, %areflow) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
          %bad = arith.cmpi slt, %r, %c0 : i64
          scf.if %bad {
            func.call @add_need(%st, %slot, %nsize) : (!llvm.ptr, i64, i64) -> ()
          }
        } else {
          scf.if %vis {
            %r = func.call @show(%st, %slot, %x, %y, %ww, %h, %full) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          }
          func.call @add_need(%st, %slot, %nsize) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // Lays workspace k out: tiled windows from its tree, its fullscreen
  // window over the display.
  func.func private @relayout(%st: !llvm.ptr, %k: i64, %anim: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gi = layout.constant @TH_GAP_IN
    %go = layout.constant @TH_GAP_OUT
    %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
    %dw = layout.load %st, @desktop::@dw : !llvm.ptr -> i64
    %dh = layout.load %st, @desktop::@dh : !llvm.ptr -> i64
    %ax, %ay, %aw, %ah = func.call @area(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %t = func.call @tree(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %wsp = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %full = layout.load %wsp, @desk_ws::@full : !llvm.ptr -> i64
    %rects = layout.addr %st, @desktop::@rects[%c0] : !llvm.ptr
    %gis = arith.muli %gi, %s : i64
    %gos = arith.muli %go, %s : i64
    %n0 = llvm.call @dw_layout(%t, %ax, %ay, %aw, %ah, %gis, %gos, %c0, %rects) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %n = arith.maxsi %n0, %c0 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %r = layout.addr %st, @desktop::@rects[%i] : !llvm.ptr
      %slot = layout.load %r, @dw_rect::@win : !llvm.ptr -> i64
      %x32 = layout.load %r, @dw_rect::@x : !llvm.ptr -> i32
      %y32 = layout.load %r, @dw_rect::@y : !llvm.ptr -> i32
      %w32 = layout.load %r, @dw_rect::@w : !llvm.ptr -> i32
      %h32 = layout.load %r, @dw_rect::@h : !llvm.ptr -> i32
      %x = arith.extsi %x32 : i32 to i64
      %y = arith.extsi %y32 : i32 to i64
      %ww = arith.extsi %w32 : i32 to i64
      %h = arith.extsi %h32 : i32 to i64
      %isfull = arith.cmpi eq, %slot, %full : i64
      scf.if %isfull {
      } else {
        func.call @set_target(%st, %slot, %x, %y, %ww, %h, %anim) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
      }
    }
    %hasfull = arith.cmpi sge, %full, %c0 : i64
    scf.if %hasfull {
      func.call @set_target(%st, %full, %c0, %c0, %dw, %dh, %anim) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
    }
    return
  }

  //===-- floating ranks and focus ------------------------------------------===//

  // Live (opening or open) floating windows of all workspaces: their
  // raise ranks are 0 .. count - 1, each once.
  func.func private @count_float(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @DESK_WINDOWS
    %fl = layout.constant @DESK_WF_FLOAT
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %used = func.call @live(%st, %i) : (!llvm.ptr, i64) -> i1
      %f = func.call @has_flag(%st, %i, %fl) : (!llvm.ptr, i64, i64) -> i1
      %y = arith.andi %used, %f : i1
      %one = arith.extui %y : i1 to i64
      %m1 = arith.addi %m, %one : i64
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  // The floating windows ranked above slot move one down.
  func.func private @drop_rank(%st: !llvm.ptr, %slot: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @DESK_WINDOWS
    %fl = layout.constant @DESK_WF_FLOAT
    %free = layout.constant @DESK_W_FREE
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %rank = layout.load %w, @desk_win::@rank : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @state_of(%st, %i) : (!llvm.ptr, i64) -> i64
      %used = arith.cmpi ne, %s, %free : i64
      %f = func.call @has_flag(%st, %i, %fl) : (!llvm.ptr, i64, i64) -> i1
      %other = arith.cmpi ne, %i, %slot : i64
      %wi = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ri = layout.load %wi, @desk_win::@rank : !llvm.ptr -> i64
      %above = arith.cmpi sgt, %ri, %rank : i64
      %a = arith.andi %used, %f : i1
      %b = arith.andi %other, %above : i1
      %go = arith.andi %a, %b : i1
      scf.if %go {
        %r1 = arith.subi %ri, %c1 : i64
        layout.store %r1, %wi, @desk_win::@rank : i64, !llvm.ptr
        func.call @restyle(%st, %i) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // A floating window goes to the top of the floating layer.
  func.func private @raise(%st: !llvm.ptr, %slot: i64) {
    %c1 = arith.constant 1 : i64
    %fl = layout.constant @DESK_WF_FLOAT
    %flt = func.call @has_flag(%st, %slot, %fl) : (!llvm.ptr, i64, i64) -> i1
    scf.if %flt {
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %rank = layout.load %w, @desk_win::@rank : !llvm.ptr -> i64
      %n = func.call @count_float(%st) : (!llvm.ptr) -> i64
      %top = arith.subi %n, %c1 : i64
      %below = arith.cmpi slt, %rank, %top : i64
      scf.if %below {
        func.call @drop_rank(%st, %slot) : (!llvm.ptr, i64) -> ()
        layout.store %top, %w, @desk_win::@rank : i64, !llvm.ptr
        func.call @restyle(%st, %slot) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Workspace k's focus moves to slot (-1: none): border colours, focus
  // order, urgency cleared, a floating window raised.
  func.func private @set_focus(%st: !llvm.ptr, %k: i64, %slot: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %accent = layout.constant @TH_ACCENT
    %control = layout.constant @TH_CONTROL
    %urg = layout.constant @DESK_WF_URGENT
    %evf = layout.constant @DESK_EV_FOCUS
    %evw = layout.constant @DESK_EV_WORKSPACE
    %wsp = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %old = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
    %moved = arith.cmpi ne, %old, %slot : i64
    scf.if %moved {
      layout.store %slot, %wsp, @desk_ws::@focus : i64, !llvm.ptr
      %hadold = arith.cmpi sge, %old, %c0 : i64
      scf.if %hadold {
        %oo = func.call @is_open(%st, %old) : (!llvm.ptr, i64) -> i1
        scf.if %oo {
          %ow = func.call @win(%st, %old) : (!llvm.ptr, i64) -> !llvm.ptr
          %os = layout.load %ow, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
          %r = llvm.call @compositor_layer_border(%os, %control) : (!llvm.ptr, i64) -> i64
        }
      }
      %hasnew = arith.cmpi sge, %slot, %c0 : i64
      scf.if %hasnew {
        %no = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
        scf.if %no {
          %nw = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          %ns = layout.load %nw, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
          %r = llvm.call @compositor_layer_border(%ns, %accent) : (!llvm.ptr, i64) -> i64
        }
      }
    }
    %has = arith.cmpi sge, %slot, %c0 : i64
    scf.if %has {
      %seq = layout.load %st, @desktop::@seq : !llvm.ptr -> i64
      %seq1 = arith.addi %seq, %c1 : i64
      layout.store %seq1, %st, @desktop::@seq : i64, !llvm.ptr
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %seq1, %w, @desk_win::@fseq : i64, !llvm.ptr
      %u = func.call @has_flag(%st, %slot, %urg) : (!llvm.ptr, i64, i64) -> i1
      scf.if %u {
        func.call @set_flag(%st, %slot, %urg, %false) : (!llvm.ptr, i64, i64, i1) -> ()
        func.call @notify(%st, %evw) : (!llvm.ptr, i64) -> ()
      }
      func.call @raise(%st, %slot) : (!llvm.ptr, i64) -> ()
    }
    func.call @notify(%st, %evf) : (!llvm.ptr, i64) -> ()
    return
  }

  // The live window of workspace k focused most recently, other than
  // slot, or -1.
  func.func private @last_focused(%st: !llvm.ptr, %k: i64, %slot: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_WINDOWS
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%b = %cm1, %bs = %cm1) -> (i64, i64) : i64 {
      %lv = func.call @live(%st, %i) : (!llvm.ptr, i64) -> i1
      %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %wk = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
      %fs = layout.load %w, @desk_win::@fseq : !llvm.ptr -> i64
      %onk = arith.cmpi eq, %wk, %k : i64
      %other = arith.cmpi ne, %i, %slot : i64
      %later = arith.cmpi sgt, %fs, %bs : i64
      %a = arith.andi %lv, %onk : i1
      %b2 = arith.andi %other, %later : i1
      %take = arith.andi %a, %b2 : i1
      %nb = arith.select %take, %i, %b : i64
      %nbs = arith.select %take, %fs, %bs : i64
      scf.yield %nb, %nbs : i64, i64
    }
    return %r#0 : i64
  }

  // Takes slot out of its workspace's layout (tree or floating ranks,
  // fullscreen), hands its focus on (Hyprland's rules) and reflows.
  func.func private @detach(%st: !llvm.ptr, %slot: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %fl = layout.constant @DESK_WF_FLOAT
    %ff = layout.constant @DESK_WF_FULL
    %evf = layout.constant @DESK_EV_FOCUS
    %evw = layout.constant @DESK_EV_WINDOWS
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
    %wsp = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @tree(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %flt = func.call @has_flag(%st, %slot, %fl) : (!llvm.ptr, i64, i64) -> i1
    %x, %y, %ww, %h = func.call @rect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %hw = arith.divsi %ww, %c2 : i64
    %hh = arith.divsi %h, %c2 : i64
    %mx = arith.addi %x, %hw : i64
    %my = arith.addi %y, %hh : i64
    scf.if %flt {
      func.call @drop_rank(%st, %slot) : (!llvm.ptr, i64) -> ()
    } else {
      %r = llvm.call @dw_remove(%t, %slot) : (!llvm.ptr, i64) -> i64
    }
    %full = layout.load %wsp, @desk_ws::@full : !llvm.ptr -> i64
    %wasfull = arith.cmpi eq, %full, %slot : i64
    scf.if %wasfull {
      layout.store %cm1, %wsp, @desk_ws::@full : i64, !llvm.ptr
    }
    func.call @set_flag(%st, %slot, %ff, %false) : (!llvm.ptr, i64, i64, i1) -> ()
    %foc = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
    %wasfoc = arith.cmpi eq, %foc, %slot : i64
    scf.if %wasfoc {
      layout.store %cm1, %wsp, @desk_ws::@focus : i64, !llvm.ptr
      %tiled = scf.if %flt -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %at = llvm.call @dw_at(%t, %mx, %my) : (!llvm.ptr, i64, i64) -> i64
        %hasat = arith.cmpi sge, %at, %c0 : i64
        %c = scf.if %hasat -> (i64) {
          scf.yield %at : i64
        } else {
          %f = llvm.call @dw_first(%t) : (!llvm.ptr) -> i64
          scf.yield %f : i64
        }
        scf.yield %c : i64
      }
      %hast = arith.cmpi sge, %tiled, %c0 : i64
      %cand = scf.if %hast -> (i64) {
        scf.yield %tiled : i64
      } else {
        %l = func.call @last_focused(%st, %k, %slot) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %l : i64
      }
      func.call @set_focus(%st, %k, %cand) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @relayout(%st, %k, %true) : (!llvm.ptr, i64, i1) -> ()
    func.call @notify(%st, %evw) : (!llvm.ptr, i64) -> ()
    return
  }

  // The window to split when one opens on workspace k: the focused tiled
  // window, else the tree's first (-1: empty tree).
  func.func private @split_target(%st: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %fl = layout.constant @DESK_WF_FLOAT
    %wsp = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @tree(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %f = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
    %hasf = arith.cmpi sge, %f, %c0 : i64
    %r = scf.if %hasf -> (i64) {
      %flt = func.call @has_flag(%st, %f, %fl) : (!llvm.ptr, i64, i64) -> i1
      %v = scf.if %flt -> (i64) {
        %d = llvm.call @dw_first(%t) : (!llvm.ptr) -> i64
        scf.yield %d : i64
      } else {
        scf.yield %f : i64
      }
      scf.yield %v : i64
    } else {
      %d = llvm.call @dw_first(%t) : (!llvm.ptr) -> i64
      scf.yield %d : i64
    }
    return %r : i64
  }

  //===-- workspaces --------------------------------------------------------===//

  // Slides workspace cur out and n in.
  func.func private @switch_ws(%st: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %full = arith.constant 255 : i64
    %nw = layout.constant @DESK_WINDOWS
    %ms = layout.constant @TH_MS_WORKSPACE
    %curve = layout.constant @CURVE_EASE_IN_OUT_CUBIC
    %hide = layout.constant @COMP_ANIM_HIDE
    %aslide = layout.constant @DESK_A_SLIDE
    %evw = layout.constant @DESK_EV_WORKSPACE
    %evf = layout.constant @DESK_EV_FOCUS
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %old = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %diff = arith.cmpi ne, %old, %n : i64
    scf.if %diff {
      func.call @wm_drag_end(%st) : (!llvm.ptr) -> ()
      layout.store %n, %st, @desktop::@cur : i64, !llvm.ptr
      %dw = layout.load %st, @desktop::@dw : !llvm.ptr -> i64
      %right = arith.cmpi sgt, %n, %old : i64
      %ndw = arith.subi %c0, %dw : i64
      %off = arith.select %right, %dw, %ndw : i64
      scf.for %i = %c0 to %nw step %c1 : i64 {
        %open = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
        %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
        %x, %y, %ww, %h = func.call @rect(%st, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %isold = arith.cmpi eq, %k, %old : i64
        %isnew = arith.cmpi eq, %k, %n : i64
        %outw = arith.andi %open, %isold : i1
        %inw = arith.andi %open, %isnew : i1
        scf.if %outw {
          %xo = arith.subi %x, %off : i64
          %r = func.call @animate(%st, %i, %xo, %y, %ww, %h, %full, %ms, %curve, %hide, %aslide) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
        }
        scf.if %inw {
          %shown = func.call @drawn(%st, %i, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          scf.if %shown {
            // Still sliding out: retarget from where it is, styled anew.
            %cx = func.call @out_at(%out, %c0) : (!llvm.ptr, i64) -> i64
            %cy = func.call @out_at(%out, %c1) : (!llvm.ptr, i64) -> i64
            %cw = func.call @out_at(%out, %c2) : (!llvm.ptr, i64) -> i64
            %ch = func.call @out_at(%out, %c3) : (!llvm.ptr, i64) -> i64
            %co = func.call @out_at(%out, %c4) : (!llvm.ptr, i64) -> i64
            %r = func.call @show(%st, %i, %cx, %cy, %cw, %ch, %co) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          } else {
            %xi = arith.addi %x, %off : i64
            %r = func.call @show(%st, %i, %xi, %y, %ww, %h, %full) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          }
          %r2 = func.call @animate(%st, %i, %x, %y, %ww, %h, %full, %ms, %curve, %c0, %aslide) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
        }
      }
      %ev = arith.ori %evw, %evf : i64
      func.call @notify(%st, %ev) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Moves slot to workspace n (focused there) and follows it.
  func.func private @move_to_ws(%st: !llvm.ptr, %slot: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %fl = layout.constant @DESK_WF_FLOAT
    %maxw = layout.constant @DW_MAX_WINDOWS
    %cm1 = arith.constant -1 : i64
    %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
    %flt = func.call @has_flag(%st, %slot, %fl) : (!llvm.ptr, i64, i64) -> i1
    %t2 = func.call @tree(%st, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %cnt = llvm.call @dw_count(%t2) : (!llvm.ptr) -> i64
    %room0 = arith.cmpi slt, %cnt, %maxw : i64
    %room = arith.ori %flt, %room0 : i1
    %other = arith.cmpi ne, %k, %n : i64
    %go = arith.andi %other, %room : i1
    scf.if %go {
      func.call @detach(%st, %slot) : (!llvm.ptr, i64) -> ()
      %tgt = func.call @split_target(%st, %n) : (!llvm.ptr, i64) -> i64
      layout.store %n, %w, @desk_win::@ws : i64, !llvm.ptr
      scf.if %flt {
        // detach moved the floating windows above it down a rank: it
        // goes on top (ranks stay a permutation, so no two share a z).
        %nf = func.call @count_float(%st) : (!llvm.ptr) -> i64
        %c1 = arith.constant 1 : i64
        %top = arith.subi %nf, %c1 : i64
        layout.store %top, %w, @desk_win::@rank : i64, !llvm.ptr
        %fx, %fy, %fw, %fh = func.call @frect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        func.call @set_target(%st, %slot, %fx, %fy, %fw, %fh, %false) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
      } else {
        %r = llvm.call @dw_insert(%t2, %slot, %tgt, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      }
      func.call @set_focus(%st, %n, %slot) : (!llvm.ptr, i64, i64) -> ()
      func.call @relayout(%st, %n, %false) : (!llvm.ptr, i64, i1) -> ()
      func.call @switch_ws(%st, %n) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- focused-window actions (bindings) ---------------------------------===//

  // The open focused window of the current workspace, or -1.
  func.func private @focused_open(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %wsp = func.call @wsr(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
    %f = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    %r = scf.if %has -> (i64) {
      %o = func.call @is_open(%st, %f) : (!llvm.ptr, i64) -> i1
      %v = arith.select %o, %f, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func private @toggle_full(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ff = layout.constant @DESK_WF_FULL
    %fl = layout.constant @DESK_WF_FLOAT
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    scf.if %has {
      %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
      %wsp = func.call @wsr(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
      %old = layout.load %wsp, @desk_ws::@full : !llvm.ptr -> i64
      %hadold = arith.cmpi sge, %old, %c0 : i64
      scf.if %hadold {
        func.call @set_flag(%st, %old, %ff, %false) : (!llvm.ptr, i64, i64, i1) -> ()
        %oflt = func.call @has_flag(%st, %old, %fl) : (!llvm.ptr, i64, i64) -> i1
        scf.if %oflt {
          %fx, %fy, %fw, %fh = func.call @frect(%st, %old) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          func.call @set_target(%st, %old, %fx, %fy, %fw, %fh, %true) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
        }
      }
      %was = arith.cmpi eq, %old, %f : i64
      %nf = arith.select %was, %cm1, %f : i64
      layout.store %nf, %wsp, @desk_ws::@full : i64, !llvm.ptr
      scf.if %was {
      } else {
        func.call @set_flag(%st, %f, %ff, %true) : (!llvm.ptr, i64, i64, i1) -> ()
      }
      func.call @relayout(%st, %cur, %true) : (!llvm.ptr, i64, i1) -> ()
      scf.if %hadold {
        func.call @restyle(%st, %old) : (!llvm.ptr, i64) -> ()
      }
      %again = arith.cmpi ne, %old, %f : i64
      scf.if %again {
        func.call @restyle(%st, %f) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func private @toggle_float(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ff = layout.constant @DESK_WF_FULL
    %fl = layout.constant @DESK_WF_FLOAT
    %maxw = layout.constant @DW_MAX_WINDOWS
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    scf.if %has {
      %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
      %wsp = func.call @wsr(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = func.call @tree(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = func.call @win(%st, %f) : (!llvm.ptr, i64) -> !llvm.ptr
      %flt = func.call @has_flag(%st, %f, %fl) : (!llvm.ptr, i64, i64) -> i1
      %cnt = llvm.call @dw_count(%t) : (!llvm.ptr) -> i64
      %room = arith.cmpi slt, %cnt, %maxw : i64
      %ok0 = arith.xori %flt, %true : i1
      %ok = arith.ori %ok0, %room : i1
      scf.if %ok {
        %full = layout.load %wsp, @desk_ws::@full : !llvm.ptr -> i64
        %isfull = arith.cmpi eq, %full, %f : i64
        scf.if %isfull {
          layout.store %cm1, %wsp, @desk_ws::@full : i64, !llvm.ptr
        }
        func.call @set_flag(%st, %f, %ff, %false) : (!llvm.ptr, i64, i64, i1) -> ()
        scf.if %flt {
          %fx, %fy, %fw, %fh = func.call @frect(%st, %f) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %hw = arith.divsi %fw, %c2 : i64
          %hh = arith.divsi %fh, %c2 : i64
          %cx = arith.addi %fx, %hw : i64
          %cy = arith.addi %fy, %hh : i64
          func.call @drop_rank(%st, %f) : (!llvm.ptr, i64) -> ()
          func.call @set_flag(%st, %f, %fl, %false) : (!llvm.ptr, i64, i64, i1) -> ()
          %at = llvm.call @dw_at(%t, %cx, %cy) : (!llvm.ptr, i64, i64) -> i64
          %hasat = arith.cmpi sge, %at, %c0 : i64
          %tgt = scf.if %hasat -> (i64) {
            scf.yield %at : i64
          } else {
            %d = llvm.call @dw_first(%t) : (!llvm.ptr) -> i64
            scf.yield %d : i64
          }
          %r = llvm.call @dw_insert(%t, %f, %tgt, %cx, %cy) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        } else {
          %x, %y, %ww, %h = func.call @rect(%st, %f) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          func.call @set_frect(%st, %f, %x, %y, %ww, %h) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          %rank = func.call @count_float(%st) : (!llvm.ptr) -> i64
          layout.store %rank, %w, @desk_win::@rank : i64, !llvm.ptr
          func.call @set_flag(%st, %f, %fl, %true) : (!llvm.ptr, i64, i64, i1) -> ()
          %r = llvm.call @dw_remove(%t, %f) : (!llvm.ptr, i64) -> i64
        }
        func.call @relayout(%st, %cur, %true) : (!llvm.ptr, i64, i1) -> ()
        func.call @restyle(%st, %f) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func private @toggle_split(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %fl = layout.constant @DESK_WF_FLOAT
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    scf.if %has {
      %flt = func.call @has_flag(%st, %f, %fl) : (!llvm.ptr, i64, i64) -> i1
      scf.if %flt {
      } else {
        %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
        %t = func.call @tree(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
        %r = llvm.call @dw_toggle_split(%t, %f) : (!llvm.ptr, i64) -> i64
        func.call @relayout(%st, %cur, %true) : (!llvm.ptr, i64, i1) -> ()
      }
    }
    return
  }

  // The window of the current workspace beyond slot's dir edge (centre
  // beyond it, overlapping along it): nearest, longest overlap, lower
  // coordinate; -1 for none.
  func.func private @neighbor(%st: !llvm.ptr, %slot: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %big = arith.constant 9223372036854775807 : i64
    %n = layout.constant @DESK_WINDOWS
    %left = layout.constant @DW_LEFT
    %right = layout.constant @DW_RIGHT
    %up = layout.constant @DW_UP
    %fx, %fy, %fw, %fh = func.call @rect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %fr = arith.addi %fx, %fw : i64
    %fb = arith.addi %fy, %fh : i64
    %isl = arith.cmpi eq, %dir, %left : i64
    %isr = arith.cmpi eq, %dir, %right : i64
    %isu = arith.cmpi eq, %dir, %up : i64
    %horiz = arith.ori %isl, %isr : i1
    %r:4 = scf.for %i = %c0 to %n step %c1 iter_args(%b = %cm1, %bd = %big, %bo = %c0, %bc = %big) -> (i64, i64, i64, i64) : i64 {
      %open = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
      %vis = func.call @visible(%st, %i) : (!llvm.ptr, i64) -> i1
      %other = arith.cmpi ne, %i, %slot : i64
      %sx, %sy, %sw, %sh = func.call @rect(%st, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %sr = arith.addi %sx, %sw : i64
      %sb = arith.addi %sy, %sh : i64
      %hw = arith.divsi %sw, %c2 : i64
      %hh = arith.divsi %sh, %c2 : i64
      %cx = arith.addi %sx, %hw : i64
      %cy = arith.addi %sy, %hh : i64
      %bl = arith.cmpi slt, %cx, %fx : i64
      %br = arith.cmpi sgt, %cx, %fr : i64
      %bu = arith.cmpi slt, %cy, %fy : i64
      %bdn = arith.cmpi sgt, %cy, %fb : i64
      %b0 = arith.select %isr, %br, %bdn : i1
      %b1 = arith.select %isu, %bu, %b0 : i1
      %beyond = arith.select %isl, %bl, %b1 : i1
      // Overlap along the edge, gap across it.
      %ylo = arith.maxsi %fy, %sy : i64
      %yhi = arith.minsi %fb, %sb : i64
      %xlo = arith.maxsi %fx, %sx : i64
      %xhi = arith.minsi %fr, %sr : i64
      %ovy = arith.subi %yhi, %ylo : i64
      %ovx = arith.subi %xhi, %xlo : i64
      %ov = arith.select %horiz, %ovy, %ovx : i64
      %dl = arith.subi %fx, %sr : i64
      %dr = arith.subi %sx, %fr : i64
      %du = arith.subi %fy, %sb : i64
      %dd = arith.subi %sy, %fb : i64
      %d0 = arith.select %isr, %dr, %dd : i64
      %d1 = arith.select %isu, %du, %d0 : i64
      %d2 = arith.select %isl, %dl, %d1 : i64
      %dist = arith.maxsi %d2, %c0 : i64
      %coord = arith.select %horiz, %sy, %sx : i64
      %pos = arith.cmpi sgt, %ov, %c0 : i64
      %a0 = arith.andi %open, %vis : i1
      %a1 = arith.andi %a0, %other : i1
      %a2 = arith.andi %a1, %beyond : i1
      %cand = arith.andi %a2, %pos : i1
      %nearer = arith.cmpi slt, %dist, %bd : i64
      %samed = arith.cmpi eq, %dist, %bd : i64
      %longer = arith.cmpi sgt, %ov, %bo : i64
      %sameo = arith.cmpi eq, %ov, %bo : i64
      %lower = arith.cmpi slt, %coord, %bc : i64
      %t0 = arith.andi %sameo, %lower : i1
      %t1 = arith.ori %longer, %t0 : i1
      %t2 = arith.andi %samed, %t1 : i1
      %better = arith.ori %nearer, %t2 : i1
      %take = arith.andi %cand, %better : i1
      %nb = arith.select %take, %i, %b : i64
      %nd = arith.select %take, %dist, %bd : i64
      %no = arith.select %take, %ov, %bo : i64
      %nc = arith.select %take, %coord, %bc : i64
      scf.yield %nb, %nd, %no, %nc : i64, i64, i64, i64
    }
    return %r#0 : i64
  }

  // The open window of the current workspace after slot in slot order
  // (cyclic), or -1.
  func.func private @next_window(%st: !llvm.ptr, %slot: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_WINDOWS
    %r = scf.for %j = %c1 to %n step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %s0 = arith.addi %slot, %j : i64
      %s1 = arith.addi %s0, %n : i64
      %i = arith.remsi %s1, %n : i64
      %open = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
      %vis = func.call @visible(%st, %i) : (!llvm.ptr, i64) -> i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %a = arith.andi %open, %vis : i1
      %take = arith.andi %a, %none : i1
      %nf = arith.select %take, %i, %f : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  func.func private @focus_dir(%st: !llvm.ptr, %dir: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    %c = scf.if %has -> (i64) {
      %nb = func.call @neighbor(%st, %f, %dir) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %nb : i64
    } else {
      %nx = func.call @next_window(%st, %cm1) : (!llvm.ptr, i64) -> i64
      scf.yield %nx : i64
    }
    %go = arith.cmpi sge, %c, %c0 : i64
    scf.if %go {
      func.call @set_focus(%st, %cur, %c) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Step (device px) in direction dir: (dx, dy).
  func.func private @step(%st: !llvm.ptr, %dir: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %xl = layout.constant @TH_SP_XL
    %left = layout.constant @DW_LEFT
    %right = layout.constant @DW_RIGHT
    %up = layout.constant @DW_UP
    %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
    %d = arith.muli %xl, %s : i64
    %nd = arith.subi %c0, %d : i64
    %isl = arith.cmpi eq, %dir, %left : i64
    %isr = arith.cmpi eq, %dir, %right : i64
    %isu = arith.cmpi eq, %dir, %up : i64
    %horiz = arith.ori %isl, %isr : i1
    %hx = arith.select %isl, %nd, %d : i64
    %vy = arith.select %isu, %nd, %d : i64
    %dx = arith.select %horiz, %hx, %c0 : i64
    %dy = arith.select %horiz, %c0, %vy : i64
    return %dx, %dy : i64, i64
  }

  func.func private @move_dir(%st: !llvm.ptr, %dir: i64) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %fl = layout.constant @DESK_WF_FLOAT
    %ff = layout.constant @DESK_WF_FULL
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    scf.if %has {
      %full = func.call @has_flag(%st, %f, %ff) : (!llvm.ptr, i64, i64) -> i1
      scf.if %full {
      } else {
        %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
        %flt = func.call @has_flag(%st, %f, %fl) : (!llvm.ptr, i64, i64) -> i1
        scf.if %flt {
          %dx, %dy = func.call @step(%st, %dir) : (!llvm.ptr, i64) -> (i64, i64)
          %fx, %fy, %fw, %fh = func.call @frect(%st, %f) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %nx = arith.addi %fx, %dx : i64
          %ny = arith.addi %fy, %dy : i64
          func.call @set_frect(%st, %f, %nx, %ny, %fw, %fh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          func.call @set_target(%st, %f, %nx, %ny, %fw, %fh, %true) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
        } else {
          %t = func.call @tree(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
          %r = llvm.call @dw_move(%t, %f, %dir) : (!llvm.ptr, i64, i64) -> i64
          %ok = arith.cmpi eq, %r, %c0 : i64
          scf.if %ok {
            func.call @relayout(%st, %cur, %true) : (!llvm.ptr, i64, i1) -> ()
          }
        }
      }
    }
    return
  }

  func.func private @resize_dir(%st: !llvm.ptr, %dir: i64) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %fl = layout.constant @DESK_WF_FLOAT
    %ff = layout.constant @DESK_WF_FULL
    %xl = layout.constant @TH_SP_XL
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    scf.if %has {
      %full = func.call @has_flag(%st, %f, %ff) : (!llvm.ptr, i64, i64) -> i1
      scf.if %full {
      } else {
        %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
        %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
        %d = arith.muli %xl, %s : i64
        %flt = func.call @has_flag(%st, %f, %fl) : (!llvm.ptr, i64, i64) -> i1
        scf.if %flt {
          // The dir edge moves outward: left / up also move the origin.
          %dx, %dy = func.call @step(%st, %dir) : (!llvm.ptr, i64) -> (i64, i64)
          %fx, %fy, %fw, %fh = func.call @frect(%st, %f) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %negx = arith.cmpi slt, %dx, %c0 : i64
          %negy = arith.cmpi slt, %dy, %c0 : i64
          %nx = arith.select %negx, %dx, %c0 : i64
          %ny = arith.select %negy, %dy, %c0 : i64
          %ax = arith.addi %fx, %nx : i64
          %ay = arith.addi %fy, %ny : i64
          %adx = math.absi %dx : i64
          %ady = math.absi %dy : i64
          %aw = arith.addi %fw, %adx : i64
          %ah = arith.addi %fh, %ady : i64
          func.call @set_frect(%st, %f, %ax, %ay, %aw, %ah) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          func.call @set_target(%st, %f, %ax, %ay, %aw, %ah, %true) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
        } else {
          %t = func.call @tree(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
          %r = llvm.call @dw_resize(%t, %f, %dir, %d) : (!llvm.ptr, i64, i64, i64) -> i64
          %ok = arith.cmpi eq, %r, %c0 : i64
          scf.if %ok {
            func.call @relayout(%st, %cur, %true) : (!llvm.ptr, i64, i1) -> ()
          }
        }
      }
    }
    return
  }

  //===-- bindings ----------------------------------------------------------===//

  // Key down (not repeat).
  func.func private @pressed(%ev: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i32
    %v = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %r = arith.cmpi eq, %v, %c1 : i32
    return %r : i1
  }

  // Runs fn(st, arg) under the hub lock (a binding's action).
  func.func private @locked_call(%fn: !llvm.ptr, %arg: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %null : !llvm.ptr
    scf.if %has {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      llvm.call %fn(%st, %arg) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      func.call @unlock(%st) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @act_full(%st: !llvm.ptr, %arg: i64) {
    func.call @toggle_full(%st) : (!llvm.ptr) -> ()
    return
  }
  func.func private @act_float(%st: !llvm.ptr, %arg: i64) {
    func.call @toggle_float(%st) : (!llvm.ptr) -> ()
    return
  }
  func.func private @act_split(%st: !llvm.ptr, %arg: i64) {
    func.call @toggle_split(%st) : (!llvm.ptr) -> ()
    return
  }
  func.func private @act_focus(%st: !llvm.ptr, %dir: i64) {
    func.call @focus_dir(%st, %dir) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @act_move(%st: !llvm.ptr, %dir: i64) {
    func.call @move_dir(%st, %dir) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @act_resize(%st: !llvm.ptr, %dir: i64) {
    func.call @resize_dir(%st, %dir) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @act_ws(%st: !llvm.ptr, %n: i64) {
    func.call @switch_ws(%st, %n) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @act_to_ws(%st: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    scf.if %has {
      func.call @move_to_ws(%st, %f, %n) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  func.func private @act_next(%st: !llvm.ptr, %arg: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    %from = arith.select %has, %f, %cm1 : i64
    %nx = func.call @next_window(%st, %from) : (!llvm.ptr, i64) -> i64
    %go = arith.cmpi sge, %nx, %c0 : i64
    scf.if %go {
      func.call @set_focus(%st, %cur, %nx) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Binding callbacks fn(ctx, ev) -> 1: ctx is the action's argument.
  func.func private @b_launch(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    scf.if %p {
      %app = llvm.mlir.addressof @app_shell : !llvm.ptr
      %r = func.call @desk_app_launch(%app, %c5) : (!llvm.ptr, i64) -> i64
    }
    return %c1 : i64
  }
  func.func private @b_close(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %null : !llvm.ptr
    %go = arith.andi %p, %has : i1
    scf.if %go {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
      %hf = arith.cmpi sge, %f, %c0 : i64
      %fc = arith.select %hf, %f, %c0 : i64
      %w = func.call @win(%st, %fc) : (!llvm.ptr, i64) -> !llvm.ptr
      %wid = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
      %id = arith.select %hf, %wid, %cm1 : i64
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %hf {
        %r = func.call @desk_window_close(%id) : (i64) -> i64
      }
    }
    return %c1 : i64
  }
  func.func private @b_full(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    scf.if %p {
      %fn = work.fn_addr @act_full
      func.call @locked_call(%fn, %c0) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }
  func.func private @b_float(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    scf.if %p {
      %fn = work.fn_addr @act_float
      func.call @locked_call(%fn, %c0) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }
  func.func private @b_split(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    scf.if %p {
      %fn = work.fn_addr @act_split
      func.call @locked_call(%fn, %c0) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }
  func.func private @b_next(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fn = work.fn_addr @act_next
    func.call @locked_call(%fn, %c0) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }
  func.func private @b_focus(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %fn = work.fn_addr @act_focus
    func.call @locked_call(%fn, %a) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }
  func.func private @b_move(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %fn = work.fn_addr @act_move
    func.call @locked_call(%fn, %a) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }
  func.func private @b_resize(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %fn = work.fn_addr @act_resize
    func.call @locked_call(%fn, %a) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }
  func.func private @b_ws(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    scf.if %p {
      %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
      %fn = work.fn_addr @act_ws
      func.call @locked_call(%fn, %a) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }
  func.func private @b_to_ws(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = func.call @pressed(%ev) : (!llvm.ptr) -> i1
    scf.if %p {
      %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
      %fn = work.fn_addr @act_to_ws
      func.call @locked_call(%fn, %a) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }

  // Binds the key named (name, len) with mods to fn(arg): 0 | error.
  func.func private @bind_key(%st: !llvm.ptr, %mods: i64, %name: !llvm.ptr, %len: i64, %fn: !llvm.ptr, %arg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %code = llvm.call @ui_key_lookup(%name, %len) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %code, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %code : i64
    } else {
      %ctx = llvm.inttoptr %arg : i64 to !llvm.ptr
      %b = func.call @desk_hub_bind(%st, %mods, %code, %fn, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %b : i64
    }
    return %r : i64
  }

  // The four arrows with mods to fn(DW_* direction).
  func.func private @bind_arrows(%st: !llvm.ptr, %mods: i64, %fn: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %left = layout.constant @DW_LEFT
    %right = layout.constant @DW_RIGHT
    %up = layout.constant @DW_UP
    %down = layout.constant @DW_DOWN
    %kl = llvm.mlir.addressof @k_left : !llvm.ptr
    %kr = llvm.mlir.addressof @k_right : !llvm.ptr
    %ku = llvm.mlir.addressof @k_up : !llvm.ptr
    %kd = llvm.mlir.addressof @k_down : !llvm.ptr
    %r1 = func.call @bind_key(%st, %mods, %kl, %c4, %fn, %left) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @bind_key(%st, %mods, %kr, %c5, %fn, %right) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @bind_key(%st, %mods, %ku, %c2, %fn, %up) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r4 = func.call @bind_key(%st, %mods, %kd, %c4, %fn, %down) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m1 = arith.minsi %r1, %r2 : i64
    %m2 = arith.minsi %r3, %r4 : i64
    %m = arith.minsi %m1, %m2 : i64
    return %m : i64
  }

  // The digit keys 1..9 with mods to fn(workspace 0..8).
  func.func private @bind_digits(%st: !llvm.ptr, %mods: i64, %fn: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @DESK_WORKSPACES
    %digits = llvm.mlir.addressof @k_digits : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %digits[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = func.call @bind_key(%st, %mods, %p, %c1, %fn, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %m1 = arith.minsi %m, %b : i64
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func @wm_bind_defaults(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %meta = layout.constant @UI_MOD_META
    %shift = layout.constant @UI_MOD_SHIFT
    %ctrl = layout.constant @UI_MOD_CTRL
    %ms = arith.ori %meta, %shift : i64
    %mc = arith.ori %meta, %ctrl : i64
    %kret = llvm.mlir.addressof @k_return : !llvm.ptr
    %kq = llvm.mlir.addressof @k_q : !llvm.ptr
    %kf = llvm.mlir.addressof @k_f : !llvm.ptr
    %kv = llvm.mlir.addressof @k_v : !llvm.ptr
    %kt = llvm.mlir.addressof @k_t : !llvm.ptr
    %ktab = llvm.mlir.addressof @k_tab : !llvm.ptr
    %flaunch = work.fn_addr @b_launch
    %fclose = work.fn_addr @b_close
    %ffull = work.fn_addr @b_full
    %ffloat = work.fn_addr @b_float
    %fsplit = work.fn_addr @b_split
    %fnext = work.fn_addr @b_next
    %ffocus = work.fn_addr @b_focus
    %fmove = work.fn_addr @b_move
    %fresize = work.fn_addr @b_resize
    %fws = work.fn_addr @b_ws
    %ftows = work.fn_addr @b_to_ws
    %r1 = func.call @bind_key(%st, %meta, %kret, %c6, %flaunch, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @bind_key(%st, %meta, %kq, %c1, %fclose, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @bind_key(%st, %meta, %kf, %c1, %ffull, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r4 = func.call @bind_key(%st, %meta, %kv, %c1, %ffloat, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r5 = func.call @bind_key(%st, %meta, %kt, %c1, %fsplit, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r6 = func.call @bind_key(%st, %meta, %ktab, %c3, %fnext, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r7 = func.call @bind_arrows(%st, %meta, %ffocus) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r8 = func.call @bind_arrows(%st, %ms, %fmove) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r9 = func.call @bind_arrows(%st, %mc, %fresize) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r10 = func.call @bind_digits(%st, %meta, %fws) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r11 = func.call @bind_digits(%st, %ms, %ftows) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %m1 = arith.minsi %r1, %r2 : i64
    %m2 = arith.minsi %r3, %r4 : i64
    %m3 = arith.minsi %r5, %r6 : i64
    %m4 = arith.minsi %r7, %r8 : i64
    %m5 = arith.minsi %r9, %r10 : i64
    %m6 = arith.minsi %m1, %m2 : i64
    %m7 = arith.minsi %m3, %m4 : i64
    %m8 = arith.minsi %m5, %r11 : i64
    %m9 = arith.minsi %m6, %m7 : i64
    %m = arith.minsi %m9, %m8 : i64
    %r = arith.minsi %m, %c0 : i64
    return %r : i64
  }

  //===-- window API --------------------------------------------------------===//

  func.func @desk_window_open(%client: !llvm.ptr, %ctx: !llvm.ptr, %app: !llvm.ptr, %title: !llvm.ptr, %tlen: i64, %flags: i64, %pw: i64, %ph: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %z8 = arith.constant 0 : i8
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %n = layout.constant @DESK_WINDOWS
    %idcap = layout.constant @DESK_APP_ID
    %tcap = layout.constant @DESK_TITLE
    %free = layout.constant @DESK_W_FREE
    %pend = layout.constant @DESK_W_PENDING
    %fwin = layout.constant @DESK_WIN_FLOAT
    %fl = layout.constant @DESK_WF_FLOAT
    %ff = layout.constant @DESK_WF_FULL
    %anone = layout.constant @DESK_A_NONE
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %nc = llvm.icmp "eq" %client, %null : !llvm.ptr
    %na = llvm.icmp "eq" %app, %null : !llvm.ptr
    %nt = arith.cmpi slt, %tlen, %c0 : i64
    %b0 = arith.ori %nc, %na : i1
    %b1 = arith.ori %b0, %nt : i1
    cf.cond_br %b1, ^out(%einval : i64), ^args2
  ^args2:
    %sfn = layout.load %client, @desk_client::@size : !llvm.ptr -> !llvm.ptr
    %nofn = llvm.icmp "eq" %sfn, %null : !llvm.ptr
    %alen = func.call @desk_hub_cstr_len(%app, %idcap) : (!llvm.ptr, i64) -> i64
    %e1 = arith.cmpi eq, %alen, %c0 : i64
    %e2 = arith.cmpi sge, %alen, %idcap : i64
    %e12 = arith.ori %e1, %e2 : i1
    %bad = arith.ori %e12, %nofn : i1
    cf.cond_br %bad, ^out(%einval : i64), ^open
  ^open:
    %tl = arith.minsi %tlen, %tcap : i64
    %flt = arith.andi %flags, %fwin : i64
    %isflt = arith.cmpi ne, %flt, %c0 : i64
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = scf.for %i = %c0 to %n step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %s = func.call @state_of(%st, %i) : (!llvm.ptr, i64) -> i64
      %isfree = arith.cmpi eq, %s, %free : i64
      %open = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %isfree, %open : i1
      %nf = arith.select %take, %i, %f : i64
      scf.yield %nf : i64
    }
    %k = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %t = func.call @tree(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %haveslot = arith.cmpi sge, %slot, %c0 : i64
    %ins = scf.if %haveslot -> (i64) {
      %r = scf.if %isflt -> (i64) {
        scf.yield %c0 : i64
      } else {
        %tgt = func.call @split_target(%st, %k) : (!llvm.ptr, i64) -> i64
        %ri = llvm.call @dw_insert(%t, %slot, %tgt, %cm1, %cm1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %ri : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %enospc : i64
    }
    %ok = arith.cmpi eq, %ins, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %gen = layout.load %st, @desktop::@gen : !llvm.ptr -> i64
      %gen1 = arith.addi %gen, %c1 : i64
      layout.store %gen1, %st, @desktop::@gen : i64, !llvm.ptr
      %hi = arith.muli %gen1, %n : i64
      %id = arith.addi %hi, %slot : i64
      %rank = func.call @count_float(%st) : (!llvm.ptr) -> i64
      %wflags = arith.select %isflt, %fl, %c0 : i64
      layout.store %client, %w, @desk_win::@client : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %w, @desk_win::@ctx : !llvm.ptr, !llvm.ptr
      layout.store %null, %w, @desk_win::@surf : !llvm.ptr, !llvm.ptr
      layout.store %id, %w, @desk_win::@id : i64, !llvm.ptr
      layout.store %pend, %w, @desk_win::@state : i64, !llvm.ptr
      // DESK_WIN_CONTENT: opening waits for desk_window_content.
      %cbit = layout.constant @DESK_WIN_CONTENT
      %wait = layout.constant @DESK_WF_WAIT
      %cf = arith.andi %flags, %cbit : i64
      %wantc = arith.cmpi ne, %cf, %c0 : i64
      %wf = arith.select %wantc, %wait, %c0 : i64
      %wflags2 = arith.ori %wflags, %wf : i64
      layout.store %wflags2, %w, @desk_win::@flags : i64, !llvm.ptr
      layout.store %null, %w, @desk_win::@content : !llvm.ptr, !llvm.ptr
      layout.store %c0, %w, @desk_win::@cw : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@ch : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@need : i64, !llvm.ptr
      layout.store %anone, %w, @desk_win::@anim : i64, !llvm.ptr
      layout.store %k, %w, @desk_win::@ws : i64, !llvm.ptr
      layout.store %rank, %w, @desk_win::@rank : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@fseq : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@x : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@y : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@w : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@h : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@sw : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@sh : i64, !llvm.ptr
      layout.store %c0, %w, @desk_win::@ss : i64, !llvm.ptr
      layout.store %alen, %w, @desk_win::@alen : i64, !llvm.ptr
      layout.store %tl, %w, @desk_win::@tlen : i64, !llvm.ptr
      %ad = layout.addr %w, @desk_win::@app[%c0] : !llvm.ptr
      %x1 = llvm.call @memcpy(%ad, %app, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ae = layout.addr %w, @desk_win::@app[%alen] : !llvm.ptr
      llvm.store %z8, %ae : i8, !llvm.ptr
      %td = layout.addr %w, @desk_win::@title[%c0] : !llvm.ptr
      %x2 = llvm.call @memcpy(%td, %title, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      // Floating: the preferred size clamped to the work area, centred.
      %ax, %ay, %aw, %ah = func.call @area(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %hw = arith.divsi %aw, %c2 : i64
      %hh = arith.divsi %ah, %c2 : i64
      %pwok = arith.cmpi sgt, %pw, %c0 : i64
      %phok = arith.cmpi sgt, %ph, %c0 : i64
      %pw1 = arith.select %pwok, %pw, %hw : i64
      %ph1 = arith.select %phok, %ph, %hh : i64
      %fw = arith.minsi %pw1, %aw : i64
      %fh = arith.minsi %ph1, %ah : i64
      %rw = arith.subi %aw, %fw : i64
      %rh = arith.subi %ah, %fh : i64
      %ox = arith.divsi %rw, %c2 : i64
      %oy = arith.divsi %rh, %c2 : i64
      %fx = arith.addi %ax, %ox : i64
      %fy = arith.addi %ay, %oy : i64
      func.call @set_frect(%st, %slot, %fx, %fy, %fw, %fh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      scf.if %isflt {
        func.call @set_target(%st, %slot, %fx, %fy, %fw, %fh, %false) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
      }
      // A new window ends the workspace's fullscreen (it would be hidden).
      %wsp = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %full = layout.load %wsp, @desk_ws::@full : !llvm.ptr -> i64
      %hasfull = arith.cmpi sge, %full, %c0 : i64
      scf.if %hasfull {
        layout.store %cm1, %wsp, @desk_ws::@full : i64, !llvm.ptr
        func.call @set_flag(%st, %full, %ff, %false) : (!llvm.ptr, i64, i64, i1) -> ()
        %oflt = func.call @has_flag(%st, %full, %fl) : (!llvm.ptr, i64, i64) -> i1
        scf.if %oflt {
          %ofx, %ofy, %ofw, %ofh = func.call @frect(%st, %full) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          func.call @set_target(%st, %full, %ofx, %ofy, %ofw, %ofh, %true) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
        }
      }
      func.call @relayout(%st, %k, %true) : (!llvm.ptr, i64, i1) -> ()
      scf.if %hasfull {
        func.call @restyle(%st, %full) : (!llvm.ptr, i64) -> ()
      }
      func.call @set_focus(%st, %k, %slot) : (!llvm.ptr, i64, i64) -> ()
      %evw = layout.constant @DESK_EV_WINDOWS
      func.call @notify(%st, %evw) : (!llvm.ptr, i64) -> ()
      scf.yield %id : i64
    } else {
      scf.yield %ins : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %ok {
      func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%res : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @desk_window_title(%id: i64, %str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %tcap = layout.constant @DESK_TITLE
    %evf = layout.constant @DESK_EV_FOCUS
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %neg = arith.cmpi slt, %len, %c0 : i64
    cf.cond_br %neg, ^out(%einval : i64), ^set
  ^set:
    %tl = arith.minsi %len, %tcap : i64
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %slot, %c0 : i64
    scf.if %ok {
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %td = layout.addr %w, @desk_win::@title[%c0] : !llvm.ptr
      %x = llvm.call @memcpy(%td, %str, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %tl, %w, @desk_win::@tlen : i64, !llvm.ptr
      %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
      %isf = arith.cmpi eq, %f, %slot : i64
      scf.if %isf {
        func.call @notify(%st, %evf) : (!llvm.ptr, i64) -> ()
      }
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %ok {
      func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    }
    %r = arith.select %ok, %c0, %enoent : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_window_content(%id: i64, %layer: !llvm.ptr, %cw: i64, %ch: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %false = arith.constant false
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %wait = layout.constant @DESK_WF_WAIT
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %has = llvm.icmp "ne" %layer, %null : !llvm.ptr
    %cwp = arith.cmpi sgt, %cw, %c0 : i64
    %chp = arith.cmpi sgt, %ch, %c0 : i64
    %sizes = arith.andi %cwp, %chp : i1
    %t = arith.constant true
    %nosize = arith.xori %sizes, %t : i1
    %bad = arith.andi %has, %nosize : i1
    cf.cond_br %bad, ^out(%einval : i64), ^set
  ^set:
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %slot, %c0 : i64
    %sc = arith.select %found, %slot, %c0 : i64
    %lv = func.call @live(%st, %sc) : (!llvm.ptr, i64) -> i1
    %ok = arith.andi %found, %lv : i1
    %r = scf.if %ok -> (i64) {
      %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %old = layout.load %w, @desk_win::@content : !llvm.ptr -> !llvm.ptr
      %hadold = llvm.icmp "ne" %old, %null : !llvm.ptr
      %other = llvm.icmp "ne" %old, %layer : !llvm.ptr
      %drop = arith.andi %hadold, %other : i1
      // A replaced layer goes (-ENOENT: it was not shown).
      scf.if %drop {
        %hr = llvm.call @compositor_layer_hide(%old) : (!llvm.ptr) -> i64
      }
      layout.store %layer, %w, @desk_win::@content : !llvm.ptr, !llvm.ptr
      layout.store %cw, %w, @desk_win::@cw : i64, !llvm.ptr
      layout.store %ch, %w, @desk_win::@ch : i64, !llvm.ptr
      func.call @set_flag(%st, %slot, %wait, %false) : (!llvm.ptr, i64, i64, i1) -> ()
      // An open window's content shows where the window is drawn now.
      %open = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
      %vis = func.call @visible(%st, %slot) : (!llvm.ptr, i64) -> i1
      %ov = arith.andi %open, %vis : i1
      %go = arith.andi %ov, %has : i1
      %x = scf.if %go -> (i64) {
        %shown = func.call @drawn(%st, %slot, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %y = scf.if %shown -> (i64) {
          %dx = func.call @out_at(%out, %c0) : (!llvm.ptr, i64) -> i64
          %dy = func.call @out_at(%out, %c1) : (!llvm.ptr, i64) -> i64
          %dw = func.call @out_at(%out, %c2) : (!llvm.ptr, i64) -> i64
          %dh = func.call @out_at(%out, %c3) : (!llvm.ptr, i64) -> i64
          %dop = func.call @out_at(%out, %c4) : (!llvm.ptr, i64) -> i64
          %rs = func.call @content_show(%st, %slot, %dx, %dy, %dw, %dh, %dop) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          scf.yield %rs : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %enoent : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %ok {
      func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_window_close(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %pm = arith.constant 1000 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %pend = layout.constant @DESK_W_PENDING
    %open = layout.constant @DESK_W_OPEN
    %closing = layout.constant @DESK_W_CLOSING
    %dead = layout.constant @DESK_W_DEAD
    %scale = layout.constant @TH_PM_CLOSE_SCALE
    %ms = layout.constant @TH_MS_WINDOW_CLOSE
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    %hide = layout.constant @COMP_ANIM_HIDE
    %aclose = layout.constant @DESK_A_CLOSE
    %dnone = layout.constant @DESK_DRAG_NONE
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi sge, %slot, %c0 : i64
      %sc = arith.select %has, %slot, %c0 : i64
      %s = func.call @state_of(%st, %sc) : (!llvm.ptr, i64) -> i64
      %isp = arith.cmpi eq, %s, %pend : i64
      %iso = arith.cmpi eq, %s, %open : i64
      %lv = arith.ori %isp, %iso : i1
      %ok = arith.andi %has, %lv : i1
      scf.if %ok {
        %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        %dw = layout.load %st, @desktop::@drag_win : !llvm.ptr -> i64
        %dragged = arith.cmpi eq, %dw, %id : i64
        scf.if %dragged {
          layout.store %dnone, %st, @desktop::@drag : i64, !llvm.ptr
        }
        %x, %y, %ww, %h = func.call @rect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %vis = func.call @visible(%st, %slot) : (!llvm.ptr, i64) -> i1
        func.call @detach(%st, %slot) : (!llvm.ptr, i64) -> ()
        %anim = arith.andi %iso, %vis : i1
        scf.if %anim {
          layout.store %closing, %w, @desk_win::@state : i64, !llvm.ptr
          %cw0 = arith.muli %ww, %scale : i64
          %ch0 = arith.muli %h, %scale : i64
          %cw1 = arith.divsi %cw0, %pm : i64
          %ch1 = arith.divsi %ch0, %pm : i64
          %one = arith.constant 1 : i64
          %cw = arith.maxsi %cw1, %one : i64
          %ch = arith.maxsi %ch1, %one : i64
          %dx = arith.subi %ww, %cw : i64
          %dy = arith.subi %h, %ch : i64
          %hx = arith.divsi %dx, %c2 : i64
          %hy = arith.divsi %dy, %c2 : i64
          %cx = arith.addi %x, %hx : i64
          %cy = arith.addi %y, %hy : i64
          %r = func.call @animate(%st, %slot, %cx, %cy, %cw, %ch, %c0, %ms, %quint, %hide, %aclose) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
          %bad = arith.cmpi slt, %r, %c0 : i64
          scf.if %bad {
            func.call @hide_layers(%st, %slot) : (!llvm.ptr, i64) -> ()
            layout.store %dead, %w, @desk_win::@state : i64, !llvm.ptr
          }
        } else {
          // Opening, or on another workspace (not shown): gone at once.
          scf.if %iso {
            func.call @hide_layers(%st, %slot) : (!llvm.ptr, i64) -> ()
          }
          layout.store %dead, %w, @desk_win::@state : i64, !llvm.ptr
        }
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %ok {
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      }
      %v = arith.select %ok, %c0, %enoent : i64
      scf.yield %v : i64
    }
    return %res : i64
  }

  func.func @desk_window_focus(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi sge, %slot, %c0 : i64
      %sc = arith.select %has, %slot, %c0 : i64
      %lv = func.call @live(%st, %sc) : (!llvm.ptr, i64) -> i1
      %ok = arith.andi %has, %lv : i1
      scf.if %ok {
        %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
        func.call @set_focus(%st, %k, %slot) : (!llvm.ptr, i64, i64) -> ()
        func.call @switch_ws(%st, %k) : (!llvm.ptr, i64) -> ()
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %ok {
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      }
      %v = arith.select %ok, %c0, %enoent : i64
      scf.yield %v : i64
    }
    return %res : i64
  }

  func.func @desk_workspace_switch(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %nws = layout.constant @DESK_WORKSPACES
    %null = llvm.mlir.zero : !llvm.ptr
    %lo = arith.cmpi sge, %k, %c0 : i64
    %hi = arith.cmpi slt, %k, %nws : i64
    %ok = arith.andi %lo, %hi : i1
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %r = scf.if %ok -> (i64) {
        func.call @lock(%st) : (!llvm.ptr) -> ()
        func.call @switch_ws(%st, %k) : (!llvm.ptr, i64) -> ()
        func.call @unlock(%st) : (!llvm.ptr) -> ()
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @desk_app_focus(%id: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %nw = layout.constant @DESK_WINDOWS
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      // The app's open window focused last (largest @fseq).
      %r:2 = scf.for %i = %c0 to %nw step %c1 iter_args(%best = %m1, %bseq = %m1) -> (i64, i64) : i64 {
        %op = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
        %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %al = layout.load %w, @desk_win::@alen : !llvm.ptr -> i64
        %same = arith.cmpi eq, %al, %n : i64
        %chk = arith.andi %op, %same : i1
        %hit = scf.if %chk -> (i1) {
          %ap = layout.addr %w, @desk_win::@app[%c0] : !llvm.ptr
          %d = llvm.call @memcmp(%ap, %id, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %eq = arith.cmpi eq, %d, %z32 : i32
          scf.yield %eq : i1
        } else {
          scf.yield %false : i1
        }
        %fs = layout.load %w, @desk_win::@fseq : !llvm.ptr -> i64
        %later = arith.cmpi sgt, %fs, %bseq : i64
        %take = arith.andi %hit, %later : i1
        %nb = arith.select %take, %i, %best : i64
        %ns = arith.select %take, %fs, %bseq : i64
        scf.yield %nb, %ns : i64, i64
      }
      %found = arith.cmpi sge, %r#0, %c0 : i64
      scf.if %found {
        %w = func.call @win(%st, %r#0) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
        func.call @set_focus(%st, %k, %r#0) : (!llvm.ptr, i64, i64) -> ()
        func.call @switch_ws(%st, %k) : (!llvm.ptr, i64) -> ()
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %found {
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      }
      %v = arith.select %found, %c0, %enoent : i64
      scf.yield %v : i64
    }
    return %res : i64
  }

  func.func @desk_window_workspace(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi sge, %slot, %c0 : i64
      %sc = arith.select %has, %slot, %c0 : i64
      %lv = func.call @live(%st, %sc) : (!llvm.ptr, i64) -> i1
      %ok = arith.andi %has, %lv : i1
      %w = func.call @win(%st, %sc) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %v = arith.select %ok, %k, %enoent : i64
      scf.yield %v : i64
    }
    return %res : i64
  }

  func.func @desk_window_urgent(%id: i64, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %urg = layout.constant @DESK_WF_URGENT
    %evw = layout.constant @DESK_EV_WORKSPACE
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %set = arith.cmpi ne, %on, %c0 : i64
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi sge, %slot, %c0 : i64
      %sc = arith.select %has, %slot, %c0 : i64
      %lv = func.call @live(%st, %sc) : (!llvm.ptr, i64) -> i1
      %ok = arith.andi %has, %lv : i1
      scf.if %ok {
        func.call @set_flag(%st, %slot, %urg, %set) : (!llvm.ptr, i64, i64, i1) -> ()
        func.call @notify(%st, %evw) : (!llvm.ptr, i64) -> ()
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %ok {
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      }
      %v = arith.select %ok, %c0, %enoent : i64
      scf.yield %v : i64
    }
    return %res : i64
  }

  func.func @desk_work_area(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %x, %y, %w, %h = func.call @area(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %p0 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %x, %p0 : i64, !llvm.ptr
      llvm.store %y, %p1 : i64, !llvm.ptr
      llvm.store %w, %p2 : i64, !llvm.ptr
      llvm.store %h, %p3 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @desk_workspaces(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %n = layout.constant @DESK_WINDOWS
    %urg = layout.constant @DESK_WF_URGENT
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
      %m:2 = scf.for %i = %c0 to %n step %c1 iter_args(%occ = %c0, %um = %c0) -> (i64, i64) : i64 {
        %lv = func.call @live(%st, %i) : (!llvm.ptr, i64) -> i1
        %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
        %bit = arith.shli %c1, %k : i64
        %u = func.call @has_flag(%st, %i, %urg) : (!llvm.ptr, i64, i64) -> i1
        %ob = arith.select %lv, %bit, %c0 : i64
        %lu = arith.andi %lv, %u : i1
        %ub = arith.select %lu, %bit, %c0 : i64
        %o1 = arith.ori %occ, %ob : i64
        %u1 = arith.ori %um, %ub : i64
        scf.yield %o1, %u1 : i64, i64
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %p0 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cur, %p0 : i64, !llvm.ptr
      llvm.store %m#0, %p1 : i64, !llvm.ptr
      llvm.store %m#1, %p2 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  // Copies the focused live window's title (what = 0) or app id (1).
  func.func private @focused_text(%buf: !llvm.ptr, %cap: i64, %what: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
      %wsp = func.call @wsr(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
      %has = arith.cmpi sge, %f, %c0 : i64
      %fc = arith.select %has, %f, %c0 : i64
      %lv = func.call @live(%st, %fc) : (!llvm.ptr, i64) -> i1
      %ok = arith.andi %has, %lv : i1
      %n = scf.if %ok -> (i64) {
        %w = func.call @win(%st, %f) : (!llvm.ptr, i64) -> !llvm.ptr
        %istitle = arith.cmpi eq, %what, %c0 : i64
        %tp = layout.addr %w, @desk_win::@title[%c0] : !llvm.ptr
        %ap = layout.addr %w, @desk_win::@app[%c0] : !llvm.ptr
        %tl = layout.load %w, @desk_win::@tlen : !llvm.ptr -> i64
        %al = layout.load %w, @desk_win::@alen : !llvm.ptr -> i64
        %src = llvm.select %istitle, %tp, %ap : i1, !llvm.ptr
        %len = arith.select %istitle, %tl, %al : i64
        %c = arith.maxsi %cap, %c0 : i64
        %m = arith.minsi %len, %c : i64
        %x = llvm.call @memcpy(%buf, %src, %m) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %m : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.yield %n : i64
    }
    return %res : i64
  }

  func.func @desk_focused_title(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @focused_text(%buf, %cap, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @desk_focused_app(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @focused_text(%buf, %cap, %c1) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  //===-- for the hub -------------------------------------------------------===//

  func.func @wm_init(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %nws = layout.constant @DESK_WORKSPACES
    %dnone = layout.constant @DESK_DRAG_NONE
    scf.for %k = %c0 to %nws step %c1 : i64 {
      %t = func.call @tree(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @dw_init(%t, %c0) : (!llvm.ptr, i64) -> ()
      %w = func.call @wsr(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %cm1, %w, @desk_ws::@focus : i64, !llvm.ptr
      layout.store %cm1, %w, @desk_ws::@full : i64, !llvm.ptr
    }
    layout.store %dnone, %st, @desktop::@drag : i64, !llvm.ptr
    layout.store %cm1, %st, @desktop::@drag_win : i64, !llvm.ptr
    return
  }

  // Display change (lock held): every workspace laid out again at once,
  // floating windows kept inside the work area, every open window's size
  // called (the scale may have changed).
  func.func @wm_display(%st: !llvm.ptr, %w: i64, %h: i64, %scale: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %full = arith.constant 255 : i64
    %n = layout.constant @DESK_WINDOWS
    %nws = layout.constant @DESK_WORKSPACES
    %fl = layout.constant @DESK_WF_FLOAT
    %ff = layout.constant @DESK_WF_FULL
    %nsize = layout.constant @DESK_N_SIZE
    layout.store %w, %st, @desktop::@dw : i64, !llvm.ptr
    layout.store %h, %st, @desktop::@dh : i64, !llvm.ptr
    layout.store %scale, %st, @desktop::@scale : i64, !llvm.ptr
    %ax, %ay, %aw, %ah = func.call @area(%st) : (!llvm.ptr) -> (i64, i64, i64, i64)
    scf.for %k = %c0 to %nws step %c1 : i64 {
      func.call @relayout(%st, %k, %false) : (!llvm.ptr, i64, i1) -> ()
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %lv = func.call @live(%st, %i) : (!llvm.ptr, i64) -> i1
      %flt = func.call @has_flag(%st, %i, %fl) : (!llvm.ptr, i64, i64) -> i1
      %isfull = func.call @has_flag(%st, %i, %ff) : (!llvm.ptr, i64, i64) -> i1
      %a = arith.andi %lv, %flt : i1
      scf.if %a {
        %fx, %fy, %fw, %fh = func.call @frect(%st, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %nw = arith.minsi %fw, %aw : i64
        %nh = arith.minsi %fh, %ah : i64
        %xr = arith.addi %ax, %aw : i64
        %yr = arith.addi %ay, %ah : i64
        %xmax = arith.subi %xr, %nw : i64
        %ymax = arith.subi %yr, %nh : i64
        %x0 = arith.minsi %fx, %xmax : i64
        %y0 = arith.minsi %fy, %ymax : i64
        %nx = arith.maxsi %x0, %ax : i64
        %ny = arith.maxsi %y0, %ay : i64
        func.call @set_frect(%st, %i, %nx, %ny, %nw, %nh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
        scf.if %isfull {
        } else {
          func.call @set_target(%st, %i, %nx, %ny, %nw, %nh, %false) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
        }
      }
      %open = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
      scf.if %open {
        func.call @add_need(%st, %i, %nsize) : (!llvm.ptr, i64, i64) -> ()
        %vis = func.call @visible(%st, %i) : (!llvm.ptr, i64) -> i1
        scf.if %vis {
          %x, %y, %ww, %hh = func.call @rect(%st, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %r = func.call @show(%st, %i, %x, %y, %ww, %hh, %full) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        }
      }
    }
    return
  }

  // Scheme change (lock held): every open window's scheme is called.
  func.func @wm_scheme(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @DESK_WINDOWS
    %nsch = layout.constant @DESK_N_SCHEME
    scf.for %i = %c0 to %n step %c1 : i64 {
      %open = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
      scf.if %open {
        func.call @add_need(%st, %i, %nsch) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // The topmost open window of the current workspace at (x, y): its
  // handle (-1: none) and z into zout.
  func.func @wm_window_at(%st: !llvm.ptr, %x: i64, %y: i64, %zout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %lowest = arith.constant -9223372036854775808 : i64
    %n = layout.constant @DESK_WINDOWS
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%b = %cm1, %bz = %lowest) -> (i64, i64) : i64 {
      %open = func.call @is_open(%st, %i) : (!llvm.ptr, i64) -> i1
      %vis = func.call @visible(%st, %i) : (!llvm.ptr, i64) -> i1
      %wx, %wy, %ww, %wh = func.call @rect(%st, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %dx = arith.subi %x, %wx : i64
      %dy = arith.subi %y, %wy : i64
      %i0 = arith.cmpi sge, %dx, %c0 : i64
      %i1 = arith.cmpi slt, %dx, %ww : i64
      %i2 = arith.cmpi sge, %dy, %c0 : i64
      %i3 = arith.cmpi slt, %dy, %wh : i64
      %ix = arith.andi %i0, %i1 : i1
      %iy = arith.andi %i2, %i3 : i1
      %in = arith.andi %ix, %iy : i1
      %z = func.call @z_of(%st, %i) : (!llvm.ptr, i64) -> i64
      %above = arith.cmpi sgt, %z, %bz : i64
      %a = arith.andi %open, %vis : i1
      %b2 = arith.andi %in, %above : i1
      %take = arith.andi %a, %b2 : i1
      %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %id = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
      %nb = arith.select %take, %id, %b : i64
      %nz = arith.select %take, %z, %bz : i64
      scf.yield %nb, %nz : i64, i64
    }
    llvm.store %r#1, %zout : i64, !llvm.ptr
    return %r#0 : i64
  }

  // out = {client, ctx, x, y} of open window id: whether it is.
  func.func @wm_win_ops(%st: !llvm.ptr, %id: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    %r = scf.if %has -> (i1) {
      %open = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
      scf.if %open {
        %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        %cl = layout.load %w, @desk_win::@client : !llvm.ptr -> !llvm.ptr
        %cx = layout.load %w, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
        %x = layout.load %w, @desk_win::@x : !llvm.ptr -> i64
        %y = layout.load %w, @desk_win::@y : !llvm.ptr -> i64
        %p0 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %cl, %p0 : !llvm.ptr, !llvm.ptr
        llvm.store %cx, %p1 : !llvm.ptr, !llvm.ptr
        llvm.store %x, %p2 : i64, !llvm.ptr
        llvm.store %y, %p3 : i64, !llvm.ptr
      }
      scf.yield %open : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // The focused open window: its handle (-1: none), out as wm_win_ops.
  func.func @wm_focused(%st: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %f, %c0 : i64
    %r = scf.if %has -> (i64) {
      %w = func.call @win(%st, %f) : (!llvm.ptr, i64) -> !llvm.ptr
      %id = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
      %ok = func.call @wm_win_ops(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %id : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // A press on window id: focus (and raise).
  func.func @wm_click(%st: !llvm.ptr, %id: i64) {
    %c0 = arith.constant 0 : i64
    %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    scf.if %has {
      %open = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
      scf.if %open {
        %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.load %w, @desk_win::@ws : !llvm.ptr -> i64
        func.call @set_focus(%st, %k, %slot) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // A Super press of button code at (x, y) on window id: moves (left) or
  // resizes (right) a floating window; otherwise the press and its drag
  // are only swallowed.
  func.func @wm_drag_begin(%st: !llvm.ptr, %id: i64, %code: i64, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %btnm = layout.constant @BTN_MOUSE
    %fl = layout.constant @DESK_WF_FLOAT
    %ff = layout.constant @DESK_WF_FULL
    %move = layout.constant @DESK_DRAG_MOVE
    %resize = layout.constant @DESK_DRAG_RESIZE
    %hold = layout.constant @DESK_DRAG_HOLD
    %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    %sc = arith.select %has, %slot, %c0 : i64
    %open = func.call @is_open(%st, %sc) : (!llvm.ptr, i64) -> i1
    %flt = func.call @has_flag(%st, %sc, %fl) : (!llvm.ptr, i64, i64) -> i1
    %full = func.call @has_flag(%st, %sc, %ff) : (!llvm.ptr, i64, i64) -> i1
    %true = arith.constant true
    %nfull = arith.xori %full, %true : i1
    %a0 = arith.andi %has, %open : i1
    %a1 = arith.andi %flt, %nfull : i1
    %can = arith.andi %a0, %a1 : i1
    %rbtn = arith.addi %btnm, %c1 : i64
    %isl = arith.cmpi eq, %code, %btnm : i64
    %isr = arith.cmpi eq, %code, %rbtn : i64
    %m0 = arith.select %isr, %resize, %hold : i64
    %m1 = arith.select %isl, %move, %m0 : i64
    %mode = arith.select %can, %m1, %hold : i64
    %x0, %y0, %w0, %h0 = func.call @rect(%st, %sc) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    layout.store %mode, %st, @desktop::@drag : i64, !llvm.ptr
    layout.store %id, %st, @desktop::@drag_win : i64, !llvm.ptr
    layout.store %x, %st, @desktop::@drag_px : i64, !llvm.ptr
    layout.store %y, %st, @desktop::@drag_py : i64, !llvm.ptr
    layout.store %x0, %st, @desktop::@drag_x : i64, !llvm.ptr
    layout.store %y0, %st, @desktop::@drag_y : i64, !llvm.ptr
    layout.store %w0, %st, @desktop::@drag_w : i64, !llvm.ptr
    layout.store %h0, %st, @desktop::@drag_h : i64, !llvm.ptr
    return
  }

  // The pointer at (x, y) during a drag: the window's rect follows at once.
  func.func @wm_drag_motion(%st: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %full = arith.constant 255 : i64
    %move = layout.constant @DESK_DRAG_MOVE
    %resize = layout.constant @DESK_DRAG_RESIZE
    %minl = layout.constant @DESK_FLOAT_MIN
    %mode = layout.load %st, @desktop::@drag : !llvm.ptr -> i64
    %ism = arith.cmpi eq, %mode, %move : i64
    %isr = arith.cmpi eq, %mode, %resize : i64
    %act = arith.ori %ism, %isr : i1
    scf.if %act {
      %id = layout.load %st, @desktop::@drag_win : !llvm.ptr -> i64
      %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi sge, %slot, %c0 : i64
      scf.if %has {
        %open = func.call @is_open(%st, %slot) : (!llvm.ptr, i64) -> i1
        scf.if %open {
          %px = layout.load %st, @desktop::@drag_px : !llvm.ptr -> i64
          %py = layout.load %st, @desktop::@drag_py : !llvm.ptr -> i64
          %x0 = layout.load %st, @desktop::@drag_x : !llvm.ptr -> i64
          %y0 = layout.load %st, @desktop::@drag_y : !llvm.ptr -> i64
          %w0 = layout.load %st, @desktop::@drag_w : !llvm.ptr -> i64
          %h0 = layout.load %st, @desktop::@drag_h : !llvm.ptr -> i64
          %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
          %min = arith.muli %minl, %s : i64
          %dx = arith.subi %x, %px : i64
          %dy = arith.subi %y, %py : i64
          %mx = arith.addi %x0, %dx : i64
          %my = arith.addi %y0, %dy : i64
          %rw0 = arith.addi %w0, %dx : i64
          %rh0 = arith.addi %h0, %dy : i64
          %rw = arith.maxsi %rw0, %min : i64
          %rh = arith.maxsi %rh0, %min : i64
          %nx = arith.select %ism, %mx, %x0 : i64
          %ny = arith.select %ism, %my, %y0 : i64
          %nw = arith.select %isr, %rw, %w0 : i64
          %nh = arith.select %isr, %rh, %h0 : i64
          func.call @set_frect(%st, %slot, %nx, %ny, %nw, %nh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          %w = func.call @win(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %nx, %w, @desk_win::@x : i64, !llvm.ptr
          layout.store %ny, %w, @desk_win::@y : i64, !llvm.ptr
          layout.store %nw, %w, @desk_win::@w : i64, !llvm.ptr
          layout.store %nh, %w, @desk_win::@h : i64, !llvm.ptr
          %r = func.call @show(%st, %slot, %nx, %ny, %nw, %nh, %full) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        }
      }
    }
    return
  }

  // Ends a drag: a resized window's size is called once.
  func.func @wm_drag_end(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %resize = layout.constant @DESK_DRAG_RESIZE
    %dnone = layout.constant @DESK_DRAG_NONE
    %nsize = layout.constant @DESK_N_SIZE
    %mode = layout.load %st, @desktop::@drag : !llvm.ptr -> i64
    %isr = arith.cmpi eq, %mode, %resize : i64
    scf.if %isr {
      %id = layout.load %st, @desktop::@drag_win : !llvm.ptr -> i64
      %slot = func.call @slot_of(%st, %id) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi sge, %slot, %c0 : i64
      scf.if %has {
        func.call @add_need(%st, %slot, %nsize) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    layout.store %dnone, %st, @desktop::@drag : i64, !llvm.ptr
    layout.store %cm1, %st, @desktop::@drag_win : i64, !llvm.ptr
    return
  }

  // rec's @running and @focused for the app whose id is (id, n).
  func.func @wm_app_counts(%st: !llvm.ptr, %id: !llvm.ptr, %n: i64, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %nw = layout.constant @DESK_WINDOWS
    %cur = layout.load %st, @desktop::@cur : !llvm.ptr -> i64
    %wsp = func.call @wsr(%st, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
    %foc = layout.load %wsp, @desk_ws::@focus : !llvm.ptr -> i64
    %r:2 = scf.for %i = %c0 to %nw step %c1 iter_args(%run = %c0, %fo = %c0) -> (i64, i64) : i64 {
      %lv = func.call @live(%st, %i) : (!llvm.ptr, i64) -> i1
      %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = layout.load %w, @desk_win::@alen : !llvm.ptr -> i64
      %same = arith.cmpi eq, %al, %n : i64
      %chk = arith.andi %lv, %same : i1
      %hit = scf.if %chk -> (i1) {
        %ap = layout.addr %w, @desk_win::@app[%c0] : !llvm.ptr
        %d = llvm.call @memcmp(%ap, %id, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z32 : i32
        scf.yield %eq : i1
      } else {
        scf.yield %false : i1
      }
      %one = arith.extui %hit : i1 to i64
      %run1 = arith.addi %run, %one : i64
      %isf = arith.cmpi eq, %i, %foc : i64
      %hf = arith.andi %hit, %isf : i1
      %fo1 = arith.select %hf, %c1, %fo : i64
      scf.yield %run1, %fo1 : i64, i64
    }
    layout.store %r#0, %rec, @desk_app::@running : i64, !llvm.ptr
    layout.store %r#1, %rec, @desk_app::@focused : i64, !llvm.ptr
    return
  }

  //===-- client callbacks (hub task) ---------------------------------------===//

  func.func private @log_app(%m: !llvm.ptr, %w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %ap = layout.addr %w, @desk_win::@app[%c0] : !llvm.ptr
    llvm.call @puts(%ap) : (!llvm.ptr) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // First slot in state s (and, when bits != 0, with a need bit of bits),
  // or -1 (lock held).
  func.func private @find_work(%st: !llvm.ptr, %s: i64, %bits: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_WINDOWS
    %anyb = arith.cmpi eq, %bits, %c0 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %w = func.call @win(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ws = layout.load %w, @desk_win::@state : !llvm.ptr -> i64
      %nd = layout.load %w, @desk_win::@need : !llvm.ptr -> i64
      %b = arith.andi %nd, %bits : i64
      %hasb = arith.cmpi ne, %b, %c0 : i64
      %needok = arith.ori %anyb, %hasb : i1
      %ins = arith.cmpi eq, %ws, %s : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %a = arith.andi %ins, %needok : i1
      %take = arith.andi %a, %none : i1
      %nf = arith.select %take, %i, %f : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  // First pending slot not waiting for its content, or -1 (lock held).
  func.func private @find_opening(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_WINDOWS
    %pend = layout.constant @DESK_W_PENDING
    %wait = layout.constant @DESK_WF_WAIT
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %s = func.call @state_of(%st, %i) : (!llvm.ptr, i64) -> i64
      %isp = arith.cmpi eq, %s, %pend : i64
      %waits = func.call @has_flag(%st, %i, %wait) : (!llvm.ptr, i64, i64) -> i1
      %t = arith.constant true
      %ready = arith.xori %waits, %t : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %a = arith.andi %isp, %ready : i1
      %take = arith.andi %a, %none : i1
      %nf = arith.select %take, %i, %f : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  // Opens a pending window: size at its rect, then the open motion.
  func.func private @open_job(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %pm = arith.constant 1000 : i64
    %full = arith.constant 255 : i64
    %pend = layout.constant @DESK_W_PENDING
    %open = layout.constant @DESK_W_OPEN
    %dead = layout.constant @DESK_W_DEAD
    %nsize = layout.constant @DESK_N_SIZE
    %oscale = layout.constant @TH_PM_OPEN_SCALE
    %ms = layout.constant @TH_MS_WINDOW_OPEN
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    %aopen = layout.constant @DESK_A_OPEN
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @find_opening(%st) : (!llvm.ptr) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    %sc = arith.select %has, %slot, %c0 : i64
    %w = func.call @win(%st, %sc) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = layout.load %w, @desk_win::@client : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %w, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
    %id = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
    %x, %y, %ww, %h = func.call @rect(%st, %sc) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %has {
      %sfn = layout.load %cl, @desk_client::@size : !llvm.ptr -> !llvm.ptr
      %surf = llvm.call %sfn(%ctx, %ww, %h, %s) : !llvm.ptr, (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %wid = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
      %ws = layout.load %w, @desk_win::@state : !llvm.ptr -> i64
      %same = arith.cmpi eq, %wid, %id : i64
      %still = arith.cmpi eq, %ws, %pend : i64
      %valid = arith.andi %same, %still : i1
      scf.if %valid {
        %nosurf = llvm.icmp "eq" %surf, %null : !llvm.ptr
        scf.if %nosurf {
          %m = llvm.mlir.addressof @msg_open : !llvm.ptr
          func.call @log_app(%m, %w) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @detach(%st, %slot) : (!llvm.ptr, i64) -> ()
          layout.store %dead, %w, @desk_win::@state : i64, !llvm.ptr
        } else {
          layout.store %surf, %w, @desk_win::@surf : !llvm.ptr, !llvm.ptr
          layout.store %ww, %w, @desk_win::@sw : i64, !llvm.ptr
          layout.store %h, %w, @desk_win::@sh : i64, !llvm.ptr
          layout.store %s, %w, @desk_win::@ss : i64, !llvm.ptr
          layout.store %open, %w, @desk_win::@state : i64, !llvm.ptr
          // The layout or the scale changed while size ran.
          %tx, %ty, %tw, %th = func.call @rect(%st, %slot) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %s2 = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
          %d1 = arith.cmpi ne, %tw, %ww : i64
          %d2 = arith.cmpi ne, %th, %h : i64
          %d3 = arith.cmpi ne, %s2, %s : i64
          %d12 = arith.ori %d1, %d2 : i1
          %moved = arith.ori %d12, %d3 : i1
          scf.if %moved {
            func.call @add_need(%st, %slot, %nsize) : (!llvm.ptr, i64, i64) -> ()
          }
          %vis = func.call @visible(%st, %slot) : (!llvm.ptr, i64) -> i1
          scf.if %vis {
            %w0a = arith.muli %tw, %oscale : i64
            %h0a = arith.muli %th, %oscale : i64
            %w0b = arith.divsi %w0a, %pm : i64
            %h0b = arith.divsi %h0a, %pm : i64
            %one = arith.constant 1 : i64
            %w0 = arith.maxsi %w0b, %one : i64
            %h0 = arith.maxsi %h0b, %one : i64
            %dx = arith.subi %tw, %w0 : i64
            %dy = arith.subi %th, %h0 : i64
            %hx = arith.divsi %dx, %c2 : i64
            %hy = arith.divsi %dy, %c2 : i64
            %x0 = arith.addi %tx, %hx : i64
            %y0 = arith.addi %ty, %hy : i64
            %r = func.call @show(%st, %slot, %x0, %y0, %w0, %h0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
            %bad = arith.cmpi slt, %r, %c0 : i64
            scf.if %bad {
              // show may have shown the window's layer before its content
              // layer failed: nothing stays shown for a dead window.
              func.call @hide_layers(%st, %slot) : (!llvm.ptr, i64) -> ()
              %m = llvm.mlir.addressof @msg_open : !llvm.ptr
              func.call @log_app(%m, %w) : (!llvm.ptr, !llvm.ptr) -> ()
              func.call @detach(%st, %slot) : (!llvm.ptr, i64) -> ()
              layout.store %dead, %w, @desk_win::@state : i64, !llvm.ptr
            } else {
              %ar = func.call @animate(%st, %slot, %tx, %ty, %tw, %th, %full, %ms, %quint, %c0, %aopen) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
            }
          }
        }
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
    }
    return %has : i1
  }

  // Calls size for a window whose layout change landed.
  func.func private @size_job(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %false = arith.constant false
    %open = layout.constant @DESK_W_OPEN
    %nsize = layout.constant @DESK_N_SIZE
    %logged = layout.constant @DESK_WF_LOGGED
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @find_work(%st, %open, %nsize) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    %sc = arith.select %has, %slot, %c0 : i64
    %w = func.call @win(%st, %sc) : (!llvm.ptr, i64) -> !llvm.ptr
    %nd = layout.load %w, @desk_win::@need : !llvm.ptr -> i64
    %nn = arith.xori %nsize, %cm1 : i64
    %nd1 = arith.andi %nd, %nn : i64
    %ndv = arith.select %has, %nd1, %nd : i64
    layout.store %ndv, %w, @desk_win::@need : i64, !llvm.ptr
    %x, %y, %ww, %h = func.call @rect(%st, %sc) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
    %sw = layout.load %w, @desk_win::@sw : !llvm.ptr -> i64
    %sh = layout.load %w, @desk_win::@sh : !llvm.ptr -> i64
    %ss = layout.load %w, @desk_win::@ss : !llvm.ptr -> i64
    %e1 = arith.cmpi eq, %ww, %sw : i64
    %e2 = arith.cmpi eq, %h, %sh : i64
    %e3 = arith.cmpi eq, %s, %ss : i64
    %e12 = arith.andi %e1, %e2 : i1
    %same = arith.andi %e12, %e3 : i1
    %differs = arith.xori %same, %true : i1
    %call = arith.andi %has, %differs : i1
    %cl = layout.load %w, @desk_win::@client : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %w, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
    %id = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
    %old = layout.load %w, @desk_win::@surf : !llvm.ptr -> !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %call {
      %sfn = layout.load %cl, @desk_client::@size : !llvm.ptr -> !llvm.ptr
      %surf = llvm.call %sfn(%ctx, %ww, %h, %s) : !llvm.ptr, (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %wid = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
      %ws = layout.load %w, @desk_win::@state : !llvm.ptr -> i64
      %m1 = arith.cmpi eq, %wid, %id : i64
      %m2 = arith.cmpi eq, %ws, %open : i64
      %valid = arith.andi %m1, %m2 : i1
      scf.if %valid {
        %nosurf = llvm.icmp "eq" %surf, %null : !llvm.ptr
        %new = llvm.icmp "ne" %surf, %old : !llvm.ptr
        %stored = scf.if %nosurf -> (i1) {
          scf.yield %false : i1
        } else {
          %r = scf.if %new -> (i64) {
            %sr = llvm.call @compositor_layer_swap(%old, %surf) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %sr : i64
          } else {
            scf.yield %c0 : i64
          }
          %ok0 = arith.cmpi eq, %r, %c0 : i64
          %ok1 = arith.cmpi eq, %r, %enoent : i64
          %ok = arith.ori %ok0, %ok1 : i1
          scf.if %ok {
            layout.store %surf, %w, @desk_win::@surf : !llvm.ptr, !llvm.ptr
            layout.store %ww, %w, @desk_win::@sw : i64, !llvm.ptr
            layout.store %h, %w, @desk_win::@sh : i64, !llvm.ptr
            layout.store %s, %w, @desk_win::@ss : i64, !llvm.ptr
          }
          scf.yield %ok : i1
        }
        scf.if %stored {
        } else {
          %lg = func.call @has_flag(%st, %slot, %logged) : (!llvm.ptr, i64, i64) -> i1
          scf.if %lg {
          } else {
            func.call @set_flag(%st, %slot, %logged, %true) : (!llvm.ptr, i64, i64, i1) -> ()
            %m = llvm.mlir.addressof @msg_size : !llvm.ptr
            func.call @log_app(%m, %w) : (!llvm.ptr, !llvm.ptr) -> ()
          }
        }
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
    }
    return %has : i1
  }

  // Calls close for a window whose close landed and frees its slot.
  func.func private @close_job(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %dead = layout.constant @DESK_W_DEAD
    %free = layout.constant @DESK_W_FREE
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @find_work(%st, %dead, %c0) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    %sc = arith.select %has, %slot, %c0 : i64
    %w = func.call @win(%st, %sc) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = layout.load %w, @desk_win::@client : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %w, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
    %id = layout.load %w, @desk_win::@id : !llvm.ptr -> i64
    scf.if %has {
      layout.store %free, %w, @desk_win::@state : i64, !llvm.ptr
      layout.store %null, %w, @desk_win::@surf : !llvm.ptr, !llvm.ptr
      layout.store %null, %w, @desk_win::@content : !llvm.ptr, !llvm.ptr
      layout.store %c0, %w, @desk_win::@need : i64, !llvm.ptr
      %told = layout.load %st, @desktop::@told : !llvm.ptr -> i64
      %was = arith.cmpi eq, %told, %id : i64
      scf.if %was {
        layout.store %cm1, %st, @desktop::@told : i64, !llvm.ptr
      }
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %has {
      %fn = layout.load %cl, @desk_client::@close : !llvm.ptr -> !llvm.ptr
      %hf = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.if %hf {
        llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
      }
    }
    return %has : i1
  }

  // Calls scheme for a window after a theme switch.
  func.func private @scheme_job(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %open = layout.constant @DESK_W_OPEN
    %nsch = layout.constant @DESK_N_SCHEME
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @find_work(%st, %open, %nsch) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi sge, %slot, %c0 : i64
    %sc = arith.select %has, %slot, %c0 : i64
    %w = func.call @win(%st, %sc) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = layout.load %w, @desk_win::@client : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %w, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
    scf.if %has {
      %nd = layout.load %w, @desk_win::@need : !llvm.ptr -> i64
      %nn = arith.xori %nsch, %cm1 : i64
      %nd1 = arith.andi %nd, %nn : i64
      layout.store %nd1, %w, @desk_win::@need : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %has {
      %fn = layout.load %cl, @desk_client::@scheme : !llvm.ptr -> !llvm.ptr
      %hf = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.if %hf {
        %s = func.call @theme_scheme() : () -> i64
        llvm.call %fn(%ctx, %s) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      }
    }
    return %has : i1
  }

  // Tells the clients a focus change: focus(0) to the window told last,
  // focus(1) to the focused one.
  func.func private @focus_job(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %open = layout.constant @DESK_W_OPEN
    %closing = layout.constant @DESK_W_CLOSING
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %f = func.call @focused_open(%st) : (!llvm.ptr) -> i64
    %hasf = arith.cmpi sge, %f, %c0 : i64
    %fc = arith.select %hasf, %f, %c0 : i64
    %fw = func.call @win(%st, %fc) : (!llvm.ptr, i64) -> !llvm.ptr
    %fid0 = layout.load %fw, @desk_win::@id : !llvm.ptr -> i64
    %fid = arith.select %hasf, %fid0, %cm1 : i64
    %told = layout.load %st, @desktop::@told : !llvm.ptr -> i64
    %changed = arith.cmpi ne, %told, %fid : i64
    %oslot = func.call @slot_of(%st, %told) : (!llvm.ptr, i64) -> i64
    %hasold = arith.cmpi sge, %oslot, %c0 : i64
    %oc = arith.select %hasold, %oslot, %c0 : i64
    %ow = func.call @win(%st, %oc) : (!llvm.ptr, i64) -> !llvm.ptr
    %os = layout.load %ow, @desk_win::@state : !llvm.ptr -> i64
    %oo = arith.cmpi eq, %os, %open : i64
    %ocl = arith.cmpi eq, %os, %closing : i64
    %oalive = arith.ori %oo, %ocl : i1
    %tellold0 = arith.andi %changed, %hasold : i1
    %tellold = arith.andi %tellold0, %oalive : i1
    %oclient = layout.load %ow, @desk_win::@client : !llvm.ptr -> !llvm.ptr
    %octx = layout.load %ow, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
    %nclient = layout.load %fw, @desk_win::@client : !llvm.ptr -> !llvm.ptr
    %nctx = layout.load %fw, @desk_win::@ctx : !llvm.ptr -> !llvm.ptr
    %tellnew = arith.andi %changed, %hasf : i1
    scf.if %changed {
      layout.store %fid, %st, @desktop::@told : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %tellold {
      %fn = layout.load %oclient, @desk_client::@focus : !llvm.ptr -> !llvm.ptr
      %hf = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.if %hf {
        llvm.call %fn(%octx, %c0) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      }
    }
    scf.if %tellnew {
      %fn = layout.load %nclient, @desk_client::@focus : !llvm.ptr -> !llvm.ptr
      %hf = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.if %hf {
        llvm.call %fn(%nctx, %c1) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      }
    }
    return %changed : i1
  }

  // One callback the hub task owes, if any: whether one ran.
  func.func private @job(%st: !llvm.ptr) -> i1 {
    %true = arith.constant true
    %a = func.call @open_job(%st) : (!llvm.ptr) -> i1
    %r = scf.if %a -> (i1) {
      scf.yield %true : i1
    } else {
      %b = func.call @close_job(%st) : (!llvm.ptr) -> i1
      %rb = scf.if %b -> (i1) {
        scf.yield %true : i1
      } else {
        %c = func.call @size_job(%st) : (!llvm.ptr) -> i1
        %rc = scf.if %c -> (i1) {
          scf.yield %true : i1
        } else {
          %d = func.call @scheme_job(%st) : (!llvm.ptr) -> i1
          %rd = scf.if %d -> (i1) {
            scf.yield %true : i1
          } else {
            %e = func.call @focus_job(%st) : (!llvm.ptr) -> i1
            scf.yield %e : i1
          }
          scf.yield %rd : i1
        }
        scf.yield %rc : i1
      }
      scf.yield %rb : i1
    }
    return %r : i1
  }

  // Runs every callback owed (hub task, lock not held).
  func.func @wm_drain(%st: !llvm.ptr) {
    %true = arith.constant true
    scf.while (%more = %true) : (i1) -> () {
      scf.condition(%more)
    } do {
      %d = func.call @job(%st) : (!llvm.ptr) -> i1
      scf.yield %d : i1
    }
    return
  }
}
