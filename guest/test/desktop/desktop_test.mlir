// The desktop hub and window manager (desktop/desktop.mlir, wm.mlir) with
// the real compositor on virtio-gpu (verify case `desktop`; the tests skip
// without a GPU).  The first test starts the compositor and the desktop
// (or finds them running: -EBUSY); they share the hub, run in name order
// and each closes its windows.
//
// Clients: six records of an in-test client whose size callback builds a
// scene of the given size (a background colour of its own, a dark
// rectangle, its label digit in TH_PX_DISPLAY SemiBold), makes a producer
// surface of it and commits it; the callbacks count their calls and keep
// what they were given (focus, key codes, pointer events with their
// window-relative position, enter / leave, scheme, close).  A record
// whose fail word is set returns null from size.  A window is settled
// when its client's newest surface is shown, not animating, at opacity
// 255 and at the size size was last called with: the layout change
// landed and size ran once for it.  Waits poll every 5 ms for at most 3 s.
// Input enters through the UI layer's producer functions (io/ui.mlir
// ui_key, ui_button, ui_pointer_abs) as a device would, so it takes the
// hub's real routing; keys are named (ui_key_lookup).
//
// test_desktop_windows: open / reflow / close with exact dwindle rects
// (one window: the work area inset by TH_GAP_OUT; two: halves with
// TH_GAP_IN between), size called once per landed change, the new window
// focused (focus callbacks), titles and app ids, urgency, focus by
// handle, focus handed to the remaining window on close, close called
// once, errors (-EINVAL, -ENOENT), a client whose size fails at open is
// closed, the listener's DESK_EV_WINDOWS / _FOCUS bits.
// test_desktop_bindings: Super + Return launches the app "shell" (the
// real shell window, desktop/shellwin.mlir: a window of app "shell"
// opens focused; closed again), the in-test app "hubtest" counts its
// window running and focused (desk_apps), an unbound key and its text reach the focused window while a consumed
// binding's key and text do not, Super + Left focuses the left window,
// Super + F fullscreen covers the display and back, Super + V floats the
// window in place and the other one takes the work area, Super + 2 slides
// workspace 0 out (its layers hidden) and Super + 1 back,
// Super + Shift + 2 moves the window to workspace 1 and follows it,
// Super + Q closes the focused window.
// test_desktop_content: a window opened with DESK_WIN_CONTENT waits (no
// size call) until desk_window_content attaches an image layer of size
// 8000 x 4000 (render/compositor.mlir image layers; argument errors
// -EINVAL / -ENOENT first); then it opens over the work area with the
// content layer settled at the largest 2 : 1 rect inside the window less
// its border, centred, at opacity 255; a new image is accepted, and
// content of 16 x 8 (fitting) is drawn at that size, centred, never
// enlarged; closing the window hides the content layer with it.
// test_desktop_pointer: a chrome region above the bar gets enter, leave,
// motion and buttons in region coordinates, the window under the pointer
// enter / leave and buttons in window coordinates, a click focuses, a
// Super press on a tiled window is swallowed, a grab takes keys and the
// pointer (display coordinates) while a DESK_BIND_ALWAYS binding still
// fires, desk_lock takes a grab away (the grabber's focus(0)) and holds
// the locker's grab (another desk_grab, desk_lock or desk_ungrab of it is
// -EBUSY until desk_unlock), the scheme switch reaches windows,
// regions and listeners,
// Super + drag moves a floating window and Super + right-drag resizes it
// (size called once at the new size).
// test_desktop_float_ranks: a floating window moved to another workspace
// (Super + Shift + 2) while ranked below that workspace's floating
// windows goes on top of them and leaves their order (a click where two
// of them overlap reaches the one raised last).
// test_desktop_input (case desktop's host helper, tools/desktop_input.py,
// drives QEMU's virtio keyboard and tablet over QMP on "DESKTOP KEYS
// <combo>" and "DESKTOP CLICK x y w h"): a tablet click focuses the
// window under it, Super + 2 / Super + 1 switch workspaces, Super +
// Return opens the shell window (app "shell", focused), Super + Q closes
// it; then two
// windows are reported ("desktop: presented WxH sha256 <hex>"), "desktop:
// held" is printed and the frame held 3 s for the screendump check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_steal_max_since(!llvm.ptr) -> i64
  llvm.func @kvm_unstolen_ns(!llvm.ptr, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @gpu_available() -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @ui_key(i64, i64, i64) -> i64
  llvm.func @ui_button(i64, i64, i64)
  llvm.func @ui_pointer_abs(i64, i64, i64)
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  func.func private @theme_set_scheme(i64) -> i64
  llvm.func @desktop_boot() -> i64
  llvm.func @desk_window_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @desk_window_close(i64) -> i64
  llvm.func @desk_window_content(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @compositor_image_layer_new(!llvm.ptr) -> !llvm.ptr
  llvm.func @compositor_image_layer_set(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_free(!llvm.ptr)
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @desk_window_title(i64, !llvm.ptr, i64) -> i64
  llvm.func @desk_window_focus(i64) -> i64
  llvm.func @desk_window_urgent(i64, i64) -> i64
  llvm.func @desk_work_area(!llvm.ptr) -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @desk_workspaces(!llvm.ptr) -> i64
  llvm.func @desk_workspace_switch(i64) -> i64
  llvm.func @desk_focused_title(!llvm.ptr, i64) -> i64
  llvm.func @desk_focused_app(!llvm.ptr, i64) -> i64
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_app_register(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_apps(!llvm.ptr, i64) -> i64
  llvm.func @shellwin_start() -> i64
  llvm.func @shellwin_stat(i64) -> i64
  llvm.func @desk_bind(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_grab(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_ungrab(!llvm.ptr) -> i64
  llvm.func @desk_lock(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_unlock(!llvm.ptr) -> i64
  llvm.func @desk_locked() -> i1
  llvm.func @desk_region_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @desk_region_remove(i64) -> i64

  llvm.mlir.global internal constant @msg_nogpu("desktop: no gpu, desktop test skipped\0A\00")
  llvm.mlir.global internal constant @msg_held("desktop: held\0A\00")
  llvm.mlir.global internal constant @msg_keys("DESKTOP KEYS \00")
  llvm.mlir.global internal constant @msg_click("DESKTOP CLICK \00")
  llvm.mlir.global internal constant @msg_sp(" \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @msg_wait("desktop_test: wait \00")
  llvm.mlir.global internal constant @msg_wall(" timed out, wall \00")
  llvm.mlir.global internal constant @msg_steal(" ms steal \00")
  llvm.mlir.global internal constant @msg_msnl(" ms\0A\00")
  llvm.mlir.global internal constant @tag_desktop("desktop\00")
  llvm.mlir.global internal constant @combo_super_ret("super_return\00")
  llvm.mlir.global internal constant @combo_super_1("super_1\00")
  llvm.mlir.global internal constant @combo_super_2("super_2\00")
  llvm.mlir.global internal constant @combo_super_q("super_q\00")
  llvm.mlir.global internal constant @app0("test0\00")
  llvm.mlir.global internal constant @app1("test1\00")
  llvm.mlir.global internal constant @app2("test2\00")
  llvm.mlir.global internal constant @app_shell("shell\00")
  llvm.mlir.global internal constant @app_hub("hubtest\00")
  llvm.mlir.global internal constant @name_hub("Hub test\00")
  llvm.mlir.global internal constant @title_b("Second\00")
  llvm.mlir.global internal constant @title_b2("B2")
  llvm.mlir.global internal constant @n_super("Super_L")
  llvm.mlir.global internal constant @n_shift("Shift_L")
  llvm.mlir.global internal constant @n_ret("Return")
  llvm.mlir.global internal constant @n_f("f")
  llvm.mlir.global internal constant @n_v("v")
  llvm.mlir.global internal constant @n_q("q")
  llvm.mlir.global internal constant @n_a("a")
  llvm.mlir.global internal constant @n_1("1")
  llvm.mlir.global internal constant @n_2("2")
  llvm.mlir.global internal constant @n_left("Left")
  llvm.mlir.global internal constant @n_f12("F12")
  // Client background colours (opaque premultiplied ARGB), one per record.
  llvm.mlir.global internal constant @colors(dense<[4280966576, 4281310811, 4289745706, 4286201776, 4283453520, 4287269408]> : tensor<6xi64>) : !llvm.array<6 x i64>
  // Client records, CW words each (word indices below).
  llvm.mlir.global internal @cli(dense<0> : tensor<144xi64>) {alignment = 8 : i64} : !llvm.array<144 x i64>
  // The client ops table (@desk_client: size, key, text, pointer, focus,
  // scheme, close).
  llvm.mlir.global internal @ops(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  // Listener {calls, bits seen}; DESK_BIND_ALWAYS binding hits; whether
  // the listener, the app and the binding are registered.
  llvm.mlir.global internal @lis(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @always_hits(0 : i64) {alignment = 8 : i64} : i64
  // The rect a kind 8 wait wants.
  llvm.mlir.global internal @want(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  //===-- client records ----------------------------------------------------===//
  // Words: 0 scene, 1 surf, 2 previous scene, 3 previous surf, 4 label
  // byte, 5 colour, 6 size calls, 7 last w, 8 last h, 9 focused, 10 focus
  // calls, 11 close calls, 12 key calls, 13 text calls, 14 pointer calls,
  // 15 last pointer type, 16 enters, 17 leaves, 18 scheme calls, 19 fail,
  // 20 last pointer x, 21 last pointer y, 22 window handle, 23 last key.

  func.func private @cli_rec(%k: i64) -> !llvm.ptr {
    %cw = arith.constant 24 : i64
    %g = llvm.mlir.addressof @cli : !llvm.ptr
    %o = arith.muli %k, %cw : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @rw(%r: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @rset(%r: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @rinc(%r: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %v = func.call @rw(%r, %i) : (!llvm.ptr, i64) -> i64
    %v1 = arith.addi %v, %c1 : i64
    func.call @rset(%r, %i, %v1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @cw(%k: i64, %i: i64) -> i64 {
    %r = func.call @cli_rec(%k) : (i64) -> !llvm.ptr
    %v = func.call @rw(%r, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  // Releases a record's surfaces and scenes from word base (0 or 2).
  func.func private @drop_pair(%r: !llvm.ptr, %base: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %i1 = arith.addi %base, %c1 : i64
    %scv = func.call @rw(%r, %base) : (!llvm.ptr, i64) -> i64
    %sfv = func.call @rw(%r, %i1) : (!llvm.ptr, i64) -> i64
    %sc = llvm.inttoptr %scv : i64 to !llvm.ptr
    %sf = llvm.inttoptr %sfv : i64 to !llvm.ptr
    %hsf = llvm.icmp "ne" %sf, %null : !llvm.ptr
    scf.if %hsf {
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    %hsc = llvm.icmp "ne" %sc, %null : !llvm.ptr
    scf.if %hsc {
      llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    }
    func.call @rset(%r, %base, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @rset(%r, %i1, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  //===-- client callbacks --------------------------------------------------===//

  func.func private @c_size(%r: !llvm.ptr, %w: i64, %h: i64, %scale: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c19 = arith.constant 19 : i64
    %dark = arith.constant 4280163872 : i64
    %white = arith.constant 4294967295 : i64
    %face = layout.constant @FACE_SANS_SEMIBOLD
    %pxl = layout.constant @TH_PX_DISPLAY
    %pad = layout.constant @TH_SP_MD
    %null = llvm.mlir.zero : !llvm.ptr
    %fail = func.call @rw(%r, %c19) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %fail, %c0 : i64
    %res = scf.if %ok -> (!llvm.ptr) {
      func.call @drop_pair(%r, %c2) : (!llvm.ptr, i64) -> ()
      %osc = func.call @rw(%r, %c0) : (!llvm.ptr, i64) -> i64
      %osf = func.call @rw(%r, %c1) : (!llvm.ptr, i64) -> i64
      func.call @rset(%r, %c2, %osc) : (!llvm.ptr, i64, i64) -> ()
      func.call @rset(%r, %c3, %osf) : (!llvm.ptr, i64, i64) -> ()
      %col = func.call @rw(%r, %c5) : (!llvm.ptr, i64) -> i64
      %sc = llvm.call @scene_new(%w, %h, %c8, %col) : (i64, i64, i64, i64) -> !llvm.ptr
      %w4 = arith.divsi %w, %c4 : i64
      %h4 = arith.divsi %h, %c4 : i64
      %w2 = arith.divsi %w, %c2 : i64
      %h2 = arith.divsi %h, %c2 : i64
      %id1 = llvm.call @scene_add_rect(%sc, %w4, %h4, %w2, %h2, %dark) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %lp = llvm.getelementptr %r[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %px = arith.muli %pxl, %scale : i64
      %off = arith.muli %pad, %scale : i64
      %id2 = llvm.call @scene_add_text(%sc, %off, %off, %lp, %c1, %face, %px, %c0, %c0, %white) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %sf = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %cr = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
      %scv = llvm.ptrtoint %sc : !llvm.ptr to i64
      %sfv = llvm.ptrtoint %sf : !llvm.ptr to i64
      func.call @rset(%r, %c0, %scv) : (!llvm.ptr, i64, i64) -> ()
      func.call @rset(%r, %c1, %sfv) : (!llvm.ptr, i64, i64) -> ()
      func.call @rset(%r, %c7, %w) : (!llvm.ptr, i64, i64) -> ()
      func.call @rset(%r, %c8, %h) : (!llvm.ptr, i64, i64) -> ()
      func.call @rinc(%r, %c6) : (!llvm.ptr, i64) -> ()
      scf.yield %sf : !llvm.ptr
    } else {
      func.call @rinc(%r, %c6) : (!llvm.ptr, i64) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  func.func private @c_key(%r: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c23 = arith.constant 23 : i64
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extsi %code32 : i32 to i64
    func.call @rset(%r, %c23, %code) : (!llvm.ptr, i64, i64) -> ()
    func.call @rinc(%r, %c12) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }

  func.func private @c_text(%r: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c13 = arith.constant 13 : i64
    func.call @rinc(%r, %c13) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_pointer(%r: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %enter = layout.constant @DESK_PTR_ENTER
    %leave = layout.constant @DESK_PTR_LEAVE
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    func.call @rset(%r, %c15, %t) : (!llvm.ptr, i64, i64) -> ()
    func.call @rset(%r, %c20, %x) : (!llvm.ptr, i64, i64) -> ()
    func.call @rset(%r, %c21, %y) : (!llvm.ptr, i64, i64) -> ()
    %ise = arith.cmpi eq, %t, %enter : i64
    %isl = arith.cmpi eq, %t, %leave : i64
    scf.if %ise {
      func.call @rinc(%r, %c16) : (!llvm.ptr, i64) -> ()
    }
    scf.if %isl {
      func.call @rinc(%r, %c17) : (!llvm.ptr, i64) -> ()
    }
    func.call @rinc(%r, %c14) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_focus(%r: !llvm.ptr, %on: i64) {
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    func.call @rset(%r, %c9, %on) : (!llvm.ptr, i64, i64) -> ()
    func.call @rinc(%r, %c10) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_scheme(%r: !llvm.ptr, %s: i64) {
    %c18 = arith.constant 18 : i64
    func.call @rinc(%r, %c18) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_close(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    func.call @drop_pair(%r, %c0) : (!llvm.ptr, i64) -> ()
    func.call @drop_pair(%r, %c2) : (!llvm.ptr, i64) -> ()
    func.call @rset(%r, %c9, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @rinc(%r, %c11) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @ops_table() -> !llvm.ptr {
    %g = llvm.mlir.addressof @ops : !llvm.ptr
    %f0 = work.fn_addr @c_size
    %f1 = work.fn_addr @c_key
    %f2 = work.fn_addr @c_text
    %f3 = work.fn_addr @c_pointer
    %f4 = work.fn_addr @c_focus
    %f5 = work.fn_addr @c_scheme
    %f6 = work.fn_addr @c_close
    layout.store %f0, %g, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %f1, %g, @desk_client::@key : !llvm.ptr, !llvm.ptr
    layout.store %f2, %g, @desk_client::@text : !llvm.ptr, !llvm.ptr
    layout.store %f3, %g, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    layout.store %f4, %g, @desk_client::@focus : !llvm.ptr, !llvm.ptr
    layout.store %f5, %g, @desk_client::@scheme : !llvm.ptr, !llvm.ptr
    layout.store %f6, %g, @desk_client::@close : !llvm.ptr, !llvm.ptr
    return %g : !llvm.ptr
  }

  // Resets record k (no window): label '0' + k, its colour.
  func.func private @cli_reset(%k: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %r = func.call @cli_rec(%k) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c24 step %c1 : i64 {
      func.call @rset(%r, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    %lab = arith.addi %c48, %k : i64
    func.call @rset(%r, %c4, %lab) : (!llvm.ptr, i64, i64) -> ()
    %cg = llvm.mlir.addressof @colors : !llvm.ptr
    %cp = llvm.getelementptr %cg[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col = llvm.load %cp : !llvm.ptr -> i64
    func.call @rset(%r, %c5, %col) : (!llvm.ptr, i64, i64) -> ()
    return %r : !llvm.ptr
  }

  // Opens a window for record k (reset first) with app id app: handle.
  func.func private @open(%k: i64, %app: !llvm.ptr, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c22 = arith.constant 22 : i64
    %r = func.call @cli_reset(%k) : (i64) -> !llvm.ptr
    %ops = func.call @ops_table() : () -> !llvm.ptr
    %t = llvm.mlir.addressof @title_b : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %id = llvm.call @desk_window_open(%ops, %r, %app, %t, %c6, %flags, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @rset(%r, %c22, %id) : (!llvm.ptr, i64, i64) -> ()
    return %id : i64
  }

  //===-- waits -------------------------------------------------------------===//

  // Layer state of record k's newest surface into out[6]: shown?
  func.func private @state(%k: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %sv = func.call @cw(%k, %c1) : (i64, i64) -> i64
    %sf = llvm.inttoptr %sv : i64 to !llvm.ptr
    %has = llvm.icmp "ne" %sf, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %s = llvm.call @compositor_layer_state(%sf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %s, %c0 : i64
      scf.yield %ok : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func private @at(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @settled(%k: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c0 = arith.constant 0 : i64
    %full = arith.constant 255 : i64
    %false = arith.constant false
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %shown = func.call @state(%k, %out) : (i64, !llvm.ptr) -> i1
    %r = scf.if %shown -> (i1) {
      %w = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
      %h = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
      %op = func.call @at(%out, %c4) : (!llvm.ptr, i64) -> i64
      %an = func.call @at(%out, %c5) : (!llvm.ptr, i64) -> i64
      %lw = func.call @cw(%k, %c7) : (i64, i64) -> i64
      %lh = func.call @cw(%k, %c8) : (i64, i64) -> i64
      %e1 = arith.cmpi eq, %w, %lw : i64
      %e2 = arith.cmpi eq, %h, %lh : i64
      %e3 = arith.cmpi eq, %op, %full : i64
      %e4 = arith.cmpi eq, %an, %c0 : i64
      %a = arith.andi %e1, %e2 : i1
      %b = arith.andi %e3, %e4 : i1
      %ab = arith.andi %a, %b : i1
      scf.yield %ab : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Waits for a condition: kind 0 record k settled, 1 word i of record k
  // equals v, 2 word i of record k >= v, 3 record k's layer not shown, 4
  // the current workspace is v; cond2's kinds 5..9.
  func.func private @cond(%kind: i64, %k: i64, %i: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %true = arith.constant true
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %k0 = arith.cmpi eq, %kind, %c0 : i64
    %k1 = arith.cmpi eq, %kind, %c1 : i64
    %k2 = arith.cmpi eq, %kind, %c2 : i64
    %k3 = arith.cmpi eq, %kind, %c3 : i64
    %r = scf.if %k0 -> (i1) {
      %s = func.call @settled(%k) : (i64) -> i1
      scf.yield %s : i1
    } else {
      %r1 = scf.if %k3 -> (i1) {
        %sh = func.call @state(%k, %out) : (i64, !llvm.ptr) -> i1
        %nsh = arith.xori %sh, %true : i1
        scf.yield %nsh : i1
      } else {
        %r2 = scf.if %k1 -> (i1) {
          %w = func.call @cw(%k, %i) : (i64, i64) -> i64
          %e = arith.cmpi eq, %w, %v : i64
          scf.yield %e : i1
        } else {
          %r3 = scf.if %k2 -> (i1) {
            %w = func.call @cw(%k, %i) : (i64, i64) -> i64
            %e = arith.cmpi sge, %w, %v : i64
            scf.yield %e : i1
          } else {
            %c4 = arith.constant 4 : i64
            %k4 = arith.cmpi eq, %kind, %c4 : i64
            %r4 = scf.if %k4 -> (i1) {
              %wr = llvm.call @desk_workspaces(%out) : (!llvm.ptr) -> i64
              %cur = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
              %e = arith.cmpi eq, %cur, %v : i64
              scf.yield %e : i1
            } else {
              %e = func.call @cond2(%kind, %k, %i, %v) : (i64, i64, i64, i64) -> i1
              scf.yield %e : i1
            }
            scf.yield %r4 : i1
          }
          scf.yield %r3 : i1
        }
        scf.yield %r2 : i1
      }
      scf.yield %r1 : i1
    }
    return %r : i1
  }

  // Kinds 5 record k settled whole in the work area, 6 records k (left)
  // and i (right) settled as the two halves, 7 record k settled over the
  // display, 8 record k settled at @want, 9 the ALWAYS binding hit v
  // times.
  func.func private @cond2(%kind: i64, %k: i64, %i: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %sk = func.call @settled(%k) : (i64) -> i1
    %k5 = arith.cmpi eq, %kind, %c5 : i64
    %k6 = arith.cmpi eq, %kind, %c6 : i64
    %k7 = arith.cmpi eq, %kind, %c7 : i64
    %k8 = arith.cmpi eq, %kind, %c8 : i64
    %r = scf.if %k5 -> (i1) {
      %w = func.call @is_whole(%k) : (i64) -> i1
      %a = arith.andi %sk, %w : i1
      scf.yield %a : i1
    } else {
      %r6 = scf.if %k6 -> (i1) {
        %si = func.call @settled(%i) : (i64) -> i1
        %h = func.call @is_halves(%k, %i) : (i64, i64) -> i1
        %a0 = arith.andi %sk, %si : i1
        %a = arith.andi %a0, %h : i1
        scf.yield %a : i1
      } else {
        %r7 = scf.if %k7 -> (i1) {
          %dr = llvm.call @desk_display(%out) : (!llvm.ptr) -> i64
          %dw = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
          %dh = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
          %f = func.call @rect_is(%k, %c0, %c0, %dw, %dh) : (i64, i64, i64, i64, i64) -> i1
          %a = arith.andi %sk, %f : i1
          scf.yield %a : i1
        } else {
          %r8 = scf.if %k8 -> (i1) {
            %g = llvm.mlir.addressof @want : !llvm.ptr
            %x = func.call @at(%g, %c0) : (!llvm.ptr, i64) -> i64
            %y = func.call @at(%g, %c1) : (!llvm.ptr, i64) -> i64
            %w = func.call @at(%g, %c2) : (!llvm.ptr, i64) -> i64
            %h = func.call @at(%g, %c3) : (!llvm.ptr, i64) -> i64
            %f = func.call @rect_is(%k, %x, %y, %w, %h) : (i64, i64, i64, i64, i64) -> i1
            %a = arith.andi %sk, %f : i1
            scf.yield %a : i1
          } else {
            %hg = llvm.mlir.addressof @always_hits : !llvm.ptr
            %hits = llvm.load %hg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
            %a = arith.cmpi sge, %hits, %v : i64
            scf.yield %a : i1
          }
          scf.yield %r8 : i1
        }
        scf.yield %r7 : i1
      }
      scf.yield %r6 : i1
    }
    return %r : i1
  }

  func.func private @wait_kind(%kind: i64, %k: i64, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %r = func.call @wait(%kind, %k, %i, %c0) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_whole(%k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %r = func.call @wait_kind(%c5, %k, %c0) : (i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_halves(%a: i64, %b: i64) -> i1 {
    %c6 = arith.constant 6 : i64
    %r = func.call @wait_kind(%c6, %a, %b) : (i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_display(%k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %r = func.call @wait_kind(%c7, %k, %c0) : (i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_rect(%k: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %g = llvm.mlir.addressof @want : !llvm.ptr
    %p0 = llvm.getelementptr %g[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %g[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %g[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %g[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %x, %p0 : i64, !llvm.ptr
    llvm.store %y, %p1 : i64, !llvm.ptr
    llvm.store %w, %p2 : i64, !llvm.ptr
    llvm.store %h, %p3 : i64, !llvm.ptr
    %r = func.call @wait_kind(%c8, %k, %c0) : (i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_hits(%v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %r = func.call @wait(%c9, %c0, %c0, %v) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }

  // A wait of 3 s guest time (wait_span).
  func.func private @wait(%kind: i64, %k: i64, %i: i64, %v: i64) -> i1 {
    %span = arith.constant 3000000000 : i64
    %r = func.call @wait_span(%kind, %k, %i, %v, %span) : (i64, i64, i64, i64, i64) -> i1
    return %r : i1
  }

  // Polls cond every 5 ms for span ns of guest time: wall time less the
  // most steal time any vCPU accrued since the wait began
  // (kvm_steal_max_since, core/clock.mlir; a loaded host deschedules the
  // VM for seconds, which is no slowness of the desktop's).  A timeout
  // prints "desktop_test: wait <kind> <k> <i> timed out, wall <ms> ms
  // steal <ms> ms".
  func.func private @wait_span(%kind: i64, %k: i64, %i: i64, %v: i64, %span: i64) -> i1 {
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 5000000 : i64
    %ms = arith.constant 1000000 : i64
    %ncpu = layout.constant @MAX_CPUS
    %snap = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
    llvm.call @kvm_steal_snap(%snap) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %done = scf.while (%ok = %false) : (i1) -> i1 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %wall = arith.subi %now, %t0 : i64
      %ran = llvm.call @kvm_unstolen_ns(%snap, %wall) : (!llvm.ptr, i64) -> i64
      %early = arith.cmpi slt, %ran, %span : i64
      %no = arith.xori %ok, %true : i1
      %more = arith.andi %early, %no : i1
      scf.condition(%more) %ok : i1
    } do {
    ^bb0(%ok: i1):
      %got = func.call @cond(%kind, %k, %i, %v) : (i64, i64, i64, i64) -> i1
      %no = arith.xori %got, %true : i1
      scf.if %no {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %got : i1
    }
    %late = arith.xori %done, %true : i1
    scf.if %late {
      %now = llvm.call @monotonic_ns() : () -> i64
      %stolen = llvm.call @kvm_steal_max_since(%snap) : (!llvm.ptr) -> i64
      %wall = arith.subi %now, %t0 : i64
      %wms = arith.divsi %wall, %ms : i64
      %sms = arith.divsi %stolen, %ms : i64
      %m0 = llvm.mlir.addressof @msg_wait : !llvm.ptr
      %m1 = llvm.mlir.addressof @msg_sp : !llvm.ptr
      %m2 = llvm.mlir.addressof @msg_wall : !llvm.ptr
      %m3 = llvm.mlir.addressof @msg_steal : !llvm.ptr
      %m4 = llvm.mlir.addressof @msg_msnl : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%kind) : (i64) -> ()
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%k) : (i64) -> ()
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%i) : (i64) -> ()
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%wms) : (i64) -> ()
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putu64(%sms) : (i64) -> ()
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    }
    return %done : i1
  }

  func.func private @wait_settled(%k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %r = func.call @wait(%c0, %k, %c0, %c0) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_eq(%k: i64, %i: i64, %v: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %r = func.call @wait(%c1, %k, %i, %v) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_ge(%k: i64, %i: i64, %v: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %r = func.call @wait(%c2, %k, %i, %v) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_hidden(%k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %r = func.call @wait(%c3, %k, %c0, %c0) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }
  func.func private @wait_ws(%n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %r = func.call @wait(%c4, %c0, %c0, %n) : (i64, i64, i64, i64) -> i1
    return %r : i1
  }

  // Record k's layer is at (x, y, w, h).
  func.func private @rect_is(%k: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %false = arith.constant false
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %shown = func.call @state(%k, %out) : (i64, !llvm.ptr) -> i1
    %r = scf.if %shown -> (i1) {
      %ax = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
      %ay = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
      %aw = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
      %ah = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
      %e1 = arith.cmpi eq, %ax, %x : i64
      %e2 = arith.cmpi eq, %ay, %y : i64
      %e3 = arith.cmpi eq, %aw, %w : i64
      %e4 = arith.cmpi eq, %ah, %h : i64
      %a = arith.andi %e1, %e2 : i1
      %b = arith.andi %e3, %e4 : i1
      %ab = arith.andi %a, %b : i1
      scf.yield %ab : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Record k's layer rect (x, y, w, h).
  func.func private @rect_of(%k: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %shown = func.call @state(%k, %out) : (i64, !llvm.ptr) -> i1
    %x = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %y = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
    %w = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %h = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
    return %x, %y, %w, %h : i64, i64, i64, i64
  }

  //===-- input -------------------------------------------------------------===//

  func.func private @code(%name: !llvm.ptr, %len: i64) -> i64 {
    %c = llvm.call @ui_key_lookup(%name, %len) : (!llvm.ptr, i64) -> i64
    return %c : i64
  }
  func.func private @key(%code: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %r = llvm.call @ui_key(%c0, %code, %v) : (i64, i64, i64) -> i64
    return
  }
  func.func private @tap(%code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @key(%code, %c1) : (i64, i64) -> ()
    func.call @key(%code, %c0) : (i64, i64) -> ()
    return
  }
  // mod (or none: < 0), mod2 (or none) held around a tap of code.
  func.func private @chord(%m1: i64, %m2: i64, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %h1 = arith.cmpi sge, %m1, %c0 : i64
    %h2 = arith.cmpi sge, %m2, %c0 : i64
    scf.if %h1 {
      func.call @key(%m1, %c1) : (i64, i64) -> ()
    }
    scf.if %h2 {
      func.call @key(%m2, %c1) : (i64, i64) -> ()
    }
    func.call @tap(%code) : (i64) -> ()
    scf.if %h2 {
      func.call @key(%m2, %c0) : (i64, i64) -> ()
    }
    scf.if %h1 {
      func.call @key(%m1, %c0) : (i64, i64) -> ()
    }
    return
  }
  func.func private @super() -> i64 {
    %c7 = arith.constant 7 : i64
    %n = llvm.mlir.addressof @n_super : !llvm.ptr
    %c = func.call @code(%n, %c7) : (!llvm.ptr, i64) -> i64
    return %c : i64
  }
  // The pointer to display pixel (x, y) through the absolute axis.
  func.func private @point(%x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %full = arith.constant 65535 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @desk_display(%out) : (!llvm.ptr) -> i64
    %w = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
    %wm = arith.subi %w, %c1 : i64
    %hm = arith.subi %h, %c1 : i64
    %wm1 = arith.subi %wm, %c1 : i64
    %hm1 = arith.subi %hm, %c1 : i64
    %xa = arith.muli %x, %full : i64
    %ya = arith.muli %y, %full : i64
    %xb = arith.addi %xa, %wm1 : i64
    %yb = arith.addi %ya, %hm1 : i64
    %nx = arith.divui %xb, %wm : i64
    %ny = arith.divui %yb, %hm : i64
    llvm.call @ui_pointer_abs(%c0, %nx, %ny) : (i64, i64, i64) -> ()
    return
  }
  func.func private @button(%code: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    llvm.call @ui_button(%c0, %code, %v) : (i64, i64, i64) -> ()
    return
  }

  //===-- setup -------------------------------------------------------------===//

  func.func private @lis_fn(%ctx: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @lis : !llvm.ptr
    %p1 = llvm.getelementptr %g[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %n = llvm.load %g : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %g : i64, !llvm.ptr
    %b = llvm.atomicrmw _or %p1, %bits acq_rel : !llvm.ptr, i64
    return
  }

  // Bits the listener saw since the last call (cleared).
  func.func private @lis_take() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @lis : !llvm.ptr
    %p1 = llvm.getelementptr %g[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = llvm.atomicrmw xchg %p1, %c0 acq_rel : !llvm.ptr, i64
    return %b : i64
  }

  func.func private @launch_hub(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %app = llvm.mlir.addressof @app_hub : !llvm.ptr
    %id = func.call @open(%c5, %app, %c0) : (i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %id, %c0 : i64
    %r = arith.select %bad, %id, %c0 : i64
    return %r : i64
  }

  func.func private @always_fn(%ctx: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %one = arith.constant 1 : i32
    %down = arith.cmpi eq, %v, %one : i32
    scf.if %down {
      %g = llvm.mlir.addressof @always_hits : !llvm.ptr
      %o = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    }
    return %c1 : i64
  }

  // Starts the compositor and the desktop (or finds them running) and
  // registers the listener, the app "hubtest" (record 5), the shell
  // window's app "shell" (desktop/shellwin.mlir) and the F12 binding
  // once: 0, 1 no GPU (skip), else a failure code.
  func.func private @up() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %eexist = arith.constant -17 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^out(%c1 : i64)
  ^start:
    %r = llvm.call @compositor_start() : () -> i64
    %ok0 = arith.cmpi eq, %r, %c0 : i64
    %ok1 = arith.cmpi eq, %r, %ebusy : i64
    %ok = arith.ori %ok0, %ok1 : i1
    cf.cond_br %ok, ^desk, ^out(%c3 : i64)
  ^desk:
    %d = llvm.call @desktop_boot() : () -> i64
    %first = arith.cmpi eq, %d, %c0 : i64
    %dok1 = arith.cmpi eq, %d, %ebusy : i64
    %dok = arith.ori %first, %dok1 : i1
    cf.cond_br %dok, ^reg(%first : i1), ^out(%c4 : i64)
  ^reg(%f: i1):
    %acc = scf.if %f -> (i64) {
      %null = llvm.mlir.zero : !llvm.ptr
      %lfn = work.fn_addr @lis_fn
      %lr = llvm.call @desk_listen(%lfn, %null) : (!llvm.ptr, !llvm.ptr) -> i64
      %app = llvm.mlir.addressof @app_hub : !llvm.ptr
      %name = llvm.mlir.addressof @name_hub : !llvm.ptr
      %lfn2 = work.fn_addr @launch_hub
      %ar = llvm.call @desk_app_register(%app, %name, %null, %lfn2, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %ar2 = llvm.call @desk_app_register(%app, %name, %null, %lfn2, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %f12n = llvm.mlir.addressof @n_f12 : !llvm.ptr
      %f12 = func.call @code(%f12n, %c3) : (!llvm.ptr, i64) -> i64
      %alw = layout.constant @DESK_BIND_ALWAYS
      %afn = work.fn_addr @always_fn
      %br = llvm.call @desk_bind(%alw, %f12, %afn, %null) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %br2 = llvm.call @desk_bind(%alw, %f12, %afn, %null) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %e0 = func.call @t_expect_eq(%c0, %lr, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %e1 = func.call @t_expect_eq(%e0, %ar, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c9 = arith.constant 9 : i64
      %e2 = func.call @t_expect_eq(%e1, %ar2, %eexist, %c7) : (i64, i64, i64, i64) -> i64
      %e3 = func.call @t_expect_eq(%e2, %br, %c0, %c8) : (i64, i64, i64, i64) -> i64
      %e4 = func.call @t_expect_eq(%e3, %br2, %eexist, %c9) : (i64, i64, i64, i64) -> i64
      %sw = llvm.call @shellwin_start() : () -> i64
      %c10 = arith.constant 10 : i64
      %e5 = func.call @t_expect_eq(%e4, %sw, %c0, %c10) : (i64, i64, i64, i64) -> i64
      scf.yield %e5 : i64
    } else {
      scf.yield %c0 : i64
    }
    cf.br ^out(%acc : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Gap and area values (device px): (ax, ay, aw, ah, gap_in, gap_out).
  func.func private @geometry() -> (i64, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %gi = layout.constant @TH_GAP_IN
    %go = layout.constant @TH_GAP_OUT
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @desk_work_area(%out) : (!llvm.ptr) -> i64
    %ax = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %ay = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
    %aw = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %ah = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
    %s = llvm.call @compositor_scale() : () -> i64
    %gis = arith.muli %gi, %s : i64
    %gos = arith.muli %go, %s : i64
    return %ax, %ay, %aw, %ah, %gis, %gos : i64, i64, i64, i64, i64, i64
  }

  // Whether record k's layer is the single-window rect of the work area.
  func.func private @is_whole(%k: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %ax, %ay, %aw, %ah, %gi, %go = func.call @geometry() : () -> (i64, i64, i64, i64, i64, i64)
    %x = arith.addi %ax, %go : i64
    %y = arith.addi %ay, %go : i64
    %g2 = arith.muli %go, %c2 : i64
    %w = arith.subi %aw, %g2 : i64
    %h = arith.subi %ah, %g2 : i64
    %r = func.call @rect_is(%k, %x, %y, %w, %h) : (i64, i64, i64, i64, i64) -> i1
    return %r : i1
  }

  // Whether records a (left) and b (right) are the two halves.
  func.func private @is_halves(%a: i64, %b: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %ax, %ay, %aw, %ah, %gi, %go = func.call @geometry() : () -> (i64, i64, i64, i64, i64, i64)
    %half = arith.divsi %aw, %c2 : i64
    %gl = arith.divsi %gi, %c2 : i64
    %gr = arith.subi %gi, %gl : i64
    %g2 = arith.muli %go, %c2 : i64
    %y = arith.addi %ay, %go : i64
    %h = arith.subi %ah, %g2 : i64
    %xa = arith.addi %ax, %go : i64
    %wa0 = arith.subi %half, %go : i64
    %wa = arith.subi %wa0, %gl : i64
    %xb0 = arith.addi %ax, %half : i64
    %xb = arith.addi %xb0, %gr : i64
    %wb0 = arith.subi %aw, %half : i64
    %wb1 = arith.subi %wb0, %gr : i64
    %wb = arith.subi %wb1, %go : i64
    %ra = func.call @rect_is(%a, %xa, %y, %wa, %h) : (i64, i64, i64, i64, i64) -> i1
    %rb = func.call @rect_is(%b, %xb, %y, %wb, %h) : (i64, i64, i64, i64, i64) -> i1
    %r = arith.andi %ra, %rb : i1
    return %r : i1
  }

  //===-- tests -------------------------------------------------------------===//

  func.func @test_desktop_windows() -> i64 attributes {test.cases = "desktop"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c19 = arith.constant 19 : i64
    %c64 = arith.constant 64 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %evw = layout.constant @DESK_EV_WINDOWS
    %evf = layout.constant @DESK_EV_FOCUS
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %ws = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %bits0 = func.call @lis_take() : () -> i64
    // One window: the work area inside TH_GAP_OUT, size called once, focused.
    %app0 = llvm.mlir.addressof @app0 : !llvm.ptr
    %app1 = llvm.mlir.addressof @app1 : !llvm.ptr
    %app2 = llvm.mlir.addressof @app2 : !llvm.ptr
    %ida = func.call @open(%c0, %app0, %c0) : (i64, !llvm.ptr, i64) -> i64
    %ok_a = arith.cmpi sge, %ida, %c0 : i64
    %e1 = func.call @t_expect(%e0, %ok_a, %c1) : (i64, i1, i64) -> i64
    %s1 = func.call @wait_settled(%c0) : (i64) -> i1
    %e2 = func.call @t_expect(%e1, %s1, %c2) : (i64, i1, i64) -> i64
    %w1 = func.call @wait_whole(%c0) : (i64) -> i1
    %e3 = func.call @t_expect(%e2, %w1, %c3) : (i64, i1, i64) -> i64
    %sz1 = func.call @cw(%c0, %c6) : (i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %sz1, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %f1 = func.call @wait_eq(%c0, %c9, %c1) : (i64, i64, i64) -> i1
    %e5 = func.call @t_expect(%e4, %f1, %c6) : (i64, i1, i64) -> i64
    %bits1 = func.call @lis_take() : () -> i64
    %bw = arith.andi %bits1, %evw : i64
    %bf = arith.andi %bits1, %evf : i64
    %hbw = arith.cmpi ne, %bw, %c0 : i64
    %hbf = arith.cmpi ne, %bf, %c0 : i64
    %hb = arith.andi %hbw, %hbf : i1
    %c7 = arith.constant 7 : i64
    %e6 = func.call @t_expect(%e5, %hb, %c7) : (i64, i1, i64) -> i64
    // Two: halves; A's size called once more when its reflow landed.
    %idb = func.call @open(%c1, %app1, %c0) : (i64, !llvm.ptr, i64) -> i64
    %sb = func.call @wait_settled(%c1) : (i64) -> i1
    %sa = func.call @wait_settled(%c0) : (i64) -> i1
    %sab = arith.andi %sa, %sb : i1
    %c8 = arith.constant 8 : i64
    %e7 = func.call @t_expect(%e6, %sab, %c8) : (i64, i1, i64) -> i64
    %h2 = func.call @wait_halves(%c0, %c1) : (i64, i64) -> i1
    %e8 = func.call @t_expect(%e7, %h2, %c9) : (i64, i1, i64) -> i64
    %sz2 = func.call @cw(%c0, %c6) : (i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %e9 = func.call @t_expect_eq(%e8, %sz2, %c2, %c10) : (i64, i64, i64, i64) -> i64
    %fb = func.call @wait_eq(%c1, %c9, %c1) : (i64, i64, i64) -> i1
    %fa = func.call @wait_eq(%c0, %c9, %c0) : (i64, i64, i64) -> i1
    %fab = arith.andi %fa, %fb : i1
    %e10 = func.call @t_expect(%e9, %fab, %c11) : (i64, i1, i64) -> i64
    // Titles, app ids, workspaces, urgency.
    %tb2 = llvm.mlir.addressof @title_b2 : !llvm.ptr
    %tr = llvm.call @desk_window_title(%idb, %tb2, %c2) : (i64, !llvm.ptr, i64) -> i64
    %tn = llvm.call @desk_focused_title(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %teq = func.call @t_memeq_n(%buf, %tb2, %tn, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %c12 = arith.constant 12 : i64
    %e11 = func.call @t_expect(%e10, %teq, %c12) : (i64, i1, i64) -> i64
    %an = llvm.call @desk_focused_app(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %aeq = func.call @t_memeq_n(%buf, %app1, %an, %c5) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %c13 = arith.constant 13 : i64
    %e12 = func.call @t_expect(%e11, %aeq, %c13) : (i64, i1, i64) -> i64
    %ur = llvm.call @desk_window_urgent(%ida, %c1) : (i64, i64) -> i64
    %wr = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %wcur = func.call @at(%ws, %c0) : (!llvm.ptr, i64) -> i64
    %wocc = func.call @at(%ws, %c1) : (!llvm.ptr, i64) -> i64
    %wurg = func.call @at(%ws, %c2) : (!llvm.ptr, i64) -> i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %e13 = func.call @t_expect_eq(%e12, %wcur, %c0, %c14) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %wocc, %c1, %c15) : (i64, i64, i64, i64) -> i64
    %e15 = func.call @t_expect_eq(%e14, %wurg, %c1, %c16) : (i64, i64, i64, i64) -> i64
    // Focus by handle clears the urgency.
    %fr = llvm.call @desk_window_focus(%ida) : (i64) -> i64
    %fa2 = func.call @wait_eq(%c0, %c9, %c1) : (i64, i64, i64) -> i1
    %c17 = arith.constant 17 : i64
    %e16 = func.call @t_expect(%e15, %fa2, %c17) : (i64, i1, i64) -> i64
    %wr2 = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %wurg2 = func.call @at(%ws, %c2) : (!llvm.ptr, i64) -> i64
    %c18 = arith.constant 18 : i64
    %e17 = func.call @t_expect_eq(%e16, %wurg2, %c0, %c18) : (i64, i64, i64, i64) -> i64
    // Closing B: close called once, A whole again.
    %cr = llvm.call @desk_window_close(%idb) : (i64) -> i64
    %cb = func.call @wait_eq(%c1, %c11, %c1) : (i64, i64, i64) -> i1
    %e18 = func.call @t_expect(%e17, %cb, %c19) : (i64, i1, i64) -> i64
    %sa3 = func.call @wait_settled(%c0) : (i64) -> i1
    %wa3 = func.call @wait_whole(%c0) : (i64) -> i1
    %ok3 = arith.andi %sa3, %wa3 : i1
    %c20 = arith.constant 20 : i64
    %e19 = func.call @t_expect(%e18, %ok3, %c20) : (i64, i1, i64) -> i64
    %cr2 = llvm.call @desk_window_close(%idb) : (i64) -> i64
    %c21 = arith.constant 21 : i64
    %e20 = func.call @t_expect_eq(%e19, %cr2, %enoent, %c21) : (i64, i64, i64, i64) -> i64
    // B again, closed while A focused: the focus stays with A.
    %idb2 = func.call @open(%c1, %app1, %c0) : (i64, !llvm.ptr, i64) -> i64
    %sb2 = func.call @wait_settled(%c1) : (i64) -> i1
    %fr2 = llvm.call @desk_window_focus(%ida) : (i64) -> i64
    %fa4 = func.call @wait_eq(%c0, %c9, %c1) : (i64, i64, i64) -> i1
    %cr3 = llvm.call @desk_window_close(%idb2) : (i64) -> i64
    %cb3 = func.call @wait_eq(%c1, %c11, %c1) : (i64, i64, i64) -> i1
    %ok4a = arith.andi %sb2, %fa4 : i1
    %ok4 = arith.andi %ok4a, %cb3 : i1
    %c22 = arith.constant 22 : i64
    %e21 = func.call @t_expect(%e20, %ok4, %c22) : (i64, i1, i64) -> i64
    // Errors; a client whose size fails at open is closed.
    %ops = func.call @ops_table() : () -> !llvm.ptr
    %bad1 = llvm.call @desk_window_open(%null, %null, %app0, %null, %c0, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %bad2 = llvm.call @desk_window_open(%ops, %null, %null, %null, %c0, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %e22 = func.call @t_expect_eq(%e21, %bad1, %einval, %c23) : (i64, i64, i64, i64) -> i64
    %e23 = func.call @t_expect_eq(%e22, %bad2, %einval, %c24) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @cli_reset(%c2) : (i64) -> !llvm.ptr
    func.call @rset(%r2, %c19, %c1) : (!llvm.ptr, i64, i64) -> ()
    %tt = llvm.mlir.addressof @title_b : !llvm.ptr
    %idc = llvm.call @desk_window_open(%ops, %r2, %app2, %tt, %c6, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %cc = func.call @wait_eq(%c2, %c11, %c1) : (i64, i64, i64) -> i1
    %c25 = arith.constant 25 : i64
    %e24 = func.call @t_expect(%e23, %cc, %c25) : (i64, i1, i64) -> i64
    %sa5 = func.call @wait_settled(%c0) : (i64) -> i1
    %wa5 = func.call @wait_whole(%c0) : (i64) -> i1
    %fa5 = func.call @wait_eq(%c0, %c9, %c1) : (i64, i64, i64) -> i1
    %ok5a = arith.andi %sa5, %wa5 : i1
    %ok5 = arith.andi %ok5a, %fa5 : i1
    %c26 = arith.constant 26 : i64
    %e25 = func.call @t_expect(%e24, %ok5, %c26) : (i64, i1, i64) -> i64
    // Close A: nothing left.
    %cra = llvm.call @desk_window_close(%ida) : (i64) -> i64
    %ca = func.call @wait_eq(%c0, %c11, %c1) : (i64, i64, i64) -> i1
    %c27 = arith.constant 27 : i64
    %e26 = func.call @t_expect(%e25, %ca, %c27) : (i64, i1, i64) -> i64
    %wr3 = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %wocc3 = func.call @at(%ws, %c1) : (!llvm.ptr, i64) -> i64
    %c28 = arith.constant 28 : i64
    %e27 = func.call @t_expect_eq(%e26, %wocc3, %c0, %c28) : (i64, i64, i64, i64) -> i64
    %tn0 = llvm.call @desk_focused_title(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %c29 = arith.constant 29 : i64
    %e28 = func.call @t_expect_eq(%e27, %tn0, %c0, %c29) : (i64, i64, i64, i64) -> i64
    cf.br ^out(%e28 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // n bytes at a equal want bytes at b, n == want.
  func.func private @t_memeq_n(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64, %want: i64) -> i1 {
    %z = arith.constant 0 : i32
    %same = arith.cmpi eq, %n, %want : i64
    %r = scf.if %same -> (i1) {
      %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %d, %z : i32
      scf.yield %e : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @test_desktop_bindings() -> i64 attributes {test.cases = "desktop"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c22 = arith.constant 22 : i64
    %cm1 = arith.constant -1 : i64
    %ws = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %asz = layout.size @desk_app
    %apps = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %evws = layout.constant @DESK_EV_WORKSPACE
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %sup = func.call @super() : () -> i64
    %nshift = llvm.mlir.addressof @n_shift : !llvm.ptr
    %c7 = arith.constant 7 : i64
    %shift = func.call @code(%nshift, %c7) : (!llvm.ptr, i64) -> i64
    %nret = llvm.mlir.addressof @n_ret : !llvm.ptr
    %kret = func.call @code(%nret, %c6) : (!llvm.ptr, i64) -> i64
    %nf = llvm.mlir.addressof @n_f : !llvm.ptr
    %kf = func.call @code(%nf, %c1) : (!llvm.ptr, i64) -> i64
    %nv = llvm.mlir.addressof @n_v : !llvm.ptr
    %kv = func.call @code(%nv, %c1) : (!llvm.ptr, i64) -> i64
    %nq = llvm.mlir.addressof @n_q : !llvm.ptr
    %kq = func.call @code(%nq, %c1) : (!llvm.ptr, i64) -> i64
    %na = llvm.mlir.addressof @n_a : !llvm.ptr
    %ka = func.call @code(%na, %c1) : (!llvm.ptr, i64) -> i64
    %n1 = llvm.mlir.addressof @n_1 : !llvm.ptr
    %k1 = func.call @code(%n1, %c1) : (!llvm.ptr, i64) -> i64
    %n2 = llvm.mlir.addressof @n_2 : !llvm.ptr
    %k2 = func.call @code(%n2, %c1) : (!llvm.ptr, i64) -> i64
    %nl = llvm.mlir.addressof @n_left : !llvm.ptr
    %kl = func.call @code(%nl, %c4) : (!llvm.ptr, i64) -> i64
    // Super + Return: the app "shell" opens its window (closed again);
    // then the app "hubtest"'s window (record 5).
    func.call @chord(%sup, %cm1, %kret) : (i64, i64, i64) -> ()
    %shop = func.call @shell_opened() : () -> i1
    %kwin = layout.constant @SHW_ST_WIN
    %swin = llvm.call @shellwin_stat(%kwin) : (i64) -> i64
    %scl = llvm.call @desk_window_close(%swin) : (i64) -> i64
    %shgone = func.call @shell_gone() : () -> i1
    %shok = arith.andi %shop, %shgone : i1
    %c23 = arith.constant 23 : i64
    %e0s = func.call @t_expect(%e0, %shok, %c23) : (i64, i1, i64) -> i64
    %apph = llvm.mlir.addressof @app_hub : !llvm.ptr
    %id5 = func.call @open(%c5, %apph, %c0) : (i64, !llvm.ptr, i64) -> i64
    %s5 = func.call @wait_settled(%c5) : (i64) -> i1
    %w5 = func.call @wait_whole(%c5) : (i64) -> i1
    %ok1 = arith.andi %s5, %w5 : i1
    %e1 = func.call @t_expect(%e0s, %ok1, %c1) : (i64, i1, i64) -> i64
    %na1 = llvm.call @desk_apps(%apps, %c1) : (!llvm.ptr, i64) -> i64
    %run = layout.load %apps, @desk_app::@running : !llvm.ptr -> i64
    %foc = layout.load %apps, @desk_app::@focused : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %na1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect_eq(%e2, %run, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %foc, %c1, %c4) : (i64, i64, i64, i64) -> i64
    // A second window (right of the shell's), focused.
    %app0 = llvm.mlir.addressof @app0 : !llvm.ptr
    %ida = func.call @open(%c0, %app0, %c0) : (i64, !llvm.ptr, i64) -> i64
    %sa = func.call @wait_settled(%c0) : (i64) -> i1
    %s5b = func.call @wait_settled(%c5) : (i64) -> i1
    %h = func.call @wait_halves(%c5, %c0) : (i64, i64) -> i1
    %ok2a = arith.andi %sa, %s5b : i1
    %ok2 = arith.andi %ok2a, %h : i1
    %e5 = func.call @t_expect(%e4, %ok2, %c5) : (i64, i1, i64) -> i64
    // An unbound key and its text reach the focused window.
    func.call @tap(%ka) : (i64) -> ()
    %gk = func.call @wait_ge(%c0, %c12, %c2) : (i64, i64, i64) -> i1
    %gt = func.call @wait_ge(%c0, %c13, %c1) : (i64, i64, i64) -> i1
    %gkt = arith.andi %gk, %gt : i1
    %e6 = func.call @t_expect(%e5, %gkt, %c6) : (i64, i1, i64) -> i64
    // Super + Left: the focus moves left; the consumed key reaches nobody.
    %keys0 = func.call @cw(%c0, %c12) : (i64, i64) -> i64
    %text0 = func.call @cw(%c0, %c13) : (i64, i64) -> i64
    func.call @chord(%sup, %cm1, %kl) : (i64, i64, i64) -> ()
    %fl = func.call @wait_eq(%c5, %c9, %c1) : (i64, i64, i64) -> i1
    %e7 = func.call @t_expect(%e6, %fl, %c7) : (i64, i1, i64) -> i64
    %keys1 = func.call @cw(%c0, %c12) : (i64, i64) -> i64
    %text1 = func.call @cw(%c0, %c13) : (i64, i64) -> i64
    %keys5 = func.call @cw(%c5, %c12) : (i64, i64) -> i64
    // Super's press reached the window focused then and its release the
    // one focused after Left (the Super release after Return went to the
    // shell window): Left itself reached nobody, nor did any text.
    %c8 = arith.constant 8 : i64
    %e8 = func.call @t_expect_eq(%e7, %text1, %text0, %c8) : (i64, i64, i64, i64) -> i64
    %kd = arith.subi %keys1, %keys0 : i64
    %e9 = func.call @t_expect_eq(%e8, %kd, %c1, %c9) : (i64, i64, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %e10 = func.call @t_expect_eq(%e9, %keys5, %c1, %c10) : (i64, i64, i64, i64) -> i64
    // Super + F: the shell's window covers the display; again: back.
    func.call @chord(%sup, %cm1, %kf) : (i64, i64, i64) -> ()
    %sf = func.call @wait_settled(%c5) : (i64) -> i1
    %rf = func.call @wait_display(%c5) : (i64) -> i1
    %okf = arith.andi %sf, %rf : i1
    %e11 = func.call @t_expect(%e10, %okf, %c11) : (i64, i1, i64) -> i64
    func.call @chord(%sup, %cm1, %kf) : (i64, i64, i64) -> ()
    %sf2 = func.call @wait_settled(%c5) : (i64) -> i1
    %hf2 = func.call @wait_halves(%c5, %c0) : (i64, i64) -> i1
    %okf2 = arith.andi %sf2, %hf2 : i1
    %e12 = func.call @t_expect(%e11, %okf2, %c12) : (i64, i1, i64) -> i64
    // Super + V: the shell's window floats in place, the other takes the
    // work area.
    %x5, %y5, %w5r, %h5r = func.call @rect_of(%c5) : (i64) -> (i64, i64, i64, i64)
    func.call @chord(%sup, %cm1, %kv) : (i64, i64, i64) -> ()
    %sa2 = func.call @wait_settled(%c0) : (i64) -> i1
    %wa2 = func.call @wait_whole(%c0) : (i64) -> i1
    %r5 = func.call @rect_is(%c5, %x5, %y5, %w5r, %h5r) : (i64, i64, i64, i64, i64) -> i1
    %okv0 = arith.andi %sa2, %wa2 : i1
    %okv = arith.andi %okv0, %r5 : i1
    %e13 = func.call @t_expect(%e12, %okv, %c13) : (i64, i1, i64) -> i64
    // Super + Q closes the focused (floating) window.
    func.call @chord(%sup, %cm1, %kq) : (i64, i64, i64) -> ()
    %cq = func.call @wait_eq(%c5, %c11, %c1) : (i64, i64, i64) -> i1
    %c14 = arith.constant 14 : i64
    %e14 = func.call @t_expect(%e13, %cq, %c14) : (i64, i1, i64) -> i64
    %fa = func.call @wait_eq(%c0, %c9, %c1) : (i64, i64, i64) -> i1
    %c15 = arith.constant 15 : i64
    %e15 = func.call @t_expect(%e14, %fa, %c15) : (i64, i1, i64) -> i64
    // Super + 2: workspace 1, workspace 0's layer slides out and hides;
    // Super + 1 back.
    %b0 = func.call @lis_take() : () -> i64
    func.call @chord(%sup, %cm1, %k2) : (i64, i64, i64) -> ()
    %w1 = func.call @wait_ws(%c1) : (i64) -> i1
    %hid = func.call @wait_hidden(%c0) : (i64) -> i1
    %okw = arith.andi %w1, %hid : i1
    %c16 = arith.constant 16 : i64
    %e16 = func.call @t_expect(%e15, %okw, %c16) : (i64, i1, i64) -> i64
    %b1 = func.call @lis_take() : () -> i64
    %bws = arith.andi %b1, %evws : i64
    %hbws = arith.cmpi ne, %bws, %c0 : i64
    %c17 = arith.constant 17 : i64
    %e17 = func.call @t_expect(%e16, %hbws, %c17) : (i64, i1, i64) -> i64
    func.call @chord(%sup, %cm1, %k1) : (i64, i64, i64) -> ()
    %w0 = func.call @wait_ws(%c0) : (i64) -> i1
    %sa3 = func.call @wait_settled(%c0) : (i64) -> i1
    %wa3 = func.call @wait_whole(%c0) : (i64) -> i1
    %okw2a = arith.andi %w0, %sa3 : i1
    %okw2 = arith.andi %okw2a, %wa3 : i1
    %c18 = arith.constant 18 : i64
    %e18 = func.call @t_expect(%e17, %okw2, %c18) : (i64, i1, i64) -> i64
    // Super + Shift + 2: the window moves to workspace 1, which shows.
    func.call @chord(%sup, %shift, %k2) : (i64, i64, i64) -> ()
    %w1b = func.call @wait_ws(%c1) : (i64) -> i1
    %sa4 = func.call @wait_settled(%c0) : (i64) -> i1
    %wr = llvm.call @desk_workspaces(%ws) : (!llvm.ptr) -> i64
    %occ = func.call @at(%ws, %c1) : (!llvm.ptr, i64) -> i64
    %okm0 = arith.andi %w1b, %sa4 : i1
    %c19 = arith.constant 19 : i64
    %e19 = func.call @t_expect(%e18, %okm0, %c19) : (i64, i1, i64) -> i64
    %c20 = arith.constant 20 : i64
    %e20 = func.call @t_expect_eq(%e19, %occ, %c2, %c20) : (i64, i64, i64, i64) -> i64
    func.call @chord(%sup, %cm1, %k1) : (i64, i64, i64) -> ()
    %w0b = func.call @wait_ws(%c0) : (i64) -> i1
    %hid2 = func.call @wait_hidden(%c0) : (i64) -> i1
    %okm1 = arith.andi %w0b, %hid2 : i1
    %c21 = arith.constant 21 : i64
    %e21 = func.call @t_expect(%e20, %okm1, %c21) : (i64, i1, i64) -> i64
    // A window on a hidden workspace closes at once.
    %cr = llvm.call @desk_window_close(%ida) : (i64) -> i64
    %ca = func.call @wait_eq(%c0, %c11, %c1) : (i64, i64, i64) -> i1
    %e22 = func.call @t_expect(%e21, %ca, %c22) : (i64, i1, i64) -> i64
    cf.br ^out(%e22 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // A 16 x 8 opaque image (one reference) of colour col, or null.
  func.func private @wide_image(%col: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %n = arith.constant 128 : i64
    %bytes = arith.constant 512 : i64
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %c32 = arith.trunci %col : i64 to i32
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %c32, %p : i32, !llvm.ptr
    }
    %img = llvm.call @scene_image_new(%px, %c16, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %img : !llvm.ptr
  }

  // Waits (3 s) for layer l to be shown, settled, opaque at (x, y, w, h).
  func.func private @wait_layer(%l: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %full = arith.constant 255 : i64
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 5000000 : i64
    %span = arith.constant 3000000000 : i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %span : i64
    %done = scf.while (%ok = %false) : (i1) -> i1 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %end : i64
      %no = arith.xori %ok, %true : i1
      %more = arith.andi %early, %no : i1
      scf.condition(%more) %ok : i1
    } do {
    ^bb0(%ok: i1):
      %r = llvm.call @compositor_layer_state(%l, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %shown = arith.cmpi eq, %r, %c0 : i64
      %ax = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
      %ay = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
      %aw = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
      %ah = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
      %op = func.call @at(%out, %c4) : (!llvm.ptr, i64) -> i64
      %an = func.call @at(%out, %c5) : (!llvm.ptr, i64) -> i64
      %e1 = arith.cmpi eq, %ax, %x : i64
      %e2 = arith.cmpi eq, %ay, %y : i64
      %e3 = arith.cmpi eq, %aw, %w : i64
      %e4 = arith.cmpi eq, %ah, %h : i64
      %e5 = arith.cmpi eq, %op, %full : i64
      %e6 = arith.cmpi eq, %an, %c0 : i64
      %a = arith.andi %e1, %e2 : i1
      %b = arith.andi %e3, %e4 : i1
      %c = arith.andi %e5, %e6 : i1
      %ab = arith.andi %a, %b : i1
      %abc = arith.andi %ab, %c : i1
      %got = arith.andi %abc, %shown : i1
      %no = arith.xori %got, %true : i1
      scf.if %no {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %got : i1
    }
    return %done : i1
  }

  // Waits (3 s) for layer l to be no longer shown.
  func.func private @wait_layer_gone(%l: !llvm.ptr) -> i1 {
    %c6 = arith.constant 6 : i64
    %enoent = arith.constant -2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 5000000 : i64
    %span = arith.constant 3000000000 : i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %span : i64
    %done = scf.while (%ok = %false) : (i1) -> i1 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %end : i64
      %no = arith.xori %ok, %true : i1
      %more = arith.andi %early, %no : i1
      scf.condition(%more) %ok : i1
    } do {
    ^bb0(%ok: i1):
      %r = llvm.call @compositor_layer_state(%l, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %got = arith.cmpi eq, %r, %enoent : i64
      %no = arith.xori %got, %true : i1
      scf.if %no {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %got : i1
    }
    return %done : i1
  }

  func.func @test_desktop_content() -> i64 attributes {test.cases = "desktop"} {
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
    %c16 = arith.constant 16 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %ca = arith.constant 4281310811 : i64
    %cb = arith.constant 4289745706 : i64
    %img1 = func.call @wide_image(%ca) : (i64) -> !llvm.ptr
    %img2 = func.call @wide_image(%cb) : (i64) -> !llvm.ptr
    %layer = llvm.call @compositor_image_layer_new(%img1) : (!llvm.ptr) -> !llvm.ptr
    %m1 = llvm.icmp "ne" %img2, %null : !llvm.ptr
    %m2 = llvm.icmp "ne" %layer, %null : !llvm.ptr
    %made = arith.andi %m1, %m2 : i1
    %e1 = func.call @t_expect(%e0, %made, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^open, ^out(%e1 : i64)
  ^open:
    // Opened with DESK_WIN_CONTENT: no size call until the content comes.
    %app0 = llvm.mlir.addressof @app0 : !llvm.ptr
    %fc = layout.constant @DESK_WIN_CONTENT
    %id = func.call @open(%c0, %app0, %fc) : (i64, !llvm.ptr, i64) -> i64
    %ok_id = arith.cmpi sge, %id, %c0 : i64
    %e2 = func.call @t_expect(%e1, %ok_id, %c2) : (i64, i1, i64) -> i64
    %pause = arith.constant 200000000 : i64
    %sl = llvm.call @sleep_ns(%pause) : (i64) -> i1
    %sz0 = func.call @cw(%c0, %c6) : (i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %sz0, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %r0 = llvm.call @desk_window_content(%id, %layer, %c0, %c8) : (i64, !llvm.ptr, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %r0, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %bad = arith.addi %id, %c1 : i64
    %r1 = llvm.call @desk_window_content(%bad, %layer, %c16, %c8) : (i64, !llvm.ptr, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %r1, %enoent, %c5) : (i64, i64, i64, i64) -> i64
    %big_w = arith.constant 8000 : i64
    %big_h = arith.constant 4000 : i64
    %r2 = llvm.call @desk_window_content(%id, %layer, %big_w, %big_h) : (i64, !llvm.ptr, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %r2, %c0, %c6) : (i64, i64, i64, i64) -> i64
    // It opens over the work area; the content at 2 : 1 inside the
    // border, centred.
    %s1 = func.call @wait_settled(%c0) : (i64) -> i1
    %w1 = func.call @wait_whole(%c0) : (i64) -> i1
    %sw = arith.andi %s1, %w1 : i1
    %e7 = func.call @t_expect(%e6, %sw, %c7) : (i64, i1, i64) -> i64
    %x, %y, %w, %h = func.call @rect_of(%c0) : (i64) -> (i64, i64, i64, i64)
    %bord = layout.constant @TH_BORDER
    %s = llvm.call @compositor_scale() : () -> i64
    %bw = arith.muli %bord, %s : i64
    %b2 = arith.muli %bw, %c2 : i64
    %iw = arith.subi %w, %b2 : i64
    %ih = arith.subi %h, %b2 : i64
    // 2 : 1 fitted: width-bound when iw <= 2 ih.
    %ih2 = arith.muli %ih, %c2 : i64
    %wide = arith.cmpi sle, %iw, %ih2 : i64
    %fh0 = arith.divsi %iw, %c2 : i64
    %fw = arith.select %wide, %iw, %ih2 : i64
    %fh = arith.select %wide, %fh0, %ih : i64
    %dx = arith.subi %iw, %fw : i64
    %dy = arith.subi %ih, %fh : i64
    %hx = arith.divsi %dx, %c2 : i64
    %hy = arith.divsi %dy, %c2 : i64
    %bx = arith.addi %x, %bw : i64
    %by = arith.addi %y, %bw : i64
    %fx = arith.addi %bx, %hx : i64
    %fy = arith.addi %by, %hy : i64
    %placed = func.call @wait_layer(%layer, %fx, %fy, %fw, %fh) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %e8 = func.call @t_expect(%e7, %placed, %c8) : (i64, i1, i64) -> i64
    %r3 = llvm.call @compositor_image_layer_set(%layer, %img2) : (!llvm.ptr, !llvm.ptr) -> i64
    %e9a = func.call @t_expect_eq(%e8, %r3, %c0, %c9) : (i64, i64, i64, i64) -> i64
    // Content that fits keeps its own size, centred.
    %r4 = llvm.call @desk_window_content(%id, %layer, %c16, %c8) : (i64, !llvm.ptr, i64, i64) -> i64
    %sx0 = arith.subi %iw, %c16 : i64
    %sy0 = arith.subi %ih, %c8 : i64
    %sx1 = arith.divsi %sx0, %c2 : i64
    %sy1 = arith.divsi %sy0, %c2 : i64
    %sx = arith.addi %bx, %sx1 : i64
    %sy = arith.addi %by, %sy1 : i64
    %small = func.call @wait_layer(%layer, %sx, %sy, %c16, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %r4ok = arith.cmpi eq, %r4, %c0 : i64
    %smallok = arith.andi %small, %r4ok : i1
    %c12 = arith.constant 12 : i64
    %e9 = func.call @t_expect(%e9a, %smallok, %c12) : (i64, i1, i64) -> i64
    // Closing hides the content with the window.
    %rc = llvm.call @desk_window_close(%id) : (i64) -> i64
    %closed = func.call @wait_eq(%c0, %c11, %c1) : (i64, i64, i64) -> i1
    %e10 = func.call @t_expect(%e9, %closed, %c10) : (i64, i1, i64) -> i64
    %gone = func.call @wait_layer_gone(%layer) : (!llvm.ptr) -> i1
    %e11 = func.call @t_expect(%e10, %gone, %c11) : (i64, i1, i64) -> i64
    llvm.call @compositor_image_layer_free(%layer) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img1) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img2) : (!llvm.ptr) -> ()
    cf.br ^out(%e11 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @test_desktop_pointer() -> i64 attributes {test.cases = "desktop"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %cm1 = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tmot = layout.constant @UI_EV_MOTION
    %btnl = layout.constant @BTN_MOUSE
    %btnr = arith.addi %btnl, %c1 : i64
    %zbar = layout.constant @DESK_Z_BAR
    %barh = layout.constant @TH_BAR_H
    %evs = layout.constant @DESK_EV_SCHEME
    %light = layout.constant @SCHEME_LIGHT
    %darks = layout.constant @SCHEME_DARK
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %sup = func.call @super() : () -> i64
    %app0 = llvm.mlir.addressof @app0 : !llvm.ptr
    %ida = func.call @open(%c0, %app0, %c0) : (i64, !llvm.ptr, i64) -> i64
    %sa = func.call @wait_settled(%c0) : (i64) -> i1
    %e1 = func.call @t_expect(%e0, %sa, %c1) : (i64, i1, i64) -> i64
    %x0, %y0, %w0, %h0 = func.call @rect_of(%c0) : (i64) -> (i64, i64, i64, i64)
    %hw = arith.divsi %w0, %c2 : i64
    %hh = arith.divsi %h0, %c2 : i64
    %cx = arith.addi %x0, %hw : i64
    %cy = arith.addi %y0, %hh : i64
    // A region over the bar's left end.
    %scale = llvm.call @compositor_scale() : () -> i64
    %bh = arith.muli %barh, %scale : i64
    %rw = arith.muli %c10, %bh : i64
    %ops = func.call @ops_table() : () -> !llvm.ptr
    %r3 = func.call @cli_reset(%c3) : (i64) -> !llvm.ptr
    %rg = llvm.call @desk_region_add(%ops, %r3, %c0, %c0, %rw, %bh, %zbar) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %rgok = arith.cmpi sgt, %rg, %c0 : i64
    %e2 = func.call @t_expect(%e1, %rgok, %c2) : (i64, i1, i64) -> i64
    // Pointer into the window: enter; into the region: leave, enter, region
    // coordinates.
    func.call @point(%cx, %cy) : (i64, i64) -> ()
    %en = func.call @wait_ge(%c0, %c16, %c1) : (i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %en, %c3) : (i64, i1, i64) -> i64
    %c7 = arith.constant 7 : i64
    func.call @point(%c10, %c7) : (i64, i64) -> ()
    %rl = func.call @wait_ge(%c0, %c17, %c1) : (i64, i64, i64) -> i1
    %re = func.call @wait_ge(%c3, %c16, %c1) : (i64, i64, i64) -> i1
    %rel = arith.andi %rl, %re : i1
    %e4 = func.call @t_expect(%e3, %rel, %c4) : (i64, i1, i64) -> i64
    %rx = func.call @cw(%c3, %c20) : (i64, i64) -> i64
    %ry = func.call @cw(%c3, %c21) : (i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %rx, %c10, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %ry, %c7, %c6) : (i64, i64, i64, i64) -> i64
    %pr0 = func.call @cw(%c3, %c14) : (i64, i64) -> i64
    func.call @button(%btnl, %c1) : (i64, i64) -> ()
    func.call @button(%btnl, %c0) : (i64, i64) -> ()
    %pr2 = arith.addi %pr0, %c2 : i64
    %rb = func.call @wait_ge(%c3, %c14, %pr2) : (i64, i64, i64) -> i1
    %e7 = func.call @t_expect(%e6, %rb, %c7) : (i64, i1, i64) -> i64
    // Back into the window: a click arrives in window coordinates.
    func.call @point(%cx, %cy) : (i64, i64) -> ()
    %en2 = func.call @wait_ge(%c0, %c16, %c2) : (i64, i64, i64) -> i1
    %pw0 = func.call @cw(%c0, %c14) : (i64, i64) -> i64
    func.call @button(%btnl, %c1) : (i64, i64) -> ()
    func.call @button(%btnl, %c0) : (i64, i64) -> ()
    %pw2 = arith.addi %pw0, %c2 : i64
    %wb = func.call @wait_ge(%c0, %c14, %pw2) : (i64, i64, i64) -> i1
    %okc = arith.andi %en2, %wb : i1
    %c8 = arith.constant 8 : i64
    %e8 = func.call @t_expect(%e7, %okc, %c8) : (i64, i1, i64) -> i64
    %wx = func.call @cw(%c0, %c20) : (i64, i64) -> i64
    %wy = func.call @cw(%c0, %c21) : (i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect_eq(%e8, %wx, %hw, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %wy, %hh, %c10) : (i64, i64, i64, i64) -> i64
    // A Super press on the tiled window is swallowed: the next motion is
    // the only pointer event the window sees.
    %p0 = func.call @cw(%c0, %c14) : (i64, i64) -> i64
    func.call @key(%sup, %c1) : (i64, i64) -> ()
    func.call @button(%btnl, %c1) : (i64, i64) -> ()
    func.call @button(%btnl, %c0) : (i64, i64) -> ()
    func.call @key(%sup, %c0) : (i64, i64) -> ()
    %cx1 = arith.addi %cx, %c1 : i64
    func.call @point(%cx1, %cy) : (i64, i64) -> ()
    %mv = func.call @wait_eq(%c0, %c15, %tmot) : (i64, i64, i64) -> i1
    %p1 = func.call @cw(%c0, %c14) : (i64, i64) -> i64
    %pd = arith.subi %p1, %p0 : i64
    %c11 = arith.constant 11 : i64
    %e11 = func.call @t_expect(%e10, %mv, %c11) : (i64, i1, i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %pd, %c1, %c12) : (i64, i64, i64, i64) -> i64
    // A grab takes keys and the pointer; the ALWAYS binding still fires.
    %r4 = func.call @cli_reset(%c4) : (i64) -> !llvm.ptr
    %g1 = llvm.call @desk_grab(%ops, %r4) : (!llvm.ptr, !llvm.ptr) -> i64
    %g2 = llvm.call @desk_grab(%ops, %r4) : (!llvm.ptr, !llvm.ptr) -> i64
    %c13 = arith.constant 13 : i64
    %e13 = func.call @t_expect_eq(%e12, %g1, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %g2, %ebusy, %c14) : (i64, i64, i64, i64) -> i64
    %k0 = func.call @cw(%c0, %c12) : (i64, i64) -> i64
    %na = llvm.mlir.addressof @n_a : !llvm.ptr
    %ka = func.call @code(%na, %c1) : (!llvm.ptr, i64) -> i64
    %nf12 = llvm.mlir.addressof @n_f12 : !llvm.ptr
    %kf12 = func.call @code(%nf12, %c3) : (!llvm.ptr, i64) -> i64
    %hg = llvm.mlir.addressof @always_hits : !llvm.ptr
    %hits0 = llvm.load %hg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    func.call @tap(%ka) : (i64) -> ()
    func.call @tap(%kf12) : (i64) -> ()
    %gk = func.call @wait_ge(%c4, %c12, %c2) : (i64, i64, i64) -> i1
    %e15 = func.call @t_expect(%e14, %gk, %c15) : (i64, i1, i64) -> i64
    %want1 = arith.addi %hits0, %c1 : i64
    %hw1 = func.call @wait_hits(%want1) : (i64) -> i1
    %e16 = func.call @t_expect(%e15, %hw1, %c16) : (i64, i1, i64) -> i64
    %gkeys = func.call @cw(%c4, %c12) : (i64, i64) -> i64
    %k1 = func.call @cw(%c0, %c12) : (i64, i64) -> i64
    %e17 = func.call @t_expect_eq(%e16, %gkeys, %c2, %c17) : (i64, i64, i64, i64) -> i64
    %e18 = func.call @t_expect_eq(%e17, %k1, %k0, %c18) : (i64, i64, i64, i64) -> i64
    func.call @point(%cx, %cy) : (i64, i64) -> ()
    %gp = func.call @wait_eq(%c4, %c20, %cx) : (i64, i64, i64) -> i1
    %c19 = arith.constant 19 : i64
    %e19 = func.call @t_expect(%e18, %gp, %c19) : (i64, i1, i64) -> i64
    %u1 = llvm.call @desk_ungrab(%r3) : (!llvm.ptr) -> i64
    %u2 = llvm.call @desk_ungrab(%r4) : (!llvm.ptr) -> i64
    %e20 = func.call @t_expect_eq(%e19, %u1, %enoent, %c20) : (i64, i64, i64, i64) -> i64
    %e21 = func.call @t_expect_eq(%e20, %u2, %c0, %c21) : (i64, i64, i64, i64) -> i64
    // Locking takes a grab away (the grabber's focus(0)) and holds the
    // locker's grab: no other grab or ungrab while locked; unlocking
    // leaves no grab.
    %c61 = arith.constant 61 : i64
    %c62 = arith.constant 62 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c66 = arith.constant 66 : i64
    %r4l = func.call @cli_reset(%c4) : (i64) -> !llvm.ptr
    %gl1 = llvm.call @desk_grab(%ops, %r4l) : (!llvm.ptr, !llvm.ptr) -> i64
    %el1 = func.call @t_expect_eq(%e21, %gl1, %c0, %c61) : (i64, i64, i64, i64) -> i64
    func.call @rset(%r4l, %c9, %c1) : (!llvm.ptr, i64, i64) -> ()
    %lk1 = llvm.call @desk_lock(%ops, %r3) : (!llvm.ptr, !llvm.ptr) -> i64
    %lost = func.call @wait_eq(%c4, %c10, %c1) : (i64, i64, i64) -> i1
    %fo = func.call @cw(%c4, %c9) : (i64, i64) -> i64
    %el2a = func.call @t_expect_eq(%el1, %lk1, %c0, %c62) : (i64, i64, i64, i64) -> i64
    %el2 = func.call @t_expect(%el2a, %lost, %c62) : (i64, i1, i64) -> i64
    %el3 = func.call @t_expect_eq(%el2, %fo, %c0, %c63) : (i64, i64, i64, i64) -> i64
    %gl2 = llvm.call @desk_grab(%ops, %r4l) : (!llvm.ptr, !llvm.ptr) -> i64
    %lk2 = llvm.call @desk_lock(%ops, %r4l) : (!llvm.ptr, !llvm.ptr) -> i64
    %ul0 = llvm.call @desk_ungrab(%r3) : (!llvm.ptr) -> i64
    %ul1 = llvm.call @desk_unlock(%r4l) : (!llvm.ptr) -> i64
    %el4a = func.call @t_expect_eq(%el3, %gl2, %ebusy, %c64) : (i64, i64, i64, i64) -> i64
    %el4 = func.call @t_expect_eq(%el4a, %lk2, %ebusy, %c64) : (i64, i64, i64, i64) -> i64
    %el5a = func.call @t_expect_eq(%el4, %ul0, %ebusy, %c65) : (i64, i64, i64, i64) -> i64
    %el5 = func.call @t_expect_eq(%el5a, %ul1, %enoent, %c65) : (i64, i64, i64, i64) -> i64
    %lk0 = llvm.call @desk_unlock(%r3) : (!llvm.ptr) -> i64
    %ul2 = llvm.call @desk_ungrab(%r3) : (!llvm.ptr) -> i64
    %el6a = func.call @t_expect_eq(%el5, %lk0, %c0, %c66) : (i64, i64, i64, i64) -> i64
    %el6 = func.call @t_expect_eq(%el6a, %ul2, %enoent, %c66) : (i64, i64, i64, i64) -> i64
    %lkd = llvm.call @desk_locked() : () -> i1
    %true_l = arith.constant true
    %unl = arith.xori %lkd, %true_l : i1
    %c67 = arith.constant 67 : i64
    %e21l = func.call @t_expect(%el6, %unl, %c67) : (i64, i1, i64) -> i64
    // The scheme reaches windows, regions and listeners.
    %lb = func.call @lis_take() : () -> i64
    %ts = func.call @theme_set_scheme(%light) : (i64) -> i64
    %ws = func.call @wait_ge(%c0, %c18, %c1) : (i64, i64, i64) -> i1
    %rs = func.call @wait_ge(%c3, %c18, %c1) : (i64, i64, i64) -> i1
    %ts2 = func.call @theme_set_scheme(%darks) : (i64) -> i64
    %wrs = arith.andi %ws, %rs : i1
    %c22 = arith.constant 22 : i64
    %e22 = func.call @t_expect(%e21l, %wrs, %c22) : (i64, i1, i64) -> i64
    %lb2 = func.call @lis_take() : () -> i64
    %bs = arith.andi %lb2, %evs : i64
    %hbs = arith.cmpi ne, %bs, %c0 : i64
    %c23 = arith.constant 23 : i64
    %e23 = func.call @t_expect(%e22, %hbs, %c23) : (i64, i1, i64) -> i64
    // Super + V floats it; Super + drag moves it by (40, 30).
    %nv = llvm.mlir.addressof @n_v : !llvm.ptr
    %kv = func.call @code(%nv, %c1) : (!llvm.ptr, i64) -> i64
    func.call @chord(%sup, %cm1, %kv) : (i64, i64, i64) -> ()
    %sf = func.call @wait_settled(%c0) : (i64) -> i1
    %fx, %fy, %fw, %fh = func.call @rect_of(%c0) : (i64) -> (i64, i64, i64, i64)
    %c40 = arith.constant 40 : i64
    %c30 = arith.constant 30 : i64
    func.call @point(%cx, %cy) : (i64, i64) -> ()
    func.call @key(%sup, %c1) : (i64, i64) -> ()
    func.call @button(%btnl, %c1) : (i64, i64) -> ()
    %mx = arith.addi %cx, %c40 : i64
    %my = arith.addi %cy, %c30 : i64
    func.call @point(%mx, %my) : (i64, i64) -> ()
    func.call @button(%btnl, %c0) : (i64, i64) -> ()
    func.call @key(%sup, %c0) : (i64, i64) -> ()
    %nx = arith.addi %fx, %c40 : i64
    %ny = arith.addi %fy, %c30 : i64
    %rm = func.call @wait_rect(%c0, %nx, %ny, %fw, %fh) : (i64, i64, i64, i64, i64) -> i1
    %okm = arith.andi %sf, %rm : i1
    %c24 = arith.constant 24 : i64
    %e24 = func.call @t_expect(%e23, %okm, %c24) : (i64, i1, i64) -> i64
    // Super + right-drag resizes it by (50, 20); size is called once.
    %c50 = arith.constant 50 : i64
    %sz0 = func.call @cw(%c0, %c6) : (i64, i64) -> i64
    func.call @key(%sup, %c1) : (i64, i64) -> ()
    func.call @button(%btnr, %c1) : (i64, i64) -> ()
    %rx2 = arith.addi %mx, %c50 : i64
    %ry2 = arith.addi %my, %c20 : i64
    func.call @point(%rx2, %ry2) : (i64, i64) -> ()
    func.call @button(%btnr, %c0) : (i64, i64) -> ()
    func.call @key(%sup, %c0) : (i64, i64) -> ()
    %nw = arith.addi %fw, %c50 : i64
    %nh = arith.addi %fh, %c20 : i64
    %sz1 = arith.addi %sz0, %c1 : i64
    %gsz = func.call @wait_ge(%c0, %c6, %sz1) : (i64, i64, i64) -> i1
    %rr = func.call @wait_rect(%c0, %nx, %ny, %nw, %nh) : (i64, i64, i64, i64, i64) -> i1
    %szn = func.call @cw(%c0, %c6) : (i64, i64) -> i64
    %okr = arith.andi %gsz, %rr : i1
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %e25 = func.call @t_expect(%e24, %okr, %c25) : (i64, i1, i64) -> i64
    %e26 = func.call @t_expect_eq(%e25, %szn, %sz1, %c26) : (i64, i64, i64, i64) -> i64
    // Clean up.
    %rr1 = llvm.call @desk_region_remove(%rg) : (i64) -> i64
    %rr2 = llvm.call @desk_region_remove(%rg) : (i64) -> i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %e27 = func.call @t_expect_eq(%e26, %rr1, %c0, %c27) : (i64, i64, i64, i64) -> i64
    %e28 = func.call @t_expect_eq(%e27, %rr2, %enoent, %c28) : (i64, i64, i64, i64) -> i64
    %cr = llvm.call @desk_window_close(%ida) : (i64) -> i64
    %c11b = arith.constant 11 : i64
    %ca = func.call @wait_eq(%c0, %c11b, %c1) : (i64, i64, i64) -> i1
    %c29 = arith.constant 29 : i64
    %e29 = func.call @t_expect(%e28, %ca, %c29) : (i64, i1, i64) -> i64
    cf.br ^out(%e29 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Opens a floating window of pref_w x pref_h for record k (reset first)
  // with app id app: handle.
  func.func private @open_float(%k: i64, %app: !llvm.ptr, %pw: i64, %ph: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %c22 = arith.constant 22 : i64
    %fl = layout.constant @DESK_WIN_FLOAT
    %r = func.call @cli_reset(%k) : (i64) -> !llvm.ptr
    %ops = func.call @ops_table() : () -> !llvm.ptr
    %t = llvm.mlir.addressof @title_b : !llvm.ptr
    %id = llvm.call @desk_window_open(%ops, %r, %app, %t, %c6, %fl, %pw, %ph) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @rset(%r, %c22, %id) : (!llvm.ptr, i64, i64) -> ()
    return %id : i64
  }

  func.func @test_desktop_float_ranks() -> i64 attributes {test.cases = "desktop"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %btnl = layout.constant @BTN_MOUSE
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %sup = func.call @super() : () -> i64
    %nshift = llvm.mlir.addressof @n_shift : !llvm.ptr
    %c7 = arith.constant 7 : i64
    %shift = func.call @code(%nshift, %c7) : (!llvm.ptr, i64) -> i64
    %n2 = llvm.mlir.addressof @n_2 : !llvm.ptr
    %k2 = func.call @code(%n2, %c1) : (!llvm.ptr, i64) -> i64
    %app0 = llvm.mlir.addressof @app0 : !llvm.ptr
    %app1 = llvm.mlir.addressof @app1 : !llvm.ptr
    %app2 = llvm.mlir.addressof @app2 : !llvm.ptr
    // A (record 0, small) floats on workspace 0; B and C (records 1, 2,
    // half the work area, the same rect around A's) on workspace 1, C
    // raised last.  Workspace 0 again: A focused there, ranked below B, C.
    %sw0 = llvm.call @desk_workspace_switch(%c0) : (i64) -> i64
    %ida = func.call @open_float(%c0, %app0, %c64, %c64) : (i64, !llvm.ptr, i64, i64) -> i64
    %sa = func.call @wait_settled(%c0) : (i64) -> i1
    %sw1 = llvm.call @desk_workspace_switch(%c1) : (i64) -> i64
    %idb = func.call @open_float(%c1, %app1, %c0, %c0) : (i64, !llvm.ptr, i64, i64) -> i64
    %sb = func.call @wait_settled(%c1) : (i64) -> i1
    %idc = func.call @open_float(%c2, %app2, %c0, %c0) : (i64, !llvm.ptr, i64, i64) -> i64
    %sc = func.call @wait_settled(%c2) : (i64) -> i1
    %sw2 = llvm.call @desk_workspace_switch(%c0) : (i64) -> i64
    %w0 = func.call @wait_ws(%c0) : (i64) -> i1
    %ok1a = arith.andi %sa, %sb : i1
    %ok1b = arith.andi %ok1a, %sc : i1
    %ok1 = arith.andi %ok1b, %w0 : i1
    %e1 = func.call @t_expect(%e0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Super + Shift + 2 moves A to workspace 1 and follows it: A goes on
    // top, B and C keep their order (C above B).
    func.call @chord(%sup, %shift, %k2) : (i64, i64, i64) -> ()
    %w1 = func.call @wait_ws(%c1) : (i64) -> i1
    %sa2 = func.call @wait_settled(%c0) : (i64) -> i1
    %ok2 = arith.andi %w1, %sa2 : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // A click inside B and C but outside A reaches C, the upper one.
    %bx, %by, %bw, %bh = func.call @rect_of(%c1) : (i64) -> (i64, i64, i64, i64)
    %px = arith.addi %bx, %c8 : i64
    %py = arith.addi %by, %c8 : i64
    func.call @point(%px, %py) : (i64, i64) -> ()
    func.call @button(%btnl, %c1) : (i64, i64) -> ()
    func.call @button(%btnl, %c0) : (i64, i64) -> ()
    %fc = func.call @wait_eq(%c2, %c9, %c1) : (i64, i64, i64) -> i1
    %fb = func.call @cw(%c1, %c9) : (i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %e3 = func.call @t_expect(%e2, %fc, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %fb, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // Clean up.
    %x1 = llvm.call @desk_window_close(%ida) : (i64) -> i64
    %x2 = llvm.call @desk_window_close(%idb) : (i64) -> i64
    %x3 = llvm.call @desk_window_close(%idc) : (i64) -> i64
    %ga = func.call @wait_eq(%c0, %c11, %c1) : (i64, i64, i64) -> i1
    %gb = func.call @wait_eq(%c1, %c11, %c1) : (i64, i64, i64) -> i1
    %gc = func.call @wait_eq(%c2, %c11, %c1) : (i64, i64, i64) -> i1
    %sw3 = llvm.call @desk_workspace_switch(%c0) : (i64) -> i64
    %g0 = arith.andi %ga, %gb : i1
    %g = arith.andi %g0, %gc : i1
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect(%e4, %g, %c5) : (i64, i1, i64) -> i64
    cf.br ^out(%e5 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Prints "DESKTOP KEYS <combo>" for the host helper.
  // shellwin_stat(key) == v within 10 s (the shell window's session
  // loads its history from the store).
  func.func private @shell_wait(%key: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 2000 : i64
    %ms = arith.constant 5000000 : i64
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %s = llvm.call @shellwin_stat(%key) : (i64) -> i64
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

  // The shell window opened (its line editable) and has the focus.
  func.func private @shell_opened() -> i1 {
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %ks = layout.constant @SHW_ST_STATE
    %idle = layout.constant @SHW_S_IDLE
    %op = func.call @shell_wait(%ks, %idle) : (i64, i64) -> i1
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %an = llvm.call @desk_focused_app(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %app = llvm.mlir.addressof @app_shell : !llvm.ptr
    %eq = func.call @t_memeq_n(%buf, %app, %an, %c5) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %r = arith.andi %op, %eq : i1
    return %r : i1
  }

  // The shell window closed and freed.
  func.func private @shell_gone() -> i1 {
    %m1 = arith.constant -1 : i64
    %ks = layout.constant @SHW_ST_STATE
    %r = func.call @shell_wait(%ks, %m1) : (i64, i64) -> i1
    return %r : i1
  }

  func.func private @ask_keys(%combo: !llvm.ptr) {
    %m = llvm.mlir.addressof @msg_keys : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%combo) : (!llvm.ptr) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Prints "DESKTOP CLICK x y w h" (w x h the display).
  func.func private @ask_click(%x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @desk_display(%out) : (!llvm.ptr) -> i64
    %w = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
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

  // Waits for the helper's input: longer than the in-guest waits (QMP).
  func.func private @wait_long(%kind: i64, %k: i64, %i: i64, %v: i64) -> i1 {
    %span = arith.constant 15000000000 : i64
    %r = func.call @wait_span(%kind, %k, %i, %v, %span) : (i64, i64, i64, i64, i64) -> i1
    return %r : i1
  }

  func.func @test_desktop_input() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %hold = arith.constant 3000000000 : i64
    %settle = arith.constant 300000000 : i64
    %u = func.call @up() : () -> i64
    %skip = arith.cmpi eq, %u, %c1 : i64
    cf.cond_br %skip, ^skip, ^run
  ^skip:
    %m = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    cf.br ^out(%sk : i64)
  ^run:
    %e0 = func.call @t_expect_eq(%c0, %u, %c0, %u) : (i64, i64, i64, i64) -> i64
    %app0 = llvm.mlir.addressof @app0 : !llvm.ptr
    %app1 = llvm.mlir.addressof @app1 : !llvm.ptr
    %ida = func.call @open(%c0, %app0, %c0) : (i64, !llvm.ptr, i64) -> i64
    %sa0 = func.call @wait_settled(%c0) : (i64) -> i1
    %idb = func.call @open(%c1, %app1, %c0) : (i64, !llvm.ptr, i64) -> i64
    %sb = func.call @wait_settled(%c1) : (i64) -> i1
    %sa = func.call @wait_settled(%c0) : (i64) -> i1
    %ok1a = arith.andi %sa0, %sb : i1
    %ok1 = arith.andi %ok1a, %sa : i1
    %e1 = func.call @t_expect(%e0, %ok1, %c1) : (i64, i1, i64) -> i64
    // A tablet click on the left window focuses it.
    %x0, %y0, %w0, %h0 = func.call @rect_of(%c0) : (i64) -> (i64, i64, i64, i64)
    %hw = arith.divsi %w0, %c2 : i64
    %hh = arith.divsi %h0, %c2 : i64
    %cx = arith.addi %x0, %hw : i64
    %cy = arith.addi %y0, %hh : i64
    func.call @ask_click(%cx, %cy) : (i64, i64) -> ()
    %c1k = arith.constant 1 : i64
    %fa = func.call @wait_long(%c1k, %c0, %c9, %c1) : (i64, i64, i64, i64) -> i1
    %e2 = func.call @t_expect(%e1, %fa, %c2) : (i64, i1, i64) -> i64
    // Super + 2, Super + 1.
    %s2 = llvm.mlir.addressof @combo_super_2 : !llvm.ptr
    func.call @ask_keys(%s2) : (!llvm.ptr) -> ()
    %c4k = arith.constant 4 : i64
    %w1 = func.call @wait_long(%c4k, %c0, %c0, %c1) : (i64, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %w1, %c3) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @combo_super_1 : !llvm.ptr
    func.call @ask_keys(%s1) : (!llvm.ptr) -> ()
    %ws0 = func.call @wait_long(%c4k, %c0, %c0, %c0) : (i64, i64, i64, i64) -> i1
    %e4 = func.call @t_expect(%e3, %ws0, %c4) : (i64, i1, i64) -> i64
    // Super + Return: the shell window; Super + Q closes it.
    %sr = llvm.mlir.addressof @combo_super_ret : !llvm.ptr
    func.call @ask_keys(%sr) : (!llvm.ptr) -> ()
    %op = func.call @shell_opened() : () -> i1
    %e5 = func.call @t_expect(%e4, %op, %c5) : (i64, i1, i64) -> i64
    %sq = llvm.mlir.addressof @combo_super_q : !llvm.ptr
    func.call @ask_keys(%sq) : (!llvm.ptr) -> ()
    %cl = func.call @shell_gone() : () -> i1
    %c7 = arith.constant 7 : i64
    %e6 = func.call @t_expect(%e5, %cl, %c7) : (i64, i1, i64) -> i64
    // The settled two windows, reported and held for the screendump.
    %sa2 = func.call @wait_settled(%c0) : (i64) -> i1
    %sb2 = func.call @wait_settled(%c1) : (i64) -> i1
    %h2 = func.call @wait_halves(%c0, %c1) : (i64, i64) -> i1
    %ok8a = arith.andi %sa2, %sb2 : i1
    %ok8 = arith.andi %ok8a, %h2 : i1
    %c8 = arith.constant 8 : i64
    %e7 = func.call @t_expect(%e6, %ok8, %c8) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag_desktop : !llvm.ptr
    %rr = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %e8 = func.call @t_expect_eq(%e7, %rr, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %sl0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %held = llvm.mlir.addressof @msg_held : !llvm.ptr
    llvm.call @puts(%held) : (!llvm.ptr) -> ()
    %sl1 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    %cra = llvm.call @desk_window_close(%ida) : (i64) -> i64
    %crb = llvm.call @desk_window_close(%idb) : (i64) -> i64
    %ca = func.call @wait_eq(%c0, %c11, %c1) : (i64, i64, i64) -> i1
    %cb = func.call @wait_eq(%c1, %c11, %c1) : (i64, i64, i64) -> i1
    %cab = arith.andi %ca, %cb : i1
    %c10 = arith.constant 10 : i64
    %e9 = func.call @t_expect(%e8, %cab, %c10) : (i64, i1, i64) -> i64
    cf.br ^out(%e9 : i64)
  ^out(%res: i64):
    return %res : i64
  }
}
