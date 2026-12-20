// The launcher overlay (docs/DESIGN.md Launcher, Motion): Super + Space opens a
// frosted panel over everything but the lock screen, a query field and up
// to TH_LAUNCHER_ROWS result rows from the launcher's search model
// (desktop/launcher.mlir); Enter runs the selected result.
//
// Look.  A producer surface (render/surface.mlir) of TH_LAUNCHER_W x
// (2 TH_SP_SM + TH_LAUNCHER_ROW + 1 px + TH_SP_SM + TH_LAUNCHER_ROWS
// TH_LAUNCHER_ROW + TH_SP_SM) logical pixels times compositor_scale(),
// shown as a compositor layer at DESK_Z_OVERLAY, horizontally centred
// with its top at TH_LAUNCHER_TOP_PM / 1000 of the display height,
// TH_R_WINDOW corners, MATERIAL_FROST and SHADOW_OVERLAY (the compositor
// draws the blurred wallpaper, the vibrancy tint and the top highlight).
// Its scene, on a transparent background, holds a fixed set of commands
// edited in place (render/scene.mlir: an edit to unchanged values damages
// nothing): the query in Title (FACE_SANS_SEMIBOLD) with a TH_ACCENT
// caret TH_SP_XXS wide (the placeholder "Search" in TH_INK3 while the
// query is empty), a TH_HAIRLINE separator, the selection (TH_SELECTION,
// TH_R_CONTROL corners) and per row: the label in Body as LUI_RUNS text
// commands alternating FACE_SANS and FACE_SANS_SEMIBOLD, so the runs of
// matched characters (the model's match positions) are emphasised (a
// label wider than its column is ellipsized and shown plain), the detail
// in Caption TH_INK2 below it, and the synopsis right-aligned in Mono
// TH_INK2 (ellipsized to 2/5 of the row).  Every size is a token times
// the scale, every colour theme_color of a role; a scheme or display
// change rebuilds the scene (the next open, or at once while shown, by
// compositor_layer_swap).
//
// Motion: opening shows the layer at TH_PM_LAUNCHER_SCALE of its rect,
// centred, at opacity 0 and animates it to its rect at 255 over
// TH_MS_LAUNCHER, ease-out-quint; closing animates back and hides
// (COMP_ANIM_HIDE).  Reduced motion is the compositor's.
//
// Input: the Super + Space binding (desk_bind, hub task) takes the
// desktop's grab (desk_grab), so every key, text and pointer event goes
// to the overlay while it is open; the grab's callbacks only queue the
// events (LUI_QUEUE, under @lock) and wake the launcher task, which does
// everything else, so the hub task never blocks.  Keys: Escape or Super +
// Space close; Up / Shift + Tab and Down / Tab move the selection; Enter
// runs; Left, Right, Home, End, Backspace, Delete (Ctrl: by word) and
// Ctrl + U edit the query through a line editor (apps/lineedit.mlir:
// le_create(null, ...), le_action, le_insert); text events with no Ctrl,
// Alt or Super insert.  Pointer: hovering a row selects it, a click runs
// it, a click outside the panel closes, the wheel moves the selection.
// The empty query lists the LUI_RECENT most recent uses (docs/DESIGN.md).
// When the hub takes the grab away (the screen locks: focus(0) on the
// grab client) the layer is hidden at once, without an ungrab.
//
// Running (in the launcher task): a command whose synopsis has a required
// argument ("<") is completed into the query ("name ") instead; anything
// else runs by launcher_exec (the shell window's runner for commands and
// lines, the action's fn, desk_app_launch for apps).  On success the use
// is recorded (launcher_record_use at desk_time_s(); 0 without a wall
// clock, which leaves recency out but keeps the counts), saved
// (launcher_recent_save; without a store, -EAGAIN, uses last for the boot)
// and the overlay closes; on failure it stays open and the selected row's
// detail says why in TH_CRITICAL: "No shell available" (-ENODEV: no
// runner registered) or "Failed, error N".
//
// The index (commands, registered actions, apps from desk_apps) is built
// at the first open and again after DESK_EV_APPS or a new registration.
// The launcher registers its own actions: theme-dark / theme-light
// (settings_set SET_SCHEME), reduced-motion (SET_MOTION toggled),
// poweroff / reboot (the shell's commands of the same names run in a
// script session, apps/shell.mlir sh_session_new(SH_SESSION_SCRIPT), so
// the shell quiesces as for its own command line).
//
// API:
//   launcher_start() -> 0 | -EBUSY (started) | -ENODEV (no desktop) |
//       -ENOMEM | desk_bind's or desk_listen's error: kmain, after
//       desktop_boot.  Prints "launcher: ..." for recent uses that could
//       not be loaded (other than none stored or no store) and for actions
//       that could not be registered
//   launcher_ui_info(out) -> 0 | -ENODEV (not started): out = {shown,
//       results, selected, query bytes of the last commit, animating}
//       (5 x i64), a snapshot for tests
// Costs: an edit O(items * fuzzy match) for the query (the previous
// query's matches only when the edit appends) plus the changed
// rows' text layouts; idle: nothing (the task sleeps on its wait object).
// State: @lui (guest/layout/launcher.mlir), allocated once.
module {
  llvm.mlir.global internal @lui_state() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal constant @s_search("Search")
  llvm.mlir.global internal constant @s_noshell("No shell available")
  llvm.mlir.global internal constant @s_failed("Failed, error ")
  llvm.mlir.global internal constant @s_load("launcher: recent uses not loaded, error \00")
  llvm.mlir.global internal constant @s_save("launcher: recent uses not saved, error \00")
  llvm.mlir.global internal constant @s_reg("launcher: action not registered, error \00")
  llvm.mlir.global internal constant @s_lost("launcher: input events dropped \00")
  llvm.mlir.global internal constant @s_build("launcher: overlay not built, error \00")
  llvm.mlir.global internal constant @s_nl("\0A\00")
  llvm.mlir.global internal constant @a_dark("theme-dark\00")
  llvm.mlir.global internal constant @a_dark_l("Dark Theme\00")
  llvm.mlir.global internal constant @a_light("theme-light\00")
  llvm.mlir.global internal constant @a_light_l("Light Theme\00")
  llvm.mlir.global internal constant @a_motion("reduced-motion\00")
  llvm.mlir.global internal constant @a_motion_l("Reduced Motion\00")
  llvm.mlir.global internal constant @a_off("poweroff\00")
  llvm.mlir.global internal constant @a_off_l("Power Off\00")
  llvm.mlir.global internal constant @a_reboot("reboot\00")
  llvm.mlir.global internal constant @a_reboot_l("Reboot\00")
  llvm.mlir.global internal constant @a_super_space("Super+Space\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @fmt_i64(!llvm.ptr, i64, i64) -> i64
  llvm.func @le_create(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @le_action(!llvm.ptr, i64) -> i64
  llvm.func @le_insert(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_len(!llvm.ptr) -> i64
  llvm.func @le_cursor(!llvm.ptr) -> i64
  llvm.func @le_text(!llvm.ptr) -> !llvm.ptr
  llvm.func @le_reset(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @text_ellipsize(i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @theme_color(i64) -> i64
  llvm.func @desk_hub_state() -> !llvm.ptr
  llvm.func @desk_bind(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_grab(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_ungrab(!llvm.ptr) -> i64
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @desk_time_s() -> i64
  llvm.func @desk_apps(!llvm.ptr, i64) -> i64
  llvm.func @settings_set(i64, i64) -> i64
  llvm.func @settings_get(i64) -> i64
  func.func private @launcher_new() -> !llvm.ptr
  func.func private @launcher_index_build(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @launcher_query(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @launcher_record_use(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @launcher_recent_load(!llvm.ptr) -> i64
  func.func private @launcher_recent_save(!llvm.ptr) -> i64
  func.func private @launcher_registry() -> !llvm.ptr
  func.func private @launcher_action_add(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @launcher_exec(!llvm.ptr, i64, !llvm.ptr, i64) -> i64

  //===-- helpers -----------------------------------------------------------===//

  func.func private @say(%m: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %neg = arith.cmpi slt, %e, %c0 : i64
    %ne = arith.subi %c0, %e : i64
    %v = arith.select %neg, %ne, %e : i64
    llvm.call @putu64(%v) : (i64) -> ()
    %nl = llvm.mlir.addressof @s_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  func.func private @row(%ui: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %ui, @lui::@rows[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @res(%ui: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %ui, @lui::@res[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @ld8u(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  // Logical pixels v at scale s.
  func.func private @px(%ui: !llvm.ptr, %v: i64) -> i64 {
    %s = layout.load %ui, @lui::@scale : !llvm.ptr -> i64
    %r = arith.muli %v, %s : i64
    return %r : i64
  }

  // Advance width of str in face at px (0 for an empty or unmeasurable
  // string: a layout failure leaves the text where it was).
  func.func private @advance(%face: i64, %px: i64, %str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %some = arith.cmpi sgt, %len, %c0 : i64
    %r = scf.if %some -> (i64) {
      %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %e = llvm.call @text_measure(%face, %px, %str, %len, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %w = llvm.load %out : !llvm.ptr -> i64
      %v = arith.select %ok, %w, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // str fitted into max_w pixels (text_ellipsize into @text): the bytes
  // to show and their count.
  func.func private @fit_text(%ui: !llvm.ptr, %face: i64, %px: i64, %str: !llvm.ptr, %len: i64, %max: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %buf = layout.addr %ui, @lui::@text : !llvm.ptr
    %cap = layout.constant @LUI_TEXT
    %some = arith.cmpi sgt, %len, %c0 : i64
    %r:2 = scf.if %some -> (!llvm.ptr, i64) {
      %n = llvm.call @text_ellipsize(%face, %px, %str, %len, %max, %buf, %cap) : (i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %n, %c0 : i64
      %m = arith.select %ok, %n, %c0 : i64
      scf.yield %buf, %m : !llvm.ptr, i64
    } else {
      scf.yield %str, %c0 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // Bytes of the UTF-8 sequence led by byte b.
  func.func private @cplen(%b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %x80 = arith.constant 128 : i64
    %xe0 = arith.constant 224 : i64
    %xf0 = arith.constant 240 : i64
    %a = arith.cmpi ult, %b, %x80 : i64
    %bb = arith.cmpi ult, %b, %xe0 : i64
    %cc = arith.cmpi ult, %b, %xf0 : i64
    %r0 = arith.select %cc, %c3, %c4 : i64
    %r1 = arith.select %bb, %c2, %r0 : i64
    %r = arith.select %a, %c1, %r1 : i64
    return %r : i64
  }

  //===-- event queue (hub task -> launcher task) -------------------------------===//

  func.func private @kick(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %w = layout.addr %ui, @lui::@wake : !llvm.ptr
    work.wake %w, %c0
    return
  }

  func.func private @post_bits(%ui: !llvm.ptr, %bits: i64) {
    %p = layout.addr %ui, @lui::@bits : !llvm.ptr
    %o = llvm.atomicrmw _or %p, %bits acq_rel : !llvm.ptr, i64
    func.call @kick(%ui) : (!llvm.ptr) -> ()
    return
  }

  // Queues a copy of ev with position (x, y); counts it lost when full.
  func.func private @enqueue(%ui: !llvm.ptr, %ev: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %cap = layout.constant @LUI_QUEUE
    %esz = layout.size @ui_event
    %lk = layout.addr %ui, @lui::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %h = layout.load %ui, @lui::@head : !llvm.ptr -> i64
    %t = layout.load %ui, @lui::@tail : !llvm.ptr -> i64
    %used = arith.subi %t, %h : i64
    %room = arith.cmpi slt, %used, %cap : i64
    scf.if %room {
      %slot = arith.remui %t, %cap : i64
      %d = layout.addr %ui, @lui::@q[%slot] : !llvm.ptr
      %x = llvm.call @memcpy(%d, %ev, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t1 = arith.addi %t, %c1 : i64
      layout.store %t1, %ui, @lui::@tail : i64, !llvm.ptr
    } else {
      %l = layout.load %ui, @lui::@lost : !llvm.ptr -> i64
      %l1 = arith.addi %l, %c1 : i64
      layout.store %l1, %ui, @lui::@lost : i64, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    func.call @kick(%ui) : (!llvm.ptr) -> ()
    return
  }

  // Takes the oldest queued event into ev: 1, or 0 when none.
  func.func private @dequeue(%ui: !llvm.ptr, %ev: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %cap = layout.constant @LUI_QUEUE
    %esz = layout.size @ui_event
    %lk = layout.addr %ui, @lui::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %h = layout.load %ui, @lui::@head : !llvm.ptr -> i64
    %t = layout.load %ui, @lui::@tail : !llvm.ptr -> i64
    %some = arith.cmpi slt, %h, %t : i64
    scf.if %some {
      %slot = arith.remui %h, %cap : i64
      %s = layout.addr %ui, @lui::@q[%slot] : !llvm.ptr
      %x = llvm.call @memcpy(%ev, %s, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %h1 = arith.addi %h, %c1 : i64
      layout.store %h1, %ui, @lui::@head : i64, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %some : i1
  }

  //===-- hub task callbacks -------------------------------------------------===//

  // Super + Space while closed: take the grab, then the task opens.
  func.func private @on_toggle(%ui: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gp = layout.addr %ui, @lui::@grabbed : !llvm.ptr
    %g = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %free = arith.cmpi eq, %g, %c0 : i64
    scf.if %free {
      %cl = layout.addr %ui, @lui::@client : !llvm.ptr
      %r = llvm.call @desk_grab(%cl, %ui) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.if %ok {
        llvm.store %c1, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %b = layout.constant @LUI_B_OPEN
        func.call @post_bits(%ui, %b) : (!llvm.ptr, i64) -> ()
      }
    }
    return %c1 : i64
  }

  // focus(0) on the grab client: the hub ended the grab (the screen
  // locks); the overlay goes away at once.
  func.func private @on_focus(%ui: !llvm.ptr, %on: i64) {
    %c0 = arith.constant 0 : i64
    %lost = arith.cmpi eq, %on, %c0 : i64
    scf.if %lost {
      %gp = layout.addr %ui, @lui::@grabbed : !llvm.ptr
      llvm.store %c0, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %b = layout.constant @LUI_B_LOST
      func.call @post_bits(%ui, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @on_key(%ui: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    func.call @enqueue(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c1 : i64
  }

  func.func private @on_text(%ui: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%ev, %z, %esz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %t = layout.constant @UI_EV_TEXT
    %t8 = arith.trunci %t : i64 to i8
    layout.store %t8, %ev, @ui_event::@type : i8, !llvm.ptr
    %m = arith.minsi %n, %c4 : i64
    %m32 = arith.trunci %m : i64 to i32
    layout.store %m32, %ev, @ui_event::@code : i32, !llvm.ptr
    %d = layout.addr %ev, @ui_event::@text : !llvm.ptr
    %x = llvm.call @memcpy(%d, %p, %m) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @enqueue(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func private @on_pointer(%ui: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %esz = layout.size @ui_event
    %cp = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c = llvm.call @memcpy(%cp, %ev, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %x32 = arith.trunci %x : i64 to i32
    %y32 = arith.trunci %y : i64 to i32
    layout.store %x32, %cp, @ui_event::@x : i32, !llvm.ptr
    layout.store %y32, %cp, @ui_event::@y : i32, !llvm.ptr
    func.call @enqueue(%ui, %cp) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func private @on_desk(%ui: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %apps = layout.constant @DESK_EV_APPS
    %sch = layout.constant @DESK_EV_SCHEME
    %disp = layout.constant @DESK_EV_DISPLAY
    %ba = layout.constant @LUI_B_APPS
    %bs = layout.constant @LUI_B_STYLE
    %a = arith.andi %bits, %apps : i64
    %st0 = arith.ori %sch, %disp : i64
    %s = arith.andi %bits, %st0 : i64
    %ha = arith.cmpi ne, %a, %c0 : i64
    %hs = arith.cmpi ne, %s, %c0 : i64
    %b0 = arith.select %ha, %ba, %c0 : i64
    %b1 = arith.select %hs, %bs, %c0 : i64
    %b = arith.ori %b0, %b1 : i64
    %any = arith.cmpi ne, %b, %c0 : i64
    scf.if %any {
      func.call @post_bits(%ui, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- index and scene (launcher task) --------------------------------------===//

  func.func private @reindex(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %lx = layout.load %ui, @lui::@lx : !llvm.ptr -> !llvm.ptr
    %apps = layout.load %ui, @lui::@apps : !llvm.ptr -> !llvm.ptr
    %max = layout.constant @DESK_APPS
    %n0 = llvm.call @desk_apps(%apps, %max) : (!llvm.ptr, i64) -> i64
    %n = arith.maxsi %n0, %c0 : i64
    %reg = func.call @launcher_registry() : () -> !llvm.ptr
    %cp = layout.addr %reg, @la_registry::@count : !llvm.ptr
    %nact = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    layout.store %nact, %ui, @lui::@nacts : i64, !llvm.ptr
    %r = func.call @launcher_index_build(%lx, %reg, %apps, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @s_build : !llvm.ptr
      func.call @say(%m, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Panel geometry from the display: {x, y, w, h} into @x .. @h and the
  // scale.
  func.func private @geometry(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c1000 = arith.constant 1000 : i64
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %dw = func.call @ld64(%d, %c0) : (!llvm.ptr, i64) -> i64
    %dh = func.call @ld64(%d, %c1) : (!llvm.ptr, i64) -> i64
    %s0 = llvm.call @compositor_scale() : () -> i64
    layout.store %s0, %ui, @lui::@scale : i64, !llvm.ptr
    %lw = layout.constant @TH_LAUNCHER_W
    %row = layout.constant @TH_LAUNCHER_ROW
    %rows = layout.constant @TH_LAUNCHER_ROWS
    %pad = layout.constant @TH_SP_SM
    %top = layout.constant @TH_LAUNCHER_TOP_PM
    %w = func.call @px(%ui, %lw) : (!llvm.ptr, i64) -> i64
    %list = arith.muli %rows, %row : i64
    %p3 = arith.muli %pad, %c3 : i64
    %hl0 = arith.addi %p3, %row : i64
    %hl = arith.addi %hl0, %list : i64
    %h0 = func.call @px(%ui, %hl) : (!llvm.ptr, i64) -> i64
    %h = arith.addi %h0, %c1 : i64
    %gx = arith.subi %dw, %w : i64
    %x = arith.divsi %gx, %c2 : i64
    %ty = arith.muli %dh, %top : i64
    %y = arith.divsi %ty, %c1000 : i64
    layout.store %x, %ui, @lui::@x : i64, !llvm.ptr
    layout.store %y, %ui, @lui::@y : i64, !llvm.ptr
    layout.store %w, %ui, @lui::@w : i64, !llvm.ptr
    layout.store %h, %ui, @lui::@h : i64, !llvm.ptr
    return
  }

  // y of the first result row (device px).
  func.func private @list_y(%ui: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pad = layout.constant @TH_SP_SM
    %row = layout.constant @TH_LAUNCHER_ROW
    %p2 = arith.muli %pad, %c2 : i64
    %l0 = arith.addi %p2, %row : i64
    %l = func.call @px(%ui, %l0) : (!llvm.ptr, i64) -> i64
    %r = arith.addi %l, %c1 : i64
    return %r : i64
  }

  // A new scene and surface at the current geometry and scheme; the old
  // ones are replaced (swapped into the layer while shown).  0 or -ENOMEM.
  func.func private @build(%ui: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @geometry(%ui) : (!llvm.ptr) -> ()
    %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
    %h = layout.load %ui, @lui::@h : !llvm.ptr -> i64
    %cap = layout.constant @LUI_CAP
    %sc = llvm.call @scene_new(%w, %h, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %nos = llvm.icmp "eq" %sc, %null : !llvm.ptr
    cf.cond_br %nos, ^out(%enomem : i64), ^cmds
  ^cmds:
    %pad = layout.constant @TH_SP_SM
    %sp = func.call @px(%ui, %pad) : (!llvm.ptr, i64) -> i64
    %row = layout.constant @TH_LAUNCHER_ROW
    %rowh = func.call @px(%ui, %row) : (!llvm.ptr, i64) -> i64
    %inner0 = arith.muli %sp, %c2 : i64
    %inner = arith.subi %w, %inner0 : i64
    // Selection (behind the rows' text).
    %rc = layout.constant @TH_R_CONTROL
    %rad = func.call @px(%ui, %rc) : (!llvm.ptr, i64) -> i64
    %ly = func.call @list_y(%ui) : (!llvm.ptr) -> i64
    %idsel = llvm.call @scene_add_round_rect(%sc, %sp, %ly, %inner, %rowh, %rad, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // Query and caret.
    %fsb = layout.constant @FACE_SANS_SEMIBOLD
    %fs = layout.constant @FACE_SANS
    %fm = layout.constant @FACE_MONO
    %pt = layout.constant @TH_PX_TITLE
    %lt = layout.constant @TH_LH_TITLE
    %ptx = func.call @px(%ui, %pt) : (!llvm.ptr, i64) -> i64
    %ltx = func.call @px(%ui, %lt) : (!llvm.ptr, i64) -> i64
    %qx = arith.addi %sp, %sp : i64
    %qg = arith.subi %rowh, %ltx : i64
    %qg2 = arith.divsi %qg, %c2 : i64
    %qy = arith.addi %sp, %qg2 : i64
    %empty = llvm.mlir.addressof @s_search : !llvm.ptr
    %idq = llvm.call @scene_add_text(%sc, %qx, %qy, %empty, %c0, %fsb, %ptx, %ltx, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %xxs = layout.constant @TH_SP_XXS
    %cw = func.call @px(%ui, %xxs) : (!llvm.ptr, i64) -> i64
    %accent = layout.constant @TH_ACCENT
    %acol = func.call @theme_color(%accent) : (i64) -> i64
    %idc = llvm.call @scene_add_rect(%sc, %qx, %qy, %cw, %ltx, %acol) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Hairline under the query: one device pixel.
    %hy = arith.addi %sp, %rowh : i64
    %hair = layout.constant @TH_HAIRLINE
    %hcol = func.call @theme_color(%hair) : (i64) -> i64
    %idh = llvm.call @scene_add_rect(%sc, %sp, %hy, %inner, %c1, %hcol) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    layout.store %idsel, %ui, @lui::@id_sel : i64, !llvm.ptr
    layout.store %idq, %ui, @lui::@id_query : i64, !llvm.ptr
    layout.store %idc, %ui, @lui::@id_caret : i64, !llvm.ptr
    layout.store %idh, %ui, @lui::@id_hair : i64, !llvm.ptr
    // Rows: label runs (Body, regular / semibold), detail (Caption), synopsis (Mono).
    %pb = layout.constant @TH_PX_BODY
    %lb = layout.constant @TH_LH_BODY
    %pc = layout.constant @TH_PX_CAPTION
    %lc = layout.constant @TH_LH_CAPTION
    %pm = layout.constant @TH_PX_MONO
    %lm = layout.constant @TH_LH_MONO
    %pbx = func.call @px(%ui, %pb) : (!llvm.ptr, i64) -> i64
    %lbx = func.call @px(%ui, %lb) : (!llvm.ptr, i64) -> i64
    %pcx = func.call @px(%ui, %pc) : (!llvm.ptr, i64) -> i64
    %lcx = func.call @px(%ui, %lc) : (!llvm.ptr, i64) -> i64
    %pmx = func.call @px(%ui, %pm) : (!llvm.ptr, i64) -> i64
    %lmx = func.call @px(%ui, %lm) : (!llvm.ptr, i64) -> i64
    %ink1r = layout.constant @TH_INK1
    %ink2r = layout.constant @TH_INK2
    %ink1 = func.call @theme_color(%ink1r) : (i64) -> i64
    %ink2 = func.call @theme_color(%ink2r) : (i64) -> i64
    %rows = layout.constant @TH_LAUNCHER_ROWS
    %runs = layout.constant @LUI_RUNS
    %bad = scf.for %i = %c0 to %rows step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %rp = func.call @row(%ui, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %e1 = scf.for %k = %c0 to %runs step %c1 iter_args(%ek = %e) -> (i64) : i64 {
        %odd = arith.andi %k, %c1 : i64
        %isb = arith.cmpi ne, %odd, %c0 : i64
        %face = arith.select %isb, %fsb, %fs : i64
        %id = llvm.call @scene_add_text(%sc, %c0, %c0, %empty, %c0, %face, %pbx, %lbx, %c0, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        layout.store %id, %rp, @lui_row::@runs[%k] : i64, !llvm.ptr
        %neg = arith.cmpi slt, %id, %c0 : i64
        %ne = arith.select %neg, %id, %ek : i64
        scf.yield %ne : i64
      }
      %idd = llvm.call @scene_add_text(%sc, %c0, %c0, %empty, %c0, %fs, %pcx, %lcx, %c0, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %ids = llvm.call @scene_add_text(%sc, %c0, %c0, %empty, %c0, %fm, %pmx, %lmx, %c0, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      layout.store %idd, %rp, @lui_row::@detail : i64, !llvm.ptr
      layout.store %ids, %rp, @lui_row::@syn : i64, !llvm.ptr
      %n1 = arith.cmpi slt, %idd, %c0 : i64
      %n2 = arith.cmpi slt, %ids, %c0 : i64
      %e2 = arith.select %n1, %idd, %e1 : i64
      %e3 = arith.select %n2, %ids, %e2 : i64
      scf.yield %e3 : i64
    }
    %neg0 = arith.cmpi slt, %idsel, %c0 : i64
    %neg1 = arith.cmpi slt, %idq, %c0 : i64
    %neg2 = arith.cmpi slt, %idc, %c0 : i64
    %neg3 = arith.cmpi slt, %idh, %c0 : i64
    %n01 = arith.ori %neg0, %neg1 : i1
    %n23 = arith.ori %neg2, %neg3 : i1
    %nany = arith.ori %n01, %n23 : i1
    %rbad = arith.cmpi slt, %bad, %c0 : i64
    %failed = arith.ori %nany, %rbad : i1
    cf.cond_br %failed, ^drop(%sc : !llvm.ptr), ^surf
  ^drop(%ds: !llvm.ptr):
    llvm.call @scene_free(%ds) : (!llvm.ptr) -> ()
    cf.br ^out(%enomem : i64)
  ^surf:
    %sf = llvm.call @surf_new_scene(%sc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosf = llvm.icmp "eq" %sf, %null : !llvm.ptr
    cf.cond_br %nosf, ^drop(%sc : !llvm.ptr), ^swap
  ^swap:
    %osc = layout.load %ui, @lui::@scene : !llvm.ptr -> !llvm.ptr
    %osf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
    %shown = layout.load %ui, @lui::@shown : !llvm.ptr -> i64
    %was = arith.cmpi ne, %shown, %c0 : i64
    layout.store %sc, %ui, @lui::@scene : !llvm.ptr, !llvm.ptr
    layout.store %sf, %ui, @lui::@surf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %ui, @lui::@stale : i64, !llvm.ptr
    // Frosted overlay dress.
    %st = layout.addr %ui, @lui::@style : !llvm.ptr
    %rw = layout.constant @TH_R_WINDOW
    %rwx = func.call @px(%ui, %rw) : (!llvm.ptr, i64) -> i64
    %frost = layout.constant @MATERIAL_FROST
    %shadow = layout.constant @SHADOW_OVERLAY
    layout.store %rwx, %st, @comp_style::@radius : i64, !llvm.ptr
    layout.store %frost, %st, @comp_style::@material : i64, !llvm.ptr
    layout.store %shadow, %st, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %st, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %c0, %st, @comp_style::@border_color : i64, !llvm.ptr
    %sflags1 = arith.constant 0 : i64
    layout.store %sflags1, %st, @comp_style::@flags : i64, !llvm.ptr
    %hasold = llvm.icmp "ne" %osf, %null : !llvm.ptr
    scf.if %hasold {
      scf.if %was {
        func.call @render(%ui) : (!llvm.ptr) -> ()
        %r = llvm.call @compositor_layer_swap(%osf, %sf) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @place(%ui) : (!llvm.ptr) -> ()
      }
      llvm.call @surf_release(%osf) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%osc) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%c0 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The shown layer at its rect, at once (a display change).
  func.func private @place(%ui: !llvm.ptr) {
    %c255 = arith.constant 255 : i64
    %sf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
    %x = layout.load %ui, @lui::@x : !llvm.ptr -> i64
    %y = layout.load %ui, @lui::@y : !llvm.ptr -> i64
    %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
    %h = layout.load %ui, @lui::@h : !llvm.ptr -> i64
    %z = layout.constant @DESK_Z_OVERLAY
    %st = layout.addr %ui, @lui::@style : !llvm.ptr
    %r = llvm.call @compositor_layer_show(%sf, %x, %y, %w, %h, %z, %c255, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return
  }

  //===-- rendering ------------------------------------------------------------===//

  // Text command id: str at (x, y), its advance in face at px.
  func.func private @put(%sc: !llvm.ptr, %id: i64, %str: !llvm.ptr, %len: i64, %x: i64, %y: i64, %face: i64, %px: i64) -> i64 {
    %a = llvm.call @scene_set_text(%sc, %id, %str, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b = llvm.call @scene_set_origin(%sc, %id, %x, %y) : (!llvm.ptr, i64, i64, i64) -> i64
    %w = func.call @advance(%face, %px, %str, %len) : (i64, i64, !llvm.ptr, i64) -> i64
    %r = arith.addi %x, %w : i64
    return %r : i64
  }

  // The label of result r in row rp at (x, y) within max_w: emphasised
  // runs when it fits and its positions index it, else ellipsized plain.
  func.func private @label(%ui: !llvm.ptr, %sc: !llvm.ptr, %rp: !llvm.ptr, %r: !llvm.ptr, %x: i64, %y: i64, %maxw: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %fs = layout.constant @FACE_SANS
    %fsb = layout.constant @FACE_SANS_SEMIBOLD
    %pb = layout.constant @TH_PX_BODY
    %px = func.call @px(%ui, %pb) : (!llvm.ptr, i64) -> i64
    %runs = layout.constant @LUI_RUNS
    %lab = layout.load %r, @lx_result::@label : !llvm.ptr -> !llvm.ptr
    %ll = layout.load %r, @lx_result::@llen : !llvm.ptr -> i64
    %field = layout.load %r, @lx_result::@field : !llvm.ptr -> i64
    %npos = layout.load %r, @lx_result::@npos : !llvm.ptr -> i64
    %lf = layout.constant @LQ_LABEL
    %wide = func.call @advance(%fs, %px, %lab, %ll) : (i64, i64, !llvm.ptr, i64) -> i64
    %fits = arith.cmpi sle, %wide, %maxw : i64
    %onlab = arith.cmpi eq, %field, %lf : i64
    %haspos = arith.cmpi sgt, %npos, %c0 : i64
    %e0 = arith.andi %fits, %onlab : i1
    %emph = arith.andi %e0, %haspos : i1
    %last = arith.subi %runs, %c2 : i64
    %empty = llvm.mlir.addressof @s_search : !llvm.ptr
    %used = scf.if %emph -> (i64) {
      // (slot, byte offset, x, next position index)
      %w:4 = scf.while (%s = %c0, %off = %c0, %cx = %x, %j = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
        %more = arith.cmpi slt, %j, %npos : i64
        %room = arith.cmpi slt, %s, %last : i64
        %go = arith.andi %more, %room : i1
        scf.condition(%go) %s, %off, %cx, %j : i64, i64, i64, i64
      } do {
      ^bb0(%s: i64, %off: i64, %cx: i64, %j: i64):
        %p0 = layout.load %r, @lx_result::@pos[%j] : !llvm.ptr -> i32
        %a = arith.extsi %p0 : i32 to i64
        %b0x = func.call @ld8u(%lab, %a) : (!llvm.ptr, i64) -> i64
        %l0 = func.call @cplen(%b0x) : (i64) -> i64
        %b0 = arith.addi %a, %l0 : i64
        %j1 = arith.addi %j, %c1 : i64
        // Extend over directly following matched code points.
        %ext:2 = scf.while (%b = %b0, %k = %j1) : (i64, i64) -> (i64, i64) {
          %in = arith.cmpi slt, %k, %npos : i64
          %adj = scf.if %in -> (i1) {
            %pk = layout.load %r, @lx_result::@pos[%k] : !llvm.ptr -> i32
            %pk64 = arith.extsi %pk : i32 to i64
            %eq = arith.cmpi eq, %pk64, %b : i64
            scf.yield %eq : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%adj) %b, %k : i64, i64
        } do {
        ^bb0(%b: i64, %k: i64):
          %bx = func.call @ld8u(%lab, %b) : (!llvm.ptr, i64) -> i64
          %lb = func.call @cplen(%bx) : (i64) -> i64
          %b1 = arith.addi %b, %lb : i64
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %b1, %k1 : i64, i64
        }
        %idr = layout.load %rp, @lui_row::@runs[%s] : !llvm.ptr -> i64
        %ulen = arith.subi %a, %off : i64
        %up = func.call @at(%lab, %off) : (!llvm.ptr, i64) -> !llvm.ptr
        %x1 = func.call @put(%sc, %idr, %up, %ulen, %cx, %y, %fs, %px) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %s1 = arith.addi %s, %c1 : i64
        %idm = layout.load %rp, @lui_row::@runs[%s1] : !llvm.ptr -> i64
        %mlen = arith.subi %ext#0, %a : i64
        %mp = func.call @at(%lab, %a) : (!llvm.ptr, i64) -> !llvm.ptr
        %x2 = func.call @put(%sc, %idm, %mp, %mlen, %x1, %y, %fsb, %px) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %s2 = arith.addi %s, %c2 : i64
        scf.yield %s2, %ext#0, %x2, %ext#1 : i64, i64, i64, i64
      }
      // The rest of the label, regular.
      %idt = layout.load %rp, @lui_row::@runs[%w#0] : !llvm.ptr -> i64
      %tlen = arith.subi %ll, %w#1 : i64
      %tp = func.call @at(%lab, %w#1) : (!llvm.ptr, i64) -> !llvm.ptr
      %x3 = func.call @put(%sc, %idt, %tp, %tlen, %w#2, %y, %fs, %px) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %n = arith.addi %w#0, %c1 : i64
      scf.yield %n : i64
    } else {
      %t:2 = func.call @fit_text(%ui, %fs, %px, %lab, %ll, %maxw) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %id0 = layout.load %rp, @lui_row::@runs[%c0] : !llvm.ptr -> i64
      %x1 = func.call @put(%sc, %id0, %t#0, %t#1, %x, %y, %fs, %px) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %c1 : i64
    }
    scf.for %k = %used to %runs step %c1 : i64 {
      %id = layout.load %rp, @lui_row::@runs[%k] : !llvm.ptr -> i64
      %a = llvm.call @scene_set_text(%sc, %id, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  // Row i: result i of n, or empty.
  func.func private @draw_row(%ui: !llvm.ptr, %sc: !llvm.ptr, %i: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %rp = func.call @row(%ui, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %empty = llvm.mlir.addressof @s_search : !llvm.ptr
    %idd = layout.load %rp, @lui_row::@detail : !llvm.ptr -> i64
    %ids = layout.load %rp, @lui_row::@syn : !llvm.ptr -> i64
    %some = arith.cmpi slt, %i, %n : i64
    scf.if %some {
      %r = func.call @res(%ui, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
      %padl = layout.constant @TH_SP_SM
      %sp = func.call @px(%ui, %padl) : (!llvm.ptr, i64) -> i64
      %mdl = layout.constant @TH_SP_MD
      %md = func.call @px(%ui, %mdl) : (!llvm.ptr, i64) -> i64
      %rowl = layout.constant @TH_LAUNCHER_ROW
      %rowh = func.call @px(%ui, %rowl) : (!llvm.ptr, i64) -> i64
      %ly = func.call @list_y(%ui) : (!llvm.ptr) -> i64
      %ro = arith.muli %i, %rowh : i64
      %ry = arith.addi %ly, %ro : i64
      %tx = arith.addi %sp, %sp : i64
      %sp4 = arith.muli %sp, %c2 : i64
      %inner0 = arith.subi %w, %sp4 : i64
      %inner = arith.subi %inner0, %sp4 : i64
      // Synopsis: Mono, right-aligned, at most 2/5 of the row.
      %fm = layout.constant @FACE_MONO
      %pml = layout.constant @TH_PX_MONO
      %pm = func.call @px(%ui, %pml) : (!llvm.ptr, i64) -> i64
      %lml = layout.constant @TH_LH_MONO
      %lm = func.call @px(%ui, %lml) : (!llvm.ptr, i64) -> i64
      %syn = layout.load %r, @lx_result::@syn : !llvm.ptr -> !llvm.ptr
      %sl = layout.load %r, @lx_result::@slen : !llvm.ptr -> i64
      %i2 = arith.muli %inner, %c2 : i64
      %smax = arith.divsi %i2, %c5 : i64
      %st:2 = func.call @fit_text(%ui, %fm, %pm, %syn, %sl, %smax) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
      %sw = func.call @advance(%fm, %pm, %st#0, %st#1) : (i64, i64, !llvm.ptr, i64) -> i64
      %sxr = arith.subi %w, %tx : i64
      %sx = arith.subi %sxr, %sw : i64
      %sg = arith.subi %rowh, %lm : i64
      %sg2 = arith.divsi %sg, %c2 : i64
      %sy = arith.addi %ry, %sg2 : i64
      %x0 = func.call @put(%sc, %ids, %st#0, %st#1, %sx, %sy, %fm, %pm) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      // Label and detail share the rest.
      %hassyn = arith.cmpi sgt, %st#1, %c0 : i64
      %gap = arith.select %hassyn, %md, %c0 : i64
      %m0 = arith.subi %inner, %sw : i64
      %maxw = arith.subi %m0, %gap : i64
      %lbl = layout.constant @TH_LH_BODY
      %lb = func.call @px(%ui, %lbl) : (!llvm.ptr, i64) -> i64
      %lcl = layout.constant @TH_LH_CAPTION
      %lc = func.call @px(%ui, %lcl) : (!llvm.ptr, i64) -> i64
      %both = arith.addi %lb, %lc : i64
      %lg = arith.subi %rowh, %both : i64
      %lg2 = arith.divsi %lg, %c2 : i64
      %ly2 = arith.addi %ry, %lg2 : i64
      func.call @label(%ui, %sc, %rp, %r, %tx, %ly2, %maxw) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %dy = arith.addi %ly2, %lb : i64
      %fs = layout.constant @FACE_SANS
      %pcl = layout.constant @TH_PX_CAPTION
      %pc = func.call @px(%ui, %pcl) : (!llvm.ptr, i64) -> i64
      // The selected row's message replaces its detail.
      %sel = layout.load %ui, @lui::@sel : !llvm.ptr -> i64
      %msg = layout.load %ui, @lui::@msg : !llvm.ptr -> i64
      %issel = arith.cmpi eq, %sel, %i : i64
      %mnone = layout.constant @LUI_M_NONE
      %hasmsg = arith.cmpi ne, %msg, %mnone : i64
      %showmsg = arith.andi %issel, %hasmsg : i1
      %dt:2 = scf.if %showmsg -> (!llvm.ptr, i64) {
        %mns = layout.constant @LUI_M_NOSHELL
        %isns = arith.cmpi eq, %msg, %mns : i64
        %m:2 = scf.if %isns -> (!llvm.ptr, i64) {
          %s = llvm.mlir.addressof @s_noshell : !llvm.ptr
          %c18 = arith.constant 18 : i64
          scf.yield %s, %c18 : !llvm.ptr, i64
        } else {
          // "Failed, error N" composed in @text.
          %buf = layout.addr %ui, @lui::@text : !llvm.ptr
          %f = llvm.mlir.addressof @s_failed : !llvm.ptr
          %c14 = arith.constant 14 : i64
          %cp = llvm.call @memcpy(%buf, %f, %c14) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %err = layout.load %ui, @lui::@err : !llvm.ptr -> i64
          %ne = arith.subi %c0, %err : i64
          %dp = func.call @at(%buf, %c14) : (!llvm.ptr, i64) -> !llvm.ptr
          %c32 = arith.constant 32 : i64
          %nd = llvm.call @fmt_i64(%dp, %c32, %ne) : (!llvm.ptr, i64, i64) -> i64
          %ndp = arith.maxsi %nd, %c0 : i64
          %tl = arith.addi %c14, %ndp : i64
          scf.yield %buf, %tl : !llvm.ptr, i64
        }
        scf.yield %m#0, %m#1 : !llvm.ptr, i64
      } else {
        %d = layout.load %r, @lx_result::@detail : !llvm.ptr -> !llvm.ptr
        %dl = layout.load %r, @lx_result::@dlen : !llvm.ptr -> i64
        %f:2 = func.call @fit_text(%ui, %fs, %pc, %d, %dl, %maxw) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
        scf.yield %f#0, %f#1 : !llvm.ptr, i64
      }
      %crit = layout.constant @TH_CRITICAL
      %ink2 = layout.constant @TH_INK2
      %role = arith.select %showmsg, %crit, %ink2 : i64
      %col = func.call @theme_color(%role) : (i64) -> i64
      %cc = llvm.call @scene_set_color(%sc, %idd, %col) : (!llvm.ptr, i64, i64) -> i64
      %x1 = func.call @put(%sc, %idd, %dt#0, %dt#1, %tx, %dy, %fs, %pc) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    } else {
      %runs = layout.constant @LUI_RUNS
      scf.for %k = %c0 to %runs step %c1 : i64 {
        %id = layout.load %rp, @lui_row::@runs[%k] : !llvm.ptr -> i64
        %a = llvm.call @scene_set_text(%sc, %id, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      }
      %a = llvm.call @scene_set_text(%sc, %idd, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %b = llvm.call @scene_set_text(%sc, %ids, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  // Runs the query and draws the panel, then commits.
  func.func private @render(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sc = layout.load %ui, @lui::@scene : !llvm.ptr -> !llvm.ptr
    %le = layout.load %ui, @lui::@le : !llvm.ptr -> !llvm.ptr
    %q = llvm.call @le_text(%le) : (!llvm.ptr) -> !llvm.ptr
    %ql = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %cur = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    // Query: the placeholder while empty.
    %idq = layout.load %ui, @lui::@id_query : !llvm.ptr -> i64
    %isempty = arith.cmpi eq, %ql, %c0 : i64
    %ph = llvm.mlir.addressof @s_search : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %qs = arith.select %isempty, %ph, %q : !llvm.ptr
    %qn = arith.select %isempty, %c6, %ql : i64
    %ink1 = layout.constant @TH_INK1
    %ink3 = layout.constant @TH_INK3
    %qrole = arith.select %isempty, %ink3, %ink1 : i64
    %qcol = func.call @theme_color(%qrole) : (i64) -> i64
    %a0 = llvm.call @scene_set_text(%sc, %idq, %qs, %qn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = llvm.call @scene_set_color(%sc, %idq, %qcol) : (!llvm.ptr, i64, i64) -> i64
    // Caret after the query's prefix up to the cursor.
    %fsb = layout.constant @FACE_SANS_SEMIBOLD
    %ptl = layout.constant @TH_PX_TITLE
    %pt = func.call @px(%ui, %ptl) : (!llvm.ptr, i64) -> i64
    %ltl = layout.constant @TH_LH_TITLE
    %lt = func.call @px(%ui, %ltl) : (!llvm.ptr, i64) -> i64
    %spl = layout.constant @TH_SP_SM
    %sp = func.call @px(%ui, %spl) : (!llvm.ptr, i64) -> i64
    %rowl = layout.constant @TH_LAUNCHER_ROW
    %rowh = func.call @px(%ui, %rowl) : (!llvm.ptr, i64) -> i64
    %qx = arith.addi %sp, %sp : i64
    %qg = arith.subi %rowh, %lt : i64
    %qg2 = arith.divsi %qg, %c2 : i64
    %qy = arith.addi %sp, %qg2 : i64
    %adv = func.call @advance(%fsb, %pt, %q, %cur) : (i64, i64, !llvm.ptr, i64) -> i64
    %cx = arith.addi %qx, %adv : i64
    %xxs = layout.constant @TH_SP_XXS
    %cw = func.call @px(%ui, %xxs) : (!llvm.ptr, i64) -> i64
    %idc = layout.load %ui, @lui::@id_caret : !llvm.ptr -> i64
    %a2 = llvm.call @scene_set_rect(%sc, %idc, %cx, %qy, %cw, %lt) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Results.
    %lx = layout.load %ui, @lui::@lx : !llvm.ptr -> !llvm.ptr
    %t0 = llvm.call @desk_time_s() : () -> i64
    %now = arith.maxsi %t0, %c0 : i64
    %rows = layout.constant @TH_LAUNCHER_ROWS
    %recent = layout.constant @LUI_RECENT
    %k = arith.select %isempty, %recent, %rows : i64
    %out = func.call @res(%ui, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %n0 = func.call @launcher_query(%lx, %q, %ql, %now, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %n = arith.maxsi %n0, %c0 : i64
    layout.store %n, %ui, @lui::@n : i64, !llvm.ptr
    %sel0 = layout.load %ui, @lui::@sel : !llvm.ptr -> i64
    %nm1 = arith.subi %n, %c1 : i64
    %sel1 = arith.minsi %sel0, %nm1 : i64
    %sel = arith.maxsi %sel1, %c0 : i64
    layout.store %sel, %ui, @lui::@sel : i64, !llvm.ptr
    scf.for %i = %c0 to %rows step %c1 : i64 {
      func.call @draw_row(%ui, %sc, %i, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    // Selection.
    %ids = layout.load %ui, @lui::@id_sel : !llvm.ptr -> i64
    %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
    %ly = func.call @list_y(%ui) : (!llvm.ptr) -> i64
    %so = arith.muli %sel, %rowh : i64
    %sy = arith.addi %ly, %so : i64
    %sp2 = arith.muli %sp, %c2 : i64
    %inner = arith.subi %w, %sp2 : i64
    %a3 = llvm.call @scene_set_rect(%sc, %ids, %sp, %sy, %inner, %rowh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %selr = layout.constant @TH_SELECTION
    %selc = func.call @theme_color(%selr) : (i64) -> i64
    %has = arith.cmpi sgt, %n, %c0 : i64
    %scol = arith.select %has, %selc, %c0 : i64
    %a4 = llvm.call @scene_set_color(%sc, %ids, %scol) : (!llvm.ptr, i64, i64) -> i64
    %sf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
    %cm = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    %dp = layout.addr %ui, @lui::@drawn : !llvm.ptr
    llvm.store %ql, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  //===-- open, close, run ---------------------------------------------------===//

  // The panel's rect at TH_PM_LAUNCHER_SCALE, centred: {x, y, w, h}.
  func.func private @small(%ui: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c2 = arith.constant 2 : i64
    %c1000 = arith.constant 1000 : i64
    %pm = layout.constant @TH_PM_LAUNCHER_SCALE
    %x = layout.load %ui, @lui::@x : !llvm.ptr -> i64
    %y = layout.load %ui, @lui::@y : !llvm.ptr -> i64
    %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
    %h = layout.load %ui, @lui::@h : !llvm.ptr -> i64
    %w0 = arith.muli %w, %pm : i64
    %sw = arith.divsi %w0, %c1000 : i64
    %h0 = arith.muli %h, %pm : i64
    %sh = arith.divsi %h0, %c1000 : i64
    %dx0 = arith.subi %w, %sw : i64
    %dx = arith.divsi %dx0, %c2 : i64
    %dy0 = arith.subi %h, %sh : i64
    %dy = arith.divsi %dy0, %c2 : i64
    %sx = arith.addi %x, %dx : i64
    %sy = arith.addi %y, %dy : i64
    return %sx, %sy, %sw, %sh : i64, i64, i64, i64
  }

  func.func private @open(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %stale = layout.load %ui, @lui::@stale : !llvm.ptr -> i64
    %sf0 = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %sf0, %null : !llvm.ptr
    %isstale = arith.cmpi ne, %stale, %c0 : i64
    %need = arith.ori %none, %isstale : i1
    %r = scf.if %need -> (i64) {
      %b = func.call @build(%ui) : (!llvm.ptr) -> i64
      scf.yield %b : i64
    } else {
      scf.yield %c0 : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %le = layout.load %ui, @lui::@le : !llvm.ptr -> !llvm.ptr
      llvm.call @le_reset(%le) : (!llvm.ptr) -> ()
      %mn = layout.constant @LUI_M_NONE
      layout.store %c0, %ui, @lui::@sel : i64, !llvm.ptr
      layout.store %mn, %ui, @lui::@msg : i64, !llvm.ptr
      func.call @render(%ui) : (!llvm.ptr) -> ()
      %sf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
      %sx, %sy, %sw, %sh = func.call @small(%ui) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %z = layout.constant @DESK_Z_OVERLAY
      %st = layout.addr %ui, @lui::@style : !llvm.ptr
      %r1 = llvm.call @compositor_layer_show(%sf, %sx, %sy, %sw, %sh, %z, %c0, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %x = layout.load %ui, @lui::@x : !llvm.ptr -> i64
      %y = layout.load %ui, @lui::@y : !llvm.ptr -> i64
      %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
      %h = layout.load %ui, @lui::@h : !llvm.ptr -> i64
      %ms = layout.constant @TH_MS_LAUNCHER
      %cv = layout.constant @CURVE_EASE_OUT_QUINT
      %r2 = llvm.call @compositor_layer_animate(%sf, %x, %y, %w, %h, %c255, %ms, %cv, %c0, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      layout.store %c1, %ui, @lui::@shown : i64, !llvm.ptr
    } else {
      // No overlay: give the input back.
      %m = llvm.mlir.addressof @s_build : !llvm.ptr
      func.call @say(%m, %r) : (!llvm.ptr, i64) -> ()
      func.call @release_grab(%ui) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @release_grab(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %u = llvm.call @desk_ungrab(%ui) : (!llvm.ptr) -> i64
    %gp = layout.addr %ui, @lui::@grabbed : !llvm.ptr
    llvm.store %c0, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @close(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %shown = layout.load %ui, @lui::@shown : !llvm.ptr -> i64
    %on = arith.cmpi ne, %shown, %c0 : i64
    scf.if %on {
      %sf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
      %sx, %sy, %sw, %sh = func.call @small(%ui) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %ms = layout.constant @TH_MS_LAUNCHER
      %cv = layout.constant @CURVE_EASE_OUT_QUINT
      %hide = layout.constant @COMP_ANIM_HIDE
      %r = llvm.call @compositor_layer_animate(%sf, %sx, %sy, %sw, %sh, %c0, %ms, %cv, %hide, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      layout.store %c0, %ui, @lui::@shown : i64, !llvm.ptr
      func.call @release_grab(%ui) : (!llvm.ptr) -> ()
    }
    return
  }

  // Whether s (n bytes) holds '<' (a required argument).
  func.func private @needs_arg(%s: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lt = arith.constant 60 : i64
    %f = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %b = func.call @ld8u(%s, %i) : (!llvm.ptr, i64) -> i64
      %is = arith.cmpi eq, %b, %lt : i64
      %one = arith.extui %is : i1 to i64
      %a1 = arith.ori %a, %one : i64
      scf.yield %a1 : i64
    }
    %r = arith.cmpi ne, %f, %c0 : i64
    return %r : i1
  }

  // Enter: complete a command that needs arguments, else run the selection.
  func.func private @run(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %ui, @lui::@n : !llvm.ptr -> i64
    %sel = layout.load %ui, @lui::@sel : !llvm.ptr -> i64
    %has = arith.cmpi slt, %sel, %n : i64
    scf.if %has {
      %r = func.call @res(%ui, %sel) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %r, @lx_result::@kind : !llvm.ptr -> i64
      %key = layout.load %r, @lx_result::@key : !llvm.ptr -> !llvm.ptr
      %kl = layout.load %r, @lx_result::@klen : !llvm.ptr -> i64
      %syn = layout.load %r, @lx_result::@syn : !llvm.ptr -> !llvm.ptr
      %sl = layout.load %r, @lx_result::@slen : !llvm.ptr -> i64
      %lkc = layout.constant @LK_CMD
      %iscmd = arith.cmpi eq, %kind, %lkc : i64
      %arg = func.call @needs_arg(%syn, %sl) : (!llvm.ptr, i64) -> i1
      %complete = arith.andi %iscmd, %arg : i1
      scf.if %complete {
        // "name " into the query.
        %le = layout.load %ui, @lui::@le : !llvm.ptr -> !llvm.ptr
        %c32 = arith.constant 32 : i8
        %sp = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
        llvm.store %c32, %sp : i8, !llvm.ptr
        %kc = llvm.alloca %kl x i8 : (i64) -> !llvm.ptr
        %cp = llvm.call @memcpy(%kc, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.call @le_reset(%le) : (!llvm.ptr) -> ()
        %i0 = llvm.call @le_insert(%le, %kc, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %i1 = llvm.call @le_insert(%le, %sp, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @render(%ui) : (!llvm.ptr) -> ()
      } else {
        // The key may point into the recent table or the line editor:
        // copied before the use is recorded.
        %buf = llvm.call @alloc(%kl) : (i64) -> !llvm.ptr
        %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
        %enomem = arith.constant -12 : i64
        scf.if %oom {
          func.call @fail_row(%ui, %enomem) : (!llvm.ptr, i64) -> ()
        } else {
          %cp = llvm.call @memcpy(%buf, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %reg = func.call @launcher_registry() : () -> !llvm.ptr
          %e = func.call @launcher_exec(%reg, %kind, %buf, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          scf.if %ok {
            func.call @close(%ui) : (!llvm.ptr) -> ()
            func.call @remember(%ui, %kind, %buf, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          } else {
            func.call @fail_row(%ui, %e) : (!llvm.ptr, i64) -> ()
          }
          llvm.call @free(%buf) : (!llvm.ptr) -> ()
        }
      }
    }
    return
  }

  func.func private @fail_row(%ui: !llvm.ptr, %e: i64) {
    %enodev = arith.constant -19 : i64
    %ns = layout.constant @LUI_M_NOSHELL
    %fl = layout.constant @LUI_M_FAILED
    %isns = arith.cmpi eq, %e, %enodev : i64
    %m = arith.select %isns, %ns, %fl : i64
    layout.store %m, %ui, @lui::@msg : i64, !llvm.ptr
    layout.store %e, %ui, @lui::@err : i64, !llvm.ptr
    func.call @render(%ui) : (!llvm.ptr) -> ()
    return
  }

  // Records the use and saves the table (errors other than a line too
  // long to remember and no store are printed).
  func.func private @remember(%ui: !llvm.ptr, %kind: i64, %key: !llvm.ptr, %kl: i64) {
    %c0 = arith.constant 0 : i64
    %e2big = arith.constant -7 : i64
    %eagain = arith.constant -11 : i64
    %lx = layout.load %ui, @lui::@lx : !llvm.ptr -> !llvm.ptr
    %t0 = llvm.call @desk_time_s() : () -> i64
    %now = arith.maxsi %t0, %c0 : i64
    %u = func.call @launcher_record_use(%lx, %kind, %key, %kl, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %u, %c0 : i64
    scf.if %ok {
      %s = func.call @launcher_recent_save(%lx) : (!llvm.ptr) -> i64
      %sok = arith.cmpi eq, %s, %c0 : i64
      %nostore = arith.cmpi eq, %s, %eagain : i64
      %quiet = arith.ori %sok, %nostore : i1
      scf.if %quiet {
      } else {
        %m = llvm.mlir.addressof @s_save : !llvm.ptr
        func.call @say(%m, %s) : (!llvm.ptr, i64) -> ()
      }
    } else {
      %long = arith.cmpi eq, %u, %e2big : i64
      scf.if %long {
      } else {
        %m = llvm.mlir.addressof @s_save : !llvm.ptr
        func.call @say(%m, %u) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  //===-- events (launcher task) -----------------------------------------------===//

  // Selection moved by d rows (clamped).
  func.func private @move(%ui: !llvm.ptr, %d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %ui, @lui::@n : !llvm.ptr -> i64
    %sel = layout.load %ui, @lui::@sel : !llvm.ptr -> i64
    %s0 = arith.addi %sel, %d : i64
    %nm1 = arith.subi %n, %c1 : i64
    %s1 = arith.minsi %s0, %nm1 : i64
    %s2 = arith.maxsi %s1, %c0 : i64
    %changed = arith.cmpi ne, %s2, %sel : i64
    scf.if %changed {
      %mn = layout.constant @LUI_M_NONE
      layout.store %s2, %ui, @lui::@sel : i64, !llvm.ptr
      layout.store %mn, %ui, @lui::@msg : i64, !llvm.ptr
      func.call @render(%ui) : (!llvm.ptr) -> ()
    }
    return
  }

  // A query edit: the selection goes back to the first row.
  func.func private @edited(%ui: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %mn = layout.constant @LUI_M_NONE
    layout.store %c0, %ui, @lui::@sel : i64, !llvm.ptr
    layout.store %mn, %ui, @lui::@msg : i64, !llvm.ptr
    func.call @render(%ui) : (!llvm.ptr) -> ()
    return
  }

  func.func private @key(%ui: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %v = arith.extsi %v32 : i32 to i64
    %down = arith.cmpi ne, %v, %c0 : i64
    scf.if %down {
      %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
      %code = arith.extui %code32 : i32 to i64
      %m16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
      %mods = arith.extui %m16 : i16 to i64
      func.call @key_down(%ui, %code, %mods) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // A key press or repeat.
  func.func private @key_down(%ui: !llvm.ptr, %code: i64, %mods: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %mshift = layout.constant @UI_MOD_SHIFT
    %mctrl = layout.constant @UI_MOD_CTRL
    %mmeta = layout.constant @UI_MOD_META
    %sh0 = arith.andi %mods, %mshift : i64
    %ct0 = arith.andi %mods, %mctrl : i64
    %me0 = arith.andi %mods, %mmeta : i64
    %shift = arith.cmpi ne, %sh0, %c0 : i64
    %ctrl = arith.cmpi ne, %ct0, %c0 : i64
    %meta = arith.cmpi ne, %me0, %c0 : i64
    %kesc = layout.constant @KEY_ESC
    %kspace = layout.constant @KEY_SPACE
    %kup = layout.constant @KEY_UP
    %kdown = layout.constant @KEY_DOWN
    %ktab = layout.constant @KEY_TAB
    %kent = layout.constant @KEY_ENTER
    %kkp = layout.constant @KEY_KPENTER
    %isesc = arith.cmpi eq, %code, %kesc : i64
    %isspace = arith.cmpi eq, %code, %kspace : i64
    %superspace = arith.andi %isspace, %meta : i1
    %closing = arith.ori %isesc, %superspace : i1
    %istab = arith.cmpi eq, %code, %ktab : i64
    %tabup = arith.andi %istab, %shift : i1
    %t = arith.constant true
    %noshift = arith.xori %shift, %t : i1
    %tabdown = arith.andi %istab, %noshift : i1
    %isup0 = arith.cmpi eq, %code, %kup : i64
    %isdn0 = arith.cmpi eq, %code, %kdown : i64
    %isup = arith.ori %isup0, %tabup : i1
    %isdn = arith.ori %isdn0, %tabdown : i1
    %e0 = arith.cmpi eq, %code, %kent : i64
    %e1 = arith.cmpi eq, %code, %kkp : i64
    %isent = arith.ori %e0, %e1 : i1
    cf.cond_br %closing, ^close, ^nav
  ^close:
    func.call @close(%ui) : (!llvm.ptr) -> ()
    cf.br ^done
  ^nav:
    cf.cond_br %isup, ^up, ^nav2
  ^up:
    func.call @move(%ui, %cm1) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^nav2:
    cf.cond_br %isdn, ^dn, ^nav3
  ^dn:
    func.call @move(%ui, %c1) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^nav3:
    cf.cond_br %isent, ^enter, ^edit
  ^enter:
    func.call @run(%ui) : (!llvm.ptr) -> ()
    cf.br ^done
  ^edit:
    %a = func.call @edit_action(%code, %ctrl) : (i64, i1) -> i64
    %some = arith.cmpi sgt, %a, %c0 : i64
    scf.if %some {
      %le = layout.load %ui, @lui::@le : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @le_action(%le, %a) : (!llvm.ptr, i64) -> i64
      func.call @edited(%ui) : (!llvm.ptr) -> ()
    }
    cf.br ^done
  ^done:
    return
  }

  // The line-editor action of a key (0: none).
  func.func private @edit_action(%code: i64, %ctrl: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %kl = layout.constant @KEY_LEFT
    %kr = layout.constant @KEY_RIGHT
    %kh = layout.constant @KEY_HOME
    %ke = layout.constant @KEY_END
    %kb = layout.constant @KEY_BACKSPACE
    %kd = layout.constant @KEY_DELETE
    %ku = layout.constant @KEY_U
    %kw = layout.constant @KEY_W
    %al = layout.constant @LE_LEFT
    %ar = layout.constant @LE_RIGHT
    %awl = layout.constant @LE_WORD_LEFT
    %awr = layout.constant @LE_WORD_RIGHT
    %ah = layout.constant @LE_HOME
    %ae = layout.constant @LE_END
    %ab = layout.constant @LE_BACKSPACE
    %awb = layout.constant @LE_DELETE_WORD_BACK
    %ad = layout.constant @LE_DELETE
    %ak = layout.constant @LE_KILL_LINE
    %isl = arith.cmpi eq, %code, %kl : i64
    %isr = arith.cmpi eq, %code, %kr : i64
    %ish = arith.cmpi eq, %code, %kh : i64
    %ise = arith.cmpi eq, %code, %ke : i64
    %isb = arith.cmpi eq, %code, %kb : i64
    %isd = arith.cmpi eq, %code, %kd : i64
    %isu = arith.cmpi eq, %code, %ku : i64
    %isw = arith.cmpi eq, %code, %kw : i64
    %lft = arith.select %ctrl, %awl, %al : i64
    %rgt = arith.select %ctrl, %awr, %ar : i64
    %bsp = arith.select %ctrl, %awb, %ab : i64
    %ctl_u = arith.select %ctrl, %ak, %c0 : i64
    %ctl_w = arith.select %ctrl, %awb, %c0 : i64
    %r0 = arith.select %isw, %ctl_w, %c0 : i64
    %r1 = arith.select %isu, %ctl_u, %r0 : i64
    %r2 = arith.select %isd, %ad, %r1 : i64
    %r3 = arith.select %isb, %bsp, %r2 : i64
    %r4 = arith.select %ise, %ae, %r3 : i64
    %r5 = arith.select %ish, %ah, %r4 : i64
    %r6 = arith.select %isr, %rgt, %r5 : i64
    %r7 = arith.select %isl, %lft, %r6 : i64
    return %r7 : i64
  }

  func.func private @text(%ui: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %m16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %mods = arith.extui %m16 : i16 to i64
    %mctrl = layout.constant @UI_MOD_CTRL
    %mmeta = layout.constant @UI_MOD_META
    %malt = layout.constant @UI_MOD_ALT
    %m0 = arith.ori %mctrl, %mmeta : i64
    %mm = arith.ori %m0, %malt : i64
    %chord0 = arith.andi %mods, %mm : i64
    %plain = arith.cmpi eq, %chord0, %c0 : i64
    %n32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %n = arith.extui %n32 : i32 to i64
    %p = layout.addr %ev, @ui_event::@text : !llvm.ptr
    %b0 = func.call @ld8u(%p, %c0) : (!llvm.ptr, i64) -> i64
    %ctl = arith.cmpi ult, %b0, %c32 : i64
    %del = arith.cmpi eq, %b0, %c127 : i64
    %bad = arith.ori %ctl, %del : i1
    %t = arith.constant true
    %good = arith.xori %bad, %t : i1
    %some = arith.cmpi sgt, %n, %c0 : i64
    %g0 = arith.andi %plain, %good : i1
    %ins = arith.andi %g0, %some : i1
    scf.if %ins {
      %le = layout.load %ui, @lui::@le : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @le_insert(%le, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @edited(%ui) : (!llvm.ptr) -> ()
    }
    return
  }

  // The row under display point (x, y), or -1.
  func.func private @row_at(%ui: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %px = layout.load %ui, @lui::@x : !llvm.ptr -> i64
    %py = layout.load %ui, @lui::@y : !llvm.ptr -> i64
    %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
    %n = layout.load %ui, @lui::@n : !llvm.ptr -> i64
    %ly = func.call @list_y(%ui) : (!llvm.ptr) -> i64
    %rowl = layout.constant @TH_LAUNCHER_ROW
    %rowh = func.call @px(%ui, %rowl) : (!llvm.ptr, i64) -> i64
    %rx = arith.subi %x, %px : i64
    %ry0 = arith.subi %y, %py : i64
    %ry = arith.subi %ry0, %ly : i64
    %x0 = arith.cmpi sge, %rx, %c0 : i64
    %x1 = arith.cmpi slt, %rx, %w : i64
    %y0 = arith.cmpi sge, %ry, %c0 : i64
    %inx = arith.andi %x0, %x1 : i1
    %in = arith.andi %inx, %y0 : i1
    %i = arith.divsi %ry, %rowh : i64
    %valid = arith.cmpi slt, %i, %n : i64
    %ok = arith.andi %in, %valid : i1
    %r = arith.select %ok, %i, %cm1 : i64
    return %r : i64
  }

  func.func private @inside(%ui: !llvm.ptr, %x: i64, %y: i64) -> i1 {
    %px = layout.load %ui, @lui::@x : !llvm.ptr -> i64
    %py = layout.load %ui, @lui::@y : !llvm.ptr -> i64
    %w = layout.load %ui, @lui::@w : !llvm.ptr -> i64
    %h = layout.load %ui, @lui::@h : !llvm.ptr -> i64
    %ex = arith.addi %px, %w : i64
    %ey = arith.addi %py, %h : i64
    %a = arith.cmpi sge, %x, %px : i64
    %b = arith.cmpi slt, %x, %ex : i64
    %c = arith.cmpi sge, %y, %py : i64
    %d = arith.cmpi slt, %y, %ey : i64
    %ab = arith.andi %a, %b : i1
    %cd = arith.andi %c, %d : i1
    %r = arith.andi %ab, %cd : i1
    return %r : i1
  }

  func.func private @pointer(%ui: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %type = arith.extui %t8 : i8 to i64
    %x32 = layout.load %ev, @ui_event::@x : !llvm.ptr -> i32
    %y32 = layout.load %ev, @ui_event::@y : !llvm.ptr -> i32
    %x = arith.extsi %x32 : i32 to i64
    %y = arith.extsi %y32 : i32 to i64
    %tmot = layout.constant @UI_EV_MOTION
    %tbtn = layout.constant @UI_EV_BUTTON
    %twhl = layout.constant @UI_EV_WHEEL
    %ismot = arith.cmpi eq, %type, %tmot : i64
    %isbtn = arith.cmpi eq, %type, %tbtn : i64
    %iswhl = arith.cmpi eq, %type, %twhl : i64
    %row = func.call @row_at(%ui, %x, %y) : (!llvm.ptr, i64, i64) -> i64
    %onrow = arith.cmpi sge, %row, %c0 : i64
    %sel = layout.load %ui, @lui::@sel : !llvm.ptr -> i64
    %d = arith.subi %row, %sel : i64
    scf.if %ismot {
      scf.if %onrow {
        func.call @move(%ui, %d) : (!llvm.ptr, i64) -> ()
      }
    }
    scf.if %isbtn {
      %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
      %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
      %code = arith.extui %c32 : i32 to i64
      %left = layout.constant @BTN_MOUSE
      %isleft = arith.cmpi eq, %code, %left : i64
      %one = arith.constant 1 : i32
      %press = arith.cmpi eq, %v32, %one : i32
      %lp = arith.andi %isleft, %press : i1
      scf.if %lp {
        %in = func.call @inside(%ui, %x, %y) : (!llvm.ptr, i64, i64) -> i1
        scf.if %in {
          scf.if %onrow {
            func.call @move(%ui, %d) : (!llvm.ptr, i64) -> ()
            func.call @run(%ui) : (!llvm.ptr) -> ()
          }
        } else {
          func.call @close(%ui) : (!llvm.ptr) -> ()
        }
      }
    }
    scf.if %iswhl {
      %dy32 = layout.load %ev, @ui_event::@dy : !llvm.ptr -> i32
      %dy = arith.extsi %dy32 : i32 to i64
      %step = arith.subi %c0, %dy : i64
      func.call @move(%ui, %step) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @event(%ui: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %shown = layout.load %ui, @lui::@shown : !llvm.ptr -> i64
    %on = arith.cmpi ne, %shown, %c0 : i64
    scf.if %on {
      %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
      %type = arith.extui %t8 : i8 to i64
      %tkey = layout.constant @UI_EV_KEY
      %ttext = layout.constant @UI_EV_TEXT
      %iskey = arith.cmpi eq, %type, %tkey : i64
      %istext = arith.cmpi eq, %type, %ttext : i64
      scf.if %iskey {
        func.call @key(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        scf.if %istext {
          func.call @text(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          func.call @pointer(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    return
  }

  // Pending bits: the grab lost (hide at once; an open still pending is
  // dropped), apps and registrations (index), style (scene), open.
  func.func private @work(%ui: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ba = layout.constant @LUI_B_APPS
    %bs = layout.constant @LUI_B_STYLE
    %bo = layout.constant @LUI_B_OPEN
    %bl = layout.constant @LUI_B_LOST
    %l = arith.andi %bits, %bl : i64
    %hasl = arith.cmpi ne, %l, %c0 : i64
    scf.if %hasl {
      %shown0 = layout.load %ui, @lui::@shown : !llvm.ptr -> i64
      %on0 = arith.cmpi ne, %shown0, %c0 : i64
      scf.if %on0 {
        %sf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
        %h = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
        layout.store %c0, %ui, @lui::@shown : i64, !llvm.ptr
      }
    }
    %a = arith.andi %bits, %ba : i64
    %s = arith.andi %bits, %bs : i64
    %o0 = arith.andi %bits, %bo : i64
    %o = arith.select %hasl, %c0, %o0 : i64
    %hasa = arith.cmpi ne, %a, %c0 : i64
    %hass = arith.cmpi ne, %s, %c0 : i64
    %haso = arith.cmpi ne, %o, %c0 : i64
    %shown = layout.load %ui, @lui::@shown : !llvm.ptr -> i64
    %on = arith.cmpi ne, %shown, %c0 : i64
    scf.if %hasa {
      func.call @reindex(%ui) : (!llvm.ptr) -> ()
      scf.if %on {
        func.call @render(%ui) : (!llvm.ptr) -> ()
      }
    }
    scf.if %hass {
      layout.store %c1, %ui, @lui::@stale : i64, !llvm.ptr
      scf.if %on {
        %r = func.call @build(%ui) : (!llvm.ptr) -> i64
      }
    }
    scf.if %haso {
      // Actions registered since the last index join it at the open.
      %reg = func.call @launcher_registry() : () -> !llvm.ptr
      %cp = layout.addr %reg, @la_registry::@count : !llvm.ptr
      %nact = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %known = layout.load %ui, @lui::@nacts : !llvm.ptr -> i64
      %newreg = arith.cmpi ne, %known, %nact : i64
      scf.if %newreg {
        func.call @reindex(%ui) : (!llvm.ptr) -> ()
      }
      func.call @open(%ui) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @lui_main(%ui: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %w = layout.addr %ui, @lui::@wake : !llvm.ptr
    %bp = layout.addr %ui, @lui::@bits : !llvm.ptr
    cf.br ^loop
  ^loop:
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %bits = llvm.atomicrmw xchg %bp, %c0 acq_rel : !llvm.ptr, i64
    func.call @work(%ui, %bits) : (!llvm.ptr, i64) -> ()
    %got = scf.while (%any = %c0) : (i64) -> i64 {
      %e = func.call @dequeue(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.condition(%e) %any : i64
    } do {
    ^bb0(%any: i64):
      func.call @event(%ui, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      %c1 = arith.constant 1 : i64
      scf.yield %c1 : i64
    }
    // Lost events are reported once per burst.
    %lk = layout.addr %ui, @lui::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %lost = layout.load %ui, @lui::@lost : !llvm.ptr -> i64
    layout.store %c0, %ui, @lui::@lost : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %dropped = arith.cmpi ne, %lost, %c0 : i64
    scf.if %dropped {
      %m = llvm.mlir.addressof @s_lost : !llvm.ptr
      func.call @say(%m, %lost) : (!llvm.ptr, i64) -> ()
    }
    %more = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %pending = arith.cmpi ne, %more, %c0 : i64
    %worked = arith.cmpi ne, %got, %c0 : i64
    %again = arith.ori %pending, %worked : i1
    cf.cond_br %again, ^loop, ^sleep
  ^sleep:
    %v = work.wait %w
    cf.br ^loop
  }

  //===-- the launcher's own actions ---------------------------------------------===//

  func.func private @act_dark(%ctx: !llvm.ptr) -> i64 {
    %k = layout.constant @SET_SCHEME
    %v = layout.constant @SCHEME_DARK
    %r = llvm.call @settings_set(%k, %v) : (i64, i64) -> i64
    return %r : i64
  }
  func.func private @act_light(%ctx: !llvm.ptr) -> i64 {
    %k = layout.constant @SET_SCHEME
    %v = layout.constant @SCHEME_LIGHT
    %r = llvm.call @settings_set(%k, %v) : (i64, i64) -> i64
    return %r : i64
  }
  func.func private @act_motion(%ctx: !llvm.ptr) -> i64 {
    %k = layout.constant @SET_MOTION
    %full = layout.constant @MOTION_FULL
    %red = layout.constant @MOTION_REDUCED
    %cur = llvm.call @settings_get(%k) : (i64) -> i64
    %isfull = arith.cmpi eq, %cur, %full : i64
    %v = arith.select %isfull, %red, %full : i64
    %r = llvm.call @settings_set(%k, %v) : (i64, i64) -> i64
    return %r : i64
  }
  // ctx: the NUL-terminated command line (poweroff, reboot), run in a
  // shell script session (console output), so the shell quiesces as for
  // its own command; a non-zero status is -EIO.
  func.func private @act_line(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 16 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kind = layout.constant @SH_SESSION_SCRIPT
    %s = llvm.call @sh_session_new(%kind, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %n = llvm.call @desk_hub_cstr_len(%ctx, %cap) : (!llvm.ptr, i64) -> i64
      %st = llvm.call @sh_session_run(%s, %ctx, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %f = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
      %ok = arith.cmpi eq, %st, %c0 : i64
      %neg = arith.cmpi slt, %st, %c0 : i64
      %e = arith.select %neg, %st, %eio : i64
      %v = arith.select %ok, %c0, %e : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  llvm.func @sh_session_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_free(!llvm.ptr) -> i64
  llvm.func @desk_hub_cstr_len(!llvm.ptr, i64) -> i64

  func.func private @own_action(%id: !llvm.ptr, %label: !llvm.ptr, %syn: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %r = func.call @launcher_action_add(%id, %label, %syn, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @s_reg : !llvm.ptr
      func.call @say(%m, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- start ------------------------------------------------------------------===//

  func.func @launcher_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %ebusy = arith.constant -16 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @lui_state : !llvm.ptr
    %old = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %started = llvm.icmp "ne" %old, %null : !llvm.ptr
    cf.cond_br %started, ^out(%ebusy : i64), ^hub
  ^hub:
    %st = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nohub = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nohub, ^out(%enodev : i64), ^alloc
  ^alloc:
    %usz = layout.size @lui
    %ui = llvm.call @alloc_zeroed(%usz) : (i64) -> !llvm.ptr
    %lx = func.call @launcher_new() : () -> !llvm.ptr
    %le = llvm.call @le_create(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %asz = layout.size @desk_app
    %amax = layout.constant @DESK_APPS
    %ab = arith.muli %asz, %amax : i64
    %apps = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %ui, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %lx, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %le, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %apps, %null : !llvm.ptr
    %n01 = arith.ori %n0, %n1 : i1
    %n23 = arith.ori %n2, %n3 : i1
    %oom = arith.ori %n01, %n23 : i1
    cf.cond_br %oom, ^out(%enomem : i64), ^init
  ^init:
    %wk = layout.addr %ui, @lui::@wake : !llvm.ptr
    llvm.call @wait_init(%wk) : (!llvm.ptr) -> ()
    layout.store %lx, %ui, @lui::@lx : !llvm.ptr, !llvm.ptr
    layout.store %le, %ui, @lui::@le : !llvm.ptr, !llvm.ptr
    layout.store %apps, %ui, @lui::@apps : !llvm.ptr, !llvm.ptr
    %cl = layout.addr %ui, @lui::@client : !llvm.ptr
    %fkey = work.fn_addr @on_key
    %ftext = work.fn_addr @on_text
    %fptr = work.fn_addr @on_pointer
    %ffoc = work.fn_addr @on_focus
    layout.store %null, %cl, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %ffoc, %cl, @desk_client::@focus : !llvm.ptr, !llvm.ptr
    layout.store %fkey, %cl, @desk_client::@key : !llvm.ptr, !llvm.ptr
    layout.store %ftext, %cl, @desk_client::@text : !llvm.ptr, !llvm.ptr
    layout.store %fptr, %cl, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    // Recent uses: none stored and no store are normal.
    %rl = func.call @launcher_recent_load(%lx) : (!llvm.ptr) -> i64
    %e0 = arith.cmpi eq, %rl, %enoent : i64
    %e1 = arith.cmpi eq, %rl, %eagain : i64
    %e2 = arith.cmpi sge, %rl, %c0 : i64
    %e01 = arith.ori %e0, %e1 : i1
    %fine = arith.ori %e01, %e2 : i1
    scf.if %fine {
    } else {
      %m = llvm.mlir.addressof @s_load : !llvm.ptr
      func.call @say(%m, %rl) : (!llvm.ptr, i64) -> ()
    }
    // The launcher's own actions.
    %fdark = work.fn_addr @act_dark
    %flight = work.fn_addr @act_light
    %fmotion = work.fn_addr @act_motion
    %fline = work.fn_addr @act_line
    %idd = llvm.mlir.addressof @a_dark : !llvm.ptr
    %ldd = llvm.mlir.addressof @a_dark_l : !llvm.ptr
    %idl = llvm.mlir.addressof @a_light : !llvm.ptr
    %ldl = llvm.mlir.addressof @a_light_l : !llvm.ptr
    %idm = llvm.mlir.addressof @a_motion : !llvm.ptr
    %ldm = llvm.mlir.addressof @a_motion_l : !llvm.ptr
    %ido = llvm.mlir.addressof @a_off : !llvm.ptr
    %ldo = llvm.mlir.addressof @a_off_l : !llvm.ptr
    %idr = llvm.mlir.addressof @a_reboot : !llvm.ptr
    %ldr = llvm.mlir.addressof @a_reboot_l : !llvm.ptr
    func.call @own_action(%idd, %ldd, %null, %fdark, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @own_action(%idl, %ldl, %null, %flight, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @own_action(%idm, %ldm, %null, %fmotion, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @own_action(%ido, %ldo, %null, %fline, %ido) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @own_action(%idr, %ldr, %null, %fline, %idr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // The index and the scene are made at the first open.
    %ba = layout.constant @LUI_B_APPS
    %bs = layout.constant @LUI_B_STYLE
    %b0 = arith.ori %ba, %bs : i64
    layout.store %b0, %ui, @lui::@bits : i64, !llvm.ptr
    %lfn = work.fn_addr @on_desk
    %lr = llvm.call @desk_listen(%lfn, %ui) : (!llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %lr, %c0 : i64
    cf.cond_br %lok, ^bind, ^out(%lr : i64)
  ^bind:
    %meta = layout.constant @UI_MOD_META
    %space = layout.constant @KEY_SPACE
    %tfn = work.fn_addr @on_toggle
    %br = llvm.call @desk_bind(%meta, %space, %tfn, %ui) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %br, %c0 : i64
    cf.cond_br %bok, ^spawn, ^out(%br : i64)
  ^spawn:
    %task = work.spawn @lui_main(%ui) interactive
    %notask = llvm.icmp "eq" %task, %null : !llvm.ptr
    cf.cond_br %notask, ^out(%enomem : i64), ^run
  ^run:
    // The task runs until poweroff: nobody joins it.
    llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
    llvm.store %ui, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @launcher_ui_info(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @lui_state : !llvm.ptr
    %ui = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %ui, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^read
  ^read:
    %shown = layout.load %ui, @lui::@shown : !llvm.ptr -> i64
    %n = layout.load %ui, @lui::@n : !llvm.ptr -> i64
    %sel = layout.load %ui, @lui::@sel : !llvm.ptr -> i64
    %dp = layout.addr %ui, @lui::@drawn : !llvm.ptr
    %ql = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %sf = layout.load %ui, @lui::@surf : !llvm.ptr -> !llvm.ptr
    %ls = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %hassf = llvm.icmp "ne" %sf, %null : !llvm.ptr
    %anim = scf.if %hassf -> (i64) {
      %r = llvm.call @compositor_layer_state(%sf, %ls) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %a = func.call @ld64(%ls, %c5) : (!llvm.ptr, i64) -> i64
      %v = arith.select %ok, %a, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %p0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %shown, %p0 : i64, !llvm.ptr
    llvm.store %n, %p1 : i64, !llvm.ptr
    llvm.store %sel, %p2 : i64, !llvm.ptr
    llvm.store %ql, %p3 : i64, !llvm.ptr
    llvm.store %anim, %p4 : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
