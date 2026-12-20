// The desktop hub (docs/DESIGN.md, docs/SPEC.md §17.6): one task that owns the
// display's input and routes it, a registry of apps, key bindings, chrome
// regions and listeners, and the lifecycle; the window manager is
// guest/desktop/wm.mlir (windows, workspaces, layout and motion), which
// shares the @desktop record (guest/layout/desktop.mlir).  Components
// (bar, dock, launcher, notifications, shell window, lock screen,
// monitor) depend on the hub, never the reverse: they register their
// clients, bindings, regions and listeners at start.
//
// Task: desktop_boot opens a UI target (io/ui.mlir), focuses it and
// starts the hub task (interactive), which blocks in ui_event_next (an
// idle desktop costs nothing: no timer, no poll), routes each event, then
// does the work other tasks left it (below).  Every client callback runs
// in this task and never under the hub lock, so a callback may call any
// desk_* function; it must not block.
//
// Routing (the seat model of Wayland compositors: wlroots' wlr_seat and
// Hyprland's InputManager):
//   - key down / repeat: a binding of the key with the event's modifiers
//     (normalised: Shift, Control and Super either side, Alt, AltGr;
//     the locks ignored, as Hyprland and sway match binds) runs first;
//     during a grab or while locked only bindings marked
//     DESK_BIND_ALWAYS.  A binding returning 1 consumes the key: its
//     text event (io/ui.mlir queues it right after the key event) and
//     its release are dropped.  Otherwise the key goes to the grabber
//     (desk_grab), else, unless locked, to the focused window.  Text
//     follows the same target.
//   - pointer (motion, button, wheel): a Super + drag in progress takes
//     everything until the last button is released; then the grabber
//     (display coordinates); while locked nothing; else the target under
//     the pointer: the region of largest z containing it when that z is
//     above the window there, else the topmost window of the current
//     workspace (wm_window_at).  While a button is held the target of
//     the first press keeps every pointer event (the implicit grab of
//     X11 and wl_pointer).  A change of target sends DESK_PTR_LEAVE to
//     the old one and DESK_PTR_ENTER to the new (wl_pointer.enter /
//     leave).  A press on a window focuses it (click to focus) and
//     raises a floating one; with Super held the press starts a drag
//     (left: move a floating window, right: resize it; on a tiled window
//     the press is only swallowed) and never reaches the client.
//     Coordinates are relative to the region or window rect.  Motion is
//     coalesced to the latest position while unread (io/ui.mlir), and
//     the compositor merges every layer edit before a 60 Hz tick into
//     that tick's frame, so a drag renders at most one frame per tick.
//
// Work from other tasks: desk_* calls from any task take the hub lock,
// change the record and the compositor's layers at once, and leave the
// client callbacks they imply (size, close, focus, scheme) to the hub
// task as flags; desk_hub_post wakes it with a UI_EV_WAKE event
// (ui_wake), at most one queued (@posted).  The compositor's animation
// completions and display listener (its loop task) and the theme
// listener (the switching task) do the same.  After every event the hub
// task runs wm_drain (opens, sizes, closes, schemes, focus changes),
// tells regions and the grabber a new scheme, then calls the listeners
// with the DESK_EV_* bits collected since the last call.  A wake event
// lost to a full event queue loses nothing: the queued events are
// followed by the same drain.
//
// API (coordinates in device pixels; errors negative errno; -ENODEV
// before desktop_boot):
//   desktop_boot() -> 0 | -ECANCELED (boot argument desktop=off) |
//       -EBUSY (started) | -ENODEV (no compositor) | -ENOMEM | ui or
//       listener error (printed "desktop: not started, error N")
//   desktop_ready()   reports "desktop" (compositor_report) after the
//       next settled frame
//   desk_app_register(id, name, icon_svg, launch, ctx) -> 0 | -EINVAL
//       (id empty or not below DESK_APP_ID bytes, name not below
//       DESK_APP_NAME, launch null) | -EEXIST | -ENOSPC: copies id and
//       name, keeps icon_svg (a NUL-terminated SVG that stays valid);
//       launch(ctx) -> 0 | -errno runs in the task of desk_app_launch's
//       caller; DESK_EV_APPS
//   desk_apps(out, max) -> n: the first n <= max apps as @desk_app with
//       @running and @focused filled in
//   desk_app_launch(id, len) -> launch's result | -ENOENT
//   desk_bind(mods, code, fn, ctx) -> 0 | -EINVAL (fn null, code not
//       below KEY_CNT) | -EEXIST (same normalised mods and code) |
//       -ENOSPC (DESK_BINDS): fn(ctx, ev) -> 1 consumed | 0, on key down
//       and repeat (ev's @value 1 / 2); mods | DESK_BIND_ALWAYS also
//       fires during a grab and while locked
//   desk_grab(client, ctx) -> 0 | -EBUSY (grabbed, or locked) | -EINVAL:
//       every key, text and pointer event goes to client's ops with ctx
//       (ends a drag); focus(0) to a grabber = the grab was taken away
//       (desk_lock): close
//   desk_ungrab(ctx) -> 0 | -ENOENT (ctx does not hold the grab) |
//       -EBUSY (it is the lock's: desk_unlock)
//   desk_region_add(client, ctx, x, y, w, h, z) -> region | -EINVAL (w or
//       h <= 0, client null) | -ENOSPC (DESK_REGIONS)
//   desk_region_move(region, x, y, w, h) -> 0 | -ENOENT | -EINVAL
//   desk_region_remove(region) -> 0 | -ENOENT
//   desk_pointer(out) -> 0: {x, y, buttons} (io/ui.mlir ui_pointer)
//   desk_listen(fn, ctx) -> 0 | -EINVAL | -ENOSPC (DESK_LISTENERS):
//       fn(ctx, DESK_EV_* bits) in the hub task after changes
//   desk_display(out) -> 0: {w, h, scale}
//   desk_locked() -> i1
//   desk_lock(client, ctx) -> 0 | -EBUSY (locked) | -EINVAL (client
//       null): locks the desktop and makes (client, ctx) the grabber in
//       one step under the hub lock, so no other component's grab comes
//       between (a grab while locked is -EBUSY); while locked nothing
//       reaches windows or regions; DESK_EV_LOCK.  A grab held then is
//       taken away: the hub task calls its client's focus(ctx, 0) before
//       the listeners hear DESK_EV_LOCK
//   desk_unlock(ctx) -> 0 | -ENOENT (not locked by ctx): ends the lock
//       and its grab; DESK_EV_LOCK
//   desk_time_ns() -> unix nanoseconds | -ENODATA (no wall clock yet):
//       frozen at the boot argument desktop.time=<unix_s> (x 10^9) when
//       given; timers aligning to wall-clock boundaries use it
//   desk_time_s() -> desk_time_ns() / 10^9 | -ENODATA
//   desk_time_frozen() -> i1: desktop.time= froze the clock (minute
//       timers have nothing to wait for)
//   desk_hub_state() -> the @desktop record | null, desk_hub_post(st),
//       desk_hub_bind(st, ...): for wm.mlir
// The window API (desk_window_*, desk_work_area, desk_workspaces,
// desk_focused_title, desk_focused_app) is in wm.mlir.
// Costs: a binding lookup O(DESK_BINDS), a region hit test
// O(DESK_REGIONS), a window hit test O(DESK_WINDOWS), a listener call
// round O(DESK_LISTENERS); every operation is short under the spin lock.
// State: @desktop (guest/layout/desktop.mlir), allocated once by
// desktop_boot and never freed.
module {
  llvm.mlir.global internal @desk_st() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @desk_starting(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @k_desktop("desktop")
  llvm.mlir.global internal constant @v_off("off")
  llvm.mlir.global internal constant @k_time("desktop.time")
  llvm.mlir.global internal constant @tag_desktop("desktop\00")
  llvm.mlir.global internal constant @msg_boot("desktop: not started, error \00")
  llvm.mlir.global internal constant @msg_input("desktop: input failed, error \00")
  llvm.mlir.global internal constant @msg_report("desktop: report failed, error \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @boot_arg_num(!llvm.ptr, i64, i64) -> i64
  llvm.func @civil_ns() -> i64
  llvm.func @ui_target_open() -> i64
  llvm.func @ui_target_close(i64) -> i64
  llvm.func @ui_focus(i64) -> i64
  llvm.func @ui_event_next(i64, !llvm.ptr, i64) -> i64
  llvm.func @ui_wake(i64) -> i64
  llvm.func @ui_pointer(!llvm.ptr) -> i64
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_display_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  func.func private @theme_listen(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @theme_scheme() -> i64
  func.func private @wm_init(!llvm.ptr)
  func.func private @wm_bind_defaults(!llvm.ptr) -> i64
  func.func private @wm_drain(!llvm.ptr)
  func.func private @wm_display(!llvm.ptr, i64, i64, i64)
  func.func private @wm_scheme(!llvm.ptr)
  func.func private @wm_window_at(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @wm_win_ops(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @wm_focused(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @wm_click(!llvm.ptr, i64)
  func.func private @wm_drag_begin(!llvm.ptr, i64, i64, i64, i64)
  func.func private @wm_drag_motion(!llvm.ptr, i64, i64)
  func.func private @wm_drag_end(!llvm.ptr)
  func.func private @wm_app_counts(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)

  //===-- state -------------------------------------------------------------===//

  func.func @desk_hub_state() -> !llvm.ptr {
    %g = llvm.mlir.addressof @desk_st : !llvm.ptr
    %st = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %st : !llvm.ptr
  }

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

  // Wakes the hub task (any task, lock held or not): one UI_EV_WAKE
  // queued until the task takes the work.
  func.func @desk_hub_post(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = layout.addr %st, @desktop::@posted : !llvm.ptr
    %old = llvm.atomicrmw xchg %p, %c1 acq_rel : !llvm.ptr, i64
    %first = arith.cmpi eq, %old, %c0 : i64
    scf.if %first {
      %t = layout.load %st, @desktop::@target : !llvm.ptr -> i64
      %r = llvm.call @ui_wake(%t) : (i64) -> i64
    }
    return
  }

  // Adds DESK_EV_* bits for the next listener round (lock held).
  func.func private @notify(%st: !llvm.ptr, %bits: i64) {
    %n = layout.load %st, @desktop::@notify : !llvm.ptr -> i64
    %m = arith.ori %n, %bits : i64
    layout.store %m, %st, @desktop::@notify : i64, !llvm.ptr
    return
  }

  func.func private @fail(%m: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %v = arith.subi %c0, %e : i64
    llvm.call @putu64(%v) : (i64) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Bytes before the first NUL of p, at most cap.
  func.func @desk_hub_cstr_len(%p: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %false = arith.constant false
    %n = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %cap : i64
      %more = scf.if %in -> (i1) {
        %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %q : !llvm.ptr -> i8
        %nz = arith.cmpi ne, %b, %z8 : i8
        scf.yield %nz : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %n : i64
  }

  //===-- bindings ----------------------------------------------------------===//

  // Modifiers as bindings compare them: Shift, Control and Super whichever
  // side, Alt and AltGr apart, locks dropped.
  func.func private @norm(%m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %shift = layout.constant @UI_MOD_SHIFT
    %ctrl = layout.constant @UI_MOD_CTRL
    %meta = layout.constant @UI_MOD_META
    %alt = layout.constant @UI_MOD_ALT
    %altgr = layout.constant @UI_MOD_ALTGR
    %s = arith.andi %m, %shift : i64
    %sn = arith.cmpi ne, %s, %c0 : i64
    %sv = arith.select %sn, %shift, %c0 : i64
    %c = arith.andi %m, %ctrl : i64
    %cn = arith.cmpi ne, %c, %c0 : i64
    %cv = arith.select %cn, %ctrl, %c0 : i64
    %e = arith.andi %m, %meta : i64
    %en = arith.cmpi ne, %e, %c0 : i64
    %ev = arith.select %en, %meta, %c0 : i64
    %aa = arith.ori %alt, %altgr : i64
    %av = arith.andi %m, %aa : i64
    %r0 = arith.ori %sv, %cv : i64
    %r1 = arith.ori %r0, %ev : i64
    %r = arith.ori %r1, %av : i64
    return %r : i64
  }

  // Index of the binding of (normalised mods, code), or -1 (lock held).
  func.func private @find_bind(%st: !llvm.ptr, %nm: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.load %st, @desktop::@nbinds : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %b = layout.addr %st, @desktop::@binds[%i] : !llvm.ptr
      %bm = layout.load %b, @desk_bind::@mods : !llvm.ptr -> i64
      %bc = layout.load %b, @desk_bind::@code : !llvm.ptr -> i64
      %m1 = arith.cmpi eq, %bm, %nm : i64
      %m2 = arith.cmpi eq, %bc, %code : i64
      %hit = arith.andi %m1, %m2 : i1
      %nf = arith.select %hit, %i, %f : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  func.func @desk_hub_bind(%st: !llvm.ptr, %mods: i64, %code: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %cnt = layout.constant @KEY_CNT
    %max = layout.constant @DESK_BINDS
    %alw = layout.constant @DESK_BIND_ALWAYS
    %null = llvm.mlir.zero : !llvm.ptr
    %nofn = llvm.icmp "eq" %fn, %null : !llvm.ptr
    %neg = arith.cmpi slt, %code, %c0 : i64
    %big = arith.cmpi sge, %code, %cnt : i64
    %b0 = arith.ori %nofn, %neg : i1
    %bad = arith.ori %b0, %big : i1
    cf.cond_br %bad, ^out(%einval : i64), ^add
  ^add:
    %always = arith.andi %mods, %alw : i64
    %nm = func.call @norm(%mods) : (i64) -> i64
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %n = layout.load %st, @desktop::@nbinds : !llvm.ptr -> i64
    %f = func.call @find_bind(%st, %nm, %code) : (!llvm.ptr, i64, i64) -> i64
    %dup = arith.cmpi sge, %f, %c0 : i64
    %full = arith.cmpi sge, %n, %max : i64
    %r0 = arith.select %full, %enospc, %c0 : i64
    %r = arith.select %dup, %eexist, %r0 : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %b = layout.addr %st, @desktop::@binds[%n] : !llvm.ptr
      layout.store %nm, %b, @desk_bind::@mods : i64, !llvm.ptr
      layout.store %code, %b, @desk_bind::@code : i64, !llvm.ptr
      layout.store %always, %b, @desk_bind::@flags : i64, !llvm.ptr
      layout.store %fn, %b, @desk_bind::@fn : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %b, @desk_bind::@ctx : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %st, @desktop::@nbinds : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_bind(%mods: i64, %code: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %b = func.call @desk_hub_bind(%st, %mods, %code, %fn, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %b : i64
    }
    return %r : i64
  }

  //===-- apps --------------------------------------------------------------===//

  // Index of the app whose id is the n bytes at p, or -1 (lock held).
  func.func private @find_app(%st: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %cap = layout.constant @DESK_APP_ID
    %na = layout.load %st, @desktop::@napps : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %na step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %a = layout.addr %st, @desktop::@apps[%i] : !llvm.ptr
      %id = layout.addr %a, @desk_app::@id[%c0] : !llvm.ptr
      %len = func.call @desk_hub_cstr_len(%id, %cap) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %len, %n : i64
      %hit = scf.if %same -> (i1) {
        %d = llvm.call @memcmp(%id, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z32 : i32
        scf.yield %eq : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %nf = arith.select %hit, %i, %f : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  func.func @desk_app_register(%id: !llvm.ptr, %name: !llvm.ptr, %icon: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %idcap = layout.constant @DESK_APP_ID
    %ncap = layout.constant @DESK_APP_NAME
    %max = layout.constant @DESK_APPS
    %evapps = layout.constant @DESK_EV_APPS
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %n1 = llvm.icmp "eq" %id, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %name, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %fn, %null : !llvm.ptr
    %n12 = arith.ori %n1, %n2 : i1
    %nulls = arith.ori %n12, %n3 : i1
    cf.cond_br %nulls, ^out(%einval : i64), ^lens
  ^lens:
    %il = func.call @desk_hub_cstr_len(%id, %idcap) : (!llvm.ptr, i64) -> i64
    %nl = func.call @desk_hub_cstr_len(%name, %ncap) : (!llvm.ptr, i64) -> i64
    %e1 = arith.cmpi eq, %il, %c0 : i64
    %e2 = arith.cmpi sge, %il, %idcap : i64
    %e3 = arith.cmpi sge, %nl, %ncap : i64
    %e12 = arith.ori %e1, %e2 : i1
    %bad = arith.ori %e12, %e3 : i1
    cf.cond_br %bad, ^out(%einval : i64), ^add
  ^add:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %na = layout.load %st, @desktop::@napps : !llvm.ptr -> i64
    %f = func.call @find_app(%st, %id, %il) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %dup = arith.cmpi sge, %f, %c0 : i64
    %full = arith.cmpi sge, %na, %max : i64
    %r0 = arith.select %full, %enospc, %c0 : i64
    %r = arith.select %dup, %eexist, %r0 : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %a = layout.addr %st, @desktop::@apps[%na] : !llvm.ptr
      %ad = layout.addr %a, @desk_app::@id[%c0] : !llvm.ptr
      %x1 = llvm.call @memcpy(%ad, %id, %il) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ae = layout.addr %a, @desk_app::@id[%il] : !llvm.ptr
      llvm.store %z8, %ae : i8, !llvm.ptr
      %nd = layout.addr %a, @desk_app::@name[%c0] : !llvm.ptr
      %x2 = llvm.call @memcpy(%nd, %name, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ne = layout.addr %a, @desk_app::@name[%nl] : !llvm.ptr
      llvm.store %z8, %ne : i8, !llvm.ptr
      layout.store %icon, %a, @desk_app::@icon : !llvm.ptr, !llvm.ptr
      layout.store %fn, %a, @desk_app::@launch : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %a, @desk_app::@ctx : !llvm.ptr, !llvm.ptr
      %na1 = arith.addi %na, %c1 : i64
      layout.store %na1, %st, @desktop::@napps : i64, !llvm.ptr
      func.call @notify(%st, %evapps) : (!llvm.ptr, i64) -> ()
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %ok {
      func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_apps(%out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %cap = layout.constant @DESK_APP_ID
    %sz = layout.size @desk_app
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %na = layout.load %st, @desktop::@napps : !llvm.ptr -> i64
      %m0 = arith.maxsi %max, %c0 : i64
      %n = arith.minsi %na, %m0 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %a = layout.addr %st, @desktop::@apps[%i] : !llvm.ptr
        %off = arith.muli %i, %sz : i64
        %d = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @memcpy(%d, %a, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %id = layout.addr %a, @desk_app::@id[%c0] : !llvm.ptr
        %il = func.call @desk_hub_cstr_len(%id, %cap) : (!llvm.ptr, i64) -> i64
        func.call @wm_app_counts(%st, %id, %il, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @desk_app_launch(%id: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %cap = layout.constant @DESK_APP_ID
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %short = arith.cmpi sle, %len, %c0 : i64
    %long = arith.cmpi sge, %len, %cap : i64
    %bad = arith.ori %short, %long : i1
    cf.cond_br %bad, ^out(%enoent : i64), ^find
  ^find:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %f = func.call @find_app(%st, %id, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %f, %c0 : i64
    %fc = arith.select %found, %f, %c0 : i64
    %a = layout.addr %st, @desktop::@apps[%fc] : !llvm.ptr
    %fn = layout.load %a, @desk_app::@launch : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %a, @desk_app::@ctx : !llvm.ptr -> !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.cond_br %found, ^launch, ^out(%enoent : i64)
  ^launch:
    %r = llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- regions -----------------------------------------------------------===//

  // Slot of region handle r, or -1 (lock held).
  func.func private @region_slot(%st: !llvm.ptr, %r: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_REGIONS
    %pos = arith.cmpi sgt, %r, %c0 : i64
    %res = scf.if %pos -> (i64) {
      %slot = arith.remsi %r, %n : i64
      %g = layout.addr %st, @desktop::@regions[%slot] : !llvm.ptr
      %id = layout.load %g, @desk_region::@id : !llvm.ptr -> i64
      %ok = arith.cmpi eq, %id, %r : i64
      %v = arith.select %ok, %slot, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  func.func @desk_region_add(%client: !llvm.ptr, %ctx: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %z: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %n = layout.constant @DESK_REGIONS
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %nc = llvm.icmp "eq" %client, %null : !llvm.ptr
    %bw = arith.cmpi sle, %w, %c0 : i64
    %bh = arith.cmpi sle, %h, %c0 : i64
    %b0 = arith.ori %nc, %bw : i1
    %bad = arith.ori %b0, %bh : i1
    cf.cond_br %bad, ^out(%einval : i64), ^add
  ^add:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = scf.for %i = %c0 to %n step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
      %g = layout.addr %st, @desktop::@regions[%i] : !llvm.ptr
      %id = layout.load %g, @desk_region::@id : !llvm.ptr -> i64
      %free = arith.cmpi eq, %id, %c0 : i64
      %open = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %free, %open : i1
      %nf = arith.select %take, %i, %f : i64
      scf.yield %nf : i64
    }
    %ok = arith.cmpi sge, %slot, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %g = layout.addr %st, @desktop::@regions[%slot] : !llvm.ptr
      %gen = layout.load %st, @desktop::@rgen : !llvm.ptr -> i64
      %gen1 = arith.addi %gen, %c1 : i64
      layout.store %gen1, %st, @desktop::@rgen : i64, !llvm.ptr
      %hi = arith.muli %gen1, %n : i64
      %id = arith.addi %hi, %slot : i64
      layout.store %client, %g, @desk_region::@client : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %g, @desk_region::@ctx : !llvm.ptr, !llvm.ptr
      layout.store %x, %g, @desk_region::@x : i64, !llvm.ptr
      layout.store %y, %g, @desk_region::@y : i64, !llvm.ptr
      layout.store %w, %g, @desk_region::@w : i64, !llvm.ptr
      layout.store %h, %g, @desk_region::@h : i64, !llvm.ptr
      layout.store %z, %g, @desk_region::@z : i64, !llvm.ptr
      layout.store %id, %g, @desk_region::@id : i64, !llvm.ptr
      scf.yield %id : i64
    } else {
      scf.yield %enospc : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_region_move(%rg: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %bw = arith.cmpi sle, %w, %c0 : i64
    %bh = arith.cmpi sle, %h, %c0 : i64
    %bad = arith.ori %bw, %bh : i1
    cf.cond_br %bad, ^out(%einval : i64), ^move
  ^move:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %slot = func.call @region_slot(%st, %rg) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %slot, %c0 : i64
    scf.if %ok {
      %g = layout.addr %st, @desktop::@regions[%slot] : !llvm.ptr
      layout.store %x, %g, @desk_region::@x : i64, !llvm.ptr
      layout.store %y, %g, @desk_region::@y : i64, !llvm.ptr
      layout.store %w, %g, @desk_region::@w : i64, !llvm.ptr
      layout.store %h, %g, @desk_region::@h : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %enoent : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_region_remove(%rg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %tnone = layout.constant @DESK_T_NONE
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %slot = func.call @region_slot(%st, %rg) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %slot, %c0 : i64
      scf.if %ok {
        %g = layout.addr %st, @desktop::@regions[%slot] : !llvm.ptr
        layout.store %c0, %g, @desk_region::@id : i64, !llvm.ptr
        %hid = layout.load %st, @desktop::@hover_id : !llvm.ptr -> i64
        %hov = arith.cmpi eq, %hid, %rg : i64
        scf.if %hov {
          layout.store %tnone, %st, @desktop::@hover_kind : i64, !llvm.ptr
        }
        %cid = layout.load %st, @desktop::@cap_id : !llvm.ptr -> i64
        %cap = arith.cmpi eq, %cid, %rg : i64
        scf.if %cap {
          layout.store %tnone, %st, @desktop::@cap_kind : i64, !llvm.ptr
        }
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %v = arith.select %ok, %c0, %enoent : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The region of largest z containing (x, y): (handle, z), handle -1
  // for none (lock held).
  func.func private @region_at(%st: !llvm.ptr, %x: i64, %y: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DESK_REGIONS
    %lowest = arith.constant -9223372036854775808 : i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bh = %cm1, %bz = %lowest) -> (i64, i64) : i64 {
      %g = layout.addr %st, @desktop::@regions[%i] : !llvm.ptr
      %id = layout.load %g, @desk_region::@id : !llvm.ptr -> i64
      %gx = layout.load %g, @desk_region::@x : !llvm.ptr -> i64
      %gy = layout.load %g, @desk_region::@y : !llvm.ptr -> i64
      %gw = layout.load %g, @desk_region::@w : !llvm.ptr -> i64
      %gh = layout.load %g, @desk_region::@h : !llvm.ptr -> i64
      %gz = layout.load %g, @desk_region::@z : !llvm.ptr -> i64
      %used = arith.cmpi ne, %id, %c0 : i64
      %dx = arith.subi %x, %gx : i64
      %dy = arith.subi %y, %gy : i64
      %inx0 = arith.cmpi sge, %dx, %c0 : i64
      %inx1 = arith.cmpi slt, %dx, %gw : i64
      %iny0 = arith.cmpi sge, %dy, %c0 : i64
      %iny1 = arith.cmpi slt, %dy, %gh : i64
      %ix = arith.andi %inx0, %inx1 : i1
      %iy = arith.andi %iny0, %iny1 : i1
      %in = arith.andi %ix, %iy : i1
      %above = arith.cmpi sgt, %gz, %bz : i64
      %t0 = arith.andi %used, %in : i1
      %take = arith.andi %t0, %above : i1
      %nh = arith.select %take, %id, %bh : i64
      %nz = arith.select %take, %gz, %bz : i64
      scf.yield %nh, %nz : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  //===-- listeners, grab, lock, observation --------------------------------===//

  func.func @desk_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @DESK_LISTENERS
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %nofn = llvm.icmp "eq" %fn, %null : !llvm.ptr
    cf.cond_br %nofn, ^out(%einval : i64), ^add
  ^add:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %n = layout.load %st, @desktop::@nlisten : !llvm.ptr -> i64
    %ok = arith.cmpi slt, %n, %max : i64
    scf.if %ok {
      %l = layout.addr %st, @desktop::@listeners[%n] : !llvm.ptr
      layout.store %fn, %l, @desk_listener::@fn : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %l, @desk_listener::@ctx : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %st, @desktop::@nlisten : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %enospc : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Calls every listener with the bits collected since the last round
  // (hub task).
  func.func private @flush_notify(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @DESK_LISTENERS
    %lsz = layout.size @desk_listener
    %bytes = arith.muli %max, %lsz : i64
    %buf = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %bits = layout.load %st, @desktop::@notify : !llvm.ptr -> i64
    layout.store %c0, %st, @desktop::@notify : i64, !llvm.ptr
    %n = layout.load %st, @desktop::@nlisten : !llvm.ptr -> i64
    %l0 = layout.addr %st, @desktop::@listeners[%c0] : !llvm.ptr
    %cb = arith.muli %n, %lsz : i64
    %x = llvm.call @memcpy(%buf, %l0, %cb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %some = arith.cmpi ne, %bits, %c0 : i64
    scf.if %some {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %off = arith.muli %i, %lsz : i64
        %l = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %fn = layout.load %l, @desk_listener::@fn : !llvm.ptr -> !llvm.ptr
        %ctx = layout.load %l, @desk_listener::@ctx : !llvm.ptr -> !llvm.ptr
        llvm.call %fn(%ctx, %bits) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func @desk_grab(%client: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %nc = llvm.icmp "eq" %client, %null : !llvm.ptr
    cf.cond_br %nc, ^out(%einval : i64), ^grab
  ^grab:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %on = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
    %lk = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
    // While locked the grab is the lock screen's (desk_lock).
    %held = arith.ori %on, %lk : i64
    %free = arith.cmpi eq, %held, %c0 : i64
    scf.if %free {
      layout.store %c1, %st, @desktop::@grab_on : i64, !llvm.ptr
      layout.store %client, %st, @desktop::@grab_client : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %st, @desktop::@grab_ctx : !llvm.ptr, !llvm.ptr
      func.call @wm_drag_end(%st) : (!llvm.ptr) -> ()
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    %r = arith.select %free, %c0, %ebusy : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @desk_ungrab(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %on = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
      %lk = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
      %gc = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
      %held = arith.cmpi ne, %on, %c0 : i64
      %mine = llvm.icmp "eq" %gc, %ctx : !llvm.ptr
      %islocked = arith.cmpi ne, %lk, %c0 : i64
      %own = arith.andi %held, %mine : i1
      %notlk = arith.xori %islocked, %true : i1
      %ok = arith.andi %own, %notlk : i1
      scf.if %ok {
        layout.store %c0, %st, @desktop::@grab_on : i64, !llvm.ptr
        layout.store %null, %st, @desktop::@grab_client : !llvm.ptr, !llvm.ptr
        layout.store %null, %st, @desktop::@grab_ctx : !llvm.ptr, !llvm.ptr
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      %busy = arith.andi %own, %islocked : i1
      %v0 = arith.select %busy, %ebusy, %enoent : i64
      %v = arith.select %ok, %c0, %v0 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @desk_locked() -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i1) {
      scf.yield %false : i1
    } else {
      %l = layout.load %st, @desktop::@locked atomic acquire : !llvm.ptr -> i64
      %on = arith.cmpi ne, %l, %c0 : i64
      scf.yield %on : i1
    }
    return %r : i1
  }

  // Locks the desktop and makes (client, ctx) the grabber in one step
  // under the hub lock, so no other grab can come between (lock screen).
  func.func @desk_lock(%client: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %evlock = layout.constant @DESK_EV_LOCK
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^args
  ^args:
    %nc = llvm.icmp "eq" %client, %null : !llvm.ptr
    cf.cond_br %nc, ^out(%einval : i64), ^take
  ^take:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %old = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
    %free = arith.cmpi eq, %old, %c0 : i64
    scf.if %free {
      layout.store %c1, %st, @desktop::@locked atomic release : i64, !llvm.ptr
      func.call @wm_drag_end(%st) : (!llvm.ptr) -> ()
      // The grab held now is taken away; the hub task tells its client.
      %g = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
      %grabbed = arith.cmpi ne, %g, %c0 : i64
      scf.if %grabbed {
        %gc = layout.load %st, @desktop::@grab_client : !llvm.ptr -> !llvm.ptr
        %gx = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
        layout.store %gc, %st, @desktop::@lost_client : !llvm.ptr, !llvm.ptr
        layout.store %gx, %st, @desktop::@lost_ctx : !llvm.ptr, !llvm.ptr
      }
      layout.store %c1, %st, @desktop::@grab_on : i64, !llvm.ptr
      layout.store %client, %st, @desktop::@grab_client : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %st, @desktop::@grab_ctx : !llvm.ptr, !llvm.ptr
      func.call @notify(%st, %evlock) : (!llvm.ptr, i64) -> ()
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %free {
      func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    }
    %r = arith.select %free, %c0, %ebusy : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Ends the lock desk_lock(_, ctx) took, and its grab.
  func.func @desk_unlock(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %evlock = layout.constant @DESK_EV_LOCK
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %l = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
      %gx = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
      %locked = arith.cmpi ne, %l, %c0 : i64
      %mine = llvm.icmp "eq" %gx, %ctx : !llvm.ptr
      %ok = arith.andi %locked, %mine : i1
      scf.if %ok {
        layout.store %c0, %st, @desktop::@locked atomic release : i64, !llvm.ptr
        layout.store %c0, %st, @desktop::@grab_on : i64, !llvm.ptr
        layout.store %null, %st, @desktop::@grab_client : !llvm.ptr, !llvm.ptr
        layout.store %null, %st, @desktop::@grab_ctx : !llvm.ptr, !llvm.ptr
        func.call @notify(%st, %evlock) : (!llvm.ptr, i64) -> ()
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.if %ok {
        func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
      }
      %v = arith.select %ok, %c0, %enoent : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @desk_display(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %w = layout.load %st, @desktop::@dw : !llvm.ptr -> i64
      %h = layout.load %st, @desktop::@dh : !llvm.ptr -> i64
      %s = layout.load %st, @desktop::@scale : !llvm.ptr -> i64
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %p0 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %w, %p0 : i64, !llvm.ptr
      llvm.store %h, %p1 : i64, !llvm.ptr
      llvm.store %s, %p2 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @desk_pointer(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = llvm.call @ui_pointer(%out) : (!llvm.ptr) -> i64
    return %c0 : i64
  }

  func.func @desk_time_ns() -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %ns = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    %frozen = scf.if %none -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %t = layout.load %st, @desktop::@time : !llvm.ptr -> i64
      scf.yield %t : i64
    }
    %fixed = arith.cmpi sge, %frozen, %c0 : i64
    %r = scf.if %fixed -> (i64) {
      %f = arith.muli %frozen, %ns : i64
      scf.yield %f : i64
    } else {
      %c = llvm.call @civil_ns() : () -> i64
      scf.yield %c : i64
    }
    return %r : i64
  }

  func.func @desk_time_frozen() -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %t = layout.load %st, @desktop::@time : !llvm.ptr -> i64
      %f = arith.cmpi sge, %t, %c0 : i64
      scf.yield %f : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @desk_time_s() -> i64 {
    %c0 = arith.constant 0 : i64
    %ns = arith.constant 1000000000 : i64
    %t = func.call @desk_time_ns() : () -> i64
    %bad = arith.cmpi slt, %t, %c0 : i64
    %s = arith.divsi %t, %ns : i64
    %r = arith.select %bad, %t, %s : i64
    return %r : i64
  }

  //===-- routing (hub task) ------------------------------------------------===//

  // The pointer callback, its context and the origin of target (kind,
  // handle) into out {fn, ctx, x, y}; false when it is gone (lock held).
  func.func private @target_ops(%st: !llvm.ptr, %kind: i64, %id: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %twin = layout.constant @DESK_T_WINDOW
    %treg = layout.constant @DESK_T_REGION
    %null = llvm.mlir.zero : !llvm.ptr
    %p0 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %isw = arith.cmpi eq, %kind, %twin : i64
    %isr = arith.cmpi eq, %kind, %treg : i64
    %ok = scf.if %isw -> (i1) {
      %f = func.call @wm_win_ops(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %f : i1
    } else {
      %rr = scf.if %isr -> (i1) {
        %slot = func.call @region_slot(%st, %id) : (!llvm.ptr, i64) -> i64
        %has = arith.cmpi sge, %slot, %c0 : i64
        scf.if %has {
          %g = layout.addr %st, @desktop::@regions[%slot] : !llvm.ptr
          %cl = layout.load %g, @desk_region::@client : !llvm.ptr -> !llvm.ptr
          %cx = layout.load %g, @desk_region::@ctx : !llvm.ptr -> !llvm.ptr
          %gx = layout.load %g, @desk_region::@x : !llvm.ptr -> i64
          %gy = layout.load %g, @desk_region::@y : !llvm.ptr -> i64
          llvm.store %cl, %p0 : !llvm.ptr, !llvm.ptr
          llvm.store %cx, %p1 : !llvm.ptr, !llvm.ptr
          llvm.store %gx, %p2 : i64, !llvm.ptr
          llvm.store %gy, %p3 : i64, !llvm.ptr
        }
        scf.yield %has : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %rr : i1
    }
    // out[0] holds the client; replace it by its pointer callback.
    %r = scf.if %ok -> (i1) {
      %cl = llvm.load %p0 : !llvm.ptr -> !llvm.ptr
      %fn = layout.load %cl, @desk_client::@pointer : !llvm.ptr -> !llvm.ptr
      llvm.store %fn, %p0 : !llvm.ptr, !llvm.ptr
      %has = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.yield %has : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Calls a pointer callback resolved by target_ops with event ev, as
  // type (an enter or leave: a copy with that type) when type >= 0.
  func.func private @send_pointer(%ops: !llvm.ptr, %ev: !llvm.ptr, %type: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %esz = layout.size @ui_event
    %buf = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %p0 = llvm.getelementptr %ops[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %ops[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %ops[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %ops[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %fn = llvm.load %p0 : !llvm.ptr -> !llvm.ptr
    %ctx = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
    %ox = llvm.load %p2 : !llvm.ptr -> i64
    %oy = llvm.load %p3 : !llvm.ptr -> i64
    %x32 = layout.load %ev, @ui_event::@x : !llvm.ptr -> i32
    %y32 = layout.load %ev, @ui_event::@y : !llvm.ptr -> i32
    %x = arith.extsi %x32 : i32 to i64
    %y = arith.extsi %y32 : i32 to i64
    %rx = arith.subi %x, %ox : i64
    %ry = arith.subi %y, %oy : i64
    %synth = arith.cmpi sge, %type, %c0 : i64
    %e = scf.if %synth -> (!llvm.ptr) {
      %m = llvm.call @memcpy(%buf, %ev, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t8 = arith.trunci %type : i64 to i8
      layout.store %t8, %buf, @ui_event::@type : i8, !llvm.ptr
      scf.yield %buf : !llvm.ptr
    } else {
      scf.yield %ev : !llvm.ptr
    }
    llvm.call %fn(%ctx, %e, %rx, %ry) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  // Key events: bindings, then the grabber or the focused window.
  func.func private @route_key(%st: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %cnt = layout.constant @KEY_CNT
    %c4 = arith.constant 4 : i64
    %ops = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %val32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %mods16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %code = arith.extsi %code32 : i32 to i64
    %val = arith.extsi %val32 : i32 to i64
    %mods = arith.extui %mods16 : i16 to i64
    %down = arith.cmpi ne, %val, %c0 : i64
    %c0k = arith.cmpi sge, %code, %c0 : i64
    %c1k = arith.cmpi slt, %code, %cnt : i64
    %known = arith.andi %c0k, %c1k : i1
    %kc = arith.select %known, %code, %c0 : i64
    %wi = arith.shrui %kc, %c6 : i64
    %bi = arith.andi %kc, %c63 : i64
    %bit0 = arith.shli %c1, %bi : i64
    %bit = arith.select %known, %bit0, %c0 : i64
    %wp = layout.addr %st, @desktop::@eaten[%wi] : !llvm.ptr
    %word = llvm.load %wp : !llvm.ptr -> i64
    // Binding lookup under the lock: (fn, ctx) of an eligible binding.
    %nm = func.call @norm(%mods) : (i64) -> i64
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %bx = func.call @find_bind(%st, %nm, %code) : (!llvm.ptr, i64, i64) -> i64
    %grab = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
    %locked = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
    %has = arith.cmpi sge, %bx, %c0 : i64
    %bxc = arith.select %has, %bx, %c0 : i64
    %b = layout.addr %st, @desktop::@binds[%bxc] : !llvm.ptr
    %bfn = layout.load %b, @desk_bind::@fn : !llvm.ptr -> !llvm.ptr
    %bctx = layout.load %b, @desk_bind::@ctx : !llvm.ptr -> !llvm.ptr
    %bfl = layout.load %b, @desk_bind::@flags : !llvm.ptr -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %always = arith.cmpi ne, %bfl, %c0 : i64
    %gl = arith.ori %grab, %locked : i64
    %free = arith.cmpi eq, %gl, %c0 : i64
    %allowed = arith.ori %always, %free : i1
    %e0 = arith.andi %has, %allowed : i1
    %eligible = arith.andi %e0, %down : i1
    %consumed = scf.if %eligible -> (i1) {
      %r = llvm.call %bfn(%bctx, %ev) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i64
      %took = arith.cmpi ne, %r, %c0 : i64
      scf.yield %took : i1
    } else {
      scf.yield %false : i1
    }
    %wb = arith.andi %word, %bit : i64
    %waseaten = arith.cmpi ne, %wb, %c0 : i64
    %up = arith.cmpi eq, %val, %c0 : i64
    %eatup = arith.andi %up, %waseaten : i1
    scf.if %consumed {
      %nw = arith.ori %word, %bit : i64
      llvm.store %nw, %wp : i64, !llvm.ptr
      layout.store %c1, %st, @desktop::@drop_text : i64, !llvm.ptr
    } else {
      layout.store %c0, %st, @desktop::@drop_text : i64, !llvm.ptr
      scf.if %eatup {
        %nb = arith.xori %bit, %cm1 : i64
        %nw = arith.andi %word, %nb : i64
        llvm.store %nw, %wp : i64, !llvm.ptr
      } else {
        // The grabber, else (unlocked) the focused window.
        func.call @lock(%st) : (!llvm.ptr) -> ()
        %g = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
        %l = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
        %gc = layout.load %st, @desktop::@grab_client : !llvm.ptr -> !llvm.ptr
        %gx = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
        %grabbed = arith.cmpi ne, %g, %c0 : i64
        %lk = arith.cmpi ne, %l, %c0 : i64
        %tgt:2 = scf.if %grabbed -> (!llvm.ptr, !llvm.ptr) {
          scf.yield %gc, %gx : !llvm.ptr, !llvm.ptr
        } else {
          %w:2 = scf.if %lk -> (!llvm.ptr, !llvm.ptr) {
            scf.yield %null, %null : !llvm.ptr, !llvm.ptr
          } else {
            %f = func.call @wm_focused(%st, %ops) : (!llvm.ptr, !llvm.ptr) -> i64
            %hasf = arith.cmpi sge, %f, %c0 : i64
            %cl = llvm.load %ops : !llvm.ptr -> !llvm.ptr
            %p1 = llvm.getelementptr %ops[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %cx = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
            %rcl = llvm.select %hasf, %cl, %null : i1, !llvm.ptr
            scf.yield %rcl, %cx : !llvm.ptr, !llvm.ptr
          }
          scf.yield %w#0, %w#1 : !llvm.ptr, !llvm.ptr
        }
        func.call @unlock(%st) : (!llvm.ptr) -> ()
        %hc = llvm.icmp "ne" %tgt#0, %null : !llvm.ptr
        scf.if %hc {
          %kfn = layout.load %tgt#0, @desk_client::@key : !llvm.ptr -> !llvm.ptr
          %hk = llvm.icmp "ne" %kfn, %null : !llvm.ptr
          scf.if %hk {
            %r = llvm.call %kfn(%tgt#1, %ev) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i64
          }
        }
      }
    }
    return
  }

  // Text events: dropped after a consumed key, else the key's target.
  func.func private @route_text(%st: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ops = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %dt = layout.load %st, @desktop::@drop_text : !llvm.ptr -> i64
    layout.store %c0, %st, @desktop::@drop_text : i64, !llvm.ptr
    %keep = arith.cmpi eq, %dt, %c0 : i64
    scf.if %keep {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %g = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
      %l = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
      %gc = layout.load %st, @desktop::@grab_client : !llvm.ptr -> !llvm.ptr
      %gx = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
      %grabbed = arith.cmpi ne, %g, %c0 : i64
      %lk = arith.cmpi ne, %l, %c0 : i64
      %tgt:2 = scf.if %grabbed -> (!llvm.ptr, !llvm.ptr) {
        scf.yield %gc, %gx : !llvm.ptr, !llvm.ptr
      } else {
        %w:2 = scf.if %lk -> (!llvm.ptr, !llvm.ptr) {
          scf.yield %null, %null : !llvm.ptr, !llvm.ptr
        } else {
          %f = func.call @wm_focused(%st, %ops) : (!llvm.ptr, !llvm.ptr) -> i64
          %hasf = arith.cmpi sge, %f, %c0 : i64
          %cl = llvm.load %ops : !llvm.ptr -> !llvm.ptr
          %p1 = llvm.getelementptr %ops[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %cx = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
          %rcl = llvm.select %hasf, %cl, %null : i1, !llvm.ptr
          scf.yield %rcl, %cx : !llvm.ptr, !llvm.ptr
        }
        scf.yield %w#0, %w#1 : !llvm.ptr, !llvm.ptr
      }
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %hc = llvm.icmp "ne" %tgt#0, %null : !llvm.ptr
      scf.if %hc {
        %tfn = layout.load %tgt#0, @desk_client::@text : !llvm.ptr -> !llvm.ptr
        %ht = llvm.icmp "ne" %tfn, %null : !llvm.ptr
        scf.if %ht {
          %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
          %n32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
          %n = arith.extsi %n32 : i32 to i64
          llvm.call %tfn(%tgt#1, %tp, %n) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  // Pointer events: a drag, the grabber, regions and windows.
  func.func private @route_pointer(%st: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tbtn = layout.constant @UI_EV_BUTTON
    %tmot = layout.constant @UI_EV_MOTION
    %btnm = layout.constant @BTN_MOUSE
    %meta = layout.constant @UI_MOD_META
    %tnone = layout.constant @DESK_T_NONE
    %twin = layout.constant @DESK_T_WINDOW
    %treg = layout.constant @DESK_T_REGION
    %dnone = layout.constant @DESK_DRAG_NONE
    %enter = layout.constant @DESK_PTR_ENTER
    %leave = layout.constant @DESK_PTR_LEAVE
    %leave_ops = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %enter_ops = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ops = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %zp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    layout.store %c0, %st, @desktop::@drop_text : i64, !llvm.ptr
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %type = arith.extui %t8 : i8 to i64
    %x32 = layout.load %ev, @ui_event::@x : !llvm.ptr -> i32
    %y32 = layout.load %ev, @ui_event::@y : !llvm.ptr -> i32
    %x = arith.extsi %x32 : i32 to i64
    %y = arith.extsi %y32 : i32 to i64
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extsi %code32 : i32 to i64
    %val32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %val = arith.extsi %val32 : i32 to i64
    %mods16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %mods = arith.extui %mods16 : i16 to i64
    %isbtn = arith.cmpi eq, %type, %tbtn : i64
    %ismot = arith.cmpi eq, %type, %tmot : i64
    %pressv = arith.cmpi ne, %val, %c0 : i64
    %press = arith.andi %isbtn, %pressv : i1
    %rel0 = arith.xori %pressv, %true : i1
    %release = arith.andi %isbtn, %rel0 : i1
    // Buttons held after this event (bit k: BTN_MOUSE + k).
    %k = arith.subi %code, %btnm : i64
    %k0 = arith.cmpi sge, %k, %c0 : i64
    %k1 = arith.cmpi slt, %k, %c8 : i64
    %kin0 = arith.andi %k0, %k1 : i1
    %kin = arith.andi %kin0, %isbtn : i1
    %kc = arith.select %kin, %k, %c0 : i64
    %bit0 = arith.shli %c1, %kc : i64
    %bit = arith.select %kin, %bit0, %c0 : i64
    %b0 = layout.load %st, @desktop::@buttons : !llvm.ptr -> i64
    %bset = arith.ori %b0, %bit : i64
    %nbit = arith.xori %bit, %cm1 : i64
    %bclr = arith.andi %b0, %nbit : i64
    %btns = arith.select %press, %bset, %bclr : i64
    layout.store %btns, %st, @desktop::@buttons : i64, !llvm.ptr
    %allup = arith.cmpi eq, %btns, %c0 : i64
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %drag = layout.load %st, @desktop::@drag : !llvm.ptr -> i64
    %dragging = arith.cmpi ne, %drag, %dnone : i64
    %g = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
    %l = layout.load %st, @desktop::@locked : !llvm.ptr -> i64
    %grabbed = arith.cmpi ne, %g, %c0 : i64
    %lk = arith.cmpi ne, %l, %c0 : i64
    %gl = arith.ori %grabbed, %lk : i1
    // A drag takes every pointer event until the last button is up.
    %ddone = scf.if %dragging -> (i1) {
      %endit = arith.ori %gl, %allup : i1
      %nomov = arith.xori %endit, %true : i1
      %mv = arith.andi %ismot, %nomov : i1
      scf.if %mv {
        func.call @wm_drag_motion(%st, %x, %y) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %endit {
        func.call @wm_drag_end(%st) : (!llvm.ptr) -> ()
      }
      %taken = arith.xori %gl, %true : i1
      scf.yield %taken : i1
    } else {
      scf.yield %false : i1
    }
    // Leave the hovered target when a grab or the lock takes the pointer.
    %hk0 = layout.load %st, @desktop::@hover_kind : !llvm.ptr -> i64
    %hid0 = layout.load %st, @desktop::@hover_id : !llvm.ptr -> i64
    %gc = layout.load %st, @desktop::@grab_client : !llvm.ptr -> !llvm.ptr
    %gx = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
    %normal0 = arith.xori %gl, %true : i1
    %ndone = arith.xori %ddone, %true : i1
    %normal = arith.andi %normal0, %ndone : i1
    // Target: the implicit grab's, else the hit test's.
    %ck = layout.load %st, @desktop::@cap_kind : !llvm.ptr -> i64
    %cid = layout.load %st, @desktop::@cap_id : !llvm.ptr -> i64
    %captured = arith.cmpi ne, %ck, %tnone : i64
    %tk, %tid = scf.if %captured -> (i64, i64) {
      scf.yield %ck, %cid : i64, i64
    } else {
      %rh, %rz = func.call @region_at(%st, %x, %y) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %wh = func.call @wm_window_at(%st, %x, %y, %zp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %wz = llvm.load %zp : !llvm.ptr -> i64
      %hasr = arith.cmpi sge, %rh, %c0 : i64
      %hasw = arith.cmpi sge, %wh, %c0 : i64
      %now = arith.xori %hasw, %true : i1
      %above = arith.cmpi sgt, %rz, %wz : i64
      %rw0 = arith.ori %now, %above : i1
      %rwin = arith.andi %hasr, %rw0 : i1
      %wk = arith.select %hasw, %twin, %tnone : i64
      %wi = arith.select %hasw, %wh, %cm1 : i64
      %kk = arith.select %rwin, %treg, %wk : i64
      %ii = arith.select %rwin, %rh, %wi : i64
      scf.yield %kk, %ii : i64, i64
    }
    // Under a grab or the lock nothing is hovered; a drag keeps the hover.
    %nk0 = arith.select %normal, %tk, %tnone : i64
    %ni0 = arith.select %normal, %tid, %cm1 : i64
    %nk = arith.select %ddone, %hk0, %nk0 : i64
    %ni = arith.select %ddone, %hid0, %ni0 : i64
    %sk = arith.cmpi eq, %nk, %hk0 : i64
    %si = arith.cmpi eq, %ni, %hid0 : i64
    %same = arith.andi %sk, %si : i1
    %hnone = arith.cmpi eq, %hk0, %tnone : i64
    %nnone = arith.cmpi eq, %nk, %tnone : i64
    %bothnone = arith.andi %hnone, %nnone : i1
    %unchanged = arith.ori %same, %bothnone : i1
    %changed = arith.xori %unchanged, %true : i1
    %sendleave = scf.if %changed -> (i1) {
      %lv = func.call @target_ops(%st, %hk0, %hid0, %leave_ops) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      layout.store %nk, %st, @desktop::@hover_kind : i64, !llvm.ptr
      layout.store %ni, %st, @desktop::@hover_id : i64, !llvm.ptr
      scf.yield %lv : i1
    } else {
      scf.yield %false : i1
    }
    %sendenter = scf.if %changed -> (i1) {
      %en = func.call @target_ops(%st, %nk, %ni, %enter_ops) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      scf.yield %en : i1
    } else {
      scf.yield %false : i1
    }
    // A press: implicit grab, click to focus, Super + drag.
    %npress = arith.andi %normal, %press : i1
    %consumed = scf.if %npress -> (i1) {
      scf.if %captured {
      } else {
        layout.store %tk, %st, @desktop::@cap_kind : i64, !llvm.ptr
        layout.store %tid, %st, @desktop::@cap_id : i64, !llvm.ptr
      }
      %onwin = arith.cmpi eq, %tk, %twin : i64
      %mm = arith.andi %mods, %meta : i64
      %super = arith.cmpi ne, %mm, %c0 : i64
      scf.if %onwin {
        func.call @wm_click(%st, %tid) : (!llvm.ptr, i64) -> ()
      }
      %sd = arith.andi %onwin, %super : i1
      scf.if %sd {
        func.call @wm_drag_begin(%st, %tid, %code, %x, %y) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      scf.yield %sd : i1
    } else {
      scf.yield %false : i1
    }
    %relall = arith.andi %release, %allup : i1
    scf.if %relall {
      layout.store %tnone, %st, @desktop::@cap_kind : i64, !llvm.ptr
      layout.store %cm1, %st, @desktop::@cap_id : i64, !llvm.ptr
    }
    %deliver0 = arith.xori %consumed, %true : i1
    %deliver1 = arith.andi %normal, %deliver0 : i1
    %deliver = scf.if %deliver1 -> (i1) {
      %d = func.call @target_ops(%st, %tk, %tid, %ops) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      scf.yield %d : i1
    } else {
      scf.yield %false : i1
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %sendleave {
      func.call @send_pointer(%leave_ops, %ev, %leave) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    scf.if %sendenter {
      func.call @send_pointer(%enter_ops, %ev, %enter) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    // The grabber gets every pointer event in display coordinates.
    %tograb0 = arith.andi %grabbed, %ndone : i1
    %hgc = llvm.icmp "ne" %gc, %null : !llvm.ptr
    %tograb = arith.andi %tograb0, %hgc : i1
    scf.if %tograb {
      %pfn = layout.load %gc, @desk_client::@pointer : !llvm.ptr -> !llvm.ptr
      %hp = llvm.icmp "ne" %pfn, %null : !llvm.ptr
      scf.if %hp {
        llvm.call %pfn(%gx, %ev, %x, %y) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
    }
    scf.if %deliver {
      func.call @send_pointer(%ops, %ev, %cm1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Region clients and the grabber learn a new scheme (hub task).
  func.func private @scheme_regions(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @DESK_REGIONS
    %cap = arith.addi %n, %c1 : i64
    %slots = arith.muli %cap, %c2 : i64
    %buf = llvm.alloca %slots x !llvm.ptr : (i64) -> !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %req = layout.load %st, @desktop::@scheme_req : !llvm.ptr -> i64
    layout.store %c0, %st, @desktop::@scheme_req : i64, !llvm.ptr
    %cnt = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %g = layout.addr %st, @desktop::@regions[%i] : !llvm.ptr
      %id = layout.load %g, @desk_region::@id : !llvm.ptr -> i64
      %used = arith.cmpi ne, %id, %c0 : i64
      %cl = layout.load %g, @desk_region::@client : !llvm.ptr -> !llvm.ptr
      %cx = layout.load %g, @desk_region::@ctx : !llvm.ptr -> !llvm.ptr
      %m1 = scf.if %used -> (i64) {
        %fn = layout.load %cl, @desk_client::@scheme : !llvm.ptr -> !llvm.ptr
        %j = arith.muli %m, %c2 : i64
        %j1 = arith.addi %j, %c1 : i64
        %p0 = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p1 = llvm.getelementptr %buf[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %fn, %p0 : !llvm.ptr, !llvm.ptr
        llvm.store %cx, %p1 : !llvm.ptr, !llvm.ptr
        %mm = arith.addi %m, %c1 : i64
        scf.yield %mm : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m1 : i64
    }
    %g = layout.load %st, @desktop::@grab_on : !llvm.ptr -> i64
    %gc = layout.load %st, @desktop::@grab_client : !llvm.ptr -> !llvm.ptr
    %gx = layout.load %st, @desktop::@grab_ctx : !llvm.ptr -> !llvm.ptr
    %grabbed = arith.cmpi ne, %g, %c0 : i64
    %total = scf.if %grabbed -> (i64) {
      %fn = layout.load %gc, @desk_client::@scheme : !llvm.ptr -> !llvm.ptr
      %j = arith.muli %cnt, %c2 : i64
      %j1 = arith.addi %j, %c1 : i64
      %p0 = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p1 = llvm.getelementptr %buf[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %fn, %p0 : !llvm.ptr, !llvm.ptr
      llvm.store %gx, %p1 : !llvm.ptr, !llvm.ptr
      %t = arith.addi %cnt, %c1 : i64
      scf.yield %t : i64
    } else {
      scf.yield %cnt : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %want = arith.cmpi ne, %req, %c0 : i64
    scf.if %want {
      %s = func.call @theme_scheme() : () -> i64
      scf.for %i = %c0 to %total step %c1 : i64 {
        %j = arith.muli %i, %c2 : i64
        %j1 = arith.addi %j, %c1 : i64
        %p0 = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p1 = llvm.getelementptr %buf[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %fn = llvm.load %p0 : !llvm.ptr -> !llvm.ptr
        %cx = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %fn, %null : !llvm.ptr
        scf.if %has {
          llvm.call %fn(%cx, %s) : !llvm.ptr, (!llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  // A grab desk_lock took away: its client's focus(ctx, 0).
  func.func private @tell_lost(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %cl = layout.load %st, @desktop::@lost_client : !llvm.ptr -> !llvm.ptr
    %cx = layout.load %st, @desktop::@lost_ctx : !llvm.ptr -> !llvm.ptr
    layout.store %null, %st, @desktop::@lost_client : !llvm.ptr, !llvm.ptr
    layout.store %null, %st, @desktop::@lost_ctx : !llvm.ptr, !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %has = llvm.icmp "ne" %cl, %null : !llvm.ptr
    scf.if %has {
      %fn = layout.load %cl, @desk_client::@focus : !llvm.ptr -> !llvm.ptr
      %hf = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.if %hf {
        llvm.call %fn(%cx, %c0) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func private @drain(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %p = layout.addr %st, @desktop::@posted : !llvm.ptr
    %old = llvm.atomicrmw xchg %p, %c0 acq_rel : !llvm.ptr, i64
    func.call @wm_drain(%st) : (!llvm.ptr) -> ()
    func.call @scheme_regions(%st) : (!llvm.ptr) -> ()
    func.call @tell_lost(%st) : (!llvm.ptr) -> ()
    func.call @flush_notify(%st) : (!llvm.ptr) -> ()
    return
  }

  // The hub task: route each event, then do the work left for it.  Runs
  // until poweroff (ui_event_next fails only for a closed target).
  func.func private @hub_task(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %forever = arith.constant -1 : i64
    %tkey = layout.constant @UI_EV_KEY
    %ttext = layout.constant @UI_EV_TEXT
    %tmot = layout.constant @UI_EV_MOTION
    %tbtn = layout.constant @UI_EV_BUTTON
    %twh = layout.constant @UI_EV_WHEEL
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %target = layout.load %st, @desktop::@target : !llvm.ptr -> i64
    func.call @drain(%st) : (!llvm.ptr) -> ()
    %err = scf.while (%r0 = %c0) : (i64) -> i64 {
      %go = arith.cmpi eq, %r0, %c0 : i64
      scf.condition(%go) %r0 : i64
    } do {
    ^bb0(%r0: i64):
      %r = llvm.call @ui_event_next(%target, %ev, %forever) : (i64, !llvm.ptr, i64) -> i64
      %got = arith.cmpi eq, %r, %c0 : i64
      scf.if %got {
        %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
        %t = arith.extui %t8 : i8 to i64
        %iskey = arith.cmpi eq, %t, %tkey : i64
        %istext = arith.cmpi eq, %t, %ttext : i64
        %ism = arith.cmpi eq, %t, %tmot : i64
        %isb = arith.cmpi eq, %t, %tbtn : i64
        %isw = arith.cmpi eq, %t, %twh : i64
        %p0 = arith.ori %ism, %isb : i1
        %isptr = arith.ori %p0, %isw : i1
        scf.if %iskey {
          func.call @route_key(%st, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.if %istext {
          func.call @route_text(%st, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.if %isptr {
          func.call @route_pointer(%st, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @drain(%st) : (!llvm.ptr) -> ()
      }
      scf.yield %r : i64
    }
    %m = llvm.mlir.addressof @msg_input : !llvm.ptr
    func.call @fail(%m, %err) : (!llvm.ptr, i64) -> ()
    return %err : i64
  }

  //===-- display and scheme listeners --------------------------------------===//

  // The compositor's display listener (its loop task): lays every window
  // out for the new size at once.
  func.func private @display_changed(%st: !llvm.ptr, %w: i64, %h: i64, %scale: i64) {
    %evd = layout.constant @DESK_EV_DISPLAY
    func.call @lock(%st) : (!llvm.ptr) -> ()
    func.call @wm_display(%st, %w, %h, %scale) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @notify(%st, %evd) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    return
  }

  // The theme listener (the switching task): every client restyles in the
  // hub task.
  func.func private @scheme_changed(%st: !llvm.ptr, %scheme: i64) {
    %c1 = arith.constant 1 : i64
    %evs = layout.constant @DESK_EV_SCHEME
    func.call @lock(%st) : (!llvm.ptr) -> ()
    func.call @wm_scheme(%st) : (!llvm.ptr) -> ()
    layout.store %c1, %st, @desktop::@scheme_req : i64, !llvm.ptr
    func.call @notify(%st, %evs) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @desk_hub_post(%st) : (!llvm.ptr) -> ()
    return
  }

  //===-- lifecycle ---------------------------------------------------------===//

  // The boot argument desktop=off.
  func.func private @off() -> i1 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %key = llvm.mlir.addressof @k_desktop : !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c7, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %len = llvm.load %lenp : !llvm.ptr -> i64
      %l3 = arith.cmpi eq, %len, %c3 : i64
      %o = scf.if %l3 -> (i1) {
        %off = llvm.mlir.addressof @v_off : !llvm.ptr
        %d = llvm.call @memcmp(%v, %off, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z32 : i32
        scf.yield %eq : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %o : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @desktop_boot() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %cm1 = arith.constant -1 : i64
    %ecanceled = arith.constant -125 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %tnone = layout.constant @DESK_T_NONE
    %null = llvm.mlir.zero : !llvm.ptr
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %isoff = func.call @off() : () -> i1
    cf.cond_br %isoff, ^done(%ecanceled : i64), ^claim
  ^claim:
    %sg = llvm.mlir.addressof @desk_starting : !llvm.ptr
    %was = llvm.atomicrmw xchg %sg, %c1 acq_rel : !llvm.ptr, i64
    %busy = arith.cmpi ne, %was, %c0 : i64
    cf.cond_br %busy, ^done(%ebusy : i64), ^size
  ^size:
    %sr = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sbad = arith.cmpi slt, %sr, %c0 : i64
    cf.cond_br %sbad, ^failed(%sr : i64), ^alloc
  ^alloc:
    %sz = layout.size @desktop
    %st = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^failed(%enomem : i64), ^init
  ^init:
    %w = llvm.load %wp : !llvm.ptr -> i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %scale = llvm.call @compositor_scale() : () -> i64
    layout.store %w, %st, @desktop::@dw : i64, !llvm.ptr
    layout.store %h, %st, @desktop::@dh : i64, !llvm.ptr
    layout.store %scale, %st, @desktop::@scale : i64, !llvm.ptr
    layout.store %cm1, %st, @desktop::@told : i64, !llvm.ptr
    layout.store %tnone, %st, @desktop::@hover_kind : i64, !llvm.ptr
    layout.store %cm1, %st, @desktop::@hover_id : i64, !llvm.ptr
    layout.store %tnone, %st, @desktop::@cap_kind : i64, !llvm.ptr
    layout.store %cm1, %st, @desktop::@cap_id : i64, !llvm.ptr
    %tk = llvm.mlir.addressof @k_time : !llvm.ptr
    %tv = llvm.call @boot_arg_num(%tk, %c12, %cm1) : (!llvm.ptr, i64, i64) -> i64
    layout.store %tv, %st, @desktop::@time : i64, !llvm.ptr
    func.call @wm_init(%st) : (!llvm.ptr) -> ()
    %br = func.call @wm_bind_defaults(%st) : (!llvm.ptr) -> i64
    %bbad = arith.cmpi slt, %br, %c0 : i64
    cf.cond_br %bbad, ^unalloc(%st, %br : !llvm.ptr, i64), ^target
  ^target:
    %t = llvm.call @ui_target_open() : () -> i64
    %tbad = arith.cmpi slt, %t, %c0 : i64
    cf.cond_br %tbad, ^unalloc(%st, %t : !llvm.ptr, i64), ^listen
  ^listen:
    layout.store %t, %st, @desktop::@target : i64, !llvm.ptr
    // Listeners cannot be removed: from here on a failure keeps the record.
    %dfn = work.fn_addr @display_changed
    %dr = llvm.call @compositor_display_listen(%dfn, %st) : (!llvm.ptr, !llvm.ptr) -> i64
    %dbad = arith.cmpi slt, %dr, %c0 : i64
    cf.cond_br %dbad, ^untarget(%t, %dr : i64, i64), ^theme
  ^theme:
    %sfn = work.fn_addr @scheme_changed
    %tr = func.call @theme_listen(%sfn, %st) : (!llvm.ptr, !llvm.ptr) -> i64
    %trbad = arith.cmpi slt, %tr, %c0 : i64
    cf.cond_br %trbad, ^untarget(%t, %tr : i64, i64), ^spawn
  ^spawn:
    %task = work.spawn @hub_task(%st) interactive
    %notask = llvm.icmp "eq" %task, %null : !llvm.ptr
    cf.cond_br %notask, ^untarget(%t, %enomem : i64, i64), ^run
  ^run:
    llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
    layout.store %task, %st, @desktop::@task : !llvm.ptr, !llvm.ptr
    %g = llvm.mlir.addressof @desk_st : !llvm.ptr
    llvm.store %st, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fr = llvm.call @ui_focus(%t) : (i64) -> i64
    cf.br ^done(%c0 : i64)
  ^untarget(%ut: i64, %ue: i64):
    %cr = llvm.call @ui_target_close(%ut) : (i64) -> i64
    cf.br ^failed(%ue : i64)
  ^unalloc(%us: !llvm.ptr, %ae: i64):
    llvm.call @free(%us) : (!llvm.ptr) -> ()
    cf.br ^failed(%ae : i64)
  ^failed(%e: i64):
    %m = llvm.mlir.addressof @msg_boot : !llvm.ptr
    func.call @fail(%m, %e) : (!llvm.ptr, i64) -> ()
    llvm.store %c0, %sg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^done(%e : i64)
  ^done(%res: i64):
    return %res : i64
  }

  func.func @desktop_ready() {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @desk_hub_state() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %st, %null : !llvm.ptr
    scf.if %has {
      %tag = llvm.mlir.addressof @tag_desktop : !llvm.ptr
      %r = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
      %bad = arith.cmpi slt, %r, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_report : !llvm.ptr
        func.call @fail(%m, %r) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }
}
