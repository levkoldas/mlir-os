// The dock (docs/DESIGN.md Components "Dock", Layout "Dock"): a frosted layer
// (TH_R_DOCK corners, the overlay shadow) TH_DOCK_H tall, bottom centre
// TH_GAP_OUT above the edge, with one TH_DOCK_ICON tile per registered app
// (desk_apps, in registration order) on an 8 px grid (TH_DOCK_PAD around,
// TH_SP_SM between).  A tile is a TH_RAISED rounded square holding the
// app's icon (its desk_app_register icon: an icon name of
// desktop/icon.mlir, else SVG path data on the 24-unit grid; none or
// unusable: workspaces) in TH_INK1; a TH_SP_XS dot under it marks a running
// app (TH_INK2) and the focused one (TH_ACCENT).  Hovering lifts the tile
// TH_DOCK_LIFT (its translation group's matrix, scene_set_transform: no
// redraw of its content), and after TH_MS_TOOLTIP still on it a Caption
// tooltip (a small TH_RAISED popover layer, SHADOW_POPOVER) names the app.
// A click focuses the app's last focused window (desk_app_focus) or, with
// none open, launches it (desk_app_launch).
//
// Auto-hide (settings SET_DOCK_AUTOHIDE, default on; settings_listen):
// a DOCK_EDGE tall region along the bottom edge reveals the dock when the
// pointer reaches it (TH_MS_DOCK translate-up from below the display,
// ease-out-quint, compositor_layer_animate); leaving either region (the
// edge, or the dock's: its rect down to the display's edge) hides it the
// same way down unless the pointer (desk_pointer, read when the chrome
// task handles the request) is still on the edge or over the dock, and a
// reveal whose pointer has already left both does not rise: a pointer
// that jumps off the edge (an absolute tablet) never strands the dock.  Off:
// the dock stays shown.  Super + D toggles it either way.  The dock never
// reserves space from the work area: it is an overlay at DESK_Z_OVERLAY.
// The scene is built again (and its surface swapped into the layer) when
// the apps change or the display or scheme does; running and focus
// changes recolour the dots only.
//
// API:
//   dock_start() -> 0 | -ENOMEM | a registration error; chrome_start's
//   dock_shown() -> i1: the dock is up or rising (tests)
//   dock_hit(x, n, scale) -> the app index under dock-relative x | -1
//       (between tiles or outside)
// Costs: a change O(apps); a hover move two matrix edits; idle: nothing
// (the tooltip delay is the only deadline, while hovering).
// State: @dock (guest/layout/dock.mlir), allocated by dock_start.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @theme_color(i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_push_transform(!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @scene_pop_transform(!llvm.ptr) -> i64
  llvm.func @scene_set_transform(!llvm.ptr, i64, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @icon_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
  llvm.func @icon_add_svg(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
  llvm.func @chrome_client(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @chrome_kick(i64)
  llvm.func @chrome_style(!llvm.ptr, i64, i64, i64)
  llvm.func @chrome_measure(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @desk_pointer(!llvm.ptr) -> i64
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_bind(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_region_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @desk_region_move(i64, i64, i64, i64, i64) -> i64
  llvm.func @desk_region_remove(i64) -> i64
  llvm.func @desk_apps(!llvm.ptr, i64) -> i64
  llvm.func @desk_app_launch(!llvm.ptr, i64) -> i64
  llvm.func @desk_app_focus(!llvm.ptr, i64) -> i64
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @settings_get(i64) -> i64
  llvm.func @settings_listen(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal @g(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dock_ops(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal @edge_ops(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @k_d("d")
  llvm.mlir.global internal constant @i_generic("workspaces")

  func.func private @tc(%role: i64) -> i64 {
    %c = llvm.call @theme_color(%role) : (i64) -> i64
    return %c : i64
  }

  func.func private @lock(%d: !llvm.ptr) -> i64 {
    %l = layout.addr %d, @dock::@lock : !llvm.ptr
    %f = llvm.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %f : i64
  }

  func.func private @unlock(%d: !llvm.ptr, %f: i64) {
    %l = layout.addr %d, @dock::@lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%l, %f) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @request(%d: !llvm.ptr, %bits: i64) {
    %rp = layout.addr %d, @dock::@req : !llvm.ptr
    %x = llvm.atomicrmw _or %rp, %bits acq_rel : !llvm.ptr, i64
    %slot = layout.load %d, @dock::@slot : !llvm.ptr -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    return
  }

  func.func private @app(%d: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @desk_app
    %a = layout.load %d, @dock::@apps : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  //===-- geometry ----------------------------------------------------------===//

  // Tile side, padding and stride (device px).
  func.func private @metrics(%s: i64) -> (i64, i64, i64) {
    %icon0 = layout.constant @TH_DOCK_ICON
    %pad0 = layout.constant @TH_DOCK_PAD
    %gap0 = layout.constant @TH_SP_SM
    %icon = arith.muli %icon0, %s : i64
    %pad = arith.muli %pad0, %s : i64
    %gap = arith.muli %gap0, %s : i64
    %stride = arith.addi %icon, %gap : i64
    return %icon, %pad, %stride : i64, i64, i64
  }

  func.func @dock_hit(%x: i64, %n: i64, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %icon, %pad, %stride = func.call @metrics(%s) : (i64) -> (i64, i64, i64)
    %rel = arith.subi %x, %pad : i64
    %pos = arith.cmpi sge, %rel, %c0 : i64
    %c1 = arith.constant 1 : i64
    %st = arith.maxsi %stride, %c1 : i64
    %i = arith.divsi %rel, %st : i64
    %into = arith.remsi %rel, %st : i64
    %on = arith.cmpi slt, %into, %icon : i64
    %lt = arith.cmpi slt, %i, %n : i64
    %a = arith.andi %pos, %on : i1
    %b = arith.andi %a, %lt : i1
    %r = arith.select %b, %i, %m1 : i64
    return %r : i64
  }

  // The dock's rect for n apps into @x .. @h.
  func.func private @geom(%d: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %h0 = layout.constant @TH_DOCK_H
    %out0 = layout.constant @TH_GAP_OUT
    %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
    %dw = layout.load %d, @dock::@dw : !llvm.ptr -> i64
    %dh = layout.load %d, @dock::@dh : !llvm.ptr -> i64
    %icon, %pad, %stride = func.call @metrics(%s) : (i64) -> (i64, i64, i64)
    %gap = arith.subi %stride, %icon : i64
    %n1 = arith.maxsi %n, %c1 : i64
    %tiles = arith.muli %n1, %stride : i64
    %t1 = arith.subi %tiles, %gap : i64
    %p2 = arith.muli %pad, %c2 : i64
    %w = arith.addi %t1, %p2 : i64
    %h = arith.muli %h0, %s : i64
    %fx = arith.subi %dw, %w : i64
    %x = arith.divsi %fx, %c2 : i64
    %out = arith.muli %out0, %s : i64
    %y0 = arith.subi %dh, %h : i64
    %y = arith.subi %y0, %out : i64
    layout.store %x, %d, @dock::@x : i64, !llvm.ptr
    layout.store %y, %d, @dock::@y : i64, !llvm.ptr
    layout.store %w, %d, @dock::@w : i64, !llvm.ptr
    layout.store %h, %d, @dock::@h : i64, !llvm.ptr
    return
  }

  //===-- scene -------------------------------------------------------------===//

  // Dot state of app record a: 0 none, 1 running, 2 focused.
  func.func private @dot_state(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %run = layout.load %a, @desk_app::@running : !llvm.ptr -> i64
    %foc = layout.load %a, @desk_app::@focused : !llvm.ptr -> i64
    %r = arith.cmpi sgt, %run, %c0 : i64
    %f = arith.cmpi ne, %foc, %c0 : i64
    %v0 = arith.select %r, %c1, %c0 : i64
    %v = arith.select %f, %c2, %v0 : i64
    return %v : i64
  }

  func.func private @dot_color(%st: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %ink2 = layout.constant @TH_INK2
    %acc = layout.constant @TH_ACCENT
    %none = arith.cmpi eq, %st, %c0 : i64
    %foc = arith.cmpi eq, %st, %c2 : i64
    %role = arith.select %foc, %acc, %ink2 : i64
    %c = func.call @tc(%role) : (i64) -> i64
    %r = arith.select %none, %c0, %c : i64
    return %r : i64
  }

  // The app's icon at (x, y) in a ipx box: its name, else its path data,
  // else the generic icon.
  func.func private @add_icon(%scene: !llvm.ptr, %a: !llvm.ptr, %x: i64, %y: i64, %ipx: i64, %sw: f64, %col: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %icon = layout.load %a, @desk_app::@icon : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %icon, %null : !llvm.ptr
    %r0 = scf.if %has -> (i64) {
      %n = llvm.call @strlen(%icon) : (!llvm.ptr) -> i64
      %e = llvm.call @icon_add(%scene, %icon, %n, %x, %y, %ipx, %sw, %col) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
      %enoent = arith.constant -2 : i64
      %named = arith.cmpi ne, %e, %enoent : i64
      %v = scf.if %named -> (i64) {
        scf.yield %e : i64
      } else {
        %e2 = llvm.call @icon_add_svg(%scene, %icon, %n, %x, %y, %ipx, %sw, %col) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
        scf.yield %e2 : i64
      }
      scf.yield %v : i64
    } else {
      %m1 = arith.constant -1 : i64
      scf.yield %m1 : i64
    }
    %bad = arith.cmpi slt, %r0, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %g = llvm.mlir.addressof @i_generic : !llvm.ptr
      %e = llvm.call @icon_add(%scene, %g, %c10, %x, %y, %ipx, %sw, %col) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %r0 : i64
    }
    return %r : i64
  }

  // Builds the scene for the current apps (@apps, @napps) and its surface,
  // records the ids shown; swaps it into a shown layer.  0 | -ENOMEM.
  func.func private @build(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %f2 = arith.constant 2.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %idlen = layout.constant @DESK_APP_ID
    %rwin = layout.constant @TH_R_WINDOW
    %raised = layout.constant @TH_RAISED
    %ink1 = layout.constant @TH_INK1
    %splg = layout.constant @TH_SP_LG
    %spxs = layout.constant @TH_SP_XS
    %spxxs = layout.constant @TH_SP_XXS
    %n = layout.load %d, @dock::@napps : !llvm.ptr -> i64
    func.call @geom(%d, %n) : (!llvm.ptr, i64) -> ()
    %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
    %w = layout.load %d, @dock::@w : !llvm.ptr -> i64
    %h = layout.load %d, @dock::@h : !llvm.ptr -> i64
    %icon, %pad, %stride = func.call @metrics(%s) : (i64) -> (i64, i64, i64)
    %cap0 = arith.muli %n, %c8 : i64
    %cap = arith.addi %cap0, %c16 : i64
    %scene = llvm.call @scene_new(%w, %h, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %noscene = llvm.icmp "eq" %scene, %null : !llvm.ptr
    cf.cond_br %noscene, ^ret(%enomem : i64), ^draw
  ^draw:
    %rad = arith.muli %rwin, %s : i64
    %tile = func.call @tc(%raised) : (i64) -> i64
    %ink = func.call @tc(%ink1) : (i64) -> i64
    %ipx0 = arith.addi %splg, %spxs : i64
    %ipx = arith.muli %ipx0, %s : i64
    %io0 = arith.subi %icon, %ipx : i64
    %io = arith.divsi %io0, %c2 : i64
    %sf = arith.sitofp %s : i64 to f64
    %sw = arith.mulf %f2, %sf : f64
    %padf = arith.sitofp %pad : i64 to f64
    %dr = arith.muli %spxxs, %s : i64
    %half = arith.divsi %icon, %c2 : i64
    // The dot's centre: in the middle of the bottom padding.
    %pd2 = arith.divsi %pad, %c2 : i64
    %dy0 = arith.addi %pad, %icon : i64
    %dy = arith.addi %dy0, %pd2 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = func.call @app(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ax = arith.muli %i, %stride : i64
      %ax1 = arith.addi %ax, %pad : i64
      %axf = arith.sitofp %ax1 : i64 to f64
      %g = llvm.call @scene_push_transform(%scene, %f1, %f0, %f0, %f1, %axf, %padf) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
      %t = llvm.call @scene_add_round_rect(%scene, %c0, %c0, %icon, %icon, %rad, %tile) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %ic = func.call @add_icon(%scene, %a, %io, %io, %ipx, %sw, %ink) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64) -> i64
      %p = llvm.call @scene_pop_transform(%scene) : (!llvm.ptr) -> i64
      %ds = func.call @dot_state(%a) : (!llvm.ptr) -> i64
      %dc = func.call @dot_color(%ds) : (i64) -> i64
      %cx = arith.addi %ax1, %half : i64
      %dot = llvm.call @scene_add_circle(%scene, %cx, %dy, %dr, %dc) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      layout.store %g, %d, @dock::@group[%i] : i64, !llvm.ptr
      layout.store %dot, %d, @dock::@dot[%i] : i64, !llvm.ptr
      layout.store %ds, %d, @dock::@dotst[%i] : i64, !llvm.ptr
      %o = arith.muli %i, %idlen : i64
      %ip = layout.addr %d, @dock::@ids[%o] : !llvm.ptr
      %src = layout.addr %a, @desk_app::@id : !llvm.ptr
      %x = llvm.call @memcpy(%ip, %src, %idlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    layout.store %n, %d, @dock::@nshown : i64, !llvm.ptr
    %m1 = arith.constant -1 : i64
    layout.store %m1, %d, @dock::@hover : i64, !llvm.ptr
    %surf = llvm.call @surf_new_scene(%scene, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosurf = llvm.icmp "eq" %surf, %null : !llvm.ptr
    cf.cond_br %nosurf, ^nosurf, ^keep
  ^nosurf:
    llvm.call @scene_free(%scene) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^keep:
    %cm = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
    %old = layout.load %d, @dock::@surf : !llvm.ptr -> !llvm.ptr
    %oldscene = layout.load %d, @dock::@scene : !llvm.ptr -> !llvm.ptr
    layout.store %scene, %d, @dock::@scene : !llvm.ptr, !llvm.ptr
    layout.store %surf, %d, @dock::@surf : !llvm.ptr, !llvm.ptr
    %had = llvm.icmp "ne" %old, %null : !llvm.ptr
    scf.if %had {
      %shown = layout.load %d, @dock::@shown : !llvm.ptr -> i64
      %on = arith.cmpi ne, %shown, %c0 : i64
      scf.if %on {
        %e = llvm.call @compositor_layer_swap(%old, %surf) : (!llvm.ptr, !llvm.ptr) -> i64
        %e2 = func.call @place_shown(%d) : (!llvm.ptr) -> i64
      }
      llvm.call @surf_release(%old) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%oldscene) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Recolours the dots to the apps' running and focus state: 1 when one
  // changed.
  func.func private @dots(%d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %n = layout.load %d, @dock::@nshown : !llvm.ptr -> i64
    %scene = layout.load %d, @dock::@scene : !llvm.ptr -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%any = %false) -> (i1) : i64 {
      %a = func.call @app(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ds = func.call @dot_state(%a) : (!llvm.ptr) -> i64
      %old = layout.load %d, @dock::@dotst[%i] : !llvm.ptr -> i64
      %ch = arith.cmpi ne, %ds, %old : i64
      scf.if %ch {
        layout.store %ds, %d, @dock::@dotst[%i] : i64, !llvm.ptr
        %dot = layout.load %d, @dock::@dot[%i] : !llvm.ptr -> i64
        %dc = func.call @dot_color(%ds) : (i64) -> i64
        %e = llvm.call @scene_set_color(%scene, %dot, %dc) : (!llvm.ptr, i64, i64) -> i64
      }
      %a2 = arith.ori %any, %ch : i1
      scf.yield %a2 : i1
    }
    return %r : i1
  }

  // The apps as listed differ from those the scene shows.
  func.func private @apps_changed(%d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %idlen = layout.constant @DESK_APP_ID
    %n = layout.load %d, @dock::@napps : !llvm.ptr -> i64
    %ns = layout.load %d, @dock::@nshown : !llvm.ptr -> i64
    %dn = arith.cmpi ne, %n, %ns : i64
    %r = scf.if %dn -> (i1) {
      scf.yield %true : i1
    } else {
      %false = arith.constant false
      %any = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %false) -> (i1) : i64 {
        %a = func.call @app(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %o = arith.muli %i, %idlen : i64
        %ip = layout.addr %d, @dock::@ids[%o] : !llvm.ptr
        %src = layout.addr %a, @desk_app::@id : !llvm.ptr
        %c = llvm.call @memcmp(%ip, %src, %idlen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %ne = arith.cmpi ne, %c, %z32 : i32
        %a2 = arith.ori %acc, %ne : i1
        scf.yield %a2 : i1
      }
      scf.yield %any : i1
    }
    return %r : i1
  }

  // Lifts app i's tile by TH_DOCK_LIFT (on) or puts it back.
  func.func private @lift(%d: !llvm.ptr, %i: i64, %on: i1) {
    %c0 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %lift0 = layout.constant @TH_DOCK_LIFT
    %valid = arith.cmpi sge, %i, %c0 : i64
    scf.if %valid {
      %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
      %icon, %pad, %stride = func.call @metrics(%s) : (i64) -> (i64, i64, i64)
      %ax0 = arith.muli %i, %stride : i64
      %ax = arith.addi %ax0, %pad : i64
      %lift = arith.muli %lift0, %s : i64
      %up = arith.subi %pad, %lift : i64
      %y = arith.select %on, %up, %pad : i64
      %axf = arith.sitofp %ax : i64 to f64
      %yf = arith.sitofp %y : i64 to f64
      %scene = layout.load %d, @dock::@scene : !llvm.ptr -> !llvm.ptr
      %g = layout.load %d, @dock::@group[%i] : !llvm.ptr -> i64
      %e = llvm.call @scene_set_transform(%scene, %g, %f1, %f0, %f0, %f1, %axf, %yf) : (!llvm.ptr, i64, f64, f64, f64, f64, f64, f64) -> i64
    }
    return
  }

  //===-- the layer ---------------------------------------------------------===//

  func.func private @style(%out: !llvm.ptr) {
    %rd = layout.constant @TH_R_DOCK
    %frost = layout.constant @MATERIAL_FROST
    %shadow = layout.constant @SHADOW_OVERLAY
    llvm.call @chrome_style(%out, %rd, %frost, %shadow) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @z() -> i64 {
    %zo = layout.constant @DESK_Z_OVERLAY
    %zd = layout.constant @CHROME_Z_DOCK
    %z = arith.addi %zo, %zd : i64
    return %z : i64
  }

  // Shows the layer at its rect at once (no motion).
  func.func private @place_shown(%d: !llvm.ptr) -> i64 {
    %full = arith.constant 255 : i64
    %ssz = layout.size @comp_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @style(%st) : (!llvm.ptr) -> ()
    %surf = layout.load %d, @dock::@surf : !llvm.ptr -> !llvm.ptr
    %x = layout.load %d, @dock::@x : !llvm.ptr -> i64
    %y = layout.load %d, @dock::@y : !llvm.ptr -> i64
    %w = layout.load %d, @dock::@w : !llvm.ptr -> i64
    %h = layout.load %d, @dock::@h : !llvm.ptr -> i64
    %z = func.call @z() : () -> i64
    %e = llvm.call @compositor_layer_show(%surf, %x, %y, %w, %h, %z, %full, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %e : i64
  }

  // The dock's region: its rect down to the display's bottom edge.
  func.func private @region_on(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zo = layout.constant @DESK_Z_OVERLAY
    %x = layout.load %d, @dock::@x : !llvm.ptr -> i64
    %y = layout.load %d, @dock::@y : !llvm.ptr -> i64
    %w = layout.load %d, @dock::@w : !llvm.ptr -> i64
    %dh = layout.load %d, @dock::@dh : !llvm.ptr -> i64
    %h = arith.subi %dh, %y : i64
    %rg = layout.load %d, @dock::@region : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rg, %c0 : i64
    scf.if %has {
      %e = llvm.call @desk_region_move(%rg, %x, %y, %w, %h) : (i64, i64, i64, i64, i64) -> i64
    } else {
      %ops = llvm.mlir.addressof @dock_ops : !llvm.ptr
      %z = arith.addi %zo, %c1 : i64
      %r = llvm.call @desk_region_add(%ops, %d, %x, %y, %w, %h, %z) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      layout.store %r, %d, @dock::@region : i64, !llvm.ptr
    }
    return
  }

  func.func private @region_off(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %rg = layout.load %d, @dock::@region : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rg, %c0 : i64
    scf.if %has {
      %e = llvm.call @desk_region_remove(%rg) : (i64) -> i64
    }
    layout.store %c0, %d, @dock::@region : i64, !llvm.ptr
    return
  }

  // The reveal edge: present while auto-hiding.
  func.func private @edge(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %e0 = layout.constant @DOCK_EDGE
    %zo = layout.constant @DESK_Z_OVERLAY
    %ah = layout.load %d, @dock::@autohide : !llvm.ptr -> i64
    %on = arith.cmpi ne, %ah, %c0 : i64
    %rg = layout.load %d, @dock::@edge : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rg, %c0 : i64
    %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
    %dw = layout.load %d, @dock::@dw : !llvm.ptr -> i64
    %dh = layout.load %d, @dock::@dh : !llvm.ptr -> i64
    %eh = arith.muli %e0, %s : i64
    %ey = arith.subi %dh, %eh : i64
    scf.if %on {
      scf.if %has {
        %e = llvm.call @desk_region_move(%rg, %c0, %ey, %dw, %eh) : (i64, i64, i64, i64, i64) -> i64
      } else {
        %ops = llvm.mlir.addressof @edge_ops : !llvm.ptr
        %r = llvm.call @desk_region_add(%ops, %d, %c0, %ey, %dw, %eh, %zo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        layout.store %r, %d, @dock::@edge : i64, !llvm.ptr
      }
    } else {
      scf.if %has {
        %e = llvm.call @desk_region_remove(%rg) : (i64) -> i64
      }
      layout.store %c0, %d, @dock::@edge : i64, !llvm.ptr
    }
    return
  }

  // The pointer (desk_pointer, display pixels) is on the reveal edge or
  // over the dock's rect down to the display's edge.
  func.func private @pointer_near(%d: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %e0 = layout.constant @DOCK_EDGE
    %pt = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @desk_pointer(%pt) : (!llvm.ptr) -> i64
    %px = llvm.load %pt : !llvm.ptr -> i64
    %pyp = llvm.getelementptr %pt[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %py = llvm.load %pyp : !llvm.ptr -> i64
    %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
    %dh = layout.load %d, @dock::@dh : !llvm.ptr -> i64
    %x = layout.load %d, @dock::@x : !llvm.ptr -> i64
    %y = layout.load %d, @dock::@y : !llvm.ptr -> i64
    %w = layout.load %d, @dock::@w : !llvm.ptr -> i64
    %eh = arith.muli %e0, %s : i64
    %ey = arith.subi %dh, %eh : i64
    %onedge = arith.cmpi sge, %py, %ey : i64
    %x1 = arith.addi %x, %w : i64
    %inx0 = arith.cmpi sge, %px, %x : i64
    %inx1 = arith.cmpi slt, %px, %x1 : i64
    %iny = arith.cmpi sge, %py, %y : i64
    %inx = arith.andi %inx0, %inx1 : i1
    %ondock = arith.andi %inx, %iny : i1
    %r = arith.ori %onedge, %ondock : i1
    return %r : i1
  }

  // The tooltip away.
  func.func private @tip_off(%d: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = layout.load %d, @dock::@tip_surf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %ts, %null : !llvm.ptr
    scf.if %has {
      %e = llvm.call @compositor_layer_hide(%ts) : (!llvm.ptr) -> i64
      llvm.call @surf_release(%ts) : (!llvm.ptr) -> ()
      %sc = layout.load %d, @dock::@tip_scene : !llvm.ptr -> !llvm.ptr
      llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
      layout.store %null, %d, @dock::@tip_surf : !llvm.ptr, !llvm.ptr
      layout.store %null, %d, @dock::@tip_scene : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // The tooltip naming app i: Caption on TH_RAISED, centred over its tile,
  // TH_SP_SM above the dock.
  func.func private @tip_on(%d: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %full = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %face = layout.constant @FACE_SANS
    %pxc = layout.constant @TH_PX_CAPTION
    %lhc = layout.constant @TH_LH_CAPTION
    %bh0 = layout.constant @TH_BUTTON_H
    %sm = layout.constant @TH_SP_SM
    %rc = layout.constant @TH_R_CONTROL
    %raised = layout.constant @TH_RAISED
    %ink1 = layout.constant @TH_INK1
    %none = layout.constant @MATERIAL_NONE
    %pop = layout.constant @SHADOW_POPOVER
    %zo = layout.constant @DESK_Z_OVERLAY
    %zt = layout.constant @CHROME_Z_TIP
    func.call @tip_off(%d) : (!llvm.ptr) -> ()
    %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
    %a = func.call @app(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %name = layout.addr %a, @desk_app::@name : !llvm.ptr
    %nl = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %px = arith.muli %pxc, %s : i64
    %lh = arith.muli %lhc, %s : i64
    %tw0 = llvm.call @chrome_measure(%face, %px, %name, %nl) : (i64, i64, !llvm.ptr, i64) -> i64
    %tw = arith.maxsi %tw0, %c0 : i64
    %pad = arith.muli %sm, %s : i64
    %p2 = arith.muli %pad, %c2 : i64
    %w = arith.addi %tw, %p2 : i64
    %h = arith.muli %bh0, %s : i64
    %cap = arith.constant 4 : i64
    %scene = llvm.call @scene_new(%w, %h, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %scene, %null : !llvm.ptr
    scf.if %ok {
      %rad = arith.muli %rc, %s : i64
      %bg = func.call @tc(%raised) : (i64) -> i64
      %b = llvm.call @scene_add_round_rect(%scene, %c0, %c0, %w, %h, %rad, %bg) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %ty0 = arith.subi %h, %lh : i64
      %ty = arith.divsi %ty0, %c2 : i64
      %ic = func.call @tc(%ink1) : (i64) -> i64
      %t = llvm.call @scene_add_text(%scene, %pad, %ty, %name, %nl, %face, %px, %lh, %c0, %ic) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %surf = llvm.call @surf_new_scene(%scene, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %sok = llvm.icmp "ne" %surf, %null : !llvm.ptr
      scf.if %sok {
        %cm = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
        %icon, %dpad, %stride = func.call @metrics(%s) : (i64) -> (i64, i64, i64)
        %dx = layout.load %d, @dock::@x : !llvm.ptr -> i64
        %dy = layout.load %d, @dock::@y : !llvm.ptr -> i64
        %ax0 = arith.muli %i, %stride : i64
        %ax1 = arith.addi %ax0, %dpad : i64
        %hi = arith.divsi %icon, %c2 : i64
        %cx0 = arith.addi %dx, %ax1 : i64
        %cx = arith.addi %cx0, %hi : i64
        %hw = arith.divsi %w, %c2 : i64
        %x = arith.subi %cx, %hw : i64
        %y0 = arith.subi %dy, %h : i64
        %y = arith.subi %y0, %pad : i64
        %ssz = layout.size @comp_style
        %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        llvm.call @chrome_style(%st, %rc, %none, %pop) : (!llvm.ptr, i64, i64, i64) -> ()
        %z = arith.addi %zo, %zt : i64
        %e = llvm.call @compositor_layer_show(%surf, %x, %y, %w, %h, %z, %full, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
        layout.store %scene, %d, @dock::@tip_scene : !llvm.ptr, !llvm.ptr
        layout.store %surf, %d, @dock::@tip_surf : !llvm.ptr, !llvm.ptr
      } else {
        llvm.call @scene_free(%scene) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Raises the dock from below the display (or from where a hide left it).
  func.func private @reveal(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %full = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %enoent = arith.constant -2 : i64
    %ms = layout.constant @TH_MS_DOCK
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %surf = layout.load %d, @dock::@surf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %d, @dock::@nshown : !llvm.ptr -> i64
    %has = llvm.icmp "ne" %surf, %null : !llvm.ptr
    %some = arith.cmpi sgt, %n, %c0 : i64
    %go = arith.andi %has, %some : i1
    scf.if %go {
      %x = layout.load %d, @dock::@x : !llvm.ptr -> i64
      %y = layout.load %d, @dock::@y : !llvm.ptr -> i64
      %w = layout.load %d, @dock::@w : !llvm.ptr -> i64
      %h = layout.load %d, @dock::@h : !llvm.ptr -> i64
      %dh = layout.load %d, @dock::@dh : !llvm.ptr -> i64
      %e = llvm.call @compositor_layer_animate(%surf, %x, %y, %w, %h, %full, %ms, %curve, %c0, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %gone = arith.cmpi eq, %e, %enoent : i64
      scf.if %gone {
        %ssz = layout.size @comp_style
        %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        func.call @style(%st) : (!llvm.ptr) -> ()
        %z = func.call @z() : () -> i64
        %e1 = llvm.call @compositor_layer_show(%surf, %x, %dh, %w, %h, %z, %full, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
        %e2 = llvm.call @compositor_layer_animate(%surf, %x, %y, %w, %h, %full, %ms, %curve, %c0, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      }
      func.call @region_on(%d) : (!llvm.ptr) -> ()
      layout.store %c1, %d, @dock::@shown : i64, !llvm.ptr
    }
    return
  }

  // Lowers the dock below the display, then hides the layer.
  func.func private @conceal(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %full = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ms = layout.constant @TH_MS_DOCK
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %hide = layout.constant @COMP_ANIM_HIDE
    %surf = layout.load %d, @dock::@surf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %surf, %null : !llvm.ptr
    scf.if %has {
      %x = layout.load %d, @dock::@x : !llvm.ptr -> i64
      %w = layout.load %d, @dock::@w : !llvm.ptr -> i64
      %h = layout.load %d, @dock::@h : !llvm.ptr -> i64
      %dh = layout.load %d, @dock::@dh : !llvm.ptr -> i64
      %e = llvm.call @compositor_layer_animate(%surf, %x, %dh, %w, %h, %full, %ms, %curve, %hide, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    }
    func.call @tip_off(%d) : (!llvm.ptr) -> ()
    %hv = layout.load %d, @dock::@hover : !llvm.ptr -> i64
    func.call @lift(%d, %hv, %false) : (!llvm.ptr, i64, i1) -> ()
    layout.store %m1, %d, @dock::@hover : i64, !llvm.ptr
    layout.store %c0, %d, @dock::@tip_at : i64, !llvm.ptr
    func.call @region_off(%d) : (!llvm.ptr) -> ()
    layout.store %c0, %d, @dock::@shown : i64, !llvm.ptr
    return
  }

  //===-- input (hub task) --------------------------------------------------===//

  func.func private @dock_pointer(%d: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %m1 = arith.constant -1 : i64
    %one = arith.constant 1 : i32
    %motion = layout.constant @UI_EV_MOTION
    %btn = layout.constant @UI_EV_BUTTON
    %enter = layout.constant @DESK_PTR_ENTER
    %leave = layout.constant @DESK_PTR_LEAVE
    %left = layout.constant @BTN_MOUSE
    %rp = layout.constant @DOCK_R_POINTER
    %rl = layout.constant @DOCK_R_LEAVE
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    %code32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extui %code32 : i32 to i64
    %val = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %ism = arith.cmpi eq, %t, %motion : i64
    %ise = arith.cmpi eq, %t, %enter : i64
    %isl = arith.cmpi eq, %t, %leave : i64
    %isb = arith.cmpi eq, %t, %btn : i64
    %isleft = arith.cmpi eq, %code, %left : i64
    %down = arith.cmpi eq, %val, %one : i32
    %b1 = arith.andi %isb, %isleft : i1
    %press = arith.andi %b1, %down : i1
    %moved = arith.ori %ism, %ise : i1
    %fl = func.call @lock(%d) : (!llvm.ptr) -> i64
    scf.if %moved {
      layout.store %x, %d, @dock::@px : i64, !llvm.ptr
      layout.store %y, %d, @dock::@py : i64, !llvm.ptr
    }
    scf.if %isl {
      layout.store %m1, %d, @dock::@px : i64, !llvm.ptr
      layout.store %m1, %d, @dock::@py : i64, !llvm.ptr
    }
    scf.if %press {
      layout.store %x, %d, @dock::@cx : i64, !llvm.ptr
      layout.store %y, %d, @dock::@cy : i64, !llvm.ptr
    }
    func.call @unlock(%d, %fl) : (!llvm.ptr, i64) -> ()
    %c0 = arith.constant 0 : i64
    %r0 = arith.select %isl, %rl, %rp : i64
    func.call @request(%d, %r0) : (!llvm.ptr, i64) -> ()
    return
  }

  // The reveal edge: motion or entering reveals, leaving it (to anywhere,
  // the dock included) asks the chrome task to check where the pointer is.
  func.func private @edge_pointer(%d: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %motion = layout.constant @UI_EV_MOTION
    %enter = layout.constant @DESK_PTR_ENTER
    %leave = layout.constant @DESK_PTR_LEAVE
    %rr = layout.constant @DOCK_R_REVEAL
    %rl = layout.constant @DOCK_R_LEAVE
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    %ism = arith.cmpi eq, %t, %motion : i64
    %ise = arith.cmpi eq, %t, %enter : i64
    %isl = arith.cmpi eq, %t, %leave : i64
    %go = arith.ori %ism, %ise : i1
    %r0 = arith.select %go, %rr, %c0 : i64
    %r = arith.select %isl, %rl, %r0 : i64
    %any = arith.cmpi ne, %r, %c0 : i64
    scf.if %any {
      func.call @request(%d, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @key_toggle(%d: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %one = arith.constant 1 : i32
    %rt = layout.constant @DOCK_R_TOGGLE
    %val = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %press = arith.cmpi eq, %val, %one : i32
    scf.if %press {
      func.call @request(%d, %rt) : (!llvm.ptr, i64) -> ()
    }
    return %c1 : i64
  }

  func.func private @desk_changed(%d: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %eva = layout.constant @DESK_EV_APPS
    %evw = layout.constant @DESK_EV_WINDOWS
    %evf = layout.constant @DESK_EV_FOCUS
    %evd = layout.constant @DESK_EV_DISPLAY
    %evs = layout.constant @DESK_EV_SCHEME
    %ra = layout.constant @DOCK_R_APPS
    %rb = layout.constant @DOCK_R_REBUILD
    %aw = arith.ori %eva, %evw : i64
    %awf = arith.ori %aw, %evf : i64
    %ds = arith.ori %evd, %evs : i64
    %am = arith.andi %bits, %awf : i64
    %dm = arith.andi %bits, %ds : i64
    %isa = arith.cmpi ne, %am, %c0 : i64
    %isd = arith.cmpi ne, %dm, %c0 : i64
    %r1 = arith.select %isa, %ra, %c0 : i64
    %r2 = arith.select %isd, %rb, %c0 : i64
    %r = arith.ori %r1, %r2 : i64
    %any = arith.cmpi ne, %r, %c0 : i64
    scf.if %any {
      func.call @request(%d, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @setting_changed(%d: !llvm.ptr, %key: i64) {
    %k = layout.constant @SET_DOCK_AUTOHIDE
    %rs = layout.constant @DOCK_R_SETTINGS
    %is = arith.cmpi eq, %key, %k : i64
    scf.if %is {
      func.call @request(%d, %rs) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- the chrome task's work --------------------------------------------===//

  func.func private @display(%d: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %dd = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @desk_display(%dd) : (!llvm.ptr) -> i64
    %w = llvm.load %dd : !llvm.ptr -> i64
    %hp = llvm.getelementptr %dd[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %dd[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    layout.store %w, %d, @dock::@dw : i64, !llvm.ptr
    layout.store %h, %d, @dock::@dh : i64, !llvm.ptr
    layout.store %s, %d, @dock::@scale : i64, !llvm.ptr
    return
  }

  // Focuses app i's window, else launches it.
  func.func private @activate(%d: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %a = func.call @app(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %id = layout.addr %a, @desk_app::@id : !llvm.ptr
    %n = llvm.call @strlen(%id) : (!llvm.ptr) -> i64
    %run = layout.load %a, @desk_app::@running : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %run, %c0 : i64
    %f = scf.if %has -> (i64) {
      %e = llvm.call @desk_app_focus(%id, %n) : (!llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      %enoent = arith.constant -2 : i64
      scf.yield %enoent : i64
    }
    %none = arith.cmpi slt, %f, %c0 : i64
    scf.if %none {
      %e = llvm.call @desk_app_launch(%id, %n) : (!llvm.ptr, i64) -> i64
    }
    return
  }

  func.func private @work(%d: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %mega = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ra = layout.constant @DOCK_R_APPS
    %rb = layout.constant @DOCK_R_REBUILD
    %rt = layout.constant @DOCK_R_TOGGLE
    %rr = layout.constant @DOCK_R_REVEAL
    %rl = layout.constant @DOCK_R_LEAVE
    %rs = layout.constant @DOCK_R_SETTINGS
    %nmax = layout.constant @DESK_APPS
    %tipms = layout.constant @TH_MS_TOOLTIP
    %kah = layout.constant @SET_DOCK_AUTOHIDE
    %rp = layout.addr %d, @dock::@req : !llvm.ptr
    %req = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    // Display and auto-hide setting.
    %rbm = arith.andi %req, %rb : i64
    %isrb = arith.cmpi ne, %rbm, %c0 : i64
    scf.if %isrb {
      func.call @display(%d) : (!llvm.ptr) -> ()
    }
    %rsm = arith.andi %req, %rs : i64
    %isrs = arith.cmpi ne, %rsm, %c0 : i64
    %ors = arith.ori %isrs, %isrb : i1
    scf.if %ors {
      %v = llvm.call @settings_get(%kah) : (i64) -> i64
      // Unreadable: the default, auto-hide.
      %bad = arith.cmpi slt, %v, %c0 : i64
      %on0 = arith.cmpi ne, %v, %c0 : i64
      %on = arith.ori %bad, %on0 : i1
      %ah = arith.extui %on : i1 to i64
      layout.store %ah, %d, @dock::@autohide : i64, !llvm.ptr
      func.call @edge(%d) : (!llvm.ptr) -> ()
    }
    // Apps: rebuild on a change of the set (or the display), else dots.
    %ram = arith.andi %req, %ra : i64
    %isra = arith.cmpi ne, %ram, %c0 : i64
    %reapps = arith.ori %isra, %isrb : i1
    scf.if %reapps {
      %apps = layout.load %d, @dock::@apps : !llvm.ptr -> !llvm.ptr
      %n = llvm.call @desk_apps(%apps, %nmax) : (!llvm.ptr, i64) -> i64
      %n0 = arith.maxsi %n, %c0 : i64
      layout.store %n0, %d, @dock::@napps : i64, !llvm.ptr
      %scene = layout.load %d, @dock::@scene : !llvm.ptr -> !llvm.ptr
      %first = llvm.icmp "eq" %scene, %null : !llvm.ptr
      %ch = func.call @apps_changed(%d) : (!llvm.ptr) -> i1
      %r1 = arith.ori %first, %ch : i1
      %rebuild = arith.ori %r1, %isrb : i1
      scf.if %rebuild {
        %e = func.call @build(%d) : (!llvm.ptr) -> i64
        %shown = layout.load %d, @dock::@shown : !llvm.ptr -> i64
        %on = arith.cmpi ne, %shown, %c0 : i64
        scf.if %on {
          func.call @region_on(%d) : (!llvm.ptr) -> ()
        }
      } else {
        %dc = func.call @dots(%d) : (!llvm.ptr) -> i1
        scf.if %dc {
          %surf = layout.load %d, @dock::@surf : !llvm.ptr -> !llvm.ptr
          %e = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
        }
      }
    }
    %ah = layout.load %d, @dock::@autohide : !llvm.ptr -> i64
    %auto = arith.cmpi ne, %ah, %c0 : i64
    %shown0 = layout.load %d, @dock::@shown : !llvm.ptr -> i64
    %isshown = arith.cmpi ne, %shown0, %c0 : i64
    // Super + D.
    %rtm = arith.andi %req, %rt : i64
    %istog = arith.cmpi ne, %rtm, %c0 : i64
    scf.if %istog {
      scf.if %isshown {
        func.call @conceal(%d) : (!llvm.ptr) -> ()
        %uh = arith.xori %auto, %true : i1
        %uhv = arith.extui %uh : i1 to i64
        layout.store %uhv, %d, @dock::@user_hidden : i64, !llvm.ptr
      } else {
        func.call @reveal(%d) : (!llvm.ptr) -> ()
        layout.store %c0, %d, @dock::@user_hidden : i64, !llvm.ptr
      }
    }
    // The edge, leaving, always shown.  Auto-hiding, the dock is up
    // exactly while the pointer is on the edge or over the dock: where it
    // is now decides (it may have moved on since the request), so a
    // pointer that jumps off the edge without crossing the dock (an
    // absolute tablet) hides the dock, and one moving between the edge
    // and the dock keeps it.
    %rrm = arith.andi %req, %rr : i64
    %isrv = arith.cmpi ne, %rrm, %c0 : i64
    %rlm = arith.andi %req, %rl : i64
    %islv = arith.cmpi ne, %rlm, %c0 : i64
    %ptr0 = arith.ori %isrv, %islv : i1
    %ptr = arith.andi %ptr0, %auto : i1
    %near = scf.if %ptr -> (i1) {
      %n = func.call @pointer_near(%d) : (!llvm.ptr) -> i1
      scf.yield %n : i1
    } else {
      scf.yield %false : i1
    }
    %far = arith.xori %near, %true : i1
    %shown1 = layout.load %d, @dock::@shown : !llvm.ptr -> i64
    %up1 = arith.cmpi ne, %shown1, %c0 : i64
    %down1 = arith.xori %up1, %true : i1
    %rv0 = arith.andi %isrv, %down1 : i1
    %rv1 = arith.andi %rv0, %ptr : i1
    %rv = arith.andi %rv1, %near : i1
    scf.if %rv {
      func.call @reveal(%d) : (!llvm.ptr) -> ()
    }
    %lv0 = arith.andi %ptr, %up1 : i1
    %lv = arith.andi %lv0, %far : i1
    scf.if %lv {
      func.call @conceal(%d) : (!llvm.ptr) -> ()
    }
    %uh2 = layout.load %d, @dock::@user_hidden : !llvm.ptr -> i64
    %noth = arith.cmpi eq, %uh2, %c0 : i64
    %shown2 = layout.load %d, @dock::@shown : !llvm.ptr -> i64
    %down2 = arith.cmpi eq, %shown2, %c0 : i64
    %manual = arith.xori %auto, %true : i1
    %st0 = arith.andi %manual, %noth : i1
    %stay = arith.andi %st0, %down2 : i1
    scf.if %stay {
      func.call @reveal(%d) : (!llvm.ptr) -> ()
    }
    // Hover, click, tooltip.
    %fl = func.call @lock(%d) : (!llvm.ptr) -> i64
    %px = layout.load %d, @dock::@px : !llvm.ptr -> i64
    %cx = layout.load %d, @dock::@cx : !llvm.ptr -> i64
    layout.store %m1, %d, @dock::@cx : i64, !llvm.ptr
    layout.store %m1, %d, @dock::@cy : i64, !llvm.ptr
    func.call @unlock(%d, %fl) : (!llvm.ptr, i64) -> ()
    %shown3 = layout.load %d, @dock::@shown : !llvm.ptr -> i64
    %up3 = arith.cmpi ne, %shown3, %c0 : i64
    scf.if %up3 {
      %s = layout.load %d, @dock::@scale : !llvm.ptr -> i64
      %n = layout.load %d, @dock::@nshown : !llvm.ptr -> i64
      %over = arith.cmpi sge, %px, %c0 : i64
      %hi = func.call @dock_hit(%px, %n, %s) : (i64, i64, i64) -> i64
      %hv = arith.select %over, %hi, %m1 : i64
      %old = layout.load %d, @dock::@hover : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %hv, %old : i64
      scf.if %moved {
        func.call @lift(%d, %old, %false) : (!llvm.ptr, i64, i1) -> ()
        func.call @lift(%d, %hv, %true) : (!llvm.ptr, i64, i1) -> ()
        %surf = layout.load %d, @dock::@surf : !llvm.ptr -> !llvm.ptr
        %e = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
        func.call @tip_off(%d) : (!llvm.ptr) -> ()
        layout.store %hv, %d, @dock::@hover : i64, !llvm.ptr
        %some = arith.cmpi sge, %hv, %c0 : i64
        %tns = arith.muli %tipms, %mega : i64
        %at = arith.addi %now, %tns : i64
        %tv = arith.select %some, %at, %c0 : i64
        layout.store %tv, %d, @dock::@tip_at : i64, !llvm.ptr
      }
      %clicked = arith.cmpi sge, %cx, %c0 : i64
      scf.if %clicked {
        %ci = func.call @dock_hit(%cx, %n, %s) : (i64, i64, i64) -> i64
        %hitc = arith.cmpi sge, %ci, %c0 : i64
        scf.if %hitc {
          func.call @activate(%d, %ci) : (!llvm.ptr, i64) -> ()
        }
      }
      %tat = layout.load %d, @dock::@tip_at : !llvm.ptr -> i64
      %hover = layout.load %d, @dock::@hover : !llvm.ptr -> i64
      %armed = arith.cmpi sgt, %tat, %c0 : i64
      %due = arith.cmpi sle, %tat, %now : i64
      %hov = arith.cmpi sge, %hover, %c0 : i64
      %t0 = arith.andi %armed, %due : i1
      %tip = arith.andi %t0, %hov : i1
      scf.if %tip {
        func.call @tip_on(%d, %hover) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %d, @dock::@tip_at : i64, !llvm.ptr
      }
    }
    %dl = layout.load %d, @dock::@tip_at : !llvm.ptr -> i64
    return %dl : i64
  }

  func.func @dock_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nmax = layout.constant @DESK_APPS
    %meta = layout.constant @UI_MOD_META
    %ra = layout.constant @DOCK_R_APPS
    %rb = layout.constant @DOCK_R_REBUILD
    %rs = layout.constant @DOCK_R_SETTINGS
    %sz = layout.size @dock
    %asz = layout.size @desk_app
    %abytes = arith.muli %asz, %nmax : i64
    %d = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %apps = llvm.call @alloc_zeroed(%abytes) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %d, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %apps, %null : !llvm.ptr
    %oom = arith.ori %n1, %n2 : i1
    cf.cond_br %oom, ^undo(%enomem : i64), ^init
  ^undo(%ue: i64):
    // Nothing registered yet (free(null) does nothing).
    llvm.call @free(%apps) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret(%ue : i64)
  ^init:
    layout.store %apps, %d, @dock::@apps : !llvm.ptr, !llvm.ptr
    layout.store %m1, %d, @dock::@px : i64, !llvm.ptr
    layout.store %m1, %d, @dock::@py : i64, !llvm.ptr
    layout.store %m1, %d, @dock::@cx : i64, !llvm.ptr
    layout.store %m1, %d, @dock::@cy : i64, !llvm.ptr
    layout.store %m1, %d, @dock::@hover : i64, !llvm.ptr
    layout.store %c1, %d, @dock::@autohide : i64, !llvm.ptr
    %r0 = arith.ori %ra, %rb : i64
    %r1 = arith.ori %r0, %rs : i64
    layout.store %r1, %d, @dock::@req : i64, !llvm.ptr
    %dops = llvm.mlir.addressof @dock_ops : !llvm.ptr
    %eops = llvm.mlir.addressof @edge_ops : !llvm.ptr
    %dfn = work.fn_addr @dock_pointer
    %efn = work.fn_addr @edge_pointer
    layout.store %dfn, %dops, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    layout.store %efn, %eops, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    %wfn = work.fn_addr @work
    %slot = llvm.call @chrome_client(%wfn, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %sbad = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %sbad, ^undo(%slot : i64), ^listen
  ^listen:
    layout.store %slot, %d, @dock::@slot : i64, !llvm.ptr
    // Published once registered: dock_shown sees no dock after a failed
    // start.
    %gp = llvm.mlir.addressof @g : !llvm.ptr
    %gv = llvm.ptrtoint %d : !llvm.ptr to i64
    llvm.store %gv, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %lfn = work.fn_addr @desk_changed
    %e1 = llvm.call @desk_listen(%lfn, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %sfn = work.fn_addr @setting_changed
    %e2 = llvm.call @settings_listen(%sfn, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %kd = llvm.mlir.addressof @k_d : !llvm.ptr
    %code = llvm.call @ui_key_lookup(%kd, %c1) : (!llvm.ptr, i64) -> i64
    %kfn = work.fn_addr @key_toggle
    %cbad = arith.cmpi slt, %code, %c0 : i64
    %e3 = scf.if %cbad -> (i64) {
      scf.yield %code : i64
    } else {
      %e = llvm.call @desk_bind(%meta, %code, %kfn, %d) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %e : i64
    }
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    %b1 = arith.cmpi slt, %e1, %c0 : i64
    %b2 = arith.cmpi slt, %e2, %c0 : i64
    %r23 = arith.select %b2, %e2, %e3 : i64
    %r = arith.select %b1, %e1, %r23 : i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @dock_shown() -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %g = llvm.mlir.addressof @g : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = llvm.inttoptr %v : i64 to !llvm.ptr
    %has = llvm.icmp "ne" %d, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %sh = layout.load %d, @dock::@shown : !llvm.ptr -> i64
      %on = arith.cmpi ne, %sh, %c0 : i64
      scf.yield %on : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

}
