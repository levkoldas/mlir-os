// Notification cards (docs/DESIGN.md Components "Notification", Layout
// "Notifications", Motion "Notification in"): the UI of the notification
// store (desktop/notify.mlir).  The CARDS_MAX newest notifications show as
// frosted overlay cards TH_NOTIF_W wide (TH_R_WINDOW corners, the overlay
// shadow), stacked top-right below the bar (TH_GAP_OUT from the bar and the
// right edge, TH_NOTIF_GAP apart), newest on top.  A card holds, inside
// TH_NOTIF_PAD: its source's icon (bell for an app, prompt for the shell,
// plug for devices, monitor, network, store; TH_PX_HEADLINE wide,
// TH_INK2), the title in Headline (Geist 600, 20/26, TH_INK1, ellipsized
// to its row), the time of the post in Caption at the row's end (%H:%M of
// desk_time_s in settings_tz's zone, TH_INK2; nothing without a wall
// clock) and the body in Body (13/18, TH_INK1) wrapped below.  A critical
// one carries a TH_SP_XS TH_CRITICAL bar on its leading edge (and is
// sticky: the store never expires it).  A click on a card dismisses it
// (notify_dismiss).
//
// Motion: a new card slides in TH_NOTIFY_SLIDE from the right with its
// opacity over TH_MS_NOTIFY (ease-out-quint); a card that leaves (expired,
// dismissed, pushed out by newer ones) slides out the same way and its
// layer hides when the motion lands (then its surface and scene are freed:
// the completion flags the card and wakes the chrome task); the cards
// below a change move to their new places over TH_MS_NOTIFY.  A card is
// drawn once per content: an updated notification (the store's
// coalescing) gets a new surface swapped into its layer.  The store's
// listener (notify_listen) and the hub's listener (display, scheme) wake
// the chrome task (desktop/chrome.mlir), which diffs the store's snapshot
// against the cards.
//
// API:
//   cards_start() -> 0 | -ENOMEM | a registration error; chrome_start's
//   cards_shown() -> live cards (tests)
//   cards_stack(heights, n, top, gap, out) -> the y of n cards of the
//       given heights stacked from top, gap apart, into out (unit tests)
// Costs: a change O(NOTIFY_MAX + CARDS_SLOTS) plus the drawing of new or
// changed cards (a body layout to measure, a scene, a commit); idle:
// nothing.
// State: @cards (guest/layout/cards.mlir), allocated by cards_start.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @theme_color(i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @text_ellipsize(i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @text_layout_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @text_layout_size(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @text_layout_release(!llvm.ptr)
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
  llvm.func @desk_region_remove(i64) -> i64
  llvm.func @desk_time_s() -> i64
  llvm.func @notify_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @notify_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @notify_dismiss(i64) -> i64

  // @desk_client of a card's region: pointer only.
  llvm.mlir.global internal @g(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @ops(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @time_fmt("%H:%M\00")
  llvm.mlir.global internal constant @i_bell("bell\00")
  llvm.mlir.global internal constant @i_prompt("prompt\00")
  llvm.mlir.global internal constant @i_plug("plug\00")
  llvm.mlir.global internal constant @i_monitor("monitor\00")
  llvm.mlir.global internal constant @i_network("network\00")
  llvm.mlir.global internal constant @i_store("store\00")

  func.func private @tc(%role: i64) -> i64 {
    %c = llvm.call @theme_color(%role) : (i64) -> i64
    return %c : i64
  }

  func.func private @card(%cs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %cs, @cards::@card[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @source_icon(%src: i64) -> !llvm.ptr {
    %si = arith.index_cast %src : i64 to index
    %r = scf.index_switch %si -> !llvm.ptr
    case 1 { %p = llvm.mlir.addressof @i_prompt : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 2 { %p = llvm.mlir.addressof @i_plug : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 3 { %p = llvm.mlir.addressof @i_monitor : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 4 { %p = llvm.mlir.addressof @i_network : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 5 { %p = llvm.mlir.addressof @i_store : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    default { %p = llvm.mlir.addressof @i_bell : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    return %r : !llvm.ptr
  }

  func.func @cards_stack(%heights: !llvm.ptr, %n: i64, %top: i64, %gap: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %end = scf.for %i = %c0 to %n step %c1 iter_args(%y = %top) -> (i64) : i64 {
      %hp = llvm.getelementptr %heights[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %h = llvm.load %hp : !llvm.ptr -> i64
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %y, %op : i64, !llvm.ptr
      %y1 = arith.addi %y, %h : i64
      %y2 = arith.addi %y1, %gap : i64
      scf.yield %y2 : i64
    }
    return %end : i64
  }

  //===-- geometry ----------------------------------------------------------===//

  func.func private @display(%cs: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %w = llvm.load %d : !llvm.ptr -> i64
    %hp = llvm.getelementptr %d[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %d[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    layout.store %w, %cs, @cards::@dw : i64, !llvm.ptr
    layout.store %h, %cs, @cards::@dh : i64, !llvm.ptr
    layout.store %s, %cs, @cards::@scale : i64, !llvm.ptr
    return
  }

  // The cards' x, width, the stack's top and the gap (device px).
  func.func private @frame(%cs: !llvm.ptr) -> (i64, i64, i64, i64) {
    %w0 = layout.constant @TH_NOTIF_W
    %out0 = layout.constant @TH_GAP_OUT
    %bar0 = layout.constant @TH_BAR_H
    %gap0 = layout.constant @TH_NOTIF_GAP
    %s = layout.load %cs, @cards::@scale : !llvm.ptr -> i64
    %dw = layout.load %cs, @cards::@dw : !llvm.ptr -> i64
    %w = arith.muli %w0, %s : i64
    %out = arith.muli %out0, %s : i64
    %x0 = arith.subi %dw, %w : i64
    %x = arith.subi %x0, %out : i64
    %t0 = arith.addi %bar0, %out0 : i64
    %top = arith.muli %t0, %s : i64
    %gap = arith.muli %gap0, %s : i64
    return %x, %w, %top, %gap : i64, i64, i64, i64
  }

  //===-- a card's content --------------------------------------------------===//

  // Draws notification rec into a new scene and surface: (scene, surf,
  // height), null on out of memory.
  func.func private @draw(%cs: !llvm.ptr, %rec: !llvm.ptr, %now: i64) -> (!llvm.ptr, !llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %cap = arith.constant 24 : i64
    %giga = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tcap = layout.constant @NOTIFY_TITLE
    %pad0 = layout.constant @TH_NOTIF_PAD
    %sm0 = layout.constant @TH_SP_SM
    %xxs0 = layout.constant @TH_SP_XXS
    %xs0 = layout.constant @TH_SP_XS
    %pxh0 = layout.constant @TH_PX_HEADLINE
    %lhh0 = layout.constant @TH_LH_HEADLINE
    %pxb0 = layout.constant @TH_PX_BODY
    %lhb0 = layout.constant @TH_LH_BODY
    %pxc0 = layout.constant @TH_PX_CAPTION
    %lhc0 = layout.constant @TH_LH_CAPTION
    %fsans = layout.constant @FACE_SANS
    %fsemi = layout.constant @FACE_SANS_SEMIBOLD
    %ink1r = layout.constant @TH_INK1
    %ink2r = layout.constant @TH_INK2
    %critr = layout.constant @TH_CRITICAL
    %crit = layout.constant @NOTICE_CRITICAL
    %s = layout.load %cs, @cards::@scale : !llvm.ptr -> i64
    %x, %w, %top, %gap = func.call @frame(%cs) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %pad = arith.muli %pad0, %s : i64
    %sm = arith.muli %sm0, %s : i64
    %pxh = arith.muli %pxh0, %s : i64
    %lhh = arith.muli %lhh0, %s : i64
    %pxb = arith.muli %pxb0, %s : i64
    %lhb = arith.muli %lhb0, %s : i64
    %pxc = arith.muli %pxc0, %s : i64
    %lhc = arith.muli %lhc0, %s : i64
    // The time of the post on the wall clock.
    %tbuf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %wall = llvm.call @desk_time_s() : () -> i64
    %posted = layout.load %rec, @notification::@time : !llvm.ptr -> i64
    %age0 = arith.subi %now, %posted : i64
    %age = arith.divsi %age0, %giga : i64
    %at = arith.subi %wall, %age : i64
    %known = arith.cmpi sge, %wall, %c0 : i64
    %tlen = scf.if %known -> (i64) {
      %f = llvm.mlir.addressof @time_fmt : !llvm.ptr
      %n = llvm.call @chrome_time(%tbuf, %cap, %f, %at) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %n, %c0 : i64
      %v = arith.select %ok, %n, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %tw0 = llvm.call @chrome_measure(%fsans, %pxc, %tbuf, %tlen) : (i64, i64, !llvm.ptr, i64) -> i64
    %tw = arith.maxsi %tw0, %c0 : i64
    // Columns: icon, then text from tx to the right padding.
    %tx0 = arith.addi %pad, %pxh : i64
    %tx = arith.addi %tx0, %sm : i64
    %tright = arith.subi %w, %pad : i64
    %textw = arith.subi %tright, %tx : i64
    %hastime = arith.cmpi sgt, %tlen, %c0 : i64
    %tws = arith.addi %tw, %sm : i64
    %treserve = arith.select %hastime, %tws, %c0 : i64
    %titlew = arith.subi %textw, %treserve : i64
    %title = layout.addr %rec, @notification::@title : !llvm.ptr
    %tl = layout.load %rec, @notification::@tlen : !llvm.ptr -> i64
    %ecap = arith.addi %tcap, %c24 : i64
    %ebuf2 = llvm.alloca %ecap x i8 : (i64) -> !llvm.ptr
    %el0 = llvm.call @text_ellipsize(%fsemi, %pxh, %title, %tl, %titlew, %ebuf2, %ecap) : (i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %elok = arith.cmpi sge, %el0, %c0 : i64
    %el = arith.select %elok, %el0, %c0 : i64
    // The body's height.
    %body = layout.addr %rec, @notification::@body : !llvm.ptr
    %bl = layout.load %rec, @notification::@blen : !llvm.ptr -> i64
    %hasbody = arith.cmpi sgt, %bl, %c0 : i64
    %bh = scf.if %hasbody -> (i64) {
      %l = llvm.call @text_layout_new(%body, %bl, %fsans, %pxb, %lhb, %textw, %m1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %lok = llvm.icmp "ne" %l, %null : !llvm.ptr
      %v = scf.if %lok -> (i64) {
        %c1 = arith.constant 1 : i64
        %wo = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %ho = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        llvm.call @text_layout_size(%l, %wo, %ho) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %hh = llvm.load %ho : !llvm.ptr -> i64
        llvm.call @text_layout_release(%l) : (!llvm.ptr) -> ()
        scf.yield %hh : i64
      } else {
        scf.yield %lhb : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %xxs = arith.muli %xxs0, %s : i64
    %bgap = arith.addi %bh, %xxs : i64
    %bpart = arith.select %hasbody, %bgap, %c0 : i64
    %h0 = arith.addi %pad, %lhh : i64
    %h1 = arith.addi %h0, %bpart : i64
    %h = arith.addi %h1, %pad : i64
    %scap = arith.constant 16 : i64
    %scene = llvm.call @scene_new(%w, %h, %scap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %noscene = llvm.icmp "eq" %scene, %null : !llvm.ptr
    cf.cond_br %noscene, ^fail, ^fill
  ^fill:
    %urg = layout.load %rec, @notification::@urgency : !llvm.ptr -> i64
    %iscrit = arith.cmpi eq, %urg, %crit : i64
    scf.if %iscrit {
      %bw = arith.muli %xs0, %s : i64
      %cc = func.call @tc(%critr) : (i64) -> i64
      %r = llvm.call @scene_add_rect(%scene, %c0, %c0, %bw, %h, %cc) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    }
    %ink1 = func.call @tc(%ink1r) : (i64) -> i64
    %ink2 = func.call @tc(%ink2r) : (i64) -> i64
    %src = layout.load %rec, @notification::@source : !llvm.ptr -> i64
    %iname = func.call @source_icon(%src) : (i64) -> !llvm.ptr
    %inl = llvm.call @strlen(%iname) : (!llvm.ptr) -> i64
    %iy0 = arith.subi %lhh, %pxh : i64
    %iy1 = arith.divsi %iy0, %c2 : i64
    %iy = arith.addi %pad, %iy1 : i64
    %sf = arith.sitofp %s : i64 to f64
    %w15 = arith.constant 1.5 : f64
    %sw = arith.mulf %w15, %sf : f64
    %ic = llvm.call @icon_add(%scene, %iname, %inl, %pad, %iy, %pxh, %sw, %ink2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
    %t1 = llvm.call @scene_add_text(%scene, %tx, %pad, %ebuf2, %el, %fsemi, %pxh, %lhh, %c0, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    scf.if %hastime {
      %tsx = arith.subi %tright, %tw : i64
      %ty0 = arith.subi %lhh, %lhc : i64
      %ty1 = arith.divsi %ty0, %c2 : i64
      %ty = arith.addi %pad, %ty1 : i64
      %t2 = llvm.call @scene_add_text(%scene, %tsx, %ty, %tbuf, %tlen, %fsans, %pxc, %lhc, %c0, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    }
    scf.if %hasbody {
      %by0 = arith.addi %pad, %lhh : i64
      %by = arith.addi %by0, %xxs : i64
      %t3 = llvm.call @scene_add_text(%scene, %tx, %by, %body, %bl, %fsans, %pxb, %lhb, %textw, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    }
    %surf = llvm.call @surf_new_scene(%scene, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosurf = llvm.icmp "eq" %surf, %null : !llvm.ptr
    cf.cond_br %nosurf, ^nosurf, ^done
  ^nosurf:
    llvm.call @scene_free(%scene) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^done:
    %cm = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
    cf.br ^ret(%scene, %surf, %h : !llvm.ptr, !llvm.ptr, i64)
  ^fail:
    cf.br ^ret(%null, %null, %c0 : !llvm.ptr, !llvm.ptr, i64)
  ^ret(%rs: !llvm.ptr, %rf: !llvm.ptr, %rh: i64):
    return %rs, %rf, %rh : !llvm.ptr, !llvm.ptr, i64
  }

  //===-- cards -------------------------------------------------------------===//

  func.func private @style(%out: !llvm.ptr) {
    %rw = layout.constant @TH_R_WINDOW
    %frost = layout.constant @MATERIAL_FROST
    %shadow = layout.constant @SHADOW_OVERLAY
    llvm.call @chrome_style(%out, %rw, %frost, %shadow) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @z() -> i64 {
    %zo = layout.constant @DESK_Z_OVERLAY
    %zc = layout.constant @CHROME_Z_CARDS
    %z = arith.addi %zo, %zc : i64
    return %z : i64
  }

  // Frees a card's surface and scene; the slot becomes free.
  func.func private @release(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %free = layout.constant @CARD_FREE
    %surf = layout.load %c, @card::@surf : !llvm.ptr -> !llvm.ptr
    %scene = layout.load %c, @card::@scene : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %surf, %null : !llvm.ptr
    scf.if %hs {
      llvm.call @surf_release(%surf) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%scene) : (!llvm.ptr) -> ()
    }
    layout.store %null, %c, @card::@surf : !llvm.ptr, !llvm.ptr
    layout.store %null, %c, @card::@scene : !llvm.ptr, !llvm.ptr
    layout.store %free, %c, @card::@state : i64, !llvm.ptr
    layout.store %c0, %c, @card::@id : i64, !llvm.ptr
    return
  }

  // The leave motion landed (compositor loop task).
  func.func private @left(%c: !llvm.ptr, %surf: !llvm.ptr, %completed: i64) {
    %c1 = arith.constant 1 : i64
    %dp = layout.addr %c, @card::@done : !llvm.ptr
    llvm.store %c1, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %cs = layout.load %c, @card::@owner : !llvm.ptr -> !llvm.ptr
    %slot = layout.load %cs, @cards::@slot : !llvm.ptr -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    return
  }

  // Slides card c out to the right; frees it when that lands.
  func.func private @leave(%cs: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %slide0 = layout.constant @TH_NOTIFY_SLIDE
    %ms = layout.constant @TH_MS_NOTIFY
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %hide = layout.constant @COMP_ANIM_HIDE
    %leaving = layout.constant @CARD_LEAVING
    %x, %w, %top, %gap = func.call @frame(%cs) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %s = layout.load %cs, @cards::@scale : !llvm.ptr -> i64
    %slide = arith.muli %slide0, %s : i64
    %xo = arith.addi %x, %slide : i64
    %y = layout.load %c, @card::@y : !llvm.ptr -> i64
    %h = layout.load %c, @card::@h : !llvm.ptr -> i64
    %rg = layout.load %c, @card::@region : !llvm.ptr -> i64
    %hasrg = arith.cmpi sgt, %rg, %c0 : i64
    scf.if %hasrg {
      %e = llvm.call @desk_region_remove(%rg) : (i64) -> i64
    }
    layout.store %c0, %c, @card::@region : i64, !llvm.ptr
    layout.store %c0, %c, @card::@done : i64, !llvm.ptr
    layout.store %leaving, %c, @card::@state : i64, !llvm.ptr
    %surf = layout.load %c, @card::@surf : !llvm.ptr -> !llvm.ptr
    %done = work.fn_addr @left
    %e = llvm.call @compositor_layer_animate(%surf, %xo, %y, %w, %h, %c0, %ms, %curve, %hide, %done, %c) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %failed = arith.cmpi ne, %e, %c0 : i64
    scf.if %failed {
      // Not shown, or no room for the motion: gone at once.
      %hd = llvm.call @compositor_layer_hide(%surf) : (!llvm.ptr) -> i64
      func.call @release(%c) : (!llvm.ptr) -> ()
    }
    return
  }

  // The live card showing id, or null.
  func.func private @find(%cs: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @CARDS_SLOTS
    %live = layout.constant @CARD_LIVE
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %null) -> (!llvm.ptr) : i64 {
      %c = func.call @card(%cs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = layout.load %c, @card::@state : !llvm.ptr -> i64
      %cid = layout.load %c, @card::@id : !llvm.ptr -> i64
      %l = arith.cmpi eq, %st, %live : i64
      %m = arith.cmpi eq, %cid, %id : i64
      %hit = arith.andi %l, %m : i1
      %v = arith.select %hit, %c, %f : !llvm.ptr
      scf.yield %v : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @free_slot(%cs: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @CARDS_SLOTS
    %free = layout.constant @CARD_FREE
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %null) -> (!llvm.ptr) : i64 {
      %c = func.call @card(%cs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = layout.load %c, @card::@state : !llvm.ptr -> i64
      %isf = arith.cmpi eq, %st, %free : i64
      %none = llvm.icmp "eq" %f, %null : !llvm.ptr
      %take = arith.andi %isf, %none : i1
      %v = arith.select %take, %c, %f : !llvm.ptr
      scf.yield %v : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Whether id is among the k newest records of the snapshot (n records).
  func.func private @wanted(%snap: !llvm.ptr, %n: i64, %k: i64, %id: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %sz = layout.size @notification
    %lo = arith.subi %n, %k : i64
    %r = scf.for %i = %lo to %n step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %o = arith.muli %i, %sz : i64
      %p = llvm.getelementptr %snap[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rid = layout.load %p, @notification::@id : !llvm.ptr -> i64
      %m = arith.cmpi eq, %rid, %id : i64
      %v = arith.ori %f, %m : i1
      scf.yield %v : i1
    }
    return %r : i1
  }

  // Region pointer callback (hub task): a left press dismisses the card.
  func.func private @pointer(%c: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %c1 = arith.constant 1 : i64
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
      %dp = layout.addr %c, @card::@dismiss : !llvm.ptr
      llvm.store %c1, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %cs = layout.load %c, @card::@owner : !llvm.ptr -> !llvm.ptr
      %slot = layout.load %cs, @cards::@slot : !llvm.ptr -> i64
      llvm.call @chrome_kick(%slot) : (i64) -> ()
    }
    return
  }

  // Places card c (shown) at y with height h: motion when it moves.
  func.func private @settle(%cs: !llvm.ptr, %c: !llvm.ptr, %y: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %full = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ms = layout.constant @TH_MS_NOTIFY
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %x, %w, %top, %gap = func.call @frame(%cs) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %oy = layout.load %c, @card::@y : !llvm.ptr -> i64
    %oh = layout.load %c, @card::@h : !llvm.ptr -> i64
    %dy = arith.cmpi ne, %oy, %y : i64
    %dh = arith.cmpi ne, %oh, %h : i64
    %moved = arith.ori %dy, %dh : i1
    scf.if %moved {
      %surf = layout.load %c, @card::@surf : !llvm.ptr -> !llvm.ptr
      %e = llvm.call @compositor_layer_animate(%surf, %x, %y, %w, %h, %full, %ms, %curve, %c0, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      layout.store %y, %c, @card::@y : i64, !llvm.ptr
      layout.store %h, %c, @card::@h : i64, !llvm.ptr
      %rg = layout.load %c, @card::@region : !llvm.ptr -> i64
      %m = llvm.call @desk_region_move(%rg, %x, %y, %w, %h) : (i64, i64, i64, i64, i64) -> i64
    }
    return
  }

  // A new card for rec at y: slides in from the right.
  func.func private @enter(%cs: !llvm.ptr, %c: !llvm.ptr, %rec: !llvm.ptr, %y: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %full = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %slide0 = layout.constant @TH_NOTIFY_SLIDE
    %ms = layout.constant @TH_MS_NOTIFY
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %live = layout.constant @CARD_LIVE
    %scene, %surf, %h = func.call @draw(%cs, %rec, %now) : (!llvm.ptr, !llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr, i64)
    %none = llvm.icmp "eq" %surf, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %x, %w, %top, %gap = func.call @frame(%cs) : (!llvm.ptr) -> (i64, i64, i64, i64)
      %s = layout.load %cs, @cards::@scale : !llvm.ptr -> i64
      %slide = arith.muli %slide0, %s : i64
      %xi = arith.addi %x, %slide : i64
      %ssz = layout.size @comp_style
      %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @style(%st) : (!llvm.ptr) -> ()
      %z = func.call @z() : () -> i64
      %id = layout.load %rec, @notification::@id : !llvm.ptr -> i64
      %up = layout.load %rec, @notification::@updated : !llvm.ptr -> i64
      layout.store %cs, %c, @card::@owner : !llvm.ptr, !llvm.ptr
      layout.store %id, %c, @card::@id : i64, !llvm.ptr
      layout.store %up, %c, @card::@updated : i64, !llvm.ptr
      layout.store %live, %c, @card::@state : i64, !llvm.ptr
      layout.store %scene, %c, @card::@scene : !llvm.ptr, !llvm.ptr
      layout.store %surf, %c, @card::@surf : !llvm.ptr, !llvm.ptr
      layout.store %y, %c, @card::@y : i64, !llvm.ptr
      layout.store %h, %c, @card::@h : i64, !llvm.ptr
      layout.store %c0, %c, @card::@done : i64, !llvm.ptr
      layout.store %c0, %c, @card::@dismiss : i64, !llvm.ptr
      %e1 = llvm.call @compositor_layer_show(%surf, %xi, %y, %w, %h, %z, %c0, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %shown = arith.cmpi eq, %e1, %c0 : i64
      scf.if %shown {
        %e2 = llvm.call @compositor_layer_animate(%surf, %x, %y, %w, %h, %full, %ms, %curve, %c0, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %ops = llvm.mlir.addressof @ops : !llvm.ptr
        %rg = llvm.call @desk_region_add(%ops, %c, %x, %y, %w, %h, %z) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        layout.store %rg, %c, @card::@region : i64, !llvm.ptr
      } else {
        // A layer the compositor refused: no card, and no invisible
        // region over what is below (the next change tries again).
        layout.store %c0, %c, @card::@region : i64, !llvm.ptr
        func.call @release(%c) : (!llvm.ptr) -> ()
      }
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  // Draws card c anew for rec (an update, or a restyle): swaps its surface.
  func.func private @redraw(%cs: !llvm.ptr, %c: !llvm.ptr, %rec: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %scene, %surf, %h = func.call @draw(%cs, %rec, %now) : (!llvm.ptr, !llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr, i64)
    %none = llvm.icmp "eq" %surf, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %old = layout.load %c, @card::@surf : !llvm.ptr -> !llvm.ptr
      %oldscene = layout.load %c, @card::@scene : !llvm.ptr -> !llvm.ptr
      %e = llvm.call @compositor_layer_swap(%old, %surf) : (!llvm.ptr, !llvm.ptr) -> i64
      layout.store %scene, %c, @card::@scene : !llvm.ptr, !llvm.ptr
      layout.store %surf, %c, @card::@surf : !llvm.ptr, !llvm.ptr
      llvm.call @surf_release(%old) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%oldscene) : (!llvm.ptr) -> ()
      %up = layout.load %rec, @notification::@updated : !llvm.ptr -> i64
      layout.store %up, %c, @card::@updated : i64, !llvm.ptr
      // The new height: settle moves and resizes the layer.
      %y = layout.load %c, @card::@y : !llvm.ptr -> i64
      %oh = layout.load %c, @card::@h : !llvm.ptr -> i64
      %diff = arith.cmpi ne, %oh, %h : i64
      scf.if %diff {
        %m1 = arith.constant -1 : i64
        layout.store %m1, %c, @card::@h : i64, !llvm.ptr
        func.call @settle(%cs, %c, %y, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func private @work(%cs: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nslots = layout.constant @CARDS_SLOTS
    %kmax = layout.constant @CARDS_MAX
    %nmax = layout.constant @NOTIFY_MAX
    %live = layout.constant @CARD_LIVE
    %leaving = layout.constant @CARD_LEAVING
    %rr = layout.constant @CARDS_R_REBUILD
    %sz = layout.size @notification
    %rp = layout.addr %cs, @cards::@req : !llvm.ptr
    %req = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    %rb = arith.andi %req, %rr : i64
    %restyle = arith.cmpi ne, %rb, %c0 : i64
    scf.if %restyle {
      func.call @display(%cs) : (!llvm.ptr) -> ()
      // Every live card is placed again (the display may have changed).
      %m1 = arith.constant -1 : i64
      %ns = layout.constant @CARDS_SLOTS
      scf.for %i = %c0 to %ns step %c1 : i64 {
        %c = func.call @card(%cs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %m1, %c, @card::@y : i64, !llvm.ptr
      }
    }
    // Landed leaves are freed; clicked cards are dismissed in the store.
    scf.for %i = %c0 to %nslots step %c1 : i64 {
      %c = func.call @card(%cs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = layout.load %c, @card::@state : !llvm.ptr -> i64
      %dp = layout.addr %c, @card::@done : !llvm.ptr
      %done = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %isl = arith.cmpi eq, %st, %leaving : i64
      %d1 = arith.cmpi ne, %done, %c0 : i64
      %free = arith.andi %isl, %d1 : i1
      scf.if %free {
        func.call @release(%c) : (!llvm.ptr) -> ()
      }
      %kp = layout.addr %c, @card::@dismiss : !llvm.ptr
      %k = llvm.atomicrmw xchg %kp, %c0 acq_rel : !llvm.ptr, i64
      %isk = arith.cmpi ne, %k, %c0 : i64
      %islive = arith.cmpi eq, %st, %live : i64
      %dis = arith.andi %isk, %islive : i1
      scf.if %dis {
        %id = layout.load %c, @card::@id : !llvm.ptr -> i64
        %e = llvm.call @notify_dismiss(%id) : (i64) -> i64
      }
    }
    // The store now.
    %snap = layout.load %cs, @cards::@snap : !llvm.ptr -> !llvm.ptr
    %n0 = llvm.call @notify_snapshot(%snap, %nmax) : (!llvm.ptr, i64) -> i64
    %n = arith.maxsi %n0, %c0 : i64
    %k = arith.minsi %n, %kmax : i64
    // Cards whose notification left the k newest leave.
    scf.for %i = %c0 to %nslots step %c1 : i64 {
      %c = func.call @card(%cs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = layout.load %c, @card::@state : !llvm.ptr -> i64
      %islive = arith.cmpi eq, %st, %live : i64
      scf.if %islive {
        %id = layout.load %c, @card::@id : !llvm.ptr -> i64
        %w = func.call @wanted(%snap, %n, %k, %id) : (!llvm.ptr, i64, i64, i64) -> i1
        %t = arith.constant true
        %gone = arith.xori %w, %t : i1
        scf.if %gone {
          func.call @leave(%cs, %c) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    // The k newest, newest on top.
    %x, %w, %top, %gap = func.call @frame(%cs) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %end = scf.for %j = %c0 to %k step %c1 iter_args(%y = %top) -> (i64) : i64 {
      %ri0 = arith.subi %n, %j : i64
      %ri = arith.subi %ri0, %c1 : i64
      %o = arith.muli %ri, %sz : i64
      %rec = llvm.getelementptr %snap[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %id = layout.load %rec, @notification::@id : !llvm.ptr -> i64
      %c = func.call @find(%cs, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %have = llvm.icmp "ne" %c, %null : !llvm.ptr
      %hh = scf.if %have -> (i64) {
        %up = layout.load %rec, @notification::@updated : !llvm.ptr -> i64
        %oup = layout.load %c, @card::@updated : !llvm.ptr -> i64
        %ch = arith.cmpi ne, %up, %oup : i64
        %again = arith.ori %ch, %restyle : i1
        scf.if %again {
          %e = func.call @redraw(%cs, %c, %rec, %now) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        }
        %h = layout.load %c, @card::@h : !llvm.ptr -> i64
        func.call @settle(%cs, %c, %y, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        scf.yield %h : i64
      } else {
        %f = func.call @free_slot(%cs) : (!llvm.ptr) -> !llvm.ptr
        %hasf = llvm.icmp "ne" %f, %null : !llvm.ptr
        // No free slot (every one still leaving): placed once a leave
        // lands (its completion wakes this work again).
        %h = scf.if %hasf -> (i64) {
          %e = func.call @enter(%cs, %f, %rec, %y, %now) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          %hv = layout.load %f, @card::@h : !llvm.ptr -> i64
          %v = arith.select %ok, %hv, %c0 : i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %h : i64
      }
      %y1 = arith.addi %y, %hh : i64
      %y2 = arith.addi %y1, %gap : i64
      scf.yield %y2 : i64
    }
    return %c0 : i64
  }

  func.func private @listener(%cs: !llvm.ptr, %what: i64, %id: i64) {
    %slot = layout.load %cs, @cards::@slot : !llvm.ptr -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    return
  }

  func.func private @desk_changed(%cs: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %evd = layout.constant @DESK_EV_DISPLAY
    %evs = layout.constant @DESK_EV_SCHEME
    %rr = layout.constant @CARDS_R_REBUILD
    %ds = arith.ori %evd, %evs : i64
    %rb = arith.andi %bits, %ds : i64
    %is = arith.cmpi ne, %rb, %c0 : i64
    scf.if %is {
      %rp = layout.addr %cs, @cards::@req : !llvm.ptr
      %x = llvm.atomicrmw _or %rp, %rr acq_rel : !llvm.ptr, i64
      %slot = layout.load %cs, @cards::@slot : !llvm.ptr -> i64
      llvm.call @chrome_kick(%slot) : (i64) -> ()
    }
    return
  }

  func.func @cards_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nmax = layout.constant @NOTIFY_MAX
    %rr = layout.constant @CARDS_R_REBUILD
    %sz = layout.size @cards
    %rsz = layout.size @notification
    %sb = arith.muli %rsz, %nmax : i64
    %cs = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %snap = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %cs, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %snap, %null : !llvm.ptr
    %oom = arith.ori %n1, %n2 : i1
    cf.cond_br %oom, ^oom, ^init
  ^oom:
    // free(null) does nothing: whichever allocation succeeded goes.
    llvm.call @free(%cs) : (!llvm.ptr) -> ()
    llvm.call @free(%snap) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^init:
    layout.store %snap, %cs, @cards::@snap : !llvm.ptr, !llvm.ptr
    %gp = llvm.mlir.addressof @g : !llvm.ptr
    %gv = llvm.ptrtoint %cs : !llvm.ptr to i64
    llvm.store %gv, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    layout.store %rr, %cs, @cards::@req : i64, !llvm.ptr
    %ops = llvm.mlir.addressof @ops : !llvm.ptr
    %pfn = work.fn_addr @pointer
    layout.store %pfn, %ops, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    %wfn = work.fn_addr @work
    %slot = llvm.call @chrome_client(%wfn, %cs) : (!llvm.ptr, !llvm.ptr) -> i64
    %sbad = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %sbad, ^ret(%slot : i64), ^listen
  ^listen:
    layout.store %slot, %cs, @cards::@slot : i64, !llvm.ptr
    %lfn = work.fn_addr @listener
    %e1 = llvm.call @notify_listen(%lfn, %cs) : (!llvm.ptr, !llvm.ptr) -> i64
    %dfn = work.fn_addr @desk_changed
    %e2 = llvm.call @desk_listen(%dfn, %cs) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    %b1 = arith.cmpi slt, %e1, %c0 : i64
    %r = arith.select %b1, %e1, %e2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @cards_shown() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nslots = layout.constant @CARDS_SLOTS
    %live = layout.constant @CARD_LIVE
    %g = llvm.mlir.addressof @g : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %cs = llvm.inttoptr %v : i64 to !llvm.ptr
    %has = llvm.icmp "ne" %cs, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %n = scf.for %i = %c0 to %nslots step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %c = func.call @card(%cs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %st = layout.load %c, @card::@state : !llvm.ptr -> i64
        %l = arith.cmpi eq, %st, %live : i64
        %one = arith.extui %l : i1 to i64
        %a = arith.addi %acc, %one : i64
        scf.yield %a : i64
      }
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

}
