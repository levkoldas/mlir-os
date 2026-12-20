// The on-screen display (docs/DESIGN.md Components "OSD", Layout "OSD"): a
// frosted TH_OSD square (TH_R_WINDOW corners, the overlay shadow),
// centred horizontally with its centre at TH_OSD_Y_PM of the display
// height, showing the master volume: its icon by level (volume at 0,
// volume-1 below 50, volume-2 from 50, volume-mute when muted; Lucide, two
// TH_SP_XL wide, TH_INK1), the value in Headline (Geist 600, 20/26;
// "Muted" when muted) and a TH_R_XS level bar (TH_ACCENT fill on a
// TH_CONTROL track).  It appears over TH_MS_MICRO (opacity), stays
// TH_MS_OSD_HOLD after the last change and fades out over TH_MS_MICRO.
//
// Keys: XF86AudioRaiseVolume / XF86AudioLowerVolume step the volume by
// OSD_STEP (audio_set_volume, clamped to 0..100; a muted output is
// unmuted first, as macOS and GNOME do) and XF86AudioMute toggles the mute
// (audio_set_mute), bound with DESK_BIND_ALWAYS so they work during a
// grab and on the lock screen; the binding runs in the hub task, changes
// the volume (media/volume.mlir: a 10 ms ramp, no blocking) and asks the
// chrome task to show the OSD (even when the value is at its limit, as
// feedback).  A change from elsewhere (the shell's `volume` command)
// arrives as EV_VOLUME on the event bus (notify_bus_listen) and shows it
// too.  The icons are all in the scene; a level change recolours them
// (the shown one opaque, the others transparent), sets the text and the
// fill's width: no layout but the value's.  The scene is built when the
// OSD first shows and again after a display or scheme change.
//
// API:
//   osd_start() -> 0 | -ENOMEM | a registration error; chrome_start's
//   osd_shown() -> i1: the OSD is up (tests)
//   osd_step(v, dir) -> the volume after a step up (dir > 0) or down from
//       v, clamped to 0..100
// Costs: a show O(icons) edits plus one text layout; idle: nothing (the
// fade is the only deadline, while shown).
// State: @osd (guest/layout/osd.mlir), allocated by osd_start.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @theme_color(i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @icon_add(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
  llvm.func @chrome_client(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @chrome_kick(i64)
  llvm.func @chrome_style(!llvm.ptr, i64, i64, i64)
  llvm.func @chrome_measure(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bar_kick()
  llvm.func @bar_fmt_pct(!llvm.ptr, i64, i64) -> i64
  llvm.func @desk_display(!llvm.ptr) -> i64
  llvm.func @desk_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_bind(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @audio_volume() -> i64
  llvm.func @audio_muted() -> i1
  llvm.func @audio_set_volume(i64) -> i64
  llvm.func @audio_set_mute(i1)
  llvm.func @notify_bus_listen(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal @g(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @k_up("XF86AudioRaiseVolume")
  llvm.mlir.global internal constant @k_down("XF86AudioLowerVolume")
  llvm.mlir.global internal constant @k_mute("XF86AudioMute")
  llvm.mlir.global internal constant @s_muted("Muted")
  llvm.mlir.global internal constant @i_vol0("volume\00")
  llvm.mlir.global internal constant @i_vol1("volume-1\00")
  llvm.mlir.global internal constant @i_vol2("volume-2\00")
  llvm.mlir.global internal constant @i_volm("volume-mute\00")

  func.func private @tc(%role: i64) -> i64 {
    %c = llvm.call @theme_color(%role) : (i64) -> i64
    return %c : i64
  }

  func.func private @request(%o: !llvm.ptr, %bits: i64) {
    %rp = layout.addr %o, @osd::@req : !llvm.ptr
    %x = llvm.atomicrmw _or %rp, %bits acq_rel : !llvm.ptr, i64
    %slot = layout.load %o, @osd::@slot : !llvm.ptr -> i64
    llvm.call @chrome_kick(%slot) : (i64) -> ()
    return
  }

  func.func @osd_step(%v: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c100 = arith.constant 100 : i64
    %step = layout.constant @OSD_STEP
    %up = arith.cmpi sgt, %dir, %c0 : i64
    %nstep = arith.subi %c0, %step : i64
    %d = arith.select %up, %step, %nstep : i64
    %n = arith.addi %v, %d : i64
    %lo = arith.maxsi %n, %c0 : i64
    %r = arith.minsi %lo, %c100 : i64
    return %r : i64
  }

  // Icon variant for (volume, muted): 0 volume, 1 volume-1, 2 volume-2,
  // 3 volume-mute.
  func.func private @variant(%v: i64, %muted: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c50 = arith.constant 50 : i64
    %zero = arith.cmpi eq, %v, %c0 : i64
    %low = arith.cmpi slt, %v, %c50 : i64
    %a = arith.select %low, %c1, %c2 : i64
    %b = arith.select %zero, %c0, %a : i64
    %r = arith.select %muted, %c3, %b : i64
    return %r : i64
  }

  func.func private @icon_name(%k: i64) -> !llvm.ptr {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> !llvm.ptr
    case 1 { %p = llvm.mlir.addressof @i_vol1 : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 2 { %p = llvm.mlir.addressof @i_vol2 : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    case 3 { %p = llvm.mlir.addressof @i_volm : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    default { %p = llvm.mlir.addressof @i_vol0 : !llvm.ptr
      scf.yield %p : !llvm.ptr }
    return %r : !llvm.ptr
  }

  // Geometry (device px): the square's side and its top-left corner.
  func.func private @place(%o: !llvm.ptr) -> (i64, i64, i64) {
    %c2 = arith.constant 2 : i64
    %c1000 = arith.constant 1000 : i64
    %side0 = layout.constant @TH_OSD
    %pm = layout.constant @TH_OSD_Y_PM
    %s = layout.load %o, @osd::@scale : !llvm.ptr -> i64
    %dw = layout.load %o, @osd::@dw : !llvm.ptr -> i64
    %dh = layout.load %o, @osd::@dh : !llvm.ptr -> i64
    %side = arith.muli %side0, %s : i64
    %fx = arith.subi %dw, %side : i64
    %x = arith.divsi %fx, %c2 : i64
    %cy0 = arith.muli %dh, %pm : i64
    %cy = arith.divsi %cy0, %c1000 : i64
    %half = arith.divsi %side, %c2 : i64
    %y = arith.subi %cy, %half : i64
    return %side, %x, %y : i64, i64, i64
  }

  func.func private @display(%o: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %d = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @desk_display(%d) : (!llvm.ptr) -> i64
    %w = llvm.load %d : !llvm.ptr -> i64
    %hp = llvm.getelementptr %d[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %d[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    layout.store %w, %o, @osd::@dw : i64, !llvm.ptr
    layout.store %h, %o, @osd::@dh : i64, !llvm.ptr
    layout.store %s, %o, @osd::@scale : i64, !llvm.ptr
    return
  }

  // The value text for (v, muted) into buf: its length.
  func.func private @value_text(%buf: !llvm.ptr, %v: i64, %muted: i1) -> i64 {
    %c5 = arith.constant 5 : i64
    %cap = layout.constant @OSD_TEXT
    %r = scf.if %muted -> (i64) {
      %m = llvm.mlir.addressof @s_muted : !llvm.ptr
      %x = llvm.call @memcpy(%buf, %m, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c5 : i64
    } else {
      %n = llvm.call @bar_fmt_pct(%buf, %cap, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Track geometry inside the square: x, y, w, h (device px).
  func.func private @track(%s: i64) -> (i64, i64, i64, i64) {
    %c2 = arith.constant 2 : i64
    %side0 = layout.constant @TH_OSD
    %xl = layout.constant @TH_SP_XL
    %sm = layout.constant @TH_SP_SM
    %x = arith.muli %xl, %s : i64
    %h = arith.muli %sm, %s : i64
    %side = arith.muli %side0, %s : i64
    %y0 = arith.subi %side, %x : i64
    %y = arith.subi %y0, %h : i64
    %two = arith.muli %x, %c2 : i64
    %w = arith.subi %side, %two : i64
    return %x, %y, %w, %h : i64, i64, i64, i64
  }

  // The text's top-left corner for a value of width tw.
  func.func private @text_at(%s: i64, %tw: i64) -> (i64, i64) {
    %c2 = arith.constant 2 : i64
    %side0 = layout.constant @TH_OSD
    %xl = layout.constant @TH_SP_XL
    %md = layout.constant @TH_SP_MD
    %side = arith.muli %side0, %s : i64
    %fx = arith.subi %side, %tw : i64
    %x = arith.divsi %fx, %c2 : i64
    // Below the icon: TH_SP_XL + 2 TH_SP_XL + TH_SP_MD.
    %three = arith.constant 3 : i64
    %y0 = arith.muli %xl, %three : i64
    %y1 = arith.addi %y0, %md : i64
    %y = arith.muli %y1, %s : i64
    return %x, %y : i64, i64
  }

  // Shows (v, muted): edits the scene, returns 1 when it changed.
  func.func private @content(%o: !llvm.ptr, %v: i64, %muted: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %nicons = layout.constant @OSD_ICONS
    %cap = layout.constant @OSD_TEXT
    %face = layout.constant @FACE_SANS_SEMIBOLD
    %pxh = layout.constant @TH_PX_HEADLINE
    %ink1 = layout.constant @TH_INK1
    %acc = layout.constant @TH_ACCENT
    %scene = layout.load %o, @osd::@scene : !llvm.ptr -> !llvm.ptr
    %s = layout.load %o, @osd::@scale : !llvm.ptr -> i64
    %ov = layout.load %o, @osd::@vol : !llvm.ptr -> i64
    %om = layout.load %o, @osd::@muted : !llvm.ptr -> i64
    %mi = arith.extui %muted : i1 to i64
    %dv = arith.cmpi ne, %ov, %v : i64
    %dm = arith.cmpi ne, %om, %mi : i64
    %ch = arith.ori %dv, %dm : i1
    scf.if %ch {
      layout.store %v, %o, @osd::@vol : i64, !llvm.ptr
      layout.store %mi, %o, @osd::@muted : i64, !llvm.ptr
      %var = func.call @variant(%v, %muted) : (i64, i1) -> i64
      %icol = func.call @tc(%ink1) : (i64) -> i64
      scf.for %k = %c0 to %nicons step %c1 : i64 {
        %id = layout.load %o, @osd::@icon[%k] : !llvm.ptr -> i64
        %ok = arith.cmpi sge, %id, %c0 : i64
        scf.if %ok {
          %on = arith.cmpi eq, %k, %var : i64
          %col = arith.select %on, %icol, %c0 : i64
          %pid = arith.addi %id, %c1 : i64
          %e = llvm.call @scene_set_color(%scene, %pid, %col) : (!llvm.ptr, i64, i64) -> i64
        }
      }
      %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
      %n = func.call @value_text(%buf, %v, %muted) : (!llvm.ptr, i64, i1) -> i64
      %tid = layout.load %o, @osd::@text_id : !llvm.ptr -> i64
      %e1 = llvm.call @scene_set_text(%scene, %tid, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %px = arith.muli %pxh, %s : i64
      %tw0 = llvm.call @chrome_measure(%face, %px, %buf, %n) : (i64, i64, !llvm.ptr, i64) -> i64
      %tw = arith.maxsi %tw0, %c0 : i64
      %tx, %ty = func.call @text_at(%s, %tw) : (i64, i64) -> (i64, i64)
      %e2 = llvm.call @scene_set_origin(%scene, %tid, %tx, %ty) : (!llvm.ptr, i64, i64, i64) -> i64
      %trx, %try, %trw, %trh = func.call @track(%s) : (i64) -> (i64, i64, i64, i64)
      %lv = arith.select %muted, %c0, %v : i64
      %fw0 = arith.muli %trw, %lv : i64
      %fw = arith.divsi %fw0, %c100 : i64
      %fid = layout.load %o, @osd::@fill_id : !llvm.ptr -> i64
      %some = arith.cmpi sgt, %fw, %c0 : i64
      %fwc = arith.maxsi %fw, %c1 : i64
      %e3 = llvm.call @scene_set_rect(%scene, %fid, %trx, %try, %fwc, %trh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %ac = func.call @tc(%acc) : (i64) -> i64
      %fcol = arith.select %some, %ac, %c0 : i64
      %e4 = llvm.call @scene_set_color(%scene, %fid, %fcol) : (!llvm.ptr, i64, i64) -> i64
    }
    return %ch : i1
  }

  // Builds the scene (showing nothing yet: content sets the values) and
  // its surface; swaps it into a shown layer.  0 | -ENOMEM.
  func.func private @build(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %cap = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nicons = layout.constant @OSD_ICONS
    %xl = layout.constant @TH_SP_XL
    %rxs = layout.constant @TH_R_XS
    %ctl = layout.constant @TH_CONTROL
    %face = layout.constant @FACE_SANS_SEMIBOLD
    %pxh = layout.constant @TH_PX_HEADLINE
    %lhh = layout.constant @TH_LH_HEADLINE
    %ink1 = layout.constant @TH_INK1
    %side, %ox, %oy = func.call @place(%o) : (!llvm.ptr) -> (i64, i64, i64)
    %s = layout.load %o, @osd::@scale : !llvm.ptr -> i64
    %scene = llvm.call @scene_new(%side, %side, %cap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %noscene = llvm.icmp "eq" %scene, %null : !llvm.ptr
    cf.cond_br %noscene, ^ret(%enomem : i64), ^draw
  ^draw:
    // Icons: 2 TH_SP_XL wide, centred, TH_SP_XL from the top; stroke 4 px
    // (Lucide's 2 on 24 at this size, rounded to an even width).
    %ipx = arith.muli %xl, %c2 : i64
    %ipxd = arith.muli %ipx, %s : i64
    %fx = arith.subi %side, %ipxd : i64
    %ix = arith.divsi %fx, %c2 : i64
    %iy = arith.muli %xl, %s : i64
    %sf = arith.sitofp %s : i64 to f64
    %w4 = arith.constant 4.0 : f64
    %sw = arith.mulf %w4, %sf : f64
    scf.for %k = %c0 to %nicons step %c1 : i64 {
      %nm = func.call @icon_name(%k) : (i64) -> !llvm.ptr
      %nl = llvm.call @strlen(%nm) : (!llvm.ptr) -> i64
      %id = llvm.call @icon_add(%scene, %nm, %nl, %ix, %iy, %ipxd, %sw, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64, i64) -> i64
      layout.store %id, %o, @osd::@icon[%k] : i64, !llvm.ptr
    }
    %px = arith.muli %pxh, %s : i64
    %lh = arith.muli %lhh, %s : i64
    %tx, %ty = func.call @text_at(%s, %c0) : (i64, i64) -> (i64, i64)
    %icol = func.call @tc(%ink1) : (i64) -> i64
    %tb = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %tid = llvm.call @scene_add_text(%scene, %tx, %ty, %tb, %c0, %face, %px, %lh, %c0, %icol) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %tid, %o, @osd::@text_id : i64, !llvm.ptr
    %trx, %try, %trw, %trh = func.call @track(%s) : (i64) -> (i64, i64, i64, i64)
    %rad = arith.muli %rxs, %s : i64
    %tcol = func.call @tc(%ctl) : (i64) -> i64
    %t0 = llvm.call @scene_add_round_rect(%scene, %trx, %try, %trw, %trh, %rad, %tcol) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %fid = llvm.call @scene_add_round_rect(%scene, %trx, %try, %c1, %trh, %rad, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %fid, %o, @osd::@fill_id : i64, !llvm.ptr
    // Nothing shown yet: the next content call sets every value.
    layout.store %m1, %o, @osd::@vol : i64, !llvm.ptr
    layout.store %m1, %o, @osd::@muted : i64, !llvm.ptr
    %surf = llvm.call @surf_new_scene(%scene, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosurf = llvm.icmp "eq" %surf, %null : !llvm.ptr
    cf.cond_br %nosurf, ^nosurf, ^keep
  ^nosurf:
    llvm.call @scene_free(%scene) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^keep:
    %old = layout.load %o, @osd::@surf : !llvm.ptr -> !llvm.ptr
    %oldscene = layout.load %o, @osd::@scene : !llvm.ptr -> !llvm.ptr
    layout.store %scene, %o, @osd::@scene : !llvm.ptr, !llvm.ptr
    layout.store %surf, %o, @osd::@surf : !llvm.ptr, !llvm.ptr
    %had = llvm.icmp "ne" %old, %null : !llvm.ptr
    scf.if %had {
      %shown = layout.load %o, @osd::@shown : !llvm.ptr -> i64
      %on = arith.cmpi ne, %shown, %c0 : i64
      scf.if %on {
        %v = llvm.call @audio_volume() : () -> i64
        %m = llvm.call @audio_muted() : () -> i1
        %chg = func.call @content(%o, %v, %m) : (!llvm.ptr, i64, i1) -> i1
        %cm = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
        %sw2 = llvm.call @compositor_layer_swap(%old, %surf) : (!llvm.ptr, !llvm.ptr) -> i64
        %e = func.call @show_at(%o, %c0) : (!llvm.ptr, i64) -> i64
      }
      llvm.call @surf_release(%old) : (!llvm.ptr) -> ()
      llvm.call @scene_free(%oldscene) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Places the layer (opacity op, kept animations superseded).
  func.func private @show_at(%o: !llvm.ptr, %op: i64) -> i64 {
    %zo = layout.constant @DESK_Z_OVERLAY
    %zk = layout.constant @CHROME_Z_OSD
    %rw = layout.constant @TH_R_WINDOW
    %frost = layout.constant @MATERIAL_FROST
    %shadow = layout.constant @SHADOW_OVERLAY
    %z = arith.addi %zo, %zk : i64
    %side, %x, %y = func.call @place(%o) : (!llvm.ptr) -> (i64, i64, i64)
    %ssz = layout.size @comp_style
    %style = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @chrome_style(%style, %rw, %frost, %shadow) : (!llvm.ptr, i64, i64, i64) -> ()
    %surf = layout.load %o, @osd::@surf : !llvm.ptr -> !llvm.ptr
    %e = llvm.call @compositor_layer_show(%surf, %x, %y, %side, %side, %z, %op, %style) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %e : i64
  }

  // Fades to opacity op over TH_MS_MICRO (hiding at 0).
  func.func private @fade(%o: !llvm.ptr, %op: i64, %flags: i64) -> i64 {
    %ms = layout.constant @TH_MS_MICRO
    %curve = layout.constant @CURVE_EASE_OUT_QUINT
    %null = llvm.mlir.zero : !llvm.ptr
    %side, %x, %y = func.call @place(%o) : (!llvm.ptr) -> (i64, i64, i64)
    %surf = layout.load %o, @osd::@surf : !llvm.ptr -> !llvm.ptr
    %e = llvm.call @compositor_layer_animate(%surf, %x, %y, %side, %side, %op, %ms, %curve, %flags, %null, %null) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %e : i64
  }

  func.func private @work(%o: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %full = arith.constant 255 : i64
    %mega = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rs = layout.constant @OSD_R_SHOW
    %rr = layout.constant @OSD_R_REBUILD
    %hold = layout.constant @TH_MS_OSD_HOLD
    %hide = layout.constant @COMP_ANIM_HIDE
    %rp = layout.addr %o, @osd::@req : !llvm.ptr
    %req = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    %rb = arith.andi %req, %rr : i64
    %isrb = arith.cmpi ne, %rb, %c0 : i64
    scf.if %isrb {
      func.call @display(%o) : (!llvm.ptr) -> ()
      %scene = layout.load %o, @osd::@scene : !llvm.ptr -> !llvm.ptr
      %built = llvm.icmp "ne" %scene, %null : !llvm.ptr
      scf.if %built {
        %e = func.call @build(%o) : (!llvm.ptr) -> i64
      }
    }
    %sb = arith.andi %req, %rs : i64
    %show = arith.cmpi ne, %sb, %c0 : i64
    scf.if %show {
      %scene = layout.load %o, @osd::@scene : !llvm.ptr -> !llvm.ptr
      %first = llvm.icmp "eq" %scene, %null : !llvm.ptr
      %eb = scf.if %first -> (i64) {
        func.call @display(%o) : (!llvm.ptr) -> ()
        %e = func.call @build(%o) : (!llvm.ptr) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %c0 : i64
      }
      %ok = arith.cmpi eq, %eb, %c0 : i64
      scf.if %ok {
        %v = llvm.call @audio_volume() : () -> i64
        %m = llvm.call @audio_muted() : () -> i1
        %chg = func.call @content(%o, %v, %m) : (!llvm.ptr, i64, i1) -> i1
        %surf = layout.load %o, @osd::@surf : !llvm.ptr -> !llvm.ptr
        scf.if %chg {
          %cm = llvm.call @surf_commit_scene(%surf) : (!llvm.ptr) -> i64
        }
        %shown = layout.load %o, @osd::@shown : !llvm.ptr -> i64
        %was = arith.cmpi ne, %shown, %c0 : i64
        // Appearing: from opacity 0; shown or fading: back to full.
        scf.if %was {
          %e = func.call @fade(%o, %full, %c0) : (!llvm.ptr, i64, i64) -> i64
        } else {
          %e0 = func.call @show_at(%o, %c0) : (!llvm.ptr, i64) -> i64
          %e = func.call @fade(%o, %full, %c0) : (!llvm.ptr, i64, i64) -> i64
        }
        layout.store %c1, %o, @osd::@shown : i64, !llvm.ptr
        %hns = arith.muli %hold, %mega : i64
        %at = arith.addi %now, %hns : i64
        layout.store %at, %o, @osd::@hide_at : i64, !llvm.ptr
      }
    }
    %at = layout.load %o, @osd::@hide_at : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %at, %c0 : i64
    %due = arith.cmpi sle, %at, %now : i64
    %go = arith.andi %has, %due : i1
    scf.if %go {
      %e = func.call @fade(%o, %c0, %hide) : (!llvm.ptr, i64, i64) -> i64
      layout.store %c0, %o, @osd::@shown : i64, !llvm.ptr
      layout.store %c0, %o, @osd::@hide_at : i64, !llvm.ptr
    }
    %dl = layout.load %o, @osd::@hide_at : !llvm.ptr -> i64
    return %dl : i64
  }

  // Key bindings (hub task); ctx is the state.
  func.func private @key_up(%o: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    func.call @step(%o, %c1) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }

  func.func private @key_down(%o: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    func.call @step(%o, %m1) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }

  func.func private @step(%o: !llvm.ptr, %dir: i64) {
    %false = arith.constant false
    %rs = layout.constant @OSD_R_SHOW
    %m = llvm.call @audio_muted() : () -> i1
    scf.if %m {
      llvm.call @audio_set_mute(%false) : (i1) -> ()
    }
    %v = llvm.call @audio_volume() : () -> i64
    %n = func.call @osd_step(%v, %dir) : (i64, i64) -> i64
    %e = llvm.call @audio_set_volume(%n) : (i64) -> i64
    func.call @request(%o, %rs) : (!llvm.ptr, i64) -> ()
    llvm.call @bar_kick() : () -> ()
    return
  }

  func.func private @key_mute(%o: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %rs = layout.constant @OSD_R_SHOW
    %one = arith.constant 1 : i32
    // A held mute key repeats: toggle on the press only.
    %val = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %press = arith.cmpi eq, %val, %one : i32
    scf.if %press {
      %m = llvm.call @audio_muted() : () -> i1
      %nm = arith.xori %m, %true : i1
      llvm.call @audio_set_mute(%nm) : (i1) -> ()
      func.call @request(%o, %rs) : (!llvm.ptr, i64) -> ()
      llvm.call @bar_kick() : () -> ()
    }
    return %c1 : i64
  }

  func.func private @desk_changed(%o: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %evd = layout.constant @DESK_EV_DISPLAY
    %evs = layout.constant @DESK_EV_SCHEME
    %rr = layout.constant @OSD_R_REBUILD
    %ds = arith.ori %evd, %evs : i64
    %rb = arith.andi %bits, %ds : i64
    %is = arith.cmpi ne, %rb, %c0 : i64
    scf.if %is {
      func.call @request(%o, %rr) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @bus_event(%o: !llvm.ptr, %ev: !llvm.ptr) {
    %kv = layout.constant @EV_VOLUME
    %rs = layout.constant @OSD_R_SHOW
    %k = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
    %is = arith.cmpi eq, %k, %kv : i64
    scf.if %is {
      func.call @request(%o, %rs) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Binds key `name` (nlen bytes) to fn: 0 | an error.
  func.func private @bind(%o: !llvm.ptr, %name: !llvm.ptr, %nlen: i64, %fn: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %always = layout.constant @DESK_BIND_ALWAYS
    %code = llvm.call @ui_key_lookup(%name, %nlen) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %code, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %code : i64
    } else {
      %e = llvm.call @desk_bind(%always, %code, %fn, %o) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @osd_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @osd
    %o = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %o, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^init
  ^init:
    %g = llvm.mlir.addressof @g : !llvm.ptr
    %ov = llvm.ptrtoint %o : !llvm.ptr to i64
    llvm.store %ov, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %wfn = work.fn_addr @work
    %slot = llvm.call @chrome_client(%wfn, %o) : (!llvm.ptr, !llvm.ptr) -> i64
    %sbad = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %sbad, ^ret(%slot : i64), ^keys
  ^keys:
    layout.store %slot, %o, @osd::@slot : i64, !llvm.ptr
    %ku = llvm.mlir.addressof @k_up : !llvm.ptr
    %kd = llvm.mlir.addressof @k_down : !llvm.ptr
    %km = llvm.mlir.addressof @k_mute : !llvm.ptr
    %fu = work.fn_addr @key_up
    %fd = work.fn_addr @key_down
    %fm = work.fn_addr @key_mute
    %e1 = func.call @bind(%o, %ku, %c20, %fu) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e2 = func.call @bind(%o, %kd, %c20, %fd) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e3 = func.call @bind(%o, %km, %c13, %fm) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %lfn = work.fn_addr @desk_changed
    %e4 = llvm.call @desk_listen(%lfn, %o) : (!llvm.ptr, !llvm.ptr) -> i64
    %bfn = work.fn_addr @bus_event
    %e5 = llvm.call @notify_bus_listen(%bfn, %o) : (!llvm.ptr, !llvm.ptr) -> i64
    %b1 = arith.cmpi slt, %e1, %c0 : i64
    %b2 = arith.cmpi slt, %e2, %c0 : i64
    %b3 = arith.cmpi slt, %e3, %c0 : i64
    %b4 = arith.cmpi slt, %e4, %c0 : i64
    %r45 = arith.select %b4, %e4, %e5 : i64
    %r3 = arith.select %b3, %e3, %r45 : i64
    %r2 = arith.select %b2, %e2, %r3 : i64
    %r = arith.select %b1, %e1, %r2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @osd_shown() -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %g = llvm.mlir.addressof @g : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %o = llvm.inttoptr %v : i64 to !llvm.ptr
    %has = llvm.icmp "ne" %o, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %sh = layout.load %o, @osd::@shown : !llvm.ptr -> i64
      %on = arith.cmpi ne, %sh, %c0 : i64
      scf.yield %on : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

}
