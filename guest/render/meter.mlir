// Audio meter: while audio plays, the compositor shows a panel in the
// bottom-left corner with a peak bar and a spectrum curve of the system
// output (media/sink.mlir's output tap).
//
// The meter is a scene surface (render/surface.mlir surf_new_scene): a
// 272 x 112 logical-pixel producer surface (times the display scale,
// compositor_scale, taken at the start) whose content is a retained
// scene of its own on a transparent background (the bar a rect, the
// spectrum 31 line segments).  Its task only edits the scene and commits
// it (surf_commit_scene: a snapshot with the scene's damage); the
// compositor draws the snapshot's damage into the surface's buffer, on
// the GPU when it renders with the GPU renderer (gpur_render_image into
// the buffer's render-target texture), else with the CPU renderer.  The
// compositor shows the surface as a layer (compositor_layer_show)
// TH_SP_MD logical pixels from the left and bottom edges in the design
// system's overlay dress (docs/DESIGN.md: frosted, TH_R_WINDOW corners,
// SHADOW_OVERLAY), so the meter never edits the display's scene and a
// refresh costs the compositor only the surface's damage.
//
// meter_start() -> 0 | -ENOMEM: called by compositor_start once the
// compositor runs.  It makes the scene and its surface and starts the
// meter task.  The task blocks in audio_tap_wait until frames
// are played; then, every 50 ms (a timer sleep; 100 or 200 ms while the
// system is loaded or overloaded: meter_period), it reads the latest 512
// samples and the peak of the last 100 ms (audio_peak: a segment-tree
// range maximum), moves the bar and the segments (scene_set_rect,
// scene_set_line, scene_set_color) and commits.  When an interval brings
// no new frame the layer is hidden (compositor_layer_hide) and the task
// goes back to waiting, so silence costs nothing.  The meter is
// transient content: compositor_transient(+1) before it shows, (-1)
// after it hid, so the compositor's report lines describe frames without
// it.
//
// Spectrum: the 512 samples weighted by the Hann window w[i] = 1/2 -
// 1/2 cos(2 pi i / 512) (cos by approx.cos within 4 ulp of f32; periodic
// form; F. J. Harris, "On the Use of
// Windows for Harmonic Analysis with the Discrete Fourier Transform",
// Proc. IEEE 1978: -31 dB first sidelobe, against -13 dB unwindowed)
// through fft_r32 (lib/math/fft.mlir: real 512-point transform, packed
// spectrum, O(n log n)), bins 1..255 grouped
// into 32 bands with edges e_b = 1 + b + floor(223 b^2 / 1024) (narrow
// bands at low frequencies, about 94 Hz per bin at 48 kHz), each band's
// largest |X|^2 shown on a continuous log scale (log2(|X|^2 2^20) - 8 in
// 3 dB steps of 80/28 pixels, clamped to 0..80; the logarithm is
// approx.log2 within 8 ulp, far below a pixel) as a point 8 pixels apart;
// the 32 points are joined by the segments, in TH_ACCENT.  The peak
// bar's length is peak / 32768 of 256 pixels, TH_OK, TH_WARNING from -6
// dBFS, TH_CRITICAL from -1 dBFS (docs/DESIGN.md State).  Every length is
// logical pixels times the scale; colours are read from the current
// scheme at each refresh.  O(512 log 512) per refresh.
// State: @meter in guest/layout/meter.mlir.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @resctl_level() -> i64
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @audio_peak(i64) -> i64
  llvm.func @audio_tap(!llvm.ptr, i64) -> i64
  llvm.func @audio_tap_wait(i64) -> i64
  llvm.func @fft_r32(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_scale() -> i64
  func.func private @theme_color(i64) -> i64
  llvm.func @compositor_transient(i64) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_line(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_line(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64

  func.func private @id(%m: !llvm.ptr, %i: i64) -> i64 {
    %v = layout.load %m, @meter::@ids[%i] : !llvm.ptr -> i64
    return %v : i64
  }

  // Band edge b (0..32): 1 + b + floor(223 b^2 / 1024).
  func.func private @edge(%b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c223 = arith.constant 223 : i64
    %c1024 = arith.constant 1024 : i64
    %b2 = arith.muli %b, %b : i64
    %q0 = arith.muli %b2, %c223 : i64
    %q = arith.divui %q0, %c1024 : i64
    %e0 = arith.addi %c1, %b : i64
    %e = arith.addi %e0, %q : i64
    return %e : i64
  }

  // Height in pixels (0..80) of band b of the transformed buffer.
  func.func private @band(%fft: !llvm.ptr, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zf = arith.constant 0.0 : f64
    %zero32 = arith.constant 0.0 : f32
    %twelve = arith.constant 12.0 : f32
    %px_per_step = arith.constant 2.85714293 : f32
    %top = arith.constant 80.0 : f32
    %lo = func.call @edge(%b) : (i64) -> i64
    %b1 = arith.addi %b, %c1 : i64
    %hi = func.call @edge(%b1) : (i64) -> i64
    %pw = scf.for %k = %lo to %hi step %c1 iter_args(%m = %zf) -> (f64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %re = llvm.getelementptr %fft[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %im = llvm.getelementptr %re[1] : (!llvm.ptr) -> !llvm.ptr, f32
      %a32 = llvm.load %re : !llvm.ptr -> f32
      %bb32 = llvm.load %im : !llvm.ptr -> f32
      %a = arith.extf %a32 : f32 to f64
      %bb = arith.extf %bb32 : f32 to f64
      %aa = arith.mulf %a, %a : f64
      %b2 = arith.mulf %bb, %bb : f64
      %p = arith.addf %aa, %b2 : f64
      %m1 = arith.maximumf %m, %p : f64
      scf.yield %m1 : f64
    }
    // log2(|X|^2 2^20) - 8 = log2 |X|^2 + 12 steps of 3 dB, 80 pixels per
    // 28 steps; a silent band (-inf) and NaN become 0.
    %p32 = arith.truncf %pw : f64 to f32
    %lg = approx.log2 %p32 ulp 8 : f32
    %d = arith.addf %lg, %twelve : f32
    %hf = arith.mulf %d, %px_per_step : f32
    %low = arith.cmpf ult, %hf, %zero32 : f32
    %h0 = arith.select %low, %zero32, %hf : f32
    %high = arith.cmpf ogt, %h0, %top : f32
    %h1 = arith.select %high, %top, %h0 : f32
    %h = arith.fptosi %h1 : f32 to i64
    return %h : i64
  }

  // Commits the meter scene to its surface (a snapshot with the scene's
  // damage; the compositor draws it).
  func.func private @draw(%m: !llvm.ptr) {
    %sf = layout.load %m, @meter::@surf : !llvm.ptr -> !llvm.ptr
    %cm = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    return
  }

  // Shows the layer TH_SP_MD logical pixels from the display's left and
  // bottom edges (again after a display change), above every other
  // layer, frosted with TH_R_WINDOW corners and the overlay shadow.
  func.func private @place(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %lw = arith.constant 272 : i64
    %lh = arith.constant 112 : i64
    %zz = arith.constant 1000 : i64
    %sf = layout.load %m, @meter::@surf : !llvm.ptr -> !llvm.ptr
    %s = layout.load %m, @meter::@scale : !llvm.ptr -> i64
    %w = arith.muli %lw, %s : i64
    %h = arith.muli %lh, %s : i64
    %md = layout.constant @TH_SP_MD
    %mg = arith.muli %md, %s : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rs = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %dh = llvm.load %hp : !llvm.ptr -> i64
    %y0 = arith.subi %dh, %h : i64
    %y1 = arith.subi %y0, %mg : i64
    %y = arith.maxsi %y1, %c0 : i64
    %ssz = layout.size @comp_style
    %st = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rw = layout.constant @TH_R_WINDOW
    %rad = arith.muli %rw, %s : i64
    %frost = layout.constant @MATERIAL_FROST
    %shadow = layout.constant @SHADOW_OVERLAY
    layout.store %rad, %st, @comp_style::@radius : i64, !llvm.ptr
    layout.store %frost, %st, @comp_style::@material : i64, !llvm.ptr
    layout.store %shadow, %st, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %st, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %c0, %st, @comp_style::@border_color : i64, !llvm.ptr
    %sflags1 = arith.constant 0 : i64
    layout.store %sflags1, %st, @comp_style::@flags : i64, !llvm.ptr
    %r = llvm.call @compositor_layer_show(%sf, %mg, %y, %w, %h, %zz, %c255, %st) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return
  }

  // One refresh from the latest samples (in @pcm) and the 100 ms peak.
  func.func private @refresh(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c104 = arith.constant 104 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c272 = arith.constant 272 : i64
    %n = arith.constant 512 : i64
    %c32768 = arith.constant 32768 : i64
    %win = arith.constant 4800 : i64
    %orange_at = arith.constant 16384 : i64
    %red_at = arith.constant 29205 : i64
    %okr = layout.constant @TH_OK
    %warnr = layout.constant @TH_WARNING
    %critr = layout.constant @TH_CRITICAL
    %accr = layout.constant @TH_ACCENT
    %inv = arith.constant 3.0517578125e-05 : f64
    %zf = arith.constant 0.0 : f64
    // Surface coordinates (logical pixels times the scale): the bar 8 in,
    // the spectrum's base line at y = 104.
    %s = layout.load %m, @meter::@scale : !llvm.ptr -> i64
    %sc = layout.load %m, @meter::@scene : !llvm.ptr -> !llvm.ptr
    %y = arith.constant 0 : i64
    %i0 = func.call @id(%m, %c0) : (!llvm.ptr, i64) -> i64
    // Peak bar.
    %pk0 = llvm.call @audio_peak(%win) : (i64) -> i64
    %pk = arith.maxsi %pk0, %c0 : i64
    %len0 = arith.muli %pk, %c256 : i64
    %len1 = arith.muli %len0, %s : i64
    %len = arith.divsi %len1, %c32768 : i64
    %bx = arith.muli %c8, %s : i64
    %by = arith.muli %c8, %s : i64
    %bh = arith.muli %c12, %s : i64
    %r1 = llvm.call @scene_set_rect(%sc, %i0, %bx, %by, %len, %bh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %loud = arith.cmpi sge, %pk, %orange_at : i64
    %clip = arith.cmpi sge, %pk, %red_at : i64
    %r_or = arith.select %loud, %warnr, %okr : i64
    %role = arith.select %clip, %critr, %r_or : i64
    %color = func.call @theme_color(%role) : (i64) -> i64
    %r2 = llvm.call @scene_set_color(%sc, %i0, %color) : (!llvm.ptr, i64, i64) -> i64
    %line = func.call @theme_color(%accr) : (i64) -> i64
    // Spectrum of the Hann-windowed samples.
    %pcm = layout.load %m, @meter::@pcm : !llvm.ptr -> !llvm.ptr
    %hann = layout.load %m, @meter::@hann : !llvm.ptr -> !llvm.ptr
    %fft = layout.load %m, @meter::@fft : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %sp : !llvm.ptr -> i16
      %sf = arith.sitofp %s16 : i16 to f64
      %wq = llvm.getelementptr %hann[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %wv = llvm.load %wq : !llvm.ptr -> f64
      %v0 = arith.mulf %sf, %wv : f64
      %v = arith.mulf %v0, %inv : f64
      %v32 = arith.truncf %v : f64 to f32
      %re = llvm.getelementptr %fft[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %v32, %re : f32, !llvm.ptr
    }
    // The transform's work area follows the n samples.
    %work = llvm.getelementptr %fft[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %rf = llvm.call @fft_r32(%fft, %work, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %b104 = arith.muli %c104, %s : i64
    %base = arith.addi %y, %b104 : i64
    %step = arith.muli %c8, %s : i64
    %h00 = func.call @band(%fft, %c0) : (!llvm.ptr, i64) -> i64
    %h0 = arith.muli %h00, %s : i64
    %py0 = arith.subi %base, %h0 : i64
    %last = scf.for %b = %c1 to %c32 step %c1 iter_args(%py = %py0) -> (i64) : i64 {
      %hb0 = func.call @band(%fft, %b) : (!llvm.ptr, i64) -> i64
      %hb = arith.muli %hb0, %s : i64
      %pyb = arith.subi %base, %hb : i64
      %b1 = arith.subi %b, %c1 : i64
      %xo1 = arith.muli %b1, %step : i64
      %xo2 = arith.muli %b, %step : i64
      %xa = arith.addi %bx, %xo1 : i64
      %xb = arith.addi %bx, %xo2 : i64
      %li = func.call @id(%m, %b) : (!llvm.ptr, i64) -> i64
      %rl = llvm.call @scene_set_line(%sc, %li, %xa, %py, %xb, %pyb) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %rc = llvm.call @scene_set_color(%sc, %li, %line) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %pyb : i64
    }
    return
  }

  // The refresh period: 50 ms, doubled per overload level of the joint
  // resource controller (core/resctl.mlir; spec 5.5 "reduce optional
  // animation"): 100 ms when loaded, 200 ms when overloaded.
  func.func @meter_period() -> i64 {
    %base = arith.constant 50000000 : i64
    %lv = llvm.call @resctl_level() : () -> i64
    %p = arith.shli %base, %lv : i64
    return %p : i64
  }

  // The meter task: wait for audio, refresh every meter_period while
  // frames arrive, hide on silence.
  func.func private @run(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = arith.constant 512 : i64
    %pcm = layout.load %m, @meter::@pcm : !llvm.ptr -> !llvm.ptr
    %seen0 = llvm.call @audio_tap(%pcm, %n) : (!llvm.ptr, i64) -> i64
    %go0 = arith.cmpi sge, %seen0, %c0 : i64
    %end = scf.while (%seen = %seen0, %go = %go0) : (i64, i1) -> i64 {
      scf.condition(%go) %seen : i64
    } do {
    ^bb0(%seen: i64):
      %t = llvm.call @audio_tap_wait(%seen) : (i64) -> i64
      %ok = arith.cmpi sge, %t, %c0 : i64
      %next = scf.if %ok -> (i64) {
        %c1 = arith.constant 1 : i64
        %cm1 = arith.constant -1 : i64
        %on = llvm.call @compositor_transient(%c1) : (i64) -> i64
        %t1 = llvm.call @audio_tap(%pcm, %n) : (!llvm.ptr, i64) -> i64
        func.call @refresh(%m) : (!llvm.ptr) -> ()
        func.call @draw(%m) : (!llvm.ptr) -> ()
        func.call @place(%m) : (!llvm.ptr) -> ()
        %last = scf.while (%s = %t1) : (i64) -> i64 {
          %pd = func.call @meter_period() : () -> i64
          %sl = llvm.call @sleep_ns(%pd) : (i64) -> i1
          %t2 = llvm.call @audio_tap(%pcm, %n) : (!llvm.ptr, i64) -> i64
          %moved = arith.cmpi ne, %t2, %s : i64
          scf.condition(%moved) %t2 : i64
        } do {
        ^bb1(%s2: i64):
          func.call @refresh(%m) : (!llvm.ptr) -> ()
          func.call @draw(%m) : (!llvm.ptr) -> ()
          func.call @place(%m) : (!llvm.ptr) -> ()
          scf.yield %s2 : i64
        }
        %sf = layout.load %m, @meter::@surf : !llvm.ptr -> !llvm.ptr
        %hid = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
        %off = llvm.call @compositor_transient(%cm1) : (i64) -> i64
        scf.yield %last : i64
      } else {
        scf.yield %t : i64
      }
      scf.yield %next, %ok : i64, i1
    }
    return %end : i64
  }

  func.func @meter_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c33 = arith.constant 33 : i64
    %n = arith.constant 512 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @meter
    %m = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %pb = arith.muli %n, %c2 : i64
    %hb = arith.muli %n, %c8 : i64
    // n f32 samples, then fft_r32's work area (n/2 complex).
    %fb = arith.muli %n, %c8 : i64
    %pcm = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
    %hann = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    %fft = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %f0 = llvm.icmp "eq" %m, %z : !llvm.ptr
    %f1 = llvm.icmp "eq" %pcm, %z : !llvm.ptr
    %f2 = llvm.icmp "eq" %hann, %z : !llvm.ptr
    %f3 = llvm.icmp "eq" %fft, %z : !llvm.ptr
    %f01 = arith.ori %f0, %f1 : i1
    %f23 = arith.ori %f2, %f3 : i1
    %fail = arith.ori %f01, %f23 : i1
    cf.cond_br %fail, ^undo(%enomem : i64), ^init
  ^init:
    layout.store %pcm, %m, @meter::@pcm : !llvm.ptr, !llvm.ptr
    layout.store %hann, %m, @meter::@hann : !llvm.ptr, !llvm.ptr
    layout.store %fft, %m, @meter::@fft : !llvm.ptr, !llvm.ptr
    %twopi = arith.constant 6.283185307179586 : f64
    %half = arith.constant 0.5 : f64
    %nf = arith.sitofp %n : i64 to f64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %if = arith.sitofp %i : i64 to f64
      %a0 = arith.mulf %twopi, %if : f64
      %a = arith.divf %a0, %nf : f64
      // Weights of i16 samples: 4 ulp of f32 is far below their 2^-15.
      %a32 = arith.truncf %a : f64 to f32
      %co32 = approx.cos %a32 ulp 4 bound 6.28318548 : f32
      %co = arith.extf %co32 : f32 to f64
      %hc = arith.mulf %half, %co : f64
      %w = arith.subf %half, %hc : f64
      %wp = llvm.getelementptr %hann[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %w, %wp : f64, !llvm.ptr
    }
    // The scene (transparent: the frost shows through; the bar and 31
    // segments, empty until the first refresh) and its surface, at the
    // display scale.
    %s = llvm.call @compositor_scale() : () -> i64
    layout.store %s, %m, @meter::@scale : i64, !llvm.ptr
    %lw = arith.constant 272 : i64
    %lh = arith.constant 112 : i64
    %sw = arith.muli %lw, %s : i64
    %sh = arith.muli %lh, %s : i64
    %c40 = arith.constant 40 : i64
    %clear = arith.constant 0 : i64
    %line = arith.constant 0 : i64
    %sc = llvm.call @scene_new(%sw, %sh, %c40, %clear) : (i64, i64, i64, i64) -> !llvm.ptr
    layout.store %sc, %m, @meter::@scene : !llvm.ptr, !llvm.ptr
    %g1 = llvm.icmp "eq" %sc, %z : !llvm.ptr
    cf.cond_br %g1, ^undo(%enomem : i64), ^surf
  ^surf:
    %sf = llvm.call @surf_new_scene(%sc, %clear) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %sf, %m, @meter::@surf : !llvm.ptr, !llvm.ptr
    %g0 = llvm.icmp "eq" %sf, %z : !llvm.ptr
    cf.cond_br %g0, ^undo(%enomem : i64), ^cmds
  ^cmds:
    %c32 = arith.constant 32 : i64
    %err = scf.for %i = %c0 to %c32 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %rect = arith.cmpi eq, %i, %c0 : i64
      %id = scf.if %rect -> (i64) {
        %r = llvm.call @scene_add_rect(%sc, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        scf.yield %r : i64
      } else {
        %r = llvm.call @scene_add_line(%sc, %c0, %c0, %c0, %c0, %line) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        scf.yield %r : i64
      }
      layout.store %id, %m, @meter::@ids[%i] : i64, !llvm.ptr
      %e1 = arith.minsi %e, %id : i64
      scf.yield %e1 : i64
    }
    %added = arith.cmpi sge, %err, %c0 : i64
    cf.cond_br %added, ^spawn, ^undo(%err : i64)
  ^spawn:
    %t = work.spawn @run(%m) interactive
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %none, ^undo(%enomem : i64), ^detach
  ^detach:
    // The meter lives as long as the compositor: nobody joins it.
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^undo(%r: i64):
    %hm0 = llvm.icmp "ne" %m, %z : !llvm.ptr
    scf.if %hm0 {
      %usf = layout.load %m, @meter::@surf : !llvm.ptr -> !llvm.ptr
      %usc = layout.load %m, @meter::@scene : !llvm.ptr -> !llvm.ptr
      %h1 = llvm.icmp "ne" %usf, %z : !llvm.ptr
      scf.if %h1 {
        llvm.call @surf_release(%usf) : (!llvm.ptr) -> ()
      }
      %h2 = llvm.icmp "ne" %usc, %z : !llvm.ptr
      scf.if %h2 {
        llvm.call @scene_free(%usc) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%pcm) : (!llvm.ptr) -> ()
    llvm.call @free(%hann) : (!llvm.ptr) -> ()
    llvm.call @free(%fft) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
